#!/usr/bin/env python3
"""
display_tracks.py — browser-based track visualiser (WSLg-compatible)

Replaces the X11/SDL2 GUI with a Flask web server that streams annotated
video as MJPEG and renders sensor charts as PNG via matplotlib.
No X11, Wayland, or SDL2 required — runs in any Windows browser over localhost.

Usage:
  python3 display_tracks.py                 # pick a batch-tracked video: date → video
                                            # (fetched from Drive / its zip if needed)
  python3 display_tracks.py --video "$VID"  # a specific local video, as before
Opens:  http://localhost:5000  (auto-launched in Windows browser)
Stop:   Ctrl+C in terminal, or click Quit in browser.
"""

import argparse, json, os, signal as _sig, sqlite3, subprocess, threading, time
from datetime import timedelta
from pathlib import Path

import cv2
import numpy as np

# Vision feature classifiers — live per-frame labels for all temp_ids
try:
    import sys as _sys, os as _os
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
    from vision_features.features.posture import extract_posture
    from vision_features.features.facing  import extract_facing
    from vision_features.schema import Posture, Facing, POSTURE_NAMES, FACING_NAMES, N_KP
    _VISION_AVAILABLE = True
except ImportError:
    _VISION_AVAILABLE = False

# Drive I/O layer
from drive_manager import DriveManager, DriveNotSyncedError, DriveUnavailableError

# session_id derivation — single source of truth, shared with track_and_dump.py
from track_and_dump import parse_filename, make_session_id
import config
import identity_record
import batch_videos
import identity_labels
import group_list
try:
    import cross_camera
except Exception as _e:
    cross_camera = None
    print(f"[viewer] WARNING: cross_camera not importable ({_e}) — zones toggle will be a no-op")


# ── optional deps checked at runtime ─────────────────────────────────────────
try:
    from flask import Flask, Response, request, jsonify
except ImportError:
    print("[viewer] Flask not found.  Run:  pip install flask --break-system-packages")
    raise

def log(msg):
    print(f"[viewer] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Shared playback state  (video thread writes, Flask threads read)
# ═══════════════════════════════════════════════════════════════════════════════
class _State:
    FF_SPEEDS = [1, 2, 4, 8, 12]

    def __init__(self):
        self._lock    = threading.Lock()
        self.paused   = False
        self.ff_idx   = 0
        self.ff_speed = 1
        self.quit     = False
        self.current_dt = None      # datetime | None — updated by video thread
        # feature-display toggles (all on by default)
        self.show_bbox      = True
        self.show_id        = True
        self.show_kp        = True
        self.show_pose      = True
        self.show_direction = True
        self.show_mask      = True
        self.show_zones     = True
        # hand labeling
        self.selected_tid = None    # track picked in the browser (highlighted)
        self._seek = None           # (frame_index, temp_id) requested by the browser
        self.redraw = False         # re-draw the paused frame (selection / label changed)

    def select(self, tid):
        with self._lock:
            self.selected_tid = tid
            self.redraw = True

    def request_seek(self, frame_index, tid=None):
        with self._lock:
            self._seek = (int(frame_index), tid)
            self.selected_tid = tid
            self.paused = True

    def take_seek(self):
        with self._lock:
            s, self._seek = self._seek, None
            return s

    def take_redraw(self):
        with self._lock:
            r, self.redraw = self.redraw, False
            return r

    def pause(self):
        with self._lock:
            self.paused = True

    def toggle_pause(self):
        with self._lock:
            self.paused = not self.paused
            return self.paused

    def cycle_ff(self):
        with self._lock:
            self.ff_idx   = (self.ff_idx + 1) % len(self.FF_SPEEDS)
            self.ff_speed = self.FF_SPEEDS[self.ff_idx]
            return self.ff_speed

    def toggle_feature(self, name):
        attr = f"show_{name}"
        with self._lock:
            if hasattr(self, attr):
                setattr(self, attr, not getattr(self, attr))
            return getattr(self, attr, None)

    def do_quit(self):
        with self._lock:
            self.quit = True

    def set_dt(self, dt):
        with self._lock:
            self.current_dt = dt

    def snapshot(self):
        with self._lock:
            return dict(paused=self.paused, ff_speed=self.ff_speed,
                        quit=self.quit,
                        show_bbox=self.show_bbox, show_id=self.show_id,
                        show_kp=self.show_kp, show_pose=self.show_pose,
                        show_direction=self.show_direction,
                        show_mask=self.show_mask,
                        show_zones=self.show_zones,
                        selected_tid=self.selected_tid,
                        current_dt=self.current_dt.isoformat()
                        if self.current_dt else None)

STATE = _State()

# Latest annotated JPEG (video thread writes, MJPEG generator reads)
_latest_jpeg      = None
_latest_jpeg_lock = threading.Lock()

# Hand labeling: what is on screen now (video thread writes, Flask reads)
_shown = {"frame_index": None, "dets": [], "W": None, "H": None, "fps": 25.0}
_shown_lock = threading.Lock()
LABELS = None          # identity_labels.SessionLabels (set in main)
HAND_LABELS = {}       # temp_id → cow_id, mirrors LABELS.current()
TRACK_INFO = {}        # temp_id → (first frame, last frame, rows)
SESSION_START = None   # datetime of frame 0
GROUP_LIST = None      # group_list.GroupList: the day's cows, to catch mistyped cow ids


# ═══════════════════════════════════════════════════════════════════════════════
# Drawing helpers (unchanged from original)
# ═══════════════════════════════════════════════════════════════════════════════
def id_color(tid):
    rng = np.random.default_rng(int(tid) * 123457)
    c = rng.integers(64, 255, size=3, dtype=np.uint8).tolist()
    return int(c[0]), int(c[1]), int(c[2])

def classify_frame_features(d: dict) -> dict | None:
    """
    Run posture + facing classifiers on a single detection dict.
    d must have "kps" (list of N_KP (x,y,v) tuples) and "kps_conf" (list[N_KP]).
    Returns {"posture": str|None, "facing": str|None} or None if unavailable.
    """
    if not _VISION_AVAILABLE:
        return None
    kps_raw  = d.get("kps")
    kps_conf = d.get("kps_conf")
    if not kps_raw or not kps_conf:
        return None
    try:
        # Reshape to (1, N_KP, 3) and (1, N_KP) for the vectorised extractors
        kps_arr  = np.array(kps_raw,  dtype=np.float32).reshape(1, N_KP, 3)
        kc_arr   = np.array(kps_conf, dtype=np.float32).reshape(1, N_KP)
        bbox_arr = np.array([[d["x1"], d["y1"], d["x2"], d["y2"]]],
                            dtype=np.float32)
        det_arr  = np.array([d.get("conf", 1.0)], dtype=np.float32)

        p_out = extract_posture(kps_arr, kc_arr, bbox_arr, det_arr)
        f_out = extract_facing(kps_arr, kc_arr, bbox_arr,
                               posture=p_out["posture"])

        posture_label = int(p_out["posture"][0])
        facing_label  = int(f_out["facing"][0])

        # Return None for uncertain — draw_box omits None parts from the label
        posture_str = (POSTURE_NAMES[Posture(posture_label)]
                       if posture_label != int(Posture.UNCERTAIN) else None)
        facing_str  = (FACING_NAMES[Facing(facing_label)]
                       if facing_label != int(Facing.UNCERTAIN) else None)

        # Never return the string "uncertain" — treat it as None
        if posture_str == "uncertain": posture_str = None
        if facing_str  == "uncertain": facing_str  = None

        # Only return a dict if at least one label is meaningful
        if posture_str is None and facing_str is None:
            return None
        return {"posture": posture_str, "facing": facing_str}
    except Exception:
        return None


def draw_mask_overlay(img, poly_pts, color, alpha=0.35, outline_thickness=1):
    """
    Fill a segmentation mask polygon with a translucent color, plus a thin
    outline. QA/visualization only — poly_pts is a list of [x,y] pixel
    coordinates in original-frame space (from track_and_dump.py's
    qa_masks/masks_part*.parquet, decoded from JSON).

    Drawn as a separate alpha-blended layer so it never fully occludes the
    frame underneath, and so draw_box()'s outline/label pills (called after
    this) render cleanly on top.
    """
    if not poly_pts or len(poly_pts) < 3:
        return
    pts = np.array(poly_pts, dtype=np.int32).reshape(-1, 1, 2)
    overlay = img.copy()
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
    cv2.polylines(img, [pts], isClosed=True, color=color,
                  thickness=outline_thickness, lineType=cv2.LINE_AA)


def draw_zones(img, zone_pairs, color=(0, 215, 255), thickness=2, alpha=0.12):
    """
    Draw each Boundary Rendezvous shared zone for this camera as a translucent
    dashed-looking polygon (thin fill + solid outline) with the partner
    camera's name labeled at its centroid. zone_pairs is this camera's rows
    from cross_camera._zone_pairs_for_camera() — each has "this_poly"
    (params.yaml pixel coords, this camera's own frame) and "partner_cam".
    QA/visualization only; never affects the actual boundary-rendezvous logic,
    which reads zone_a_poly/zone_b_poly from params.yaml directly.
    """
    if not zone_pairs:
        return
    for zp in zone_pairs:
        poly = zp.get("this_poly")
        if not poly or len(poly) < 3:
            continue
        pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
        overlay = img.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, dst=img)
        cv2.polylines(img, [pts], isClosed=True, color=color,
                      thickness=thickness, lineType=cv2.LINE_AA)
        cx = int(np.mean(pts[:, 0, 0])); cy = int(np.mean(pts[:, 0, 1]))
        label = f"\u2194 {zp.get('partner_cam', '?')}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(img, (cx - tw//2 - 6, cy - th - 8), (cx + tw//2 + 6, cy + 6),
                      (0, 0, 0), -1)
        cv2.putText(img, label, (cx - tw//2, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    color, 2, cv2.LINE_AA)


def draw_box(img, x1, y1, x2, y2, tid, conf=None, animal_id=None, features=None,
             show_bbox=True, show_id=True, show_pose=True, show_direction=True):
    """
    Draw bounding box with a two-line label stack above it:
        Line 1 (top)    — vision features: posture · facing  (only when available)
        Line 2 (bottom) — identity: "cow 6366 (t2)"  or  "id 2"
    conf is accepted for API compatibility but never displayed.

    features: dict with optional keys:
        "posture" : str  e.g. "standing" | "lying"   (shown only if show_pose)
        "facing"  : str  e.g. "left" | "right" | "toward" | "away"  (shown only if show_direction)

    show_bbox/show_id/show_pose/show_direction independently gate each visual element.
    """
    color = id_color(tid)
    x1,y1,x2,y2 = [int(round(float(v))) for v in (x1,y1,x2,y2)]
    if show_bbox:
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)

    font      = cv2.FONT_HERSHEY_SIMPLEX
    id_scale  = 0.55
    ft_scale  = 0.48
    pad       = 4

    # ── identity label ────────────────────────────────────────────────────────
    id_y0 = y1
    if show_id:
        id_lbl = (f"cow {animal_id} (t{int(tid)})" if animal_id is not None
                  else f"id {int(tid)}")
        (id_w, id_h), _ = cv2.getTextSize(id_lbl, font, id_scale, 2)
        id_pill_h = id_h + pad * 2
        id_y0     = max(0, y1 - id_pill_h)
        cv2.rectangle(img, (x1, id_y0), (x1 + id_w + pad*2, id_y0 + id_pill_h), color, -1)
        cv2.putText(img, id_lbl, (x1 + pad, id_y0 + id_h + pad - 1),
                    font, id_scale, (0,0,0), 2, cv2.LINE_AA)

    # ── features label (posture · facing) ────────────────────────────────────
    feat_parts = []
    if features:
        if show_pose      and features.get("posture"): feat_parts.append(features["posture"])
        if show_direction and features.get("facing"):  feat_parts.append(features["facing"])
    if feat_parts:
        ft_lbl = "  ·  ".join(feat_parts)
        (ft_w, ft_h), _ = cv2.getTextSize(ft_lbl, font, ft_scale, 1)
        ft_pill_h = ft_h + pad * 2
        ft_y0     = max(0, id_y0 - ft_pill_h)
        # slightly darker version of the track colour
        dark = tuple(max(0, int(c * 0.60)) for c in color)
        cv2.rectangle(img, (x1, ft_y0), (x1 + ft_w + pad*2, ft_y0 + ft_pill_h), dark, -1)
        cv2.putText(img, ft_lbl, (x1 + pad, ft_y0 + ft_h + pad - 1),
                    font, ft_scale, (255,255,255), 1, cv2.LINE_AA)

# Skeleton for the 26-kp cow-pose-estimation-2 scheme, taken directly from
# that Roboflow project's _annotations_coco.json "skeleton" array (there
# 1-indexed; converted to 0-indexed here). Replaces the old 19-kp
# BASE_EDGES/CUSTOM_EDGES list, which has no equivalent indices in this scheme.
EDGES = [
    (0, 1),   (1, 2),   (2, 0),              # nose - eye_r - eye_l triangle
    (2, 3),   (1, 3),                        # eyes - neck
    (3, 4),   (4, 5),   (5, 6),   (6, 7),    # neck - withers - spine_mid - sacrum - tail_base
    (7, 8),   (8, 9),                        # tail_base - tail_mid - tail_tip
    (4, 10),  (10, 11), (11, 12), (12, 13),  # withers - shoulder_L - carpus_L - fetlock_fore_L - hoof_fore_L
    (4, 14),  (14, 15), (15, 16), (16, 17),  # withers - shoulder_R - carpus_R - fetlock_fore_R - hoof_fore_R
    (6, 18),  (18, 19), (19, 20), (20, 21),  # sacrum - hip_L - hock_L - fetlock_back_L - hoof_back_L
    (6, 22),  (22, 23), (23, 24), (24, 25),  # sacrum - hip_R - hock_R - fetlock_back_R - hoof_back_R
]

def draw_pose(img, kps_xyv, color, kps_conf=None, kp_radius=3, sk_thickness=2,
              kp_thresh=0.0, kp_conf_thresh=0.30, hide_lowconf=False,
              show_index=False, index_scale=0.45, index_thickness=1, index_offset=6,
              show_kp=True, show_skeleton=True):
    K = len(kps_xyv)
    mask = [False]*K
    for i in range(K):
        x,y,v = kps_xyv[i]
        if v is None or float(v)<=kp_thresh: continue
        if hide_lowconf and kps_conf and i<len(kps_conf):
            try:
                if float(kps_conf[i])<kp_conf_thresh: continue
            except: pass
        mask[i]=True
    if show_kp:
        for i in range(K):
            if not mask[i]: continue
            x,y,_ = kps_xyv[i]
            xi,yi = int(round(x)),int(round(y))
            cv2.circle(img,(xi,yi),kp_radius,color,-1,lineType=cv2.LINE_AA)
            if show_index:
                s = str(i)
                cv2.putText(img,s,(xi+index_offset,yi-index_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,index_scale,(0,0,0),index_thickness+2,cv2.LINE_AA)
                cv2.putText(img,s,(xi+index_offset,yi-index_offset),
                            cv2.FONT_HERSHEY_SIMPLEX,index_scale,(255,255,255),index_thickness,cv2.LINE_AA)
    if show_skeleton:
        for (i,j) in EDGES:
            if i<K and j<K and mask[i] and mask[j]:
                xi,yi,_ = kps_xyv[i]; xj,yj,_ = kps_xyv[j]
                cv2.line(img,(int(round(xi)),int(round(yi))),(int(round(xj)),int(round(yj))),
                         color,sk_thickness,lineType=cv2.LINE_AA)


# ═══════════════════════════════════════════════════════════════════════════════
# SQLite track stream  (unchanged)
# ═══════════════════════════════════════════════════════════════════════════════
def load_kps_index(session_id, kps_parquet_path):
    """All of a session's keypoints, indexed by (frame_index, temp_id); None if none."""
    import pandas as pd
    kps_dir = Path(kps_parquet_path).parent
    part_files = sorted(kps_dir.glob("kps_part*.parquet"))
    if not part_files and Path(kps_parquet_path).exists():
        part_files = [Path(kps_parquet_path)]
    if not part_files:
        log(f"WARNING: no kps parquet files found in {kps_dir}")
        return None
    kps_df = pd.concat([pd.read_parquet(str(p), columns=["session_id", "frame_index",
                                                         "temp_id", "kps", "kps_kconf"])
                        for p in part_files], ignore_index=True)
    kps_df = kps_df[kps_df["session_id"] == session_id].copy()
    kps_df["frame_index"] = kps_df["frame_index"].astype(int)
    kps_df["temp_id"] = kps_df["temp_id"].astype(int)
    kps_df = kps_df.set_index(["frame_index", "temp_id"])
    log(f"kps parquet loaded: {len(part_files)} part(s), {len(kps_df)} rows for session")
    return kps_df


def stream_sqlite(db_path, session_id, start_frame=0, want_pose=False, kps_parquet_path="",
                  want_masks=False, masks_parquet_path="", preloaded_kps=False):
    """preloaded_kps: a load_kps_index() result to reuse (None = there are none);
    False = load them here."""
    import pandas as pd
    from datetime import datetime as _dt

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    kps_df = None
    if want_pose and preloaded_kps is not False:
        kps_df = preloaded_kps
    elif want_pose and kps_parquet_path:
        kps_dir  = Path(kps_parquet_path).parent
        kps_stem = Path(kps_parquet_path).name  # e.g. "kps.parquet" (ignored if parts exist)
        # Collect all part files (kps_part000.parquet, …) or fall back to the exact path
        part_files = sorted(kps_dir.glob("kps_part*.parquet"))
        if not part_files and Path(kps_parquet_path).exists():
            part_files = [Path(kps_parquet_path)]
        if part_files:
            kps_df = pd.concat([pd.read_parquet(str(p), columns=["session_id", "frame_index",
                                                                 "temp_id", "kps", "kps_kconf"])
                                for p in part_files], ignore_index=True)
            kps_df = kps_df[kps_df["session_id"]==session_id].copy()
            kps_df["frame_index"] = kps_df["frame_index"].astype(int)
            kps_df["temp_id"]     = kps_df["temp_id"].astype(int)
            kps_df = kps_df.set_index(["frame_index","temp_id"])
            log(f"kps parquet loaded: {len(part_files)} part(s), {len(kps_df)} rows for session")
        else:
            log(f"WARNING: no kps parquet files found in {kps_dir}")

    masks_df = None
    if want_masks and masks_parquet_path:
        masks_dir = Path(masks_parquet_path).parent
        # QA-only files, written by track_and_dump.py (cli.yaml save_masks) to qa_masks/
        # (local disk only — never on Drive, never in the main DB).
        part_files = sorted(masks_dir.glob("masks_part*.parquet"))
        if not part_files and Path(masks_parquet_path).exists():
            part_files = [Path(masks_parquet_path)]
        if part_files:
            masks_df = pd.concat([pd.read_parquet(str(p)) for p in part_files], ignore_index=True)
            masks_df = masks_df[masks_df["session_id"]==session_id].copy()
            masks_df["frame_index"] = masks_df["frame_index"].astype(int)
            masks_df["temp_id"]     = masks_df["temp_id"].astype(int)
            masks_df = masks_df.set_index(["frame_index","temp_id"])
            log(f"masks parquet loaded: {len(part_files)} part(s), {len(masks_df)} rows for session")
        else:
            log(f"draw_masks set but no qa_masks/masks_part*.parquet found in {masks_dir} "
                f"(re-run track_and_dump.py with save_masks: true in cli.yaml)")
    try:
        rows = conn.execute("""
            SELECT frame_index,frame_datetime,temp_id,det_conf,x1,y1,x2,y2,kps_conf,kps_parquet_row
            FROM raw_tracks WHERE session_id=? AND frame_index>=?
            ORDER BY frame_index,temp_id""", (session_id,start_frame)).fetchall()
        has_dt=True
    except sqlite3.OperationalError:
        rows = conn.execute("""
            SELECT frame_index,temp_id,det_conf,x1,y1,x2,y2,kps_conf,kps_parquet_row
            FROM raw_tracks WHERE session_id=? AND frame_index>=?
            ORDER BY frame_index,temp_id""", (session_id,start_frame)).fetchall()
        has_dt=False
    conn.close()
    cur_fi=cur_fdt=None; bucket=[]
    for row in rows:
        fi=row["frame_index"]; fdt=None
        if has_dt:
            r=row["frame_datetime"]
            if r:
                try: fdt=(_dt.utcfromtimestamp(r) if isinstance(r,(int,float)) else _dt.fromisoformat(str(r)))
                except: pass
        if cur_fi is None: cur_fi,cur_fdt=fi,fdt
        if fi!=cur_fi:
            yield cur_fi,cur_fdt,bucket; bucket=[]; cur_fi,cur_fdt=fi,fdt
        d={"temp_id":row["temp_id"] if row["temp_id"] is not None else -1,
           "conf":row["det_conf"] or 0.0,
           "x1":row["x1"],"y1":row["y1"],"x2":row["x2"],"y2":row["y2"]}
        if want_pose and kps_df is not None:
            try:
                krow=kps_df.loc[(fi,row["temp_id"])]
                flat=list(krow["kps"])
                if len(flat)%3==0:
                    d["kps"]=[(flat[i],flat[i+1],flat[i+2]) for i in range(0,len(flat),3)]
                    d["kps_conf"]=list(krow["kps_kconf"])
            except: pass
        if want_masks and masks_df is not None:
            try:
                mrow = masks_df.loc[(fi, row["temp_id"])]
                poly_json = mrow["mask_poly_json"]
                if poly_json:
                    d["mask_poly"] = json.loads(poly_json)
            except: pass
        bucket.append(d)
    if bucket: yield cur_fi,cur_fdt,bucket


# ═══════════════════════════════════════════════════════════════════════════════
# Vision features  (loaded once from resolved_cow_timeline)
# ═══════════════════════════════════════════════════════════════════════════════
def load_vision_features(db_path: str, session_id: str) -> dict:
    """
    Load posture + facing features from resolved_cow_timeline for this session.

    Returns nested dict:
        { real_id (int) -> { window_start_dt (datetime) -> {"posture": str, "facing": str} } }

    Returns empty dict if the vision columns don't exist yet (pre-migration DB).
    """
    from datetime import datetime as _dt
    result = {}
    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute("""
            SELECT real_id, window_start_dt, facing_dominant, lying_fraction
            FROM   resolved_cow_timeline
            WHERE  session_id = ?
              AND  (facing_dominant IS NOT NULL OR lying_fraction IS NOT NULL)
        """, (session_id,)).fetchall()
        conn.close()
        for real_id, win_dt_str, facing, lying_frac in rows:
            if real_id is None:
                continue
            try:
                win_dt = _dt.fromisoformat(str(win_dt_str))
            except Exception:
                continue
            posture = None
            if lying_frac is not None:
                posture = "lying" if float(lying_frac) >= 0.5 else "standing"
            # Sanitise: treat "uncertain" and empty string as None
            clean_facing = facing if (facing and facing != "uncertain") else None
            result.setdefault(int(real_id), {})[win_dt] = {
                "posture": posture,
                "facing":  clean_facing,
            }
        log(f"Vision features loaded: {sum(len(v) for v in result.values())} windows "
            f"across {len(result)} cows")
    except sqlite3.OperationalError:
        log("Vision feature columns not yet in DB — labels will be omitted")
    return result


def get_features_for(vision_index: dict, real_id: int, frame_dt) -> dict | None:
    """
    Look up vision features for a cow at a given frame datetime.
    Finds the most recent window that started at or before frame_dt.
    Returns None if no data available.
    """
    if real_id is None or real_id not in vision_index or frame_dt is None:
        return None
    windows = vision_index[real_id]
    best = None
    for win_dt in windows:
        if win_dt <= frame_dt:
            if best is None or win_dt > best:
                best = win_dt
    return windows[best] if best is not None else None



# ═══════════════════════════════════════════════════════════════════════════════
# Sensor data  (loaded once into DataFrames)
# ═══════════════════════════════════════════════════════════════════════════════
def load_sensor_data(kin_df, beh_df):
    """
    Build the {AnimalId -> indexed DataFrame} sensor lookup used for the
    live sensor chart overlay. Accepts DataFrames (as returned by
    drive_manager.load_collar_data) rather than file paths — sensor CSVs
    are always auto-discovered from Drive by session time window, never
    passed in as a manual path.
    """
    import pandas as pd
    frames={}
    if kin_df is not None and not kin_df.empty:
        kdf=kin_df.sort_values(["AnimalId","datetime"]).reset_index(drop=True)
        for col in ["KineticsCountX","KineticsCountY","KineticsCountZ","KineticsCountR"]:
            kdf[f"d{col.replace('KineticsCount','Kin')}"]=kdf.groupby("AnimalId")[col].diff()
        for aid,grp in kdf.groupby("AnimalId"):
            frames[int(aid)]=grp.set_index("datetime").sort_index()
    if beh_df is not None and not beh_df.empty:
        bdf=beh_df.sort_values(["AnimalId","datetime"]).reset_index(drop=True)
        for aid,grp in bdf.groupby("AnimalId"):
            aid=int(aid)
            sub=grp.set_index("datetime")[["f_1_2","f_2_3","v"]].sort_index()
            frames[aid]=(frames[aid].join(sub,how="outer").sort_index() if aid in frames else sub)
    return frames

SENSOR_DATA   = {}   # aid → DataFrame
SENSOR_AIDS   = []   # sorted list of animal ids
SESSION_ID    = ""   # shown in the page, copyable (set in main)
_SENSOR_LOCK  = threading.Lock()   # guards matplotlib figure generation


# ═══════════════════════════════════════════════════════════════════════════════
# Sensor chart PNG generator
# ═══════════════════════════════════════════════════════════════════════════════
_SIGNAL_META = [
    ("f_1_2",  "f₁₂",  "Behaviour · f₁₂"),
    ("f_2_3",  "f₂₃",  "Behaviour · f₂₃"),
    ("v",      "v",    "Behaviour · v"),
    ("dKinX",  "ΔKinX","Kinetics · ΔX"),
    ("dKinY",  "ΔKinY","Kinetics · ΔY"),
    ("dKinZ",  "ΔKinZ","Kinetics · ΔZ"),
    ("dKinR",  "ΔKinR","Kinetics · ΔR"),
]
_LINE_COLORS = ["#89b4fa","#cba6f7","#a6e3a1","#fab387","#f9e2af","#89dceb","#f38ba8"]
_PLOT_BG  = "#181825"
_BG       = "#1e1e2e"
_MUTED    = "#6c7086"
_OVERLAY  = "#45475a"
_CURSOR   = "#f38ba8"

def render_sensor_png(aid: int, now_dt, lookback_hours: float) -> bytes:
    """Generate a 7-panel sensor chart and return it as PNG bytes."""
    import io, matplotlib
    matplotlib.use("Agg")   # non-interactive backend — no display needed
    from matplotlib.figure import Figure
    import matplotlib.dates as mdates

    df = SENSOR_DATA.get(int(aid))
    lookback  = timedelta(hours=lookback_hours)
    win_start = now_dt - lookback
    win_end   = now_dt
    right_pad = lookback * 0.04

    n = len(_SIGNAL_META)
    with _SENSOR_LOCK:
        fig = Figure(figsize=(12, 8), facecolor=_PLOT_BG)
        fig.subplots_adjust(hspace=0.06, top=0.97, bottom=0.07, left=0.07, right=0.97)
        shared_ax = None
        axes = []
        for i in range(n):
            ax = fig.add_subplot(n, 1, i+1, sharex=shared_ax)
            if shared_ax is None: shared_ax = ax
            axes.append(ax)

        for i,(ax,color,(col,ylabel,title)) in enumerate(zip(axes,_LINE_COLORS,_SIGNAL_META)):
            ax.set_facecolor(_PLOT_BG)
            ax.tick_params(colors=_MUTED, labelsize=7)
            ax.spines[:].set_color(_OVERLAY)
            ax.set_ylabel(ylabel, fontsize=8, color=_MUTED)
            ax.set_title(title, fontsize=8, color=_MUTED, loc="left", pad=2)
            ax.yaxis.grid(True, color=_OVERLAY, linewidth=0.5, linestyle="--")
            ax.set_axisbelow(True)
            if i < n-1: ax.tick_params(labelbottom=False)

            if df is not None and col in df.columns:
                series = df[col].loc[:win_end].dropna()
                if not series.empty:
                    ax.plot(series.index, series.values, color=color, linewidth=1.1, alpha=0.92)
                    ax.fill_between(series.index, series.values, alpha=0.10, color=color)

            ax.axvline(x=now_dt, color=_CURSOR, linewidth=1.4, linestyle="--", alpha=0.85, zorder=10)
            ax.set_xlim(win_start, win_end+right_pad)

            if df is not None and col in df.columns:
                vis = df[col].loc[win_start:win_end].dropna()
                if not vis.empty:
                    lo,hi = vis.min(),vis.max()
                    m = max((hi-lo)*0.12, abs(hi)*0.05, 1e-6)
                    ax.set_ylim(lo-m, hi+m)

        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        axes[-1].tick_params(axis="x", labelsize=7, colors=_MUTED)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", facecolor=_PLOT_BG, dpi=110)
        fig.clf()

    buf.seek(0)
    return buf.read()


# ═══════════════════════════════════════════════════════════════════════════════
# Flask app  (runs in main thread via app.run)
# ═══════════════════════════════════════════════════════════════════════════════
app = Flask(__name__, static_folder=None)
app.logger.disabled = True
import logging; logging.getLogger("werkzeug").setLevel(logging.ERROR)

HTML_PAGE = r"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Display Tracks</title>
<style>
* { box-sizing: border-box; margin:0; padding:0; }
body { background:#1e1e2e; color:#cdd6f4; font-family:Helvetica,sans-serif;
       display:flex; flex-direction:column; height:100vh; overflow:hidden; }
#top  { display:flex; flex:1; overflow:hidden; }
#vid  { flex:0 0 auto; padding:8px; display:flex; align-items:flex-start; }
#vid img { border:2px solid #45475a; max-height:calc(100vh - 60px); width:auto; }
#sensor { flex:1; padding:8px; overflow:hidden; display:flex; flex-direction:column; }
#animalRow { display:flex; gap:8px; margin-bottom:8px; flex-wrap:wrap; align-items:center; }
#sensorImg { flex:1; overflow:hidden; }
#sensorImg img { width:100%; height:100%; object-fit:contain; }
#bar { background:#313244; padding:8px 14px; display:flex; gap:10px;
       align-items:center; height:52px; flex-shrink:0; }
button { background:#45475a; color:#cdd6f4; border:none; padding:8px 18px;
         font-size:13px; cursor:pointer; border-radius:4px; }
button:hover { background:#585b70; }
button.active { background:#a6e3a1; color:#1e1e2e; }
#animalSel { background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:4px;
             padding:6px 10px; font-size:13px; min-width:160px; cursor:pointer; }
#animalSel:focus { outline:1px solid #89b4fa; }
#clock { color:#89b4fa; font-weight:bold; margin-left:auto; font-size:13px; }
#ffLabel { color:#cdd6f4; font-size:13px; }
#qbtn   { color:#f38ba8; }
#status { font-size:11px; color:#6c7086; }
#sessRow { display:flex; gap:8px; margin-bottom:8px; align-items:center; }
#sessId  { flex:1; min-width:0; background:#313244; color:#cdd6f4; border:1px solid #45475a;
           border-radius:4px; padding:6px 8px; font-family:monospace; font-size:12px; }
#copyBtn { padding:6px 14px; }
#vid img { cursor:crosshair; }
#labelBox { background:#181825; border:1px solid #45475a; border-radius:6px; padding:8px 10px;
            margin-bottom:8px; max-height:46vh; overflow:auto; font-size:13px; flex-shrink:0; }
#labelBox .lbTitle { font-weight:bold; color:#f9e2af; margin-bottom:6px; display:flex; gap:10px; }
#lbCount, #lbSync { font-weight:normal; font-size:12px; color:#6c7086; }
#lbSync.warn { color:#fab387; }
#lbSel { margin-bottom:6px; }
#lbForm { display:flex; gap:6px; align-items:center; margin-bottom:6px; flex-wrap:wrap; }
#cowInput { background:#313244; color:#cdd6f4; border:1px solid #45475a; border-radius:4px;
            padding:6px 8px; font-size:14px; width:120px; }
#cowInput:focus { outline:1px solid #f9e2af; }
#lbMsg { font-size:12px; color:#a6e3a1; }
#lbMsg.err { color:#f38ba8; }
#lbMsg.warn { color:#fab387; }
#lbMsg button { padding:1px 8px; font-size:12px; margin-left:4px; }
#lbGroup { font-size:12px; color:#6c7086; margin-bottom:4px; }
.offList { color:#fab387; }
#labelBox summary { cursor:pointer; color:#89b4fa; margin:4px 0; }
.lbRow { display:flex; gap:8px; align-items:center; padding:2px 0; font-family:monospace; font-size:12px; }
.lbRow button { padding:2px 10px; font-size:12px; }
.lbRow.sel { color:#f9e2af; }
</style>
</head>
<body>
<div id="top">
  <div id="vid">
    <img id="vstream" src="/video" alt="video stream">
  </div>
  <div id="sensor">
    <div id="sessRow">
      <span style="color:#6c7086;font-size:12px;">Session:</span>
      <input id="sessId" type="text" readonly value="" title="session_id as stored in the DB — click to select"
             onclick="this.select()">
      <button id="copyBtn" onclick="copySession()">📋 Copy</button>
    </div>
    <div id="animalRow">
      <label for="animalSel" style="color:#6c7086;font-size:12px;">Animal ID:</label>
      <select id="animalSel" onchange="selectAnimal(this.value)">
        <option value="">Loading…</option>
      </select>
    </div>
    <div id="labelBox" style="display:none">
      <div class="lbTitle">Label tracks <span id="lbCount"></span><span id="lbSync"></span></div>
      <div id="lbGroup"></div>
      <div id="lbSel">Click a cow in the video to select its track (playback pauses).</div>
      <div id="lbForm" style="display:none">
        <input id="cowInput" list="cowList" placeholder="cow id" inputmode="numeric" autocomplete="off">
        <datalist id="cowList"></datalist>
        <button onclick="saveLabel()">✔ Save</button>
        <button onclick="clearLabel()">✖ Remove label</button>
        <span id="lbMsg"></span>
      </div>
      <div class="lbRow">Go to track <input id="goTid" placeholder="temp_id" style="width:90px;background:#313244;color:#cdd6f4;border:1px solid #45475a;border-radius:4px;padding:3px 6px">
        <button onclick="goTrack()">Go</button></div>
      <details open><summary>Longest unlabelled tracks</summary><div id="lbLong"></div></details>
      <details><summary>Labelled in this session</summary><div id="lbDone"></div></details>
    </div>
    <div id="sensorImg">
      <img id="simg" src="" alt="select an animal" style="display:none">
      <span id="noSensor" style="color:#6c7086;font-size:13px;">↑ select an animal to see sensor data</span>
    </div>
  </div>
</div>
<div id="bar">
  <button id="pauseBtn" onclick="togglePause()">⏸ Pause</button>
  <button onclick="cycleFF()">⏩ Fast Forward</button>
  <span id="ffLabel">Speed: 1×</span>
  <button id="t_bbox"      class="active" onclick="toggleFeature('bbox')">▭ Bbox</button>
  <button id="t_id"        class="active" onclick="toggleFeature('id')">🏷 ID</button>
  <button id="t_kp"        class="active" onclick="toggleFeature('kp')">• Keypoints</button>
  <button id="t_pose"      class="active" onclick="toggleFeature('pose')">🦴 Pose</button>
  <button id="t_direction" class="active" onclick="toggleFeature('direction')">🧭 Direction</button>
  <button id="t_mask"      class="active" onclick="toggleFeature('mask')">🎭 Mask</button>
  <button id="t_zones"     class="active" onclick="toggleFeature('zones')">🚧 Zones</button>
  <button id="qbtn" onclick="doQuit()">⏹ Quit</button>
  <span id="gotoTime" title="clock time (HH:MM, HH:MM:SS or YYYY-MM-DD HH:MM:SS) or time into the video (+MM:SS, +H:MM:SS)">Go to time
    <input id="goTime" placeholder="HH:MM:SS" autocomplete="off" style="width:110px;background:#313244;color:#cdd6f4;border:1px solid #45475a;border-radius:4px;padding:3px 6px">
    <button onclick="goTime()">Go</button></span>
  <span id="clock" title="click to copy this time into Go to time" style="cursor:pointer" onclick="const c=this.textContent.replace('▶','').trim(); if(c) document.getElementById('goTime').value=c.slice(11);"></span>
  <span id="status"></span>
</div>
<script>
let selectedAid = null;
let sensorTimer = null;
const LOOKBACK = 2.0;

// ── session_id (copyable) ───────────────────────────────────────────────────
fetch('/api/session').then(r=>r.json()).then(s=>{
  document.getElementById('sessId').value = s.session_id;
});
function copySession(){
  const box = document.getElementById('sessId'), btn = document.getElementById('copyBtn');
  const done = ok => { btn.textContent = ok ? '✓ Copied' : 'Ctrl+C'; setTimeout(()=>btn.textContent='📋 Copy', 1500); };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(box.value).then(()=>done(true), ()=>fallback());
  } else { fallback(); }
  function fallback(){
    box.focus(); box.select();
    let ok = false; try { ok = document.execCommand('copy'); } catch(e) {}
    done(ok);
  }
}

// ── hand labeling ────────────────────────────────────────────────────────────
let frameW = null, frameH = null, selTid = null;
fetch('/api/session').then(r=>r.json()).then(s=>{
  frameW = s.W; frameH = s.H;
  if (s.labeling) { document.getElementById('labelBox').style.display = 'block'; refreshLabels(); }
});
function post(url, body){
  return fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}).then(r=>r.json());
}
document.getElementById('vstream').addEventListener('click', e=>{
  const img = e.target, r = img.getBoundingClientRect();
  if (!frameW) { fetch('/api/session').then(r=>r.json()).then(s=>{frameW=s.W; frameH=s.H;}); return; }
  const bw = img.clientLeft || 0;            // border width
  const x = (e.clientX - r.left - bw) * frameW / img.clientWidth;
  const y = (e.clientY - r.top  - bw) * frameH / img.clientHeight;
  post('/api/pick', {x, y}).then(res=>{
    if (!res.ok) { showSelected(null); msg(res.why, true); return; }
    showSelected(res.track); msg('');
    const inp = document.getElementById('cowInput'); inp.focus(); inp.select();
  });
});
function msg(t, err){ const m = document.getElementById('lbMsg'); m.textContent = t || ''; m.className = err ? 'err' : ''; }
function trackLine(t){
  return `t${t.temp_id} · starts ${t.start} · ${t.duration} · ${t.rows.toLocaleString()} rows`;
}
function showSelected(t){
  const sel = document.getElementById('lbSel'), form = document.getElementById('lbForm');
  const inp = document.getElementById('cowInput');
  if (!t) { selTid = null; sel.textContent = 'Click a cow in the video to select its track (playback pauses).'; form.style.display='none'; return; }
  if (t.temp_id !== selTid) { inp.value = t.cow_id != null ? t.cow_id : ''; }
  selTid = t.temp_id;
  sel.innerHTML = `<b>Selected:</b> ${t.rows !== undefined ? trackLine(t) : 't'+t.temp_id}` +
                  (t.cow_id != null ? ` — <b style="color:#a6e3a1">cow ${t.cow_id}</b>` : ' — not labelled') +
                  (t.off_list ? `<div class="offList">⚠ ${t.off_list}</div>` : '');
  form.style.display = 'flex';
}
// A cow id not in the group that day is held back once: Save again (or Enter)
// with the same id keeps it; a suggested id saves straight away.
let offListPending = null;     // "tid:cow" waiting for a second Save
function saveLabel(cowId){
  if (selTid === null) return;
  const inp = document.getElementById('cowInput');
  if (cowId !== undefined) inp.value = cowId;
  const v = inp.value.trim();
  if (!/^\d+$/.test(v)) { msg('cow id must be a number', true); return; }
  const key = `${selTid}:${v}`;
  post('/api/label', {temp_id: selTid, cow_id: v, confirm_off_list: offListPending === key}).then(res=>{
    if (res.off_list) {
      offListPending = key;
      const m = document.getElementById('lbMsg'); m.className = 'warn';
      m.textContent = `⚠ ${res.why} `;
      (res.suggestions || []).forEach(c=>{
        const b = document.createElement('button'); b.textContent = `use ${c}`;
        b.onclick = ()=>saveLabel(String(c)); m.appendChild(b);
      });
      m.appendChild(document.createTextNode(` — or Save again to keep ${v}`));
      inp.focus(); return;
    }
    offListPending = null;
    if (!res.ok) { msg(res.why, true); return; }
    msg(`saved: t${selTid} → cow ${v}` + (res.track && res.track.off_list ? ' (not in the group list)' : ''));
    showSelected(res.track); refreshLabels();
  });
}
function clearLabel(){
  if (selTid === null) return;
  post('/api/label', {temp_id: selTid, clear: true}).then(res=>{
    if (!res.ok) { msg(res.why, true); return; }
    document.getElementById('cowInput').value = '';
    msg(`label removed from t${selTid}`); showSelected(res.track); refreshLabels();
  });
}
document.getElementById('cowInput').addEventListener('keydown', e=>{ if (e.key === 'Enter') saveLabel(); });
document.getElementById('cowInput').addEventListener('input', ()=>{ offListPending = null; });
function seekTrack(tid){
  post('/api/seek', {temp_id: tid}).then(res=>{ if (res.ok) { showSelected(res.track); msg('jumped to the start of t'+tid); } });
}
function goTrack(){
  const v = document.getElementById('goTid').value.trim().replace(/^t/, '');
  if (!/^\d+$/.test(v)) { msg('track id must be a number', true); return; }
  post('/api/seek', {temp_id: parseInt(v)}).then(res=>{
    if (res.ok) { showSelected(res.track); msg('jumped to the start of t'+v); } else { msg(res.why, true); }
  });
}
document.getElementById('goTid').addEventListener('keydown', e=>{ if (e.key === 'Enter') goTrack(); });
function goTime(){
  const v = document.getElementById('goTime').value.trim(), st = document.getElementById('status');
  if (!v) return;
  post('/api/seek_time', {time: v}).then(res=>{
    st.textContent = res.ok ? `jumped to ${res.at} (paused)` : '⚠ ' + res.why;
    st.style.color = res.ok ? '' : '#f38ba8';
    setTimeout(()=>{ if (st.textContent !== '[stopped]') st.textContent = ''; }, 6000);
  });
}
document.getElementById('goTime').addEventListener('keydown', e=>{ if (e.key === 'Enter') goTime(); });
function refreshLabels(){
  fetch('/api/labels').then(r=>r.json()).then(d=>{
    if (!d.available) return;
    document.getElementById('lbCount').textContent = `${d.n_tracks} tracks · ${d.n_cows} cows labelled`;
    const sync = document.getElementById('lbSync');
    sync.textContent = d.unpushed ? '⚠ not on Drive yet' + (d.push_error ? ' ('+d.push_error+')' : '') : '✓ on Drive';
    sync.className = d.unpushed ? 'warn' : '';
    const dl = document.getElementById('cowList'); dl.innerHTML = '';
    d.known_cows.forEach(c=>{ const o=document.createElement('option'); o.value=c; dl.appendChild(o); });
    const row = t => `<div class="lbRow${t.temp_id===selTid?' sel':''}"><button onclick="seekTrack(${t.temp_id})">Go</button>${trackLine(t)}${t.cow_id!=null?' → cow '+t.cow_id:''}${t.off_list?` <span class="offList" title="${t.off_list}">⚠ not in group</span>`:''}</div>`;
    document.getElementById('lbGroup').innerHTML = d.group_note ? d.group_note :
      (d.n_off_list ? `<span class="offList">⚠ ${d.n_off_list} label(s) with a cow not in the group that day — see "Labelled in this session"</span>` : '');
    document.getElementById('lbLong').innerHTML = d.longest_unlabelled.map(row).join('') || '<i>none</i>';
    document.getElementById('lbDone').innerHTML = d.labelled.filter(t=>t.rows!==undefined).map(row).join('') || '<i>none yet</i>';
    if (d.selected && d.selected.temp_id === selTid) showSelected(d.selected);
  }).catch(()=>{});
}
setInterval(refreshLabels, 3000);

// ── populate animal dropdown ─────────────────────────────────────────────────
fetch('/api/animals').then(r=>r.json()).then(aids=>{
  const sel = document.getElementById('animalSel');
  sel.innerHTML = '';
  const ph = document.createElement('option');
  ph.value = '';
  ph.textContent = aids.length ? `— select (${aids.length}) —` : 'No sensor data';
  sel.appendChild(ph);
  aids.forEach(aid=>{
    const o = document.createElement('option');
    o.value = aid; o.textContent = aid;
    sel.appendChild(o);
  });
  sel.disabled = aids.length === 0;
}).catch(()=>{
  const sel = document.getElementById('animalSel');
  sel.innerHTML = '<option value="">Failed to load IDs</option>';
  sel.disabled = true;
});

function selectAnimal(aid){
  selectedAid = aid || null;
  const show = !!selectedAid;
  document.getElementById('noSensor').style.display = show ? 'none' : 'inline';
  document.getElementById('simg').style.display    = show ? 'block' : 'none';
  if(show) refreshSensor();
}

function refreshSensor(){
  if(!selectedAid) return;
  fetch('/api/status').then(r=>r.json()).then(s=>{
    if(!s.current_dt) return;
    const url = `/api/sensor_chart?aid=${selectedAid}&lookback=${LOOKBACK}&_t=${Date.now()}`;
    document.getElementById('simg').src = url;
  });
}

// ── status polling ───────────────────────────────────────────────────────────
let paused=false;
const FEATURES = ['bbox','id','kp','pose','direction','mask','zones'];
setInterval(()=>{
  fetch('/api/status').then(r=>r.json()).then(s=>{
    paused = s.paused;
    document.getElementById('pauseBtn').textContent = s.paused ? '▶ Resume' : '⏸ Pause';
    document.getElementById('pauseBtn').classList.toggle('active', s.paused);
    document.getElementById('ffLabel').textContent = `Speed: ${s.ff_speed}×`;
    FEATURES.forEach(f=>{
      document.getElementById('t_'+f).classList.toggle('active', !!s['show_'+f]);
    });
    if(s.current_dt) document.getElementById('clock').textContent = '▶  '+s.current_dt.replace('T',' ').slice(0,19);
    if(s.quit){ document.getElementById('status').textContent='[stopped]'; }
  }).catch(()=>{});
}, 500);

// sensor refresh every 3s
setInterval(refreshSensor, 3000);

// ── controls ─────────────────────────────────────────────────────────────────
function togglePause(){ fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'pause'})}); }
function cycleFF()    { fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'ff'})}); }
function toggleFeature(name){ fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'toggle_'+name})}); }
function doQuit()     { fetch('/api/control',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({action:'quit'})}); }
</script>
</body>
</html>"""

@app.route("/")
def index():
    return HTML_PAGE

@app.route("/video")
def video():
    def generate():
        last = None
        while True:
            with _latest_jpeg_lock:
                jpeg = _latest_jpeg
            if jpeg is None or jpeg is last:
                time.sleep(0.02)
                continue
            last = jpeg
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
            time.sleep(0.02)
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/session")
def api_session():
    with _shown_lock:
        W, H = _shown["W"], _shown["H"]
    return jsonify({"session_id": SESSION_ID, "W": W, "H": H,
                    "labeling": LABELS is not None})


# ── hand labeling ────────────────────────────────────────────────────────────
def _fmt_dur(s):
    s = int(round(s))
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


def _track_info(tid):
    if tid is None or int(tid) not in TRACK_INFO:
        return None
    f0, f1, n = TRACK_INFO[int(tid)]
    with _shown_lock:
        fps = _shown["fps"] or 25.0
    start = (SESSION_START + timedelta(seconds=f0 / fps)).strftime("%H:%M:%S") \
        if SESSION_START else f"frame {f0}"
    cow = HAND_LABELS.get(int(tid))
    off = None
    if cow is not None and GROUP_LIST is not None:
        chk = GROUP_LIST.check(cow, _track_days(tid))
        off = chk["message"] if chk["status"] == "off_list" else None
    return {"temp_id": int(tid), "first_frame": f0, "last_frame": f1, "rows": n,
            "start": start, "duration_s": (f1 - f0) / fps, "duration": _fmt_dur((f1 - f0) / fps),
            "cow_id": cow, "off_list": off}


def _frame_day(fi):
    """Calendar day of a frame (None without a session start time)."""
    if SESSION_START is None or fi is None:
        return None
    with _shown_lock:
        fps = _shown["fps"] or 25.0
    return (SESSION_START + timedelta(seconds=int(fi) / fps)).date()


def _track_days(tid):
    f0, f1, _ = TRACK_INFO.get(int(tid), (None, None, 0))
    return [d for d in (_frame_day(f0), _frame_day(f1)) if d is not None]


def _session_cows():
    """Cows on the group list on any day this session covers (None if unknown)."""
    if GROUP_LIST is None or SESSION_START is None or not TRACK_INFO:
        return None
    days = {_frame_day(min(f0 for f0, _, _ in TRACK_INFO.values())),
            _frame_day(max(f1 for _, f1, _ in TRACK_INFO.values()))}
    lists = [GROUP_LIST.cows_on(d) for d in days if d is not None]
    lists = [c for c in lists if c]
    return set().union(*lists) if lists else None


@app.route("/api/pick", methods=["POST"])
def api_pick():
    """A click on the video, in frame pixels → the track under it (smallest box
    containing the point, else the nearest box centre within 40 px)."""
    x, y = float(request.json.get("x", -1)), float(request.json.get("y", -1))
    with _shown_lock:
        dets = list(_shown["dets"])
    inside = [d for d in dets if d["x1"] <= x <= d["x2"] and d["y1"] <= y <= d["y2"]]
    if inside:
        d = min(inside, key=lambda d: (d["x2"] - d["x1"]) * (d["y2"] - d["y1"]))
    else:
        near = [(((d["x1"] + d["x2"]) / 2 - x) ** 2 + ((d["y1"] + d["y2"]) / 2 - y) ** 2, d)
                for d in dets]
        near = [(dist, d) for dist, d in near if dist <= 40 ** 2]
        d = min(near, key=lambda t: t[0])[1] if near else None
    STATE.pause()
    if d is None:
        STATE.select(None)
        return jsonify({"ok": False, "why": "no track there"})
    tid = int(d["temp_id"])
    STATE.select(tid)
    return jsonify({"ok": True, "track": _track_info(tid) or {"temp_id": tid}})


@app.route("/api/label", methods=["POST"])
def api_label():
    if LABELS is None:
        return jsonify({"ok": False, "why": "labeling not available for this session"})
    body = request.json or {}
    try:
        tid = int(body["temp_id"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"ok": False, "why": "no track selected"})
    with _shown_lock:
        fi = _shown["frame_index"]
    if body.get("clear"):
        LABELS.clear(tid, frame_index=fi)
        HAND_LABELS.pop(tid, None)
    else:
        raw = str(body.get("cow_id", "")).strip()
        if not raw.isdigit():
            return jsonify({"ok": False, "why": "cow id must be a number"})
        note = str(body.get("note", ""))[:200]
        # typo check: is this cow in the group on the day of the frame on screen?
        if GROUP_LIST is not None:
            days = [d for d in [_frame_day(fi)] + _track_days(tid) if d is not None]
            chk = GROUP_LIST.check(int(raw), days)
            if chk["status"] == "off_list":
                if not body.get("confirm_off_list"):
                    return jsonify({"ok": False, "off_list": True, "why": chk["message"],
                                    "suggestions": chk["suggestions"]})
                note = ("not on group list, kept by labeller; " + note).strip("; ")[:200]
        LABELS.set(tid, int(raw), frame_index=fi, note=note)
        HAND_LABELS[tid] = int(raw)
    STATE.select(tid)
    LABELS.push_async()
    return jsonify({"ok": True, "track": _track_info(tid)})


@app.route("/api/labels")
def api_labels():
    labelled = sorted(HAND_LABELS.items())
    unlabelled = sorted((t for t in TRACK_INFO if t not in HAND_LABELS),
                        key=lambda t: TRACK_INFO[t][1] - TRACK_INFO[t][0], reverse=True)[:25]
    sel = STATE.snapshot()["selected_tid"]
    return jsonify({
        "available": LABELS is not None,
        "n_tracks": len(labelled), "n_cows": len({c for _, c in labelled}),
        "labelled": [_track_info(t) or {"temp_id": t, "cow_id": c} for t, c in labelled],
        "longest_unlabelled": [_track_info(t) for t in unlabelled],
        "selected": _track_info(sel) if sel is not None else None,
        "unpushed": bool(LABELS and LABELS.unpushed),
        "push_error": LABELS.last_push_error if LABELS else None,
        "known_cows": sorted((_session_cows() or set(SENSOR_AIDS)) | {c for _, c in labelled}),
        "n_off_list": sum(1 for t, c in labelled
                          if (_track_info(t) or {}).get("off_list")),
        "group_note": (None if _session_cows() is not None else
                       "cow ids not checked: no group list for this session's day(s)"),
    })


@app.route("/api/seek", methods=["POST"])
def api_seek():
    tid = request.json.get("temp_id")
    info = _track_info(tid)
    if info is None:
        return jsonify({"ok": False, "why": "unknown track"})
    STATE.request_seek(info["first_frame"], int(tid))
    return jsonify({"ok": True, "track": info})

def _parse_hms(txt, two_parts="hm"):
    """'H:MM:SS', two parts ('H:MM' if two_parts='hm', else 'M:SS') or 'SS'
    → seconds (None if not a time)."""
    parts = txt.split(":")
    if not 1 <= len(parts) <= 3:
        return None
    try:
        nums = [float(x) for x in parts]
    except ValueError:
        return None
    if any(n < 0 for n in nums) or any(n >= 60 for n in nums[1:]):
        return None
    if len(parts) == 2 and two_parts == "hm":   # H:MM
        nums = nums + [0]
    while len(nums) < 3:
        nums.insert(0, 0)
    return nums[0] * 3600 + nums[1] * 60 + nums[2]


def _time_to_frame(txt):
    """Typed time → (frame_index, None) or (None, why).
    '+1:20:00' / '+90:00' = time into the video; '22:15' / '22:15:30' = clock time
    (the first such moment after the video starts, so a session past midnight works);
    '2026-07-12 22:15:30' = full date and time."""
    from datetime import datetime as _dt
    txt = txt.strip().replace("T", " ")
    with _shown_lock:
        fps, n_total = _shown["fps"] or 25.0, _shown.get("n_total")
    if txt.startswith("+"):
        sec = _parse_hms(txt[1:].strip(), two_parts="ms")
        if sec is None:
            return None, "use +MM:SS or +H:MM:SS for time into the video"
    else:
        if SESSION_START is None:
            return None, "this video has no start time — type the time into the video as +H:MM:SS"
        when = None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                when = _dt.strptime(txt, fmt); break
            except ValueError:
                pass
        if when is None:
            clock = _parse_hms(txt)
            if clock is None or ":" not in txt or clock >= 24 * 3600:
                return None, "type HH:MM, HH:MM:SS, YYYY-MM-DD HH:MM:SS or +H:MM:SS"
            day0 = SESSION_START.replace(hour=0, minute=0, second=0, microsecond=0)
            when = day0 + timedelta(seconds=clock)
            if when < SESSION_START:
                when += timedelta(days=1)       # e.g. 01:30 in a video that starts at 21:28
        sec = (when - SESSION_START).total_seconds()
        if sec < 0:
            return None, f"before the video starts ({SESSION_START:%Y-%m-%d %H:%M:%S})"
    fi = int(round(sec * fps))
    if n_total and fi >= n_total:
        end = (SESSION_START + timedelta(seconds=n_total / fps)).strftime("%Y-%m-%d %H:%M:%S") \
            if SESSION_START else "+" + _fmt_dur(n_total / fps)
        return None, f"after the video ends ({end})"
    return fi, None


@app.route("/api/seek_time", methods=["POST"])
def api_seek_time():
    fi, why = _time_to_frame(str(request.json.get("time", "")))
    if fi is None:
        return jsonify({"ok": False, "why": why})
    STATE.request_seek(fi, None)
    with _shown_lock:
        fps = _shown["fps"] or 25.0
    at = (SESSION_START + timedelta(seconds=fi / fps)).strftime("%Y-%m-%d %H:%M:%S") \
        if SESSION_START else f"+{_fmt_dur(fi / fps)}"
    return jsonify({"ok": True, "frame_index": fi, "at": at})

@app.route("/api/animals")
def api_animals():
    return jsonify(SENSOR_AIDS)

@app.route("/api/status")
def api_status():
    return jsonify(STATE.snapshot())

@app.route("/api/control", methods=["POST"])
def api_control():
    action = request.json.get("action","")
    if action=="pause":   STATE.toggle_pause()
    elif action=="ff":    STATE.cycle_ff()
    elif action=="quit":  STATE.do_quit()
    elif action.startswith("toggle_"):
        STATE.toggle_feature(action[len("toggle_"):])
    return jsonify({"ok":True})

@app.route("/api/sensor_chart")
def api_sensor_chart():
    try:
        aid   = int(request.args.get("aid",-1))
        lb    = float(request.args.get("lookback",2.0))
        now   = STATE.snapshot()["current_dt"]
        if now is None:
            return Response(b"", mimetype="image/png")
        from datetime import datetime as _dt
        now_dt = _dt.fromisoformat(now)
        png = render_sensor_png(aid, now_dt, lb)
        return Response(png, mimetype="image/png",
                        headers={"Cache-Control":"no-store"})
    except Exception as e:
        log(f"sensor_chart error: {e}")
        return Response(b"", mimetype="image/png")


# ═══════════════════════════════════════════════════════════════════════════════
# Video loop  (background thread)
# ═══════════════════════════════════════════════════════════════════════════════
def _video_loop(args, assignment, scores_df, session_start_dt, vision_index=None, db_path=None,
                session_dir=None):
    global _latest_jpeg

    vid = Path(args.video)
    # db_path: the DB holding this session's raw_tracks + video_sessions — the
    # per-session outputs/<sid>/tracks.db (batch, db_mode session) or the shared DB.
    db = Path(db_path)
    sdir = Path(session_dir) if session_dir else db.parent / "outputs" / args.session_id
    kps_pq   = str(sdir / "kps.parquet")
    masks_pq = str(sdir / "qa_masks" / "masks.parquet")

    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        log(f"Cannot open video: {vid}"); return

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log(f"Video: {W}x{H} @ {fps:.2f} fps")

    # ── cross-camera boundary zones for the "Zones" toggle ──────────────────
    # camera_id comes from video_sessions (authoritative; session_id itself is
    # an opaque key per README #23), falling back to parse_filename() for a
    # session not in the DB yet. QA overlay only — never touches params.yaml.
    zone_pairs = []
    if cross_camera is not None:
        camera_id = None
        try:
            c3 = sqlite3.connect(str(db))
            row = c3.execute("SELECT camera_id FROM video_sessions WHERE session_id=?",
                              (args.session_id,)).fetchone()
            c3.close()
            if row and row[0]:
                camera_id = row[0]
        except Exception:
            pass
        if camera_id is None:
            try:
                camera_id, *_ = parse_filename(str(vid))
            except Exception:
                camera_id = None
        if camera_id:
            try:
                zone_pairs = cross_camera._zone_pairs_for_camera(camera_id)
                if zone_pairs:
                    log(f"Zones: {len(zone_pairs)} shared boundary(ies) for camera_id={camera_id!r}")
                    for zp in zone_pairs:
                        poly = zp.get("this_poly") or []
                        xs = [p[0] for p in poly]; ys = [p[1] for p in poly]
                        if xs and ys and (min(xs) < 0 or max(xs) > W or min(ys) < 0 or max(ys) > H):
                            log(f"WARNING: zone vs {zp.get('partner_cam')} extends outside "
                                f"this {W}x{H} frame — params.yaml may be stale for this camera")
                else:
                    log(f"Zones: no camera_topology entries for camera_id={camera_id!r}")
            except Exception as e:
                log(f"WARNING: could not load camera_topology for zones overlay: {e}")
        else:
            log("Zones: could not determine this session's camera_id — zones toggle will be a no-op")

    with _shown_lock:
        _shown.update(W=W, H=H, fps=fps,
                      n_total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None)
    kps_pre = load_kps_index(args.session_id, kps_pq) if args.draw_pose else None

    def open_stream(start):
        return stream_sqlite(str(db), args.session_id,
                             start_frame=start,
                             want_pose=args.draw_pose,
                             kps_parquet_path=kps_pq,
                             want_masks=args.draw_masks,
                             masks_parquet_path=masks_pq,
                             preloaded_kps=kps_pre)

    row_stream = open_stream(args.start)
    try:
        next_fi, next_fdt, next_rows = next(row_stream)
        log(f"First track frame_index: {next_fi}  rows: {len(next_rows)}")
    except StopIteration:
        log("No tracks found."); cap.release(); return

    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    frame_idx   = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
    current_fdt = None
    stream_done = False
    n_frames    = 0
    render_once = False         # show one frame while paused (after a jump)
    last_raw    = None          # last frame read, un-annotated (for re-draws while paused)
    last_dets   = []

    kp_thresh_eff = args.kp_thresh
    if args.hide_occluded: kp_thresh_eff = max(kp_thresh_eff, 0.5)

    # target ~25 fps output to browser (don't saturate the MJPEG stream)
    _frame_interval = 1.0 / min(fps, 25.0)

    # carry-forward cache: tid -> last known detection dict (bbox + kps)
    # keeps boxes and poses visible on non-sampled frames
    det_cache = {}

    def publish(img):
        global _latest_jpeg
        ok2, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok2:
            with _latest_jpeg_lock:
                _latest_jpeg = buf.tobytes()

    def draw_label_marks(img, dets, selected):
        """Hand-labelled tracks get a white inner frame; the selected one a thick yellow one."""
        for d in dets:
            tid = int(d["temp_id"])
            x1, y1, x2, y2 = (int(round(float(d[k]))) for k in ("x1", "y1", "x2", "y2"))
            if tid in HAND_LABELS:
                cv2.rectangle(img, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), (255, 255, 255), 1)
            if selected is not None and tid == selected:
                cv2.rectangle(img, (x1 - 3, y1 - 3), (x2 + 3, y2 + 3), (0, 230, 255), 3)

    while True:
        if STATE.quit: break

        # ── jump requested from the browser (track list, Go to track, Go to time) ──────────────────
        seek = STATE.take_seek()
        if seek is not None:
            target = max(0, seek[0])
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            frame_idx = target
            det_cache.clear()
            # start a few seconds back: tracks are saved only every few frames,
            # so the latest sample at or before the target is drawn on the first frame
            row_stream = open_stream(max(0, target - int(fps * 5)))
            stream_done = False
            try:
                next_fi, next_fdt, next_rows = next(row_stream)
            except StopIteration:
                stream_done = True
            render_once = True
            log(f"jumped to frame {target}" + (f" (t{seek[1]})" if seek[1] is not None else ""))

        if STATE.paused and not render_once:
            # selection or label changed: re-draw the paused frame
            if STATE.take_redraw() and last_raw is not None:
                img = last_raw.copy()
                _s = STATE.snapshot()
                for d in last_dets:
                    tid = int(d["temp_id"])
                    _aid = HAND_LABELS.get(tid, assignment.get(tid))
                    draw_box(img, d["x1"], d["y1"], d["x2"], d["y2"], tid, d["conf"],
                             animal_id=_aid, show_bbox=_s["show_bbox"], show_id=_s["show_id"],
                             show_pose=False, show_direction=False)
                draw_label_marks(img, last_dets, _s["selected_tid"])
                publish(img)
            time.sleep(0.05)
            continue

        _snap = STATE.snapshot()
        ff_speed        = _snap["ff_speed"]
        _show_bbox      = _snap["show_bbox"]
        _show_id        = _snap["show_id"]
        _show_kp        = _snap["show_kp"]
        _show_pose      = _snap["show_pose"]
        _show_direction = _snap["show_direction"]
        _show_mask      = _snap["show_mask"]
        _show_zones     = _snap["show_zones"]

        # ── advance past any fast-forwarded frames FIRST, then read the one
        # frame we are actually going to display. Previously cap.read() ran
        # before this loop, so `frame` held an old image while `frame_idx`
        # kept climbing underneath it — every ff grab desynced the overlay
        # from the picture by up to (ff_speed-1) frames. ──────────────────
        if ff_speed > 1 and not render_once:
            for _ in range(ff_speed-1):
                if not cap.grab(): break
                frame_idx+=1; n_frames+=1
                if args.limit>0 and n_frames>=args.limit: break

        ok, frame = cap.read()
        if not ok:
            log("End of video."); break
        last_raw = frame.copy()

        # ── catch the track stream up to (at most) frame_idx, keeping the
        # MOST RECENT sample seen along the way. The old code required
        # next_fi == frame_idx exactly to ever touch det_cache — any sample
        # whose frame_index didn't land exactly on frame_idx (guaranteed
        # whenever ff_speed>1, since frame_idx then jumps in steps of
        # ff_speed, and also possible at 1x since samples are spaced by
        # sampling.save_every and aren't guaranteed to align) was fetched from
        # row_stream and then silently thrown away. That's why boxes froze
        # (cache never refreshed) and then appeared to "taper off" — a much
        # later sample would eventually land exactly on frame_idx and wipe
        # out every tid not present in that single late sample at once. ──
        got_fresh  = False
        fresh_rows = None
        fresh_fdt  = None
        if not stream_done:
            while next_fi <= frame_idx:
                fresh_rows, fresh_fdt, got_fresh = next_rows, next_fdt, True
                try:
                    next_fi, next_fdt, next_rows = next(row_stream)
                except StopIteration:
                    stream_done = True
                    break

        if got_fresh:
            dets = fresh_rows
            if fresh_fdt is not None: current_fdt = fresh_fdt
            # update det_cache with fresh data for this sample
            # evict tids that are no longer present in this sample
            active_tids = {int(d["temp_id"]) for d in dets}
            for tid in list(det_cache.keys()):
                if tid not in active_tids:
                    del det_cache[tid]
            for d in dets:
                det_cache[int(d["temp_id"])] = d
        else:
            # no new sample since the last one — reuse cached detections so
            # nothing flickers between sample windows
            dets = list(det_cache.values())

        if session_start_dt is not None:
            current_fdt = session_start_dt + timedelta(seconds=frame_idx/fps)
        if current_fdt: STATE.set_dt(current_fdt)

        last_dets = list(dets)
        with _shown_lock:
            _shown["frame_index"] = frame_idx
            _shown["dets"] = [{k: d[k] for k in ("temp_id", "x1", "y1", "x2", "y2")}
                              for d in dets]

        if _show_zones and zone_pairs:
            draw_zones(frame, zone_pairs)

        for d in dets:
            _aid = HAND_LABELS.get(int(d["temp_id"]), assignment.get(int(d["temp_id"])))

            # Live classification (all temp_ids, requires draw_pose / kps loaded)
            _feats = classify_frame_features(d) if d.get("kps") else None

            # Fall back to DB lookup for resolved cows when live classify unavailable
            if _feats is None and _aid is not None:
                _feats = get_features_for(vision_index or {}, _aid, current_fdt)

            if args.draw_masks and _show_mask and d.get("mask_poly"):
                draw_mask_overlay(frame, d["mask_poly"],
                                  color=id_color(int(d["temp_id"])))
            draw_box(frame, d["x1"], d["y1"], d["x2"], d["y2"],
                     d["temp_id"], d["conf"],
                     animal_id=_aid, features=_feats,
                     show_bbox=_show_bbox, show_id=_show_id,
                     show_pose=_show_pose, show_direction=_show_direction)
            if args.draw_pose and d.get("kps") and (_show_kp or _show_pose):
                draw_pose(frame,d["kps"],
                          color=id_color(int(d["temp_id"])),
                          kps_conf=d.get("kps_conf"),
                          kp_radius=args.kp_radius,
                          sk_thickness=args.sk_thickness,
                          kp_thresh=kp_thresh_eff,
                          kp_conf_thresh=args.kp_conf_thresh,
                          hide_lowconf=(not args.show_lowconf),
                          show_index=args.kp_index,
                          show_kp=_show_kp,
                          show_skeleton=_show_pose,
                          index_scale=args.kp_index_scale,
                          index_thickness=args.kp_index_thickness,
                          index_offset=args.kp_index_offset)

        if ff_speed>1:
            lbl=f">> {ff_speed}x"
            (sw,sh),_=cv2.getTextSize(lbl,cv2.FONT_HERSHEY_SIMPLEX,1.1,3)
            sx,sy=frame.shape[1]-sw-14,38
            cv2.putText(frame,lbl,(sx,sy),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,0,0),4,cv2.LINE_AA)
            cv2.putText(frame,lbl,(sx,sy),cv2.FONT_HERSHEY_SIMPLEX,1.1,(0,220,255),2,cv2.LINE_AA)

        draw_label_marks(frame, dets, _snap["selected_tid"])

        # encode to JPEG and publish
        publish(frame)
        render_once = False

        frame_idx+=1; n_frames+=1
        if args.limit>0 and n_frames>=args.limit:
            log("Limit reached."); break

        time.sleep(_frame_interval / max(ff_speed,1))

    cap.release()
    log("Video loop done.")


# ═══════════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════════
def parse_args():
    """--video / --session_id / --bypass_upload_check / --params come from the
    command line; every display option comes from config/cli.yaml
    (display_tracks:). Both are merged into one namespace so the rest of the
    script reads args.<name> exactly as before."""
    ap = argparse.ArgumentParser(
        description="Browser track visualiser. Overlay options: config/cli.yaml "
                    "(display_tracks:).")
    ap.add_argument("--video",      default="",
                    help="local video to show. Omit to pick from the videos batch_runner.py "
                         "has tracked (date → video); missing videos are fetched from Drive")
    ap.add_argument("--staging", default=str(batch_videos.DEFAULT_STAGING),
                    help="batch_runner staging folder holding state.json (default %(default)s)")
    ap.add_argument("--cache", default=str(batch_videos.DEFAULT_CACHE),
                    help="where fetched videos and session outputs are kept (default %(default)s)")
    ap.add_argument("--drive-folder", default=batch_videos.DEFAULT_DRIVE_FOLDER,
                    help="Drive folder searched for a loose copy of the video (default %(default)s)")
    ap.add_argument("--min-free-gb", type=float, default=25.0,
                    help="free disk always kept when downloading (default %(default)s, "
                         "same as batch_runner)")
    # NOTE: no --db argument. The DB is always the canonical copy pulled from
    # Drive via drive_manager.py.
    ap.add_argument("--session_id", default="",
                     help="Override auto-derived session_id (normally derived "
                          "from --video filename, same logic as track_and_dump.py)")
    ap.add_argument("--bypass_upload_check", action="store_true",
                    help="Skip dirty-flag check when reading from Drive "
                         "(proceeds with potentially stale data — use with caution)")
    ap.add_argument("--start", type=int, default=None,
                    help="First frame to show — overrides cli.yaml display_tracks.start for this "
                         "run (pipeline_check.py review rows use it to jump to the frame in question)")
    config.add_params_arg(ap)   # cameras for session_id derivation
    cli_args = ap.parse_args()
    config.init(cli_args.params)
    opts = vars(config.cli().display_tracks)
    given = {k: v for k, v in vars(cli_args).items() if not (k == "start" and v is None)}
    return argparse.Namespace(**{**opts, **given})


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    global SENSOR_DATA, SENSOR_AIDS, SESSION_ID, LABELS, TRACK_INFO, SESSION_START, GROUP_LIST
    args = parse_args()
    cache = Path(args.cache).expanduser()

    # ── which video: picked from the batch record, or --video ────────────────
    session_dir = None          # local folder with this session's tracks.db + kps parquets
    batch_entry = None
    if not args.video:
        batch_entry, bstate = batch_videos.pick_video(Path(args.staging), cache)
        args.session_id = args.session_id or batch_entry["v"]["session_id"]
        session_dir = batch_videos.ensure_session_files(args.session_id, cache, batch_entry["v"])
        if session_dir is None:
            log(f"ERROR: no tracks.db for {args.session_id} on Drive (outputs/{args.session_id}/)")
            return
        args.video = str(batch_videos.ensure_video(
            batch_entry, bstate, Path(args.staging), cache,
            drive_folder=args.drive_folder, min_free_gb=args.min_free_gb))

    vid = Path(args.video)
    if not vid.exists(): raise FileNotFoundError(f"Video not found: {vid}")

    # ── session_id: auto-derive from filename (same logic as track_and_dump.py) ──
    if not args.session_id:
        args.session_id = make_session_id(str(vid))
        log(f"session_id auto-derived: {args.session_id}")
    else:
        log(f"session_id: {args.session_id}")
    SESSION_ID = args.session_id

    # ── Drive: pull canonical DB ──────────────────────────────────────────────
    # Batch sessions (db_mode session) have their tracks in their own tracks.db;
    # the shared DB then only supplies identities (manual / reconcile), so a
    # problem with it is a warning, not a stop.
    dm = DriveManager(bypass=args.bypass_upload_check, caller=__file__)
    db = None
    try:
        dm.check_flag("db")
        db = dm.pull_db(allow_stale=args.bypass_upload_check or session_dir is not None)
    except (DriveNotSyncedError, DriveUnavailableError) as e:
        if session_dir is None:
            log(f"ERROR: {e}")
            log("Use --bypass_upload_check to proceed with current Drive state.")
            return
        log(f"WARNING: shared DB not pulled ({e}) — identities may be missing or stale")
        from drive_manager import LOCAL_DB_PATH
        db = LOCAL_DB_PATH if LOCAL_DB_PATH.exists() else None

    # ── where this session's tracks are ──────────────────────────────────────
    if session_dir is None:
        has_rows = False
        if db is not None and Path(db).exists():
            try:
                c = sqlite3.connect(str(db))
                has_rows = c.execute("SELECT 1 FROM raw_tracks WHERE session_id=? LIMIT 1",
                                     (args.session_id,)).fetchone() is not None
                c.close()
            except sqlite3.OperationalError:
                pass
        if not has_rows:
            log(f"{args.session_id} not in the shared DB — looking for its batch outputs on Drive")
            session_dir = batch_videos.ensure_session_files(args.session_id, cache)
            if session_dir is None:
                log("No tracks for this session (shared DB or outputs/<sid>/tracks.db).")
                return
    tracks_db = Path(session_dir) / "tracks.db" if session_dir else Path(db)
    log(f"Tracks from: {tracks_db}")
    if db is None:
        db = tracks_db          # no shared DB at all: identities/vision features just come up empty

    # ── identity assignment ──────────────────────────────────────────────────
    assignment = {}
    try:
        if Path(db) == tracks_db and session_dir is not None:
            # no shared DB: don't let identity_record.ensure() write into the
            # cached tracks.db (its size is how the cache is checked against Drive)
            raise RuntimeError("no shared DB available")
        conn = sqlite3.connect(str(db))
        for tid,aid in conn.execute(
                "SELECT temp_id,real_id FROM manual_assignments WHERE session_id=?",
                (args.session_id,)).fetchall():
            assignment[int(tid)]=int(aid)
        # ids from the last reconcile run (session_assignments, one per raw
        # temp_id); manual assignments above win. Local copy only: ensure()
        # just creates/backfills the table if reconcile hasn't run since it existed.
        identity_record.ensure(conn, log=log)
        for tid,(aid,_src) in identity_record.session_map(conn,args.session_id).items():
            if tid not in assignment: assignment[tid]=int(aid)
        conn.close()
        if assignment:
            log("Assignments: "+", ".join(f"t{t}->{a}" for t,a in sorted(assignment.items())))
    except Exception as e:
        log(f"WARNING: assignments not loaded: {e}")

    # ── session window (start/end) ────────────────────────────────────────────
    session_start_dt = None
    session_end_dt = None
    try:
        from datetime import datetime as _dt2
        row=None
        for _p in dict.fromkeys([str(tracks_db), str(db)]):
            c2=sqlite3.connect(_p)
            try:
                row=c2.execute("SELECT start_dt, end_dt FROM video_sessions WHERE session_id=?",
                               (args.session_id,)).fetchone()
            except sqlite3.OperationalError:
                row=None
            c2.close()
            if row: break
        if row and row[0]:
            session_start_dt=_dt2.fromisoformat(str(row[0]))
            session_end_dt=_dt2.fromisoformat(str(row[1])) if row[1] else session_start_dt
            log(f"Session start_dt: {session_start_dt}  end_dt: {session_end_dt}")
    except: pass
    if session_start_dt is None:
        import re; from datetime import datetime as _dt3
        m=re.search(r'_S(\d{14})',vid.name)
        if m:
            try: session_start_dt=_dt3.strptime(m.group(1),"%Y%m%d%H%M%S"); log(f"start_dt from filename: {session_start_dt}")
            except: pass
        session_end_dt = session_start_dt

    SESSION_START = session_start_dt

    # ── hand labels (identity/labels/<sid>.csv on Drive, local copy in the cache) ──
    try:
        c4 = sqlite3.connect(f"file:{tracks_db}?mode=ro", uri=True)
        TRACK_INFO = {int(t): (int(f0), int(f1), int(n)) for t, f0, f1, n in c4.execute(
            "SELECT temp_id, MIN(frame_index), MAX(frame_index), COUNT(*) FROM raw_tracks "
            "WHERE session_id=? AND temp_id IS NOT NULL GROUP BY temp_id", (args.session_id,))}
        c4.close()
        LABELS = identity_labels.SessionLabels(args.session_id, cache, log=log)
        LABELS.pull()
        if LABELS.unpushed:
            LABELS.push_async()
        HAND_LABELS.update(LABELS.current())
        try:
            GROUP_LIST = group_list.load(cache, args.group_list_pattern, log=log)
        except Exception as e:
            GROUP_LIST = None
            log(f"WARNING: group list unavailable, cow ids won't be checked: {e}")
        if GROUP_LIST is not None and SESSION_START is not None:
            off = {t: c for t, c in HAND_LABELS.items()
                   if GROUP_LIST.check(c, _track_days(t))["status"] == "off_list"}
            for t, c in sorted(off.items()):
                log(f"  ⚠ t{t} is labelled cow {c}, who is not in {GROUP_LIST.name} that day")
        log(f"Labeling on: {len(TRACK_INFO)} tracks, {len(HAND_LABELS)} hand-labelled — "
            f"click a cow in the browser to label its track")
    except Exception as e:
        LABELS = None
        log(f"WARNING: hand labeling unavailable: {e}")

    # ── sensor data — always auto-discovered from Drive by session time window ──
    if session_start_dt is not None and session_end_dt is not None:
        log("Auto-discovering collar data from Drive...")
        kin_df = dm.load_collar_data(session_start_dt, session_end_dt, kind="kinetic")
        beh_df = dm.load_collar_data(session_start_dt, session_end_dt, kind="behavior")
        SENSOR_DATA = load_sensor_data(kin_df, beh_df)
        if SENSOR_DATA:
            SENSOR_AIDS = sorted(SENSOR_DATA.keys())
            log(f"Sensor data loaded for AnimalIds: {SENSOR_AIDS}")
        else:
            log("No sensor data found for this session window.")
    else:
        log("WARNING: no session window known — cannot auto-discover sensor data.")

    # ── vision features ──────────────────────────────────────────────────────
    vision_index = load_vision_features(str(db), args.session_id)

    # ── SIGINT ───────────────────────────────────────────────────────────────
    def _sigint(s,f):
        log("Interrupted.")
        if LABELS is not None and LABELS.unpushed:
            log("uploading labels before exit ...")
            log("labels on Drive" if LABELS.push() else
                f"labels kept locally ({LABELS.path}); they upload next time this session is opened")
        os._exit(0)
    _sig.signal(_sig.SIGINT, _sigint)

    # ── video thread ─────────────────────────────────────────────────────────
    vt = threading.Thread(
                            target=_video_loop,
                            args=(args, assignment, None, session_start_dt, vision_index,
                                  str(tracks_db), session_dir),
                            daemon=True)
    vt.start()

    # ── open Windows browser ─────────────────────────────────────────────────
    url = f"http://localhost:{args.port}"
    log(f"Starting web server on {url}")
    log(f"Opening browser...")
    try:
        subprocess.Popen(
            ["cmd.exe", "/c", "start", url],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        try:
            subprocess.Popen(
                ["/mnt/c/Windows/System32/cmd.exe", "/c", "start", url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            log(f"Could not auto-open browser. Open manually: {url}")

    # ── Flask (blocking, main thread) ────────────────────────────────────────
    app.run(host="0.0.0.0", port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()


# Example usage:
# python3 display_tracks.py                 # pick a batch-tracked video (date → video)
# python3 display_tracks.py --video "$VID"
# Overlays (draw_pose, kp_index, hide_occluded, kp_conf_thresh, ...) are set in
# config/cli.yaml under display_tracks:.
# (session_id is auto-derived from $VID's filename, same logic as
#  track_and_dump.py; pass --session_id explicitly only to override.
#  db and sensor data are always resolved via drive_manager.py — there
#  is no --db, --kinetic_csv, or --behavior_csv flag.)
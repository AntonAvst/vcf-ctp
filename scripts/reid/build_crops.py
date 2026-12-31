#!/usr/bin/env python3
"""
build_crops.py: the training set for the appearance embedding, cut from the hand-labelled tracks.

For every labelled track (identity/labels/<sid>.csv) it picks up to crops.per_track frames near
the labelled frame, reads them from the video, finds the cow's outline with the frozen detector
and stores the crop exactly as track_and_dump.py gives it to the embedder (same margin,
background set to black).

Left out on purpose:
  - the far side of a track whose appearance switches abruptly (likely two cows)
  - frames more than crops.window_s from the labelled frame
  - small boxes, boxes cut off by the frame edge, and boxes another cow largely covers
  - frames where the detector no longer finds the stored box

Held-out tracks are stored too, with held_out = true: they are only ever tested on.

Output, in --out:
    crops/<sid>.parquet    one row per crop: key, session_id, temp_id, cow_id, camera, night,
                           held_out, t_start, t_end (of the track), frame_index, t, q, size, jpg
    crops/<sid>.json       counts, and why frames were dropped
A session whose parquet is there is skipped, so a cut-off run continues where it stopped.

Usage (DATA = the vcf_ctp_data folder: mounted Drive in Colab, or a local copy):
    python3 build_crops.py --data DATA --out DATA/reid --detector best.pt
    python3 build_crops.py --data DATA --out DATA/reid --plan-only     # counts, no video read
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

from reid_common import SCRIPTS_DIR, git_commit, is_held_out, load_config, log
import appearance_quality as aq
import config
import identity_labels as il
from session_ids import make_session_id

VIDEO_EXT = {".mp4", ".ts", ".avi", ".mov", ".mkv"}


def read_labels(folder: Path, sid: str) -> pd.DataFrame:
    rows = il.current(il._parse((folder / f"{sid}.csv").read_text(encoding="utf-8")))
    out = [{"temp_id": int(t), "cow_id": int(float(r["cow_id"])),
            "label_frame": float(r["frame_index"]) if r["frame_index"] else np.nan}
           for t, r in rows.items() if r["cow_id"]]
    return pd.DataFrame(out, columns=["temp_id", "cow_id", "label_frame"])


def switch_times(summary: Path) -> dict[int, float]:
    """temp_id → time of a likely tracker switch (same thresholds as the identity solve)."""
    import yaml
    s = yaml.safe_load((SCRIPTS_DIR / "config/identity.yaml").read_text(encoding="utf-8"))["labels"]
    E = pd.read_parquet(summary / "track_embeds.parquet",
                        columns=["temp_id", "kind", "n_eff", "split_gap", "split_frac",
                                 "split_interleave", "split_t"])
    E = E[(E.kind == "track") & (E.n_eff >= s["switch_min_eff"]) & (E.split_gap >= s["switch_min_gap"])
          & (E.split_frac >= s["switch_min_frac"]) & (E.split_interleave <= s["switch_max_interleave"])]
    E = E.sort_values("n_eff").drop_duplicates("temp_id", keep="last")
    return {int(t): float(x) for t, x in zip(E.temp_id, E.split_t)}


def covered_share(box: np.ndarray, others: np.ndarray) -> float:
    """Largest share of `box` that one other box covers."""
    if not len(others):
        return 0.0
    w = np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0])
    h = np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1])
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    return float((np.clip(w, 0, None) * np.clip(h, 0, None)).max() / area)


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    w = np.clip(np.minimum(box[2], others[:, 2]) - np.maximum(box[0], others[:, 0]), 0, None)
    h = np.clip(np.minimum(box[3], others[:, 3]) - np.maximum(box[1], others[:, 1]), 0, None)
    i = w * h
    a = (box[2] - box[0]) * (box[3] - box[1])
    b = (others[:, 2] - others[:, 0]) * (others[:, 3] - others[:, 1])
    return i / np.maximum(a + b - i, 1e-9)


def plan(db: Path, summary: Path, labels: pd.DataFrame, sid: str, c: dict) -> tuple[pd.DataFrame, dict]:
    """The frames to cut, one row per crop. Tracks are read from tracks.db."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    vs = pd.read_sql("SELECT * FROM video_sessions", conn).iloc[0]
    R = pd.read_sql("SELECT frame_index, frame_time_sec AS sec, temp_id, x1, y1, x2, y2, is_night "
                    "FROM raw_tracks", conn)
    conn.close()
    t0 = (pd.Timestamp(vs.start_dt) - pd.Timestamp("1970-01-01")).total_seconds()
    R["t"] = t0 + R.sec
    span = R.groupby("temp_id").t.agg(["min", "max"])
    switched = switch_times(summary)
    # rows of one tracking window can be a frame or two apart: neighbours are looked up by window
    save_every = max(1, int(config.params().sampling.save_every))
    R["win"] = R.frame_index // save_every
    drop = {"labelled_tracks": len(labels), "track_missing": 0, "switched_tracks": 0,
            "tracks_without_good_frames": 0}
    want = R[R.temp_id.isin(labels.temp_id)].copy()
    want["q"] = aq.frame_weights(want, vs.frame_w, vs.frame_h)
    # every box, sorted by window, so that a window's boxes are one slice
    R = R.sort_values("win", kind="stable")
    win, tid, xy = R.win.to_numpy(), R.temp_id.to_numpy(), R[["x1", "y1", "x2", "y2"]].to_numpy()
    out = []
    for lab in labels.itertuples():
        g = want[want.temp_id == lab.temp_id].sort_values("frame_index")
        if g.empty:
            drop["track_missing"] += 1
            continue
        t_lab = (float(np.interp(lab.label_frame, g.frame_index, g.t)) if np.isfinite(lab.label_frame)
                 else float(g.t.median()))
        st = switched.get(int(lab.temp_id))
        if st is not None:
            drop["switched_tracks"] += 1
            g = g[(g.t >= st) == (t_lab >= st)]
        g = g[((g.t - t_lab).abs() <= c["window_s"]) & (g.q >= c["min_quality"])]
        # candidates: at most one per min_step_s, checked for overlap from the spread-out ones on
        g = g.assign(step=((g.t - t_lab) // c["min_step_s"]).astype(int)).drop_duplicates("step")
        keep = []
        for r in g.itertuples():
            a, b = np.searchsorted(win, [r.win, r.win + 1])
            box = np.array([r.x1, r.y1, r.x2, r.y2])
            if covered_share(box, xy[a:b][tid[a:b] != lab.temp_id]) <= c["max_overlap"]:
                keep.append(r.Index)
        if not keep:
            drop["tracks_without_good_frames"] += 1
            continue
        if len(keep) > c["per_track"]:
            keep = [keep[i] for i in np.linspace(0, len(keep) - 1, c["per_track"]).round().astype(int)]
        p = g.loc[keep, ["frame_index", "t", "temp_id", "x1", "y1", "x2", "y2", "q", "is_night"]].copy()
        p["cow_id"] = lab.cow_id
        p["t_start"], p["t_end"] = span.loc[lab.temp_id, "min"], span.loc[lab.temp_id, "max"]
        out.append(p)
    P = pd.concat(out, ignore_index=True) if out else pd.DataFrame()
    if len(P):
        P["session_id"], P["camera"] = sid, vs.camera_id
        P["night"] = P.pop("is_night").fillna(0).astype(bool)
        P["size"] = np.sqrt((P.x2 - P.x1) * (P.y2 - P.y1))
        P["key"] = sid + ":" + P.temp_id.astype(str)
        P["held_out"] = is_held_out(P.key)
        P = P.sort_values("frame_index", ignore_index=True)
    drop["tracks_used"], drop["crops_planned"] = int(P.key.nunique()) if len(P) else 0, len(P)
    return P, drop


def read_crops(video: Path, P: pd.DataFrame, detector, c: dict, drop: dict):
    """Yields (row of P, crop as the tracker's embedder gets it: background black). Reads the video
    from the start, as the tracker did (a seek can land on another frame)."""
    import cv2
    params = config.params()
    m = params.embedder.crop_margin
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    by_frame = dict(tuple(P.groupby("frame_index")))
    last, k, n, t_log = max(by_frame), -1, 0, time.time()
    drop["detector_lost_box"] = 0
    while k < last:
        if not cap.grab():
            log(f"  video ends at frame {k}, {last} was wanted")
            break
        k += 1
        if time.time() - t_log > 60:
            log(f"  frame {k:,} of {last:,}, {n:,} crops")
            t_log = time.time()
        rows = by_frame.get(k)
        if rows is None:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        H, W = frame.shape[:2]
        boxes, polys = detector(frame)
        for r in rows.itertuples():
            box = np.array([r.x1, r.y1, r.x2, r.y2])
            v = iou(box, boxes) if len(boxes) else np.zeros(1)
            j = int(v.argmax())
            if v[j] < c["mask_min_iou"] or polys[j] is None or len(polys[j]) < 3:
                drop["detector_lost_box"] += 1
                continue
            # the same crop as track_and_dump.crops_from_bboxes + masked_crops_from_polys
            mx, my = int(round((r.x2 - r.x1) * m)), int(round((r.y2 - r.y1) * m))
            x1, y1 = max(0, int(r.x1) - mx), max(0, int(r.y1) - my)
            x2, y2 = min(W - 1, int(r.x2) + mx), min(H - 1, int(r.y2) + my)
            mask = np.zeros((H, W), np.uint8)
            cv2.fillPoly(mask, [np.asarray(polys[j]).astype(np.int32)], 1)
            crop = frame[y1:y2, x1:x2].copy()
            crop[mask[y1:y2, x1:x2] == 0] = 0
            n += 1
            yield r.Index, crop
    cap.release()


def cut(video: Path, P: pd.DataFrame, detector, c: dict, drop: dict) -> pd.DataFrame:
    import cv2
    jpgs = {}
    for i, crop in read_crops(video, P, detector, c, drop):
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, int(c["jpeg_quality"])])
        if ok:
            jpgs[i] = buf.tobytes()
    out = P.loc[sorted(jpgs)].copy()
    out["jpg"] = [jpgs[i] for i in out.index]
    drop["crops"] = len(out)
    return out.reset_index(drop=True)


def find_videos(data: Path, sids) -> dict[str, Path]:
    """session id → its video in raw_data/videos/<day>/."""
    days = {f"{s.split('_S')[1][:4]}-{s.split('_S')[1][4:6]}-{s.split('_S')[1][6:8]}" for s in sids}
    return {make_session_id(str(v)): v for day in sorted(days)
            for v in (data / "raw_data" / "videos" / day).glob("*") if v.suffix.lower() in VIDEO_EXT}


def yolo_detector(weights: str):
    from ultralytics import YOLO
    model = YOLO(weights)
    d = config.params().detection

    def run(frame):
        r = model.predict(frame, imgsz=d.imgsz, conf=d.conf, iou=d.iou, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            return np.zeros((0, 4)), []
        if r.masks is None:
            raise SystemExit(f"{weights} gives no outlines: use the frozen segmentation model (cow_seg/run14)")
        return r.boxes.xyxy.cpu().numpy(), list(r.masks.xy)
    return run


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="the vcf_ctp_data folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--detector", help="the frozen cow_seg/run14 best.pt")
    ap.add_argument("--sessions", nargs="*", help="only these session ids")
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/reid"), help="fast local disk for copies")
    ap.add_argument("--config", default=None)
    a = ap.parse_args()
    if not a.plan_only and not a.detector:
        ap.error("--detector is needed (or --plan-only)")
    c = load_config(a.config)["crops"]
    labels = a.data / "identity" / "labels"
    sids = sorted(f.stem for f in labels.glob("*.csv") if not a.sessions or f.stem in a.sessions)
    if not sids:
        raise SystemExit(f"no label files in {labels}")
    out = a.out / "crops"
    out.mkdir(parents=True, exist_ok=True)
    a.tmp.mkdir(parents=True, exist_ok=True)
    videos = {} if a.plan_only else find_videos(a.data, sids)
    detector, total = None, {}
    for sid in sids:
        dest = out / f"{sid}.parquet"
        if dest.exists() and not a.plan_only:
            log(f"{sid}: already there")
            continue
        L = read_labels(labels, sid)
        src = a.data / "outputs" / sid
        if L.empty or not (src / "tracks.db").exists():
            log(f"{sid}: skipped ({'no labels' if L.empty else 'no tracks.db'})")
            continue
        db = a.tmp / f"{sid}.db"
        shutil.copyfile(src / "tracks.db", db)      # SQLite over a mounted Drive is very slow
        P, info = plan(db, src / "summary", L, sid, c)
        db.unlink()
        log(f"{sid}: " + ", ".join(f"{k} {v:,}" for k, v in info.items()))
        total[sid] = info
        if a.plan_only or P.empty:
            continue
        if sid not in videos:
            log(f"{sid}: its video is not in raw_data/videos/, skipped")
            continue
        detector = detector or yolo_detector(a.detector)
        local = a.tmp / f"{sid}{videos[sid].suffix}"
        log(f"{sid}: copying the video ({videos[sid].stat().st_size / 1e9:.1f} GB)")
        shutil.copyfile(videos[sid], local)
        try:
            D = cut(local, P, detector, c, info)
        finally:
            local.unlink()
        part = dest.with_suffix(".part")
        D.to_parquet(part, index=False)
        (out / f"{sid}.json").write_text(json.dumps(info | {"settings": c, "git_commit": git_commit()}, indent=1))
        os.replace(part, dest)
        log(f"{sid}: {len(D):,} crops, {D.key.nunique()} tracks, {D.cow_id.nunique()} cows -> {dest}")
    if a.plan_only and total:
        log("total: " + ", ".join(f"{k} {sum(v[k] for v in total.values()):,}" for k in next(iter(total.values()))))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
summarize_session.py — reduce one tracked session to the small files the
identity solve works on.

A tracked video leaves ~GBs of per-frame data on Drive (tracks.db, embeds and
kps parquets). The identity solve and the cow timeline only need a few MB of
it, so each session is read ONCE here and never again:

    outputs/<session_id>/summary/
      track_summary.parquet   one row per raw temp_id: time span, start/end box,
                              noise stats, posture/facing counts, size, quality
      track_embeds.parquet    embeddings, one row each, by `kind`:
                                track   quality-weighted, outlier-trimmed mean
                                        per camera mode + consistency and
                                        ID-switch statistics
                                slot    mean per pose slot (posture × facing)
                                        per camera mode
                                window  mean per 5-minute clock window per
                                        camera mode (tracks spanning >1 window)
      track_seconds.parquet   one row per temp_id per second: median box,
                              detection confidence, quality, camera mode,
                              confident posture / facing frame counts
      session_summary.json    session row, run_info, input/output counts,
                              data-quality statistics for the thesis metrics,
                              timings, peak memory, versions

Nothing here is an identity decision: no stitching, no noise filter, no
thresholds the identity solve may want to tune. Those run on these files.
What IS fixed here, and needs a re-run of this script to change: the
appearance-quality weights (params appearance_quality), the robust-mean trim
and the posture / facing extractors (params vision). Re-running needs the raw
outputs from Drive again (--from-drive), never a re-track.

Times are seconds since 1970-01-01 on the farm's local clock (the clock in the
video file names), as float64 / int64, so tracks from different sessions and
cameras share one time axis.

Usage (from scripts/):
    # a session folder on this machine (tracks.db, embeds_part*, kps_part*, run_info.json)
    python3 summarize_session.py ~/thesis_workspace/vcf-ctp/data/outputs/<session_id>
    python3 summarize_session.py <dir> --upload        # also upload summary/ to Drive
    python3 summarize_session.py <dir> --out /tmp/sum  # write elsewhere (tests)

    # sessions already on Drive: download one at a time, summarise, upload, delete
    python3 summarize_session.py --from-drive cam33_3_S20260630092728_E20260630120000
    python3 summarize_session.py --from-drive all            # every session not summarised yet
    python3 summarize_session.py --from-drive all --force    # redo every session

batch_runner.py calls this on each video's local outputs before deleting them.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import config                                            # noqa: E402
import appearance_quality as aq                          # noqa: E402
from vision_features.features import extract_posture, extract_facing   # noqa: E402
from vision_features.schema import (                     # noqa: E402
    N_KP, Posture, Facing, GALLERY_SLOTS,
)

SUMMARY_VERSION = 1
SUMMARY_DIRNAME = "summary"
EMBED_DIM = 128
WINDOW_S = 300                     # time-local embeddings: 5-minute clock windows
END_WINDOW_S = 1.0                 # start / end box = median over the first / last second
FILES = ("track_summary.parquet", "track_embeds.parquet", "track_seconds.parquet",
         "session_summary.json")
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)


def log(msg: str) -> None:
    print(f"[summary] {msg}", flush=True)


def _peak_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0   # Linux: KB


def _quantiles(x) -> dict | None:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    return {f"p{int(q * 100):02d}": round(float(np.quantile(x, q)), 4) for q in QUANTILES} | {
        "mean": round(float(x.mean()), 4), "n": int(len(x))}


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=SCRIPTS_DIR,
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def _session_row(conn: sqlite3.Connection, session_id: str | None) -> dict:
    conn.row_factory = sqlite3.Row
    rows = [dict(r) for r in conn.execute("SELECT * FROM video_sessions").fetchall()]
    conn.row_factory = None
    if session_id:
        rows = [r for r in rows if r["session_id"] == session_id]
    if len(rows) != 1:
        raise SystemExit(f"expected exactly one video_sessions row"
                         f"{' for ' + session_id if session_id else ''} in tracks.db, "
                         f"found {len(rows)} — pass --session-id")
    return rows[0]


def _epoch_seconds(ts) -> float:
    """Naive local timestamp → seconds since 1970-01-01 on the same clock."""
    return (pd.Timestamp(ts) - pd.Timestamp("1970-01-01")).total_seconds()


def load_tracks(db_path: Path, session_id: str | None) -> tuple[dict, pd.DataFrame]:
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        vs = _session_row(conn, session_id)
        have = {r[1] for r in conn.execute("PRAGMA table_info(raw_tracks)").fetchall()}
        want = ["frame_index", "frame_time_sec", "frame_datetime", "temp_id", "det_conf",
                "x1", "y1", "x2", "y2", "kps_conf", "embed_parquet_row", "kps_parquet_row",
                "is_night"]
        sel = ", ".join(c if c in have else f"NULL AS {c}" for c in want)
        raw = pd.read_sql(f"SELECT {sel} FROM raw_tracks WHERE session_id = ?",
                          conn, params=(vs["session_id"],))
    finally:
        conn.close()

    # absolute time on the farm clock
    start = pd.to_datetime(vs.get("start_dt"), errors="coerce")
    if raw["frame_time_sec"].notna().all() and not pd.isna(start):
        raw["t"] = _epoch_seconds(start) + raw["frame_time_sec"].astype(float)
    else:
        dt = pd.to_datetime(raw["frame_datetime"], errors="coerce")
        if dt.isna().any():
            raise SystemExit("raw_tracks has rows with neither frame_time_sec + start_dt "
                             "nor a parseable frame_datetime")
        raw["t"] = (dt - pd.Timestamp("1970-01-01")).dt.total_seconds()
    raw = raw.drop(columns=["frame_datetime"])

    fallback_night = int(bool(vs.get("is_night") or 0))
    raw["is_night"] = raw["is_night"].fillna(fallback_night).astype(np.int8)
    for c in ("x1", "y1", "x2", "y2", "det_conf", "kps_conf"):
        raw[c] = raw[c].astype(np.float32)
    raw["temp_id"] = raw["temp_id"].astype(np.int64)
    raw["frame_index"] = raw["frame_index"].astype(np.int64)
    return vs, raw


def _parquet_parts(session_dir: Path, prefix: str) -> list[Path]:
    return sorted(session_dir.glob(f"{prefix}_part*.parquet"))


def _list_to_matrix(col: pa.ChunkedArray | pa.Array, width: int) -> np.ndarray:
    """(Fixed-size) list column → (n, width) float32 matrix; null rows → NaN."""
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    n = len(col)
    out = np.full((n, width), np.nan, dtype=np.float32)
    valid = ~np.asarray(col.is_null().to_numpy(zero_copy_only=False), dtype=bool)
    if valid.any():
        flat = col.filter(pa.array(valid)).flatten().to_numpy(zero_copy_only=False)
        out[valid] = np.asarray(flat, dtype=np.float32).reshape(-1, width)
    return out


def _pack_key(frame: np.ndarray, tid: np.ndarray) -> np.ndarray:
    return (np.asarray(frame, np.int64) << 32) | (np.asarray(tid, np.int64) & 0xFFFFFFFF)


def _align(raw: pd.DataFrame, ptr_col: str, frames: np.ndarray, tids: np.ndarray,
           label: str, stats: dict) -> np.ndarray:
    """Row in the concatenated parquet parts for every raw_tracks row (-1 = none).
    Uses raw_tracks' own pointer column when it agrees with (frame_index,
    temp_id); otherwise joins on (frame_index, temp_id)."""
    n = len(frames)
    ptr = raw[ptr_col].to_numpy(dtype=float, na_value=np.nan)
    ok = np.isfinite(ptr) & (ptr >= 0) & (ptr < n)
    idx = np.full(len(raw), -1, dtype=np.int64)
    idx[ok] = ptr[ok].astype(np.int64)
    rf, rt = raw["frame_index"].to_numpy(), raw["temp_id"].to_numpy()
    good = ok.copy()
    good[ok] = (frames[idx[ok]] == rf[ok]) & (tids[idx[ok]] == rt[ok])
    n_bad = int(ok.sum() - good.sum())
    method = "pointer"
    if n_bad or (ok.sum() < n * 0.99):
        # pointers missing or inconsistent: join on the key instead
        method = "key"
        pkey = pd.Index(_pack_key(frames, tids))
        dup = pkey.duplicated()
        pos = np.arange(n)[~dup]
        lookup = pd.Index(pkey[~dup])
        hit = lookup.get_indexer(_pack_key(rf, rt))
        idx = np.where(hit >= 0, pos[np.clip(hit, 0, None)], -1)
    stats[label] = {"parquet_rows": int(n), "matched_raw_rows": int((idx >= 0).sum()),
                    "align": method, "pointer_mismatches": n_bad}
    return idx


def load_embeds(session_dir: Path, raw: pd.DataFrame, stats: dict) -> tuple[np.ndarray, np.ndarray]:
    """(embeds float16 (n_embed_rows, 128) L2-normalised, raw→embed row index)."""
    parts = _parquet_parts(session_dir, "embeds")
    if not parts:
        log("WARNING: no embeds_part*.parquet — no embeddings for this session")
        stats["embeds"] = {"parquet_rows": 0, "matched_raw_rows": 0, "align": None}
        return np.zeros((0, EMBED_DIM), np.float16), np.full(len(raw), -1, np.int64)
    total = sum(pq.ParquetFile(p).metadata.num_rows for p in parts)
    emb = np.empty((total, EMBED_DIM), dtype=np.float16)
    frames = np.empty(total, dtype=np.int64)
    tids = np.empty(total, dtype=np.int64)
    off = 0
    for p in parts:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(columns=["frame_index", "temp_id", "embed"],
                                     batch_size=100_000):
            n = batch.num_rows
            m = _list_to_matrix(batch.column("embed"), EMBED_DIM)
            norm = np.linalg.norm(m, axis=1, keepdims=True)
            m = np.where(norm > 1e-8, m / np.maximum(norm, 1e-8), np.nan)
            emb[off:off + n] = m.astype(np.float16)
            frames[off:off + n] = batch.column("frame_index").to_numpy()
            tids[off:off + n] = batch.column("temp_id").to_numpy()
            off += n
    log(f"  embeds: {total:,} rows from {len(parts)} part(s)")
    return emb, _align(raw, "embed_parquet_row", frames, tids, "embeds", stats)


def load_pose_labels(session_dir: Path, raw: pd.DataFrame, stats: dict) -> dict:
    """Per raw_tracks row: posture, posture_conf, facing, facing_conf
    (posture = -1 where the row has no keypoints). The kps parquets are read
    part by part and only the per-frame labels are kept, so memory stays at
    one part's keypoints."""
    n_raw = len(raw)
    out = {"posture": np.full(n_raw, -1, np.int8), "posture_conf": np.zeros(n_raw, np.float32),
           "facing": np.full(n_raw, -1, np.int8), "facing_conf": np.zeros(n_raw, np.float32),
           "kp_conf_mean": np.full(n_raw, np.nan, np.float32)}
    parts = _parquet_parts(session_dir, "kps")
    if not parts:
        log("WARNING: no kps_part*.parquet — no posture / facing for this session")
        stats["kps"] = {"parquet_rows": 0, "matched_raw_rows": 0, "align": None}
        return out

    # pass 1: keys only, to align parquet rows with raw_tracks rows
    frames, tids = [], []
    for p in parts:
        t = pq.read_table(p, columns=["frame_index", "temp_id"])
        frames.append(t.column("frame_index").to_numpy())
        tids.append(t.column("temp_id").to_numpy())
    frames = np.concatenate(frames).astype(np.int64)
    tids = np.concatenate(tids).astype(np.int64)
    raw_to_kps = _align(raw, "kps_parquet_row", frames, tids, "kps", stats)
    kps_to_raw = np.full(len(frames), -1, np.int64)
    has = raw_to_kps >= 0
    kps_to_raw[raw_to_kps[has]] = np.flatnonzero(has)

    bbox_all = raw[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
    det_all = raw["det_conf"].to_numpy(np.float32)
    off = 0
    for p in parts:
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(columns=["kps", "kps_kconf"], batch_size=100_000):
            n = batch.num_rows
            r = kps_to_raw[off:off + n]
            off += n
            keep = r >= 0
            if not keep.any():
                continue
            kps = _list_to_matrix(batch.column("kps"), N_KP * 3)[keep]
            kc = _list_to_matrix(batch.column("kps_kconf"), N_KP)[keep]
            r = r[keep]
            ok = np.isfinite(kps).all(axis=1) & np.isfinite(kc).all(axis=1)
            if not ok.all():
                kps, kc, r = kps[ok], kc[ok], r[ok]
            if len(r) == 0:
                continue
            kps3 = kps.reshape(-1, N_KP, 3)
            po = extract_posture(kps=kps3, kps_kconf=kc, bbox=bbox_all[r], det_conf=det_all[r])
            fo = extract_facing(kps=kps3, kps_kconf=kc, bbox=bbox_all[r], posture=po["posture"])
            out["posture"][r] = np.asarray(po["posture"], np.int8)
            out["posture_conf"][r] = np.asarray(po["posture_conf"], np.float32)
            out["facing"][r] = np.asarray(fo["facing"], np.int8)
            out["facing_conf"][r] = np.asarray(fo["facing_conf"], np.float32)
            out["kp_conf_mean"][r] = kc.mean(axis=1)
    log(f"  kps: {len(frames):,} rows from {len(parts)} part(s), "
        f"{int((out['posture'] >= 0).sum()):,} raw rows with posture / facing")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Per-track reductions
# ─────────────────────────────────────────────────────────────────────────────

_SLOT_LUT = np.full((3, 5), -1, dtype=np.int8)       # [posture, facing] → slot
for _i, (_p, _f) in enumerate(GALLERY_SLOTS):
    _SLOT_LUT[int(_p), int(_f)] = _i


def _embed_stats(E: np.ndarray, w: np.ndarray, t: np.ndarray, frames: np.ndarray) -> dict:
    """Robust mean of one track's frames in one camera mode, plus the
    statistics behind the ID-switch check — raw numbers, no thresholds (the
    identity solve decides what counts as a switch)."""
    n_total = float(w.sum()) if w.sum() > 0 else float(len(E))
    keep = aq._trim_outliers(E, w)
    if not keep.any():
        keep[:] = True
    vec = aq._wmean(E[keep], w[keep])
    Ek, wk = E[keep], w[keep]
    cos = Ek @ vec
    wsum = wk.sum()
    if wsum > 0:
        cmean = float((cos * wk).sum() / wsum)
        cstd = float(np.sqrt(max(((cos - cmean) ** 2 * wk).sum() / wsum, 0.0)))
    else:
        cmean, cstd = float(cos.mean()), float(cos.std())
    res = {"embed": vec, "n_frames": int(len(E)), "n_eff": round(n_total, 3),
           "n_trimmed": round(float(w[~keep].sum()), 3),
           "cos_mean": cmean, "cos_std": cstd,
           "cos_p10": float(np.quantile(cos, 0.10)),
           "split_gap": np.nan, "split_frac": np.nan, "split_interleave": np.nan,
           "split_t": np.nan}
    if len(Ek) >= 4 and wsum > 0:
        groups = aq._two_groups(Ek, wk)
        if groups is not None:
            labels, gap, frac = groups
            inter, switch_frame = aq._best_switch_point(labels, wk, frames[keep])
            tk = t[keep]
            at = np.flatnonzero(frames[keep] == switch_frame)
            res.update(split_gap=float(gap), split_frac=float(frac),
                       split_interleave=float(inter),
                       split_t=float(tk[at[0]]) if len(at) else np.nan)
    return res


def _weighted_unit_mean(E: np.ndarray, w: np.ndarray) -> np.ndarray | None:
    if w.sum() <= 0:
        return None
    m = (E * w[:, None]).sum(axis=0) / w.sum()
    n = np.linalg.norm(m)
    return (m / n).astype(np.float32) if n > 1e-8 else None


def summarize_tracks(raw: pd.DataFrame, emb: np.ndarray, emb_idx: np.ndarray,
                     pose: dict, frame_w, frame_h) -> tuple[pd.DataFrame, pd.DataFrame]:
    P = config.params()
    agg_conf = float(P.vision.aggregate_min_conf)
    slot_conf = float(P.vision.min_slot_conf)

    tid = raw["temp_id"].to_numpy()
    t = raw["t"].to_numpy()
    order = np.lexsort((t, tid))
    tid, t = tid[order], t[order]
    frames = raw["frame_index"].to_numpy()[order]
    x1, y1, x2, y2 = (raw[c].to_numpy()[order] for c in ("x1", "y1", "x2", "y2"))
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    bw, bh = x2 - x1, y2 - y1
    size = np.sqrt(np.clip(bw * bh, 0, None))
    det = raw["det_conf"].to_numpy()[order]
    night = raw["is_night"].to_numpy()[order]
    q = aq.frame_weights(raw, frame_w, frame_h)[order].astype(np.float32)
    eidx = emb_idx[order]
    post, pconf = pose["posture"][order], pose["posture_conf"][order]
    face, fconf = pose["facing"][order], pose["facing_conf"][order]
    at_edge = np.zeros(len(t), bool)
    if frame_w and frame_h and not (pd.isna(frame_w) or pd.isna(frame_h)):
        m = P.appearance_quality.edge_margin_px
        at_edge = (x1 <= m) | (y1 <= m) | (x2 >= float(frame_w) - m) | (y2 >= float(frame_h) - m)

    starts = np.flatnonzero(np.r_[True, tid[1:] != tid[:-1]])
    ends = np.r_[starts[1:], len(tid)]
    rows, erows = [], []
    for s, e in zip(starts, ends):
        tt = t[s:e]
        first = slice(s, s + int(np.searchsorted(tt, tt[0] + END_WINDOW_S, side="right")))
        last = slice(s + int(np.searchsorted(tt, tt[-1] - END_WINDOW_S, side="left")), e)
        p_ok = pconf[s:e] >= agg_conf
        f_ok = fconf[s:e] >= agg_conf
        has_e = eidx[s:e] >= 0
        row = {
            "temp_id": int(tid[s]),
            "t_start": float(tt[0]), "t_end": float(tt[-1]),
            "duration_s": float(tt[-1] - tt[0]),
            "frame_start": int(frames[s]), "frame_end": int(frames[e - 1]),
            "n_rows": int(e - s),
            "n_embed": int(has_e.sum()),
            "n_kps": int((post[s:e] >= 0).sum()),
            "eff_frames": float(q[s:e][has_e].sum()),
            "det_conf_mean": float(det[s:e].mean()),
            "size_median": float(np.median(size[s:e])),
            "q_mean": float(q[s:e].mean()),
            "q_zero_frac": float((q[s:e] <= 0).mean()),
            "edge_frac": float(at_edge[s:e].mean()),
            "night_frac": float(night[s:e].mean()),
            "start_cx": float(np.median(cx[first])), "start_cy": float(np.median(cy[first])),
            "start_w": float(np.median(bw[first])), "start_h": float(np.median(bh[first])),
            "end_cx": float(np.median(cx[last])), "end_cy": float(np.median(cy[last])),
            "end_w": float(np.median(bw[last])), "end_h": float(np.median(bh[last])),
            "n_standing": int((p_ok & (post[s:e] == int(Posture.STANDING))).sum()),
            "n_lying": int((p_ok & (post[s:e] == int(Posture.LYING))).sum()),
            "n_facing_left": int((f_ok & (face[s:e] == int(Facing.LEFT))).sum()),
            "n_facing_right": int((f_ok & (face[s:e] == int(Facing.RIGHT))).sum()),
            "n_facing_toward": int((f_ok & (face[s:e] == int(Facing.TOWARD))).sum()),
            "n_facing_away": int((f_ok & (face[s:e] == int(Facing.AWAY))).sum()),
        }
        rows.append(row)

        if not has_e.any():
            continue
        sel = np.flatnonzero(has_e) + s
        E_all = emb[eidx[sel]].astype(np.float32)
        finite = np.isfinite(E_all).all(axis=1)
        sel, E_all = sel[finite], E_all[finite]
        for mode_val, modality in ((0, "day"), (1, "night")):
            mm = night[sel] == mode_val
            if not mm.any():
                continue
            ms = sel[mm]
            E, w = E_all[mm], q[ms]
            base = {"temp_id": int(tid[s]), "modality": modality}

            st = _embed_stats(E, w, t[ms], frames[ms])
            erows.append(base | {"kind": "track", "slot": -1,
                                 "t0": float(t[ms][0]), "t1": float(t[ms][-1])} | st)

            # pose slots — confident posture AND facing, quality > 0
            pp, ff = post[ms], face[ms]
            conf = ((pconf[ms] >= slot_conf) & (fconf[ms] >= slot_conf)
                    & (pp > 0) & (ff > 0) & (w > 0))
            if conf.any():
                slots = _SLOT_LUT[np.clip(pp, 0, 2), np.clip(ff, 0, 4)]
                for sl in np.unique(slots[conf]):
                    if sl < 0:
                        continue
                    k = conf & (slots == sl)
                    v = _weighted_unit_mean(E[k], w[k])
                    if v is None:
                        continue
                    erows.append(base | {"kind": "slot", "slot": int(sl),
                                         "t0": float(t[ms][k][0]), "t1": float(t[ms][k][-1]),
                                         "embed": v, "n_frames": int(k.sum()),
                                         "n_eff": round(float(w[k].sum()), 3)})

            # 5-minute clock windows (only for tracks spanning more than one)
            win = np.floor(t[ms] / WINDOW_S).astype(np.int64)
            if win[0] != win[-1]:
                for wv in np.unique(win):
                    k = win == wv
                    v = _weighted_unit_mean(E[k], w[k])
                    if v is None:
                        continue
                    erows.append(base | {"kind": "window", "slot": -1,
                                         "t0": float(wv * WINDOW_S),
                                         "t1": float((wv + 1) * WINDOW_S),
                                         "embed": v, "n_frames": int(k.sum()),
                                         "n_eff": round(float(w[k].sum()), 3)})

    return pd.DataFrame(rows), pd.DataFrame(erows)


def summarize_seconds(raw: pd.DataFrame, pose: dict, frame_w, frame_h) -> pd.DataFrame:
    """One row per (temp_id, whole second): median box, mean confidence,
    quality and camera mode, and the number of frames with a confident
    posture / facing of each kind (counts, so any window can sum them)."""
    agg_conf = float(config.params().vision.aggregate_min_conf)
    tid = raw["temp_id"].to_numpy()
    sec = np.floor(raw["t"].to_numpy()).astype(np.int64)
    order = np.lexsort((sec, tid))
    tid, sec = tid[order], sec[order]
    brk = np.r_[True, (tid[1:] != tid[:-1]) | (sec[1:] != sec[:-1])]
    gid = np.cumsum(brk) - 1
    starts = np.flatnonzero(brk)

    def o(c):
        return raw[c].to_numpy()[order]
    x1, y1, x2, y2 = o("x1"), o("y1"), o("x2"), o("y2")
    med = pd.DataFrame({"g": gid, "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
                        "w": x2 - x1, "h": y2 - y1}).groupby("g", sort=True).median()
    cnt = np.diff(np.r_[starts, len(tid)])

    def mean(a):
        return np.add.reduceat(np.asarray(a, np.float64), starts) / cnt

    def count(mask):
        return np.add.reduceat(mask.astype(np.int32), starts)

    q = aq.frame_weights(raw, frame_w, frame_h)[order]
    post, pconf = pose["posture"][order], pose["posture_conf"][order]
    face, fconf = pose["facing"][order], pose["facing_conf"][order]
    p_ok, f_ok = pconf >= agg_conf, fconf >= agg_conf
    out = pd.DataFrame({
        "temp_id": tid[starts].astype(np.int64),
        "t": sec[starts],
        "cx": med["cx"].to_numpy(np.float32), "cy": med["cy"].to_numpy(np.float32),
        "w": med["w"].to_numpy(np.float32), "h": med["h"].to_numpy(np.float32),
        "n": cnt.astype(np.int16),
        "det_conf": mean(o("det_conf")).astype(np.float32),
        "q": mean(q).astype(np.float32),
        "night": mean(o("is_night")).astype(np.float32),
        "n_kps": count(post >= 0).astype(np.int16),
        "n_standing": count(p_ok & (post == int(Posture.STANDING))).astype(np.int16),
        "n_lying": count(p_ok & (post == int(Posture.LYING))).astype(np.int16),
        "n_left": count(f_ok & (face == int(Facing.LEFT))).astype(np.int16),
        "n_right": count(f_ok & (face == int(Facing.RIGHT))).astype(np.int16),
        "n_toward": count(f_ok & (face == int(Facing.TOWARD))).astype(np.int16),
        "n_away": count(f_ok & (face == int(Facing.AWAY))).astype(np.int16),
    })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Writing
# ─────────────────────────────────────────────────────────────────────────────

def _write_embeds(df: pd.DataFrame, path: Path) -> None:
    cols = ["temp_id", "modality", "kind", "slot", "t0", "t1", "n_frames", "n_eff",
            "n_trimmed", "cos_mean", "cos_std", "cos_p10", "split_gap", "split_frac",
            "split_interleave", "split_t"]
    if df.empty:
        df = pd.DataFrame(columns=cols + ["embed"])
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    flat = (np.stack(df["embed"].to_list()).astype(np.float32).ravel()
            if len(df) else np.zeros(0, np.float32))
    arrays = {
        "temp_id": pa.array(df["temp_id"].astype(np.int64)),
        "modality": pa.array(df["modality"].astype(str)),
        "kind": pa.array(df["kind"].astype(str)),
        "slot": pa.array(df["slot"].astype(np.int8)),
    }
    for c in cols[4:]:
        arrays[c] = pa.array(df[c].astype(np.float64) if c in ("t0", "t1", "split_t")
                             else df[c].astype(np.float32))
    arrays["embed"] = pa.FixedSizeListArray.from_arrays(pa.array(flat), EMBED_DIM)
    pq.write_table(pa.table(arrays), path, compression="zstd")


def _session_stats(raw, pose, summ, edf, secs, frame_w, frame_h) -> dict:
    q = aq.frame_weights(raw, frame_w, frame_h)
    size = np.sqrt(np.clip((raw["x2"] - raw["x1"]) * (raw["y2"] - raw["y1"]), 0, None))
    has_kps = pose["posture"] >= 0
    post = pose["posture"][has_kps]
    face = pose["facing"][has_kps]
    agg_conf = float(config.params().vision.aggregate_min_conf)
    pc, fc = pose["posture_conf"][has_kps], pose["facing_conf"][has_kps]
    tr = edf[edf["kind"] == "track"] if not edf.empty else edf

    def share(mask):
        return round(float(np.mean(mask)), 4) if len(mask) else None

    return {
        "detections": {
            "det_conf": _quantiles(raw["det_conf"]),
            "box_size_px": _quantiles(size),
            "quality": _quantiles(q),
            "quality_zero_share": share(q <= 0),
            "kp_conf_mean": _quantiles(pose["kp_conf_mean"]),
            "night_share": share(raw["is_night"].to_numpy() > 0),
        },
        "posture": {   # shares of detections with keypoints
            "standing": share((post == int(Posture.STANDING)) & (pc >= agg_conf)),
            "lying": share((post == int(Posture.LYING)) & (pc >= agg_conf)),
            "uncertain_or_low_conf": share((post == int(Posture.UNCERTAIN)) | (pc < agg_conf)),
            "no_keypoints_share_of_all": share(~has_kps),
        },
        "facing": {
            "left": share((face == int(Facing.LEFT)) & (fc >= agg_conf)),
            "right": share((face == int(Facing.RIGHT)) & (fc >= agg_conf)),
            "toward": share((face == int(Facing.TOWARD)) & (fc >= agg_conf)),
            "away": share((face == int(Facing.AWAY)) & (fc >= agg_conf)),
            "uncertain_or_low_conf": share((face == int(Facing.UNCERTAIN)) | (fc < agg_conf)),
        },
        "tracks": {
            "n": int(len(summ)),
            "duration_s": _quantiles(summ["duration_s"]) if len(summ) else None,
            "rows": _quantiles(summ["n_rows"]) if len(summ) else None,
            "eff_frames": _quantiles(summ["eff_frames"]) if len(summ) else None,
            "concurrent_per_second": (_quantiles(secs.groupby("t").size())
                                      if len(secs) else None),
        },
        "embeddings": {   # per track and camera mode, tracks with >= 20 effective frames
            "cos_to_track_mean": (_quantiles(tr.loc[tr["n_eff"] >= 20, "cos_mean"])
                                  if len(tr) else None),
            "trimmed_share": (_quantiles((tr["n_trimmed"] / tr["n_eff"].clip(lower=1e-9))
                                         [tr["n_eff"] >= 20]) if len(tr) else None),
            "split_gap": (_quantiles(tr.loc[tr["n_eff"] >= 20, "split_gap"])
                          if len(tr) else None),
            "slot_rows": int((edf["kind"] == "slot").sum()) if len(edf) else 0,
            "window_rows": int((edf["kind"] == "window").sum()) if len(edf) else 0,
        },
    }


def summarize_session(session_dir: Path, out_dir: Path | None = None,
                      session_id: str | None = None) -> dict:
    """Summarise one session folder. Returns the session_summary dict."""
    session_dir = Path(session_dir).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve() if out_dir else session_dir / SUMMARY_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    db = session_dir / "tracks.db"
    if not db.exists():
        raise SystemExit(f"no tracks.db in {session_dir}")
    timings, align = {}, {}
    t_all = time.time()

    t0 = time.time()
    vs, raw = load_tracks(db, session_id)
    sid = vs["session_id"]
    frame_w, frame_h = vs.get("frame_w"), vs.get("frame_h")
    log(f"{sid}: {len(raw):,} raw_tracks rows, {raw['temp_id'].nunique():,} temp_ids")
    timings["load_tracks_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    emb, emb_idx = load_embeds(session_dir, raw, align)
    timings["load_embeds_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    pose = load_pose_labels(session_dir, raw, align)
    timings["posture_facing_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    summ, edf = summarize_tracks(raw, emb, emb_idx, pose, frame_w, frame_h)
    summ.insert(0, "session_id", sid)
    timings["tracks_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    secs = summarize_seconds(raw, pose, frame_w, frame_h)
    timings["seconds_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    summ.to_parquet(out_dir / "track_summary.parquet", index=False, compression="zstd")
    _write_embeds(edf, out_dir / "track_embeds.parquet")
    secs.to_parquet(out_dir / "track_seconds.parquet", index=False, compression="zstd")
    timings["write_s"] = round(time.time() - t0, 1)

    run_info = {}
    ri = session_dir / "run_info.json"
    if ri.exists():
        try:
            run_info = json.loads(ri.read_text())
        except Exception as e:
            log(f"WARNING: could not read run_info.json: {e}")

    input_bytes = sum(p.stat().st_size for p in
                      [db] + _parquet_parts(session_dir, "embeds") + _parquet_parts(session_dir, "kps"))
    outputs = {f: (out_dir / f).stat().st_size for f in FILES[:3]}
    _, params_sha = config.params_snapshot()
    info = {
        "summary_version": SUMMARY_VERSION,
        "session_id": sid,
        "created": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "params_path": str(config.params_path()),
        "params_sha": params_sha,
        "settings": {
            "window_s": WINDOW_S, "end_window_s": END_WINDOW_S,
            "aggregate_min_conf": float(config.params().vision.aggregate_min_conf),
            "min_slot_conf": float(config.params().vision.min_slot_conf),
            "time_axis": "seconds since 1970-01-01, farm local clock",
        },
        "session": {k: (v if not isinstance(v, float) or np.isfinite(v) else None)
                    for k, v in vs.items()},
        "tracking": run_info,
        "inputs": {"raw_tracks_rows": int(len(raw)),
                   "temp_ids": int(raw["temp_id"].nunique()),
                   "bytes": int(input_bytes), **align},
        "outputs": {"bytes": outputs,
                    "track_summary_rows": int(len(summ)),
                    "track_embeds_rows": int(len(edf)),
                    "track_seconds_rows": int(len(secs))},
        "stats": _session_stats(raw, pose, summ, edf, secs, frame_w, frame_h),
        "timings": timings | {"total_s": round(time.time() - t_all, 1)},
        "peak_memory_mb": round(_peak_mb(), 1),
    }
    (out_dir / "session_summary.json").write_text(json.dumps(info, indent=2, default=str))
    log(f"{sid}: wrote {', '.join(f'{k} {v / 1e6:.2f} MB' for k, v in outputs.items())} "
        f"(from {input_bytes / 1e9:.2f} GB) in {info['timings']['total_s']} s, "
        f"peak memory {info['peak_memory_mb']:.0f} MB")
    return info


# ─────────────────────────────────────────────────────────────────────────────
# Drive
# ─────────────────────────────────────────────────────────────────────────────

def _drive_root() -> str:
    import drive_manager as dmod
    return dmod.DRIVE_ROOT


def _rclone(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["rclone", *args], capture_output=True, text=True, timeout=timeout)


def drive_list(rel_dir: str, dirs: bool = False) -> dict[str, int] | None:
    """{name: size} in DRIVE_ROOT/rel_dir (dirs=True: folder names, size 0);
    {} if missing, None if Drive could not be listed."""
    r = _rclone(["lsf", "--dirs-only" if dirs else "--files-only", "--format", "sp",
                 "--separator", "|", f"{_drive_root()}/{rel_dir.strip('/')}/"], timeout=180)
    if r.returncode != 0:
        return {} if "not found" in r.stderr.lower() else None
    out = {}
    for line in r.stdout.splitlines():
        size, _, name = line.strip().partition("|")
        if name:
            out[name.rstrip("/")] = int(size) if size.lstrip("-").isdigit() and not dirs else 0
    return out


def drive_read_json(rel: str) -> dict | None:
    r = _rclone(["cat", f"{_drive_root()}/{rel}"], timeout=120)
    if r.returncode != 0:
        return None
    try:
        return json.loads(r.stdout)
    except Exception:
        return None


def drive_download(rel: str, dest: Path, size: int) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, 4):
        r = _rclone(["copyto", "--retries", "5", "--low-level-retries", "20",
                     f"{_drive_root()}/{rel}", str(part)], timeout=max(600, size // 200_000))
        if r.returncode == 0 and part.exists() and part.stat().st_size == size:
            part.replace(dest)
            return True
        log(f"  download of {rel} failed (attempt {attempt}/3): {r.stderr.strip()[-200:]}")
        part.unlink(missing_ok=True)
        time.sleep(10 * attempt)
    return False


def upload_summary(out_dir: Path, session_id: str) -> bool:
    ok = True
    for f in FILES:
        p = out_dir / f
        r = _rclone(["copyto", "--retries", "3", str(p),
                     f"{_drive_root()}/outputs/{session_id}/{SUMMARY_DIRNAME}/{f}"])
        if r.returncode != 0:
            log(f"  upload of {f} failed: {r.stderr.strip()[-200:]}")
            ok = False
    if ok:
        log(f"  uploaded summary to outputs/{session_id}/{SUMMARY_DIRNAME}/")
    return ok


def needs_summary(session_id: str, files: dict[str, int]) -> tuple[bool, str]:
    """Is there no current summary on Drive for this session?"""
    if "tracks.db" not in files:
        return False, "no tracks.db (not tracked in db_mode session)"
    have = drive_list(f"outputs/{session_id}/{SUMMARY_DIRNAME}")
    if not have or "session_summary.json" not in have:
        return True, "no summary yet"
    info = drive_read_json(f"outputs/{session_id}/{SUMMARY_DIRNAME}/session_summary.json")
    if not info:
        return True, "summary unreadable"
    if info.get("summary_version") != SUMMARY_VERSION:
        return True, f"summary version {info.get('summary_version')} ≠ {SUMMARY_VERSION}"
    ri = drive_read_json(f"outputs/{session_id}/run_info.json") or {}
    if ri.get("finished") and ri.get("finished") != (info.get("tracking") or {}).get("finished"):
        return True, "session was re-tracked after its summary"
    return False, "summary up to date"


def from_drive(session_ids: list[str], force: bool, keep: bool) -> int:
    import drive_manager as dmod
    if session_ids == ["all"]:
        listing = drive_list("outputs", dirs=True)
        if listing is None:
            log("ERROR: could not list outputs/ on Drive")
            return 1
        session_ids = sorted(listing)
    work_root = dmod.LOCAL_ROOT / "summary_work"
    n_ok = n_fail = n_skip = 0
    for sid in session_ids:
        files = drive_list(f"outputs/{sid}")
        if files is None:
            log(f"{sid}: Drive not reachable — stopping")
            return 1
        if not files:
            log(f"{sid}: no files on Drive — skipped")
            n_skip += 1
            continue
        if not force:
            need, why = needs_summary(sid, files)
            if not need:
                log(f"{sid}: {why} — skipped")
                n_skip += 1
                continue
            log(f"{sid}: {why}")
        wanted = {n: s for n, s in files.items()
                  if n in ("tracks.db", "run_info.json")
                  or (n.endswith(".parquet") and n.split("_part")[0] in ("embeds", "kps"))}
        need_b = sum(wanted.values())
        work = work_root / sid
        free = shutil.disk_usage(work_root.parent if work_root.parent.exists() else Path.home()).free
        if free < need_b * 1.3 + 2e9:
            log(f"{sid}: needs {need_b / 1e9:.1f} GB, only {free / 1e9:.1f} GB free — skipped")
            n_fail += 1
            continue
        log(f"{sid}: downloading {len(wanted)} files ({need_b / 1e9:.2f} GB)")
        t0 = time.time()
        ok = all(drive_download(f"outputs/{sid}/{n}", work / n, s) for n, s in sorted(wanted.items()))
        if not ok:
            log(f"{sid}: download failed — skipped")
            n_fail += 1
            if not keep:
                shutil.rmtree(work, ignore_errors=True)
            continue
        log(f"{sid}: downloaded in {time.time() - t0:.0f} s")
        try:
            summarize_session(work, work / SUMMARY_DIRNAME)
            ok = upload_summary(work / SUMMARY_DIRNAME, sid)
        except (Exception, SystemExit) as e:
            log(f"{sid}: FAILED — {e}")
            ok = False
        n_ok += ok
        n_fail += not ok
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
    log(f"done: {n_ok} summarised, {n_skip} skipped, {n_fail} failed")
    return 0 if n_fail == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir", nargs="?", help="local session folder (tracks.db + parquets)")
    ap.add_argument("--out", help="output folder (default: <session_dir>/summary)")
    ap.add_argument("--session-id", help="only needed if tracks.db holds several sessions")
    ap.add_argument("--upload", action="store_true", help="upload the summary to Drive")
    ap.add_argument("--from-drive", nargs="+", metavar="SESSION_ID",
                    help="download, summarise, upload and delete these sessions ('all' = every one)")
    ap.add_argument("--force", action="store_true", help="--from-drive: redo sessions already summarised")
    ap.add_argument("--keep", action="store_true", help="--from-drive: keep the downloaded files")
    ap.add_argument("--params", default=None, help="params.yaml (default: config/params.yaml)")
    args = ap.parse_args()
    config.init(args.params)

    if args.from_drive:
        return from_drive(args.from_drive, args.force, args.keep)
    if not args.session_dir:
        ap.error("give a session folder or --from-drive")
    info = summarize_session(Path(args.session_dir), Path(args.out) if args.out else None,
                             args.session_id)
    if args.upload:
        out = Path(args.out) if args.out else Path(args.session_dir).expanduser() / SUMMARY_DIRNAME
        return 0 if upload_summary(out, info["session_id"]) else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
solve_identities.py — the identity solve over all session summaries.

Works only on what summarize_session.py wrote (outputs/<sid>/summary/, a few
MB per session), never on the raw per-frame data, so a run over every session
takes minutes and can be repeated freely while settings are tuned.

PART 1 — the track graph, no identities yet:
  0. pen filter  tracks whose box centre is inside a camera's exclusion zone (other
                 pens) most of the time, and tracks with tiny boxes, are set aside
                 before anything else: they are never stitched, linked or named
                 (--no-pen-filter turns this off, to compare)
  1. stitching   join one cow's track fragments within a camera (also across
                 two consecutive video files): 'short' dropouts by position,
                 'still' re-detections of a cow that stayed in place by position
                 AND appearance; ambiguous links are left out
  2. noise       stitched chains too short to be a cow are flagged
  3. duplicates  two boxes on one cow (same camera, same seconds, boxes overlapping)
  4. constraints what can never be the same cow: chains overlapping in time on
                 one camera; chains on two cameras at once (beyond the clock
                 tolerance) unless both are in their shared zone; a jump within
                 a camera faster than a cow walks
PART 2 — identities (skipped with --stitch-only):
  5. inputs      hand labels (display_tracks.py), the daily group list, collar data
  6. units       a track that looks like two cows (split statistics) is cut at the
                 switch point; crowded seconds (huddles) are marked per box
  7. anchors     hand labels (minus a held-out share, kept for the test) name the
                 side of the track holding the labelled frame; long chains are
                 matched to collars (kinetic_match.py scoring, candidates = the
                 group that day); a hand label overrules a collar match;
                 appearance: a unit that looks clearly more like one labelled
                 cow than any other on the same camera within an hour (pose-slot
                 embeddings) is named after her
  8. links       part 1's links, chain → later chain on one camera (walking speed,
                 alike, mutual best), and two cameras' shared zones
  9. spread      best-first from all anchors; confidence falls at each link (much
                 more in a crowd); stops at min_conf, max_hops, max_reach_s, a cow
                 not in the group that day, a cow already somewhere else then, and
                 where two cows arrive about equally sure
 10. collar rounds  each cow's named units on one camera are joined into stretches
                 and checked against the collars (confirmed → anchor; another cow
                 accepted → the stretch's spread names are dropped); unnamed chains
                 joined along reconnect links are scored as new candidates; then
                 spread again (collar.stretch_rounds times at most)

Each run writes a folder (default ~/thesis_workspace/identity/runs/<run_id>/):
  tracks.parquet            every raw track: its chain, position in it, pen-filter
                            reason (excluded_zone / too_small / empty) and zone share
  chains.parquet            one row per stitched chain: camera, time span, size,
                            noise flag, embedding per camera mode
  stitch_candidates.parquet every candidate link and what was decided (linked,
                            ambiguous, rival_better, taken, appearance_veto,
                            no_appearance)
  same_camera_pairs.parquet chain pairs seen together on one camera: shared
                            seconds, box overlap, duplicate or not
  audit_stitches.csv        random accepted links to check by eye in display_tracks.py
  identity_assignments.parquet  (part 2) one row per unit (a track, or one side of a
                            switched track): cow_id, confidence, source (label,
                            collar, spread), anchor, links / hops followed, time
                            from the anchor, contested flag
  labels.parquet            every labelled track: status (anchor, held_out, ...)
  holdout_check.parquet     held-out labels against what the solve gave them
  collar_matches.parquet    every chain (round 0) and stretch (round ≥ 1) scored against
                            the collars: best cow, r, margin, p, accepted, status; for
                            stretches the named cow's r and rank and the unit keys; for
                            labelled ones the labelled cow's r and rank
  appearance_matches.parquet every unit compared with the labelled tracks nearby: best
                            and runner-up cow, cosines, margin, accepted
  anchors.parquet           every anchor placed
  propagation_links.parquet every link propagation may follow, with weight and
                            crowded flag
  conflicts.parquet         assignments refused, and why
  huddles.parquet           crowded share per camera and minute
  identity.yaml             the settings used
  run.json                  inputs, counts at every step, constraint statistics,
                            identity counts, collar check, held-out check, timings

Usage (from scripts/):
    python3 solve_identities.py --sync                      # fetch new summaries from Drive, all days
    python3 solve_identities.py --days 2026-06-30           # one day, summaries already fetched
    python3 solve_identities.py --summaries ~/summaries     # summaries from a local folder
    python3 solve_identities.py --upload                    # also copy the run folder to Drive
    python3 solve_identities.py --days 2026-07-12 --no-collar   # labels only
    python3 solve_identities.py --stitch-only               # part 1 only
    python3 solve_identities.py --days 2026-07-12 --no-pen-filter   # keep other pens' cows (to compare)
    python3 solve_identities.py --days 2026-07-12 --holdout-by cow   # test on whole held-out cows
    # local copies instead of Drive:
    python3 solve_identities.py --labels DIR --group-list FILE --collar-dir DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import config                                    # noqa: E402

WORK = Path("~/thesis_workspace/identity").expanduser()
DEFAULT_SUMMARIES = WORK / "summaries"
DEFAULT_RUNS = WORK / "runs"
DEFAULT_CONFIG = SCRIPTS_DIR / "config" / "identity.yaml"
EMBED_DIM = 128
SUMMARY_VERSION = 1


def log(msg: str) -> None:
    print(f"[identity] {msg}", flush=True)


def _ns(d):
    if isinstance(d, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in d.items()})
    return d


REQUIRED = {
    "stitching": ["max_overlap_s", "short_max_gap_s", "short_max_dist", "short_dist_per_s",
                  "still_max_gap_s", "still_max_dist", "still_min_cos", "max_size_ratio",
                  "ambiguity_margin", "veto_cos", "min_eff_frames_for_cos",
                  "still_no_cos_max_dist", "gap_cost_per_s"],
    "pen_filter": ["exclude_share", "min_box_px", "exclusion_zones"],
    "noise_filter": ["min_duration_s", "min_rows"],
    "constraints": ["same_camera_max_overlap_s", "duplicate_iou", "duplicate_share",
                    "max_speed_body_per_s", "max_speed_base", "camera_clock_tolerance_s",
                    "min_zone_share", "transit_s"],
    "labels": ["anchor_conf", "holdout_share", "holdout_by", "holdout_seed",
               "switch_min_eff", "switch_min_gap", "switch_min_frac", "switch_max_interleave"],
    "appearance": ["enabled", "window_s", "min_eff", "min_margin", "anchor_conf"],
    "collar": ["enabled", "min_chain_s", "null_pad_s", "anchor_conf", "corr_threshold",
               "min_margin", "max_p", "stretch_rounds", "stretch_gap_s"],
    "huddle": ["near_dist", "min_neighbours", "edge_window_s", "min_share", "factor"],
    "propagation": ["stitch_weight_short", "stitch_weight_still", "reconnect_max_gap_s",
                    "reconnect_min_cos", "reconnect_margin", "reconnect_max_dist", "reconnect_weight", "cross_min_s",
                    "cross_weight", "max_hops", "max_reach_s", "min_conf", "contest_margin"],
}


def load_settings(path: Path) -> tuple[SimpleNamespace, dict]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for sec, keys in REQUIRED.items():
        if sec not in raw:
            raise SystemExit(f"{path}: missing section {sec!r}")
        unknown = set(raw[sec]) - set(keys)
        missing = set(keys) - set(raw[sec])
        if unknown or missing:
            raise SystemExit(f"{path}: {sec}: unknown {sorted(unknown)} missing {sorted(missing)}")
    return _ns(raw), raw


# ─────────────────────────────────────────────────────────────────────────────
# Inputs
# ─────────────────────────────────────────────────────────────────────────────

def sync_summaries(dest: Path) -> bool:
    """Copy every outputs/<sid>/summary/ from Drive (only new or changed files)."""
    import drive_manager as dmod
    dest.mkdir(parents=True, exist_ok=True)
    log(f"syncing summaries from Drive into {dest} ...")
    r = subprocess.run(["rclone", "copy", f"{dmod.DRIVE_ROOT}/outputs", str(dest),
                        "--include", "*/summary/**", "--retries", "3"],
                       capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        log(f"WARNING: sync failed: {(r.stderr or '').strip()[-300:]}")
        return False
    return True


def find_sessions(root: Path, days: list[str] | None) -> list[tuple[str, Path, dict]]:
    out = []
    for info_p in sorted(Path(root).expanduser().glob("*/summary/session_summary.json")):
        info = json.loads(info_p.read_text())
        if info.get("summary_version") != SUMMARY_VERSION:
            log(f"skipping {info.get('session_id')}: summary version "
                f"{info.get('summary_version')} ≠ {SUMMARY_VERSION} (re-run summarize_session.py)")
            continue
        s = info["session"]
        start = pd.Timestamp(s["start_dt"])
        end = pd.Timestamp(s.get("end_dt") or s["start_dt"])
        if days:
            span = {d.strftime("%Y-%m-%d") for d in pd.date_range(start.normalize(), end.normalize())}
            if not span & set(days):
                continue
        out.append((info["session_id"], info_p.parent, info))
    return out


def load_inputs(sessions):
    """→ tracks (one row per raw track, index = track number), embeddings
    (day / night matrices + effective frames), per-second rows, and the pose-slot
    embeddings (one row per track, camera mode and pose slot)."""
    T, E, X, SL = [], [], [], []
    for sid, d, info in sessions:
        cam = info["session"]["camera_id"]
        s = pd.read_parquet(d / "track_summary.parquet")
        s["camera"] = cam
        T.append(s)
        e = pd.read_parquet(d / "track_embeds.parquet", filters=[("kind", "in", ["track", "slot"])])
        e["session_id"] = sid
        SL.append(e[e["kind"] == "slot"])
        E.append(e[e["kind"] == "track"])
        x = pd.read_parquet(d / "track_seconds.parquet",
                            columns=["temp_id", "t", "cx", "cy", "w", "h"])
        x["session_id"] = sid
        X.append(x)
    T = pd.concat(T, ignore_index=True)
    T["key"] = T["session_id"] + ":" + T["temp_id"].astype(str)
    T["start_size"] = np.sqrt(np.clip(T.start_w * T.start_h, 1, None))
    T["end_size"] = np.sqrt(np.clip(T.end_w * T.end_h, 1, None))
    idx = pd.Series(T.index.values, index=pd.MultiIndex.from_frame(T[["session_id", "temp_id"]]))

    E = pd.concat(E, ignore_index=True)
    # ID-switch statistics: from the camera mode with the most effective frames
    sw = (E.sort_values("n_eff").drop_duplicates(["session_id", "temp_id"], keep="last")
          .set_index(["session_id", "temp_id"]))
    at = pd.MultiIndex.from_frame(T[["session_id", "temp_id"]])
    for c in ("n_eff", "split_gap", "split_frac", "split_interleave", "split_t"):
        T[f"sw_{c}"] = sw[c].reindex(at).to_numpy(np.float64)
    emb = {}
    for mode in ("day", "night"):
        m = np.full((len(T), EMBED_DIM), np.nan, np.float32)
        n = np.zeros(len(T), np.float32)
        sub = E[E.modality == mode]
        rows = idx.reindex(pd.MultiIndex.from_frame(sub[["session_id", "temp_id"]])).to_numpy()
        ok = ~pd.isna(rows)
        if ok.any():
            r = rows[ok].astype(int)
            m[r] = np.stack(sub["embed"].to_numpy()[ok]).astype(np.float32)
            n[r] = sub["n_eff"].to_numpy()[ok]
        emb[mode] = (m, n)

    X = pd.concat(X, ignore_index=True)
    X["track"] = idx.reindex(pd.MultiIndex.from_frame(X[["session_id", "temp_id"]])).to_numpy()
    X = X.dropna(subset=["track"])
    X["track"] = X["track"].astype(np.int64)
    X["camera"] = T["camera"].to_numpy()[X["track"].to_numpy()]

    SL = pd.concat(SL, ignore_index=True) if SL else pd.DataFrame()
    slots = SimpleNamespace(track=np.empty(0, np.int64), key=np.empty(0, np.int64),
                            n_eff=np.empty(0, np.float32), vec=np.empty((0, EMBED_DIM), np.float32))
    if len(SL):
        tr = idx.reindex(pd.MultiIndex.from_frame(SL[["session_id", "temp_id"]])).to_numpy()
        ok = ~pd.isna(tr)
        SL = SL[ok]
        vec = np.stack(SL["embed"].to_numpy()).astype(np.float32)
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
        slots = SimpleNamespace(
            track=tr[ok].astype(np.int64),
            key=(SL["modality"].eq("night").to_numpy().astype(np.int64) * 100
                 + SL["slot"].to_numpy().astype(np.int64)),          # camera mode × pose slot
            n_eff=SL["n_eff"].to_numpy(np.float32), vec=vec)
    return T, emb, X[["track", "camera", "t", "cx", "cy", "w", "h"]], slots


def pair_cos(emb, a: np.ndarray, b: np.ndarray, min_eff: float) -> np.ndarray:
    """Cosine between tracks a[i] and b[i]: day embeddings if both have them,
    else night; NaN if no shared camera mode has enough effective frames."""
    out = np.full(len(a), np.nan, np.float32)
    for mode in ("night", "day"):        # day last: preferred when both exist
        m, n = emb[mode]
        ok = (n[a] >= min_eff) & (n[b] >= min_eff)
        if ok.any():
            out[ok] = np.einsum("ij,ij->i", m[a[ok]], m[b[ok]])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 1. Stitching
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
# 0. Pen filter
# ─────────────────────────────────────────────────────────────────────────────

def _per_camera(value, cam: str, default=None):
    """A setting given as one number for every camera, or as {camera: number}
    with an optional "default" key."""
    if isinstance(value, dict):
        return value.get(cam, value.get("default", default))
    return value if value is not None else default


def pen_filter(T: pd.DataFrame, X: pd.DataFrame, pf) -> tuple[np.ndarray, np.ndarray]:
    """→ (reason, zone_share) per track.

    zone_share  share of the track's seconds whose box centre is inside one of its
                camera's exclusion zones (other pens seen through the fence)
    reason      'excluded_zone' when zone_share ≥ exclude_share, else 'too_small'
                when the track's median box size (sqrt(w·h), px) is below
                min_box_px, else ''"""
    zones = vars(pf.exclusion_zones) if isinstance(pf.exclusion_zones, SimpleNamespace) \
        else (pf.exclusion_zones or {})
    unknown = sorted(set(zones) - set(T.camera.unique()))
    if unknown:
        log(f"pen filter: exclusion zones for cameras not in this run: {unknown}")
    inside = np.zeros(len(X), bool)
    cams = X.camera.to_numpy()
    for cam, polys in zones.items():
        m = cams == cam
        if not m.any():
            continue
        cx, cy = X.cx.to_numpy()[m], X.cy.to_numpy()[m]
        hit = np.zeros(m.sum(), bool)
        for poly in polys or []:
            hit |= _in_poly(cx, cy, poly)
        inside[m] = hit
    share = (pd.Series(inside).groupby(X.track.to_numpy()).mean()
             .reindex(T.index).fillna(0.0).to_numpy(np.float64))
    reason = np.full(len(T), "", dtype=object)
    reason[share >= float(pf.exclude_share)] = "excluded_zone"
    mbp = vars(pf.min_box_px) if isinstance(pf.min_box_px, SimpleNamespace) else pf.min_box_px
    limit = T.camera.map(lambda c: float(_per_camera(mbp, c, 0) or 0)).to_numpy()
    small = (reason == "") & (T.size_median.to_numpy(np.float64) < limit)
    reason[small] = "too_small"
    return reason, share


def pen_filter_stats(T: pd.DataFrame, X: pd.DataFrame) -> dict:
    secs = pd.Series(1, index=X.track.to_numpy()).groupby(level=0).size().reindex(T.index).fillna(0)
    out = {}
    for cam, g in T.groupby("camera"):
        s = secs.loc[g.index]
        out[cam] = {"tracks": int(len(g)), "track_seconds": int(s.sum())}
        for r in ("excluded_zone", "too_small"):
            m = (g.pen == r).to_numpy()
            out[cam][r] = {"tracks": int(m.sum()),
                           "track_seconds_share": round(float(s[m].sum() / max(s.sum(), 1)), 4)}
        part = (g.zone_share > 0.05) & (g.pen != "excluded_zone")
        out[cam]["partly_in_zone_kept"] = int(part.sum())
    return out


def stitch_candidates(T: pd.DataFrame, emb, s) -> pd.DataFrame:
    rows = []
    for cam, g in T.groupby("camera"):
        g = g.sort_values("t_start")
        tidx = g.index.to_numpy()
        ts, te = g.t_start.to_numpy(), g.t_end.to_numpy()
        sx, sy, ss = g.start_cx.to_numpy(), g.start_cy.to_numpy(), g.start_size.to_numpy()
        ex, ey, es = g.end_cx.to_numpy(), g.end_cy.to_numpy(), g.end_size.to_numpy()
        for i in range(len(g)):
            lo = np.searchsorted(ts, te[i] - s.max_overlap_s, side="left")
            hi = np.searchsorted(ts, te[i] + s.still_max_gap_s, side="right")
            j = np.arange(lo, hi)
            j = j[(j != i) & (ts[j] > ts[i])]
            if len(j) == 0:
                continue
            gap = ts[j] - te[i]
            size = (es[i] + ss[j]) / 2
            dist = np.hypot(sx[j] - ex[i], sy[j] - ey[i]) / size
            ratio = np.maximum(es[i], ss[j]) / np.minimum(es[i], ss[j])
            short = (gap <= s.short_max_gap_s) & (dist <= s.short_max_dist + s.short_dist_per_s * np.clip(gap, 0, None))
            still = ~short & (dist <= s.still_max_dist)
            keep = (short | still) & (ratio <= s.max_size_ratio)
            if not keep.any():
                continue
            for k in np.flatnonzero(keep):
                rows.append((int(tidx[i]), int(tidx[j[k]]), cam, "short" if short[k] else "still",
                             float(gap[k]), float(dist[k]), float(ratio[k])))
    C = pd.DataFrame(rows, columns=["a", "b", "camera", "tier", "gap", "dist", "size_ratio"])
    if C.empty:
        C["cos"] = []
        C["cost"] = []
        return C
    C["cos"] = pair_cos(emb, C.a.to_numpy(), C.b.to_numpy(), s.min_eff_frames_for_cos)
    C["cost"] = C.dist + s.gap_cost_per_s * C.gap.clip(lower=0)
    return C


def choose_links(C: pd.DataFrame, T: pd.DataFrame, s) -> pd.DataFrame:
    """Decide every candidate link.

    A rival is another candidate for the same end (or start) that is a real
    alternative: its own track overlaps this candidate's in time. Candidates
    that follow one another (a cow re-detected twice at the same spot) are not
    rivals — the nearer one in time is linked first and the later one then
    joins the chain from there.
    """
    C = C.copy()
    C["decision"] = ""
    C["rival_margin"] = np.nan
    veto = C.cos.notna() & (C.cos < s.veto_cos)
    C.loc[veto, "decision"] = "appearance_veto"
    still = (C.tier == "still") & ~veto
    no_cos_ok = C.dist <= s.still_no_cos_max_dist
    C.loc[still & C.cos.isna() & ~no_cos_ok, "decision"] = "no_appearance"
    C.loc[still & C.cos.notna() & (C.cos < s.still_min_cos), "decision"] = "appearance_veto"

    live = C[C.decision == ""]
    ts, te = T.t_start.to_numpy(), T.t_end.to_numpy()
    tol = s.max_overlap_s

    def overlaps(x, y):
        return (ts[x] < te[y] - tol) & (ts[y] < te[x] - tol)

    margin = pd.Series(np.inf, index=live.index)
    for col, other in (("a", "b"), ("b", "a")):
        for _, g in live.groupby(col):
            if len(g) < 2:
                continue
            o = g[other].to_numpy()
            cost = g.cost.to_numpy()
            for i, k in enumerate(g.index):
                riv = [j for j in range(len(g)) if j != i and overlaps(o[i], o[j])]
                if riv:
                    margin[k] = min(margin[k], min(cost[j] for j in riv) - cost[i])
    C.loc[live.index, "rival_margin"] = margin
    C.loc[live.index[margin < 0], "decision"] = "rival_better"
    C.loc[live.index[(margin >= 0) & (margin < s.ambiguity_margin)], "decision"] = "ambiguous"

    has_succ, has_pred = set(), set()
    for r in C[C.decision == ""].sort_values("cost").itertuples():
        if r.a in has_succ or r.b in has_pred:
            C.at[r.Index, "decision"] = "taken"
            continue
        C.at[r.Index, "decision"] = "linked"
        has_succ.add(r.a)
        has_pred.add(r.b)
    return C


def build_chains(T: pd.DataFrame, C: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """chain id and position per track, following accepted links."""
    nxt = dict(zip(C.loc[C.decision == "linked", "a"], C.loc[C.decision == "linked", "b"]))
    has_pred = set(nxt.values())
    chain = np.full(len(T), -1, np.int64)
    pos = np.zeros(len(T), np.int32)
    cid = 0
    for t in T.sort_values("t_start").index:
        if t in has_pred or chain[t] >= 0:
            continue
        k, p = t, 0
        while True:
            chain[k], pos[k] = cid, p
            if k not in nxt:
                break
            k, p = nxt[k], p + 1
        cid += 1
    return chain, pos


def chain_table(T: pd.DataFrame, emb, X: pd.DataFrame, n) -> pd.DataFrame:
    g = T.groupby("chain")
    ch = pd.DataFrame({
        "camera": g.camera.first(),
        "t_start": g.t_start.min(), "t_end": g.t_end.max(),
        "n_tracks": g.size(), "n_rows": g.n_rows.sum(), "eff_frames": g.eff_frames.sum(),
        "first_key": T.sort_values("t_start").groupby("chain").key.first(),
        "sessions": g.session_id.nunique(),
    })
    ch["duration_s"] = ch.t_end - ch.t_start
    ch["seen_s"] = X.assign(chain=T.chain.to_numpy()[X.track.to_numpy()]) \
        .drop_duplicates(["chain", "t"]).groupby("chain").size().reindex(ch.index).fillna(0)
    ch["noise"] = (ch.duration_s < n.min_duration_s) | (ch.n_rows < n.min_rows)
    for mode in ("day", "night"):
        m, w = emb[mode]
        W = np.nan_to_num(m) * w[:, None]
        num = pd.DataFrame(W).groupby(T.chain.to_numpy()).sum().reindex(ch.index).to_numpy()
        tot = pd.Series(w).groupby(T.chain.to_numpy()).sum().reindex(ch.index).to_numpy()
        nrm = np.linalg.norm(num, axis=1, keepdims=True)
        vec = np.where(nrm > 1e-8, num / np.maximum(nrm, 1e-8), np.nan).astype(np.float32)
        ch[f"n_eff_{mode}"] = tot
        ch[f"embed_{mode}"] = list(vec)
    ch.index.name = "chain"
    return ch


# ─────────────────────────────────────────────────────────────────────────────
# 3–4. Duplicates and constraints
# ─────────────────────────────────────────────────────────────────────────────

def same_camera_pairs(T: pd.DataFrame, X: pd.DataFrame, c) -> pd.DataFrame:
    """Chain pairs present in the same seconds on one camera: shared seconds and
    how often their boxes overlap (IoU ≥ duplicate_iou)."""
    X = X.assign(chain=T.chain.to_numpy()[X.track.to_numpy()],
                 x1=X.cx - X.w / 2, x2=X.cx + X.w / 2, y1=X.cy - X.h / 2, y2=X.cy + X.h / 2)
    X = X[~T.noise.to_numpy()[X.track.to_numpy()]]
    out = []
    for (cam, hour), g in X.groupby([X.camera, X.t // 3600]):
        m = g.merge(g, on="t", suffixes=("a", "b"))
        m = m[m.chaina < m.chainb]
        if m.empty:
            continue
        iw = (np.minimum(m.x2a, m.x2b) - np.maximum(m.x1a, m.x1b)).clip(lower=0)
        ih = (np.minimum(m.y2a, m.y2b) - np.maximum(m.y1a, m.y1b)).clip(lower=0)
        inter = iw * ih
        union = (m.x2a - m.x1a) * (m.y2a - m.y1a) + (m.x2b - m.x1b) * (m.y2b - m.y1b) - inter
        m = m.assign(hi=(inter / union.clip(lower=1e-6)) >= c.duplicate_iou)
        agg = m.drop_duplicates(["chaina", "chainb", "t"]).groupby(["chaina", "chainb"]) \
            .agg(shared_s=("t", "size"), hi_s=("hi", "sum"))
        agg["camera"] = cam
        out.append(agg)
    if not out:
        return pd.DataFrame(columns=["chain_a", "chain_b", "shared_s", "hi_iou_share",
                                     "duplicate", "camera"])
    P = pd.concat(out).groupby(level=[0, 1]).agg(shared_s=("shared_s", "sum"),
                                                 hi_s=("hi_s", "sum"), camera=("camera", "first"))
    P["hi_iou_share"] = P.hi_s / P.shared_s
    P["duplicate"] = P.hi_iou_share >= c.duplicate_share
    P = P.drop(columns="hi_s").reset_index().rename(columns={"chaina": "chain_a", "chainb": "chain_b"})
    return P


def _in_poly(x, y, poly) -> np.ndarray:
    poly = np.asarray(poly, float)
    inside = np.zeros(len(x), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]
        xj, yj = poly[j]
        cross = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi)
        inside ^= cross
        j = i
    return inside


def zone_shares(ch: pd.DataFrame, T: pd.DataFrame, X: pd.DataFrame) -> dict:
    """{(camera, partner camera): share of each chain's seconds inside their shared zone}."""
    out = {}
    chain_of = T.chain.to_numpy()[X.track.to_numpy()]
    for zp in config.params().camera_topology:
        for cam, partner, poly in ((zp.camera_a, zp.camera_b, zp.zone_a_poly),
                                   (zp.camera_b, zp.camera_a, zp.zone_b_poly)):
            m = (X.camera == cam).to_numpy()
            if not m.any():
                continue
            inz = _in_poly(X.cx.to_numpy()[m], X.cy.to_numpy()[m], poly)
            share = pd.Series(inz).groupby(chain_of[m]).mean()
            out[(cam, partner)] = share
    return out


def constraint_stats(ch: pd.DataFrame, P: pd.DataFrame, zones: dict, c) -> dict:
    """How many chain pairs each rule rules out (chains that are not noise)."""
    live = ch[~ch.noise]
    st = {"chains": int(len(live))}
    sc = P[(P.shared_s > c.same_camera_max_overlap_s)]
    st["same_camera_overlap_pairs"] = int((~sc.duplicate).sum())
    st["same_camera_duplicate_pairs"] = int(P.duplicate.sum())

    # within a camera: the next chain starts too far away too soon (walking speed)
    n_speed = 0
    for cam, g in live.groupby("camera"):
        g = g.sort_values("t_start")
        ts = g.t_start.to_numpy()
        for r in g.itertuples():
            lo = np.searchsorted(ts, r.t_end, side="right")
            hi = np.searchsorted(ts, r.t_end + 30.0, side="right")
            n_speed += hi - lo
    st["same_camera_pairs_within_30s"] = int(n_speed)

    # across cameras: present at the same time beyond the clock tolerance
    cams = sorted(live.camera.unique())
    cross = {}
    for i, ca in enumerate(cams):
        for cb in cams[i + 1:]:
            A = live[live.camera == ca].sort_values("t_start")
            B = live[live.camera == cb].sort_values("t_start")
            bs, be = B.t_start.to_numpy(), B.t_end.to_numpy()
            za, zb = zones.get((ca, cb)), zones.get((cb, ca))
            n_pairs = n_exempt = 0
            for r in A.itertuples():
                hi = np.searchsorted(bs, r.t_end - c.camera_clock_tolerance_s, side="left")
                cand = np.flatnonzero(be[:hi] > r.t_start + c.camera_clock_tolerance_s)
                n_pairs += len(cand)
                if len(cand) and za is not None and zb is not None \
                        and za.get(r.Index, 0) >= c.min_zone_share:
                    n_exempt += int((zb.reindex(B.index[cand]).fillna(0) >= c.min_zone_share).sum())
            cross[f"{ca}|{cb}"] = {"overlapping_pairs": int(n_pairs),
                                   "exempt_by_zone": int(n_exempt),
                                   "zone_defined": za is not None}
    st["cross_camera"] = cross
    return st


# ═════════════════════════════════════════════════════════════════════════════
# PART 2 — identities
# ═════════════════════════════════════════════════════════════════════════════

def day_of(t: float):
    """Calendar day of a time (seconds since 1970 on the farm clock)."""
    return (datetime(1970, 1, 1) + timedelta(seconds=float(t))).date()


# ─────────────────────────────────────────────────────────────────────────────
# 5. Inputs: group list, hand labels, collar data
# ─────────────────────────────────────────────────────────────────────────────

def load_group_list(path: str | None):
    """The daily group lists: from a local file or folder, else from Drive."""
    import group_list
    if not path:
        return group_list.load(pattern=config.cli().display_tracks.group_list_pattern, log=log)
    p = Path(path).expanduser()
    files = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    days, groups = {}, set()
    for f in files:
        group_list._parse_file(f, days, groups)
    if not days:
        log(f"group list: nothing read from {p}")
        return None
    gl = group_list.GroupList(days, groups, [f.name for f in files])
    log(f"group list: {gl.name}, {len(days)} days from {', '.join(gl.sources)}")
    return gl


def load_label_rows(path: str | None) -> list[dict]:
    """Every label row (all sessions): from a local folder of <sid>.csv, else from Drive."""
    import identity_labels as il
    if path:
        rows = []
        for f in sorted(Path(path).expanduser().glob("*.csv")):
            rows += il._parse(f.read_text(encoding="utf-8"))
        return rows
    rows = il.load_all_from_drive(log=log)
    if rows is None:
        raise SystemExit("labels: could not read them from Drive (use --labels DIR for a local copy)")
    return rows


def _hash_share(value: str, seed: str) -> float:
    return int(hashlib.sha1(f"{seed}|{value}".encode()).hexdigest()[:12], 16) / float(16 ** 12)


def label_table(rows: list[dict], T: pd.DataFrame, gl, s) -> pd.DataFrame:
    """One row per labelled track (its latest label), with the track it points to,
    the time of the labelled frame, held-out flag and status:
      anchor            used as an anchor
      held_out          kept for the test (never an anchor)
      track_not_loaded  the session is not in this run
      excluded          the pen filter set the track aside (exclusion zone or tiny box):
                        a label here means the zone or the size limit is wrong
      noise             the track's chain is flagged as noise
      off_group         the cow is not in the group that day (a typo?)"""
    import identity_labels as il
    by_s: dict[str, list[dict]] = {}
    for r in rows:
        by_s.setdefault(r["session_id"], []).append(r)
    out = []
    for sid, rs in by_s.items():
        for tid, r in il.current(rs).items():
            try:
                cow = int(float(r["cow_id"]))
            except (TypeError, ValueError):
                continue
            fi = r.get("frame_index")
            out.append({"session_id": sid, "temp_id": int(tid), "cow_id": cow,
                        "frame_index": float(fi) if fi not in ("", None) else np.nan,
                        "labelled_at": r.get("labelled_at", "")})
    cols = ["session_id", "temp_id", "cow_id", "frame_index", "labelled_at"]
    L = pd.DataFrame(out, columns=cols)
    L["key"] = L.session_id + ":" + L.temp_id.astype(str)
    L["track"] = pd.Series(T.index.values, index=T.key).reindex(L.key).to_numpy()
    by = L.key if s.holdout_by == "track" else L.cow_id.astype(str)
    L["held_out"] = [_hash_share(v, str(s.holdout_seed)) < s.holdout_share for v in by]

    L["t_label"] = np.nan
    L["status"] = "anchor"
    ok = L.track.notna()
    L.loc[~ok, "status"] = "track_not_loaded"
    if ok.any():
        tr = T.loc[L.loc[ok, "track"].astype(int)]
        span_f = (tr.frame_end - tr.frame_start).to_numpy(float)
        frac = np.where(span_f > 0, (L.loc[ok, "frame_index"].to_numpy(float) - tr.frame_start.to_numpy())
                        / np.where(span_f > 0, span_f, 1), 0.5)
        frac = np.clip(np.nan_to_num(frac, nan=0.5), 0, 1)
        L.loc[ok, "t_label"] = tr.t_start.to_numpy() + frac * (tr.t_end - tr.t_start).to_numpy()
        L.loc[ok & L.track.map(lambda k: bool(T.noise.iat[int(k)]) if pd.notna(k) else False),
              "status"] = "noise"
        if "pen" in T:
            L.loc[ok & L.track.map(lambda k: T.pen.iat[int(k)] != "" if pd.notna(k) else False),
                  "status"] = "excluded"
    if gl is not None:
        for i in L.index[L.status == "anchor"]:
            if gl.check(int(L.at[i, "cow_id"]), [day_of(L.at[i, "t_label"])])["status"] == "off_list":
                L.at[i, "status"] = "off_group"
    L.loc[(L.status == "anchor") & L.held_out, "status"] = "held_out"
    return L


def collar_params(S) -> SimpleNamespace:
    """The collar matcher's settings: params.yaml kinetic_match, with the
    acceptance thresholds taken from identity.yaml collar:."""
    km = dict(vars(config.params().kinetic_match))
    for k in ("corr_threshold", "min_margin", "max_p"):
        km[k] = getattr(S.collar, k)
    return SimpleNamespace(**km)


def load_collar(days: list, signal: str, collar_dir: str | None) -> pd.DataFrame | None:
    """Collar rows for these days (signal: behavior or kinetic). From a local
    folder of <signal>_data_*.csv (read in chunks, only these days kept), or
    from Drive through drive_manager's day cache."""
    if not days:
        return None
    lo = datetime.combine(min(days), datetime.min.time())
    hi = datetime.combine(max(days), datetime.min.time()) + timedelta(days=1)
    if collar_dir is None:
        import drive_manager as dmod
        return dmod.load_collar_data(lo, hi, kind=signal)
    want = {d.strftime("%Y-%m-%d") for d in pd.date_range(lo - timedelta(days=1), hi)}
    cols = (["AnimalId", "datetime", "f_1_2", "f_2_3", "v"] if signal == "behavior"
            else ["AnimalId", "datetime", "KineticsCountR"])
    parts = []
    for f in sorted(Path(collar_dir).expanduser().glob(f"{signal}_data_*.csv")):
        for chunk in pd.read_csv(f, usecols=cols, chunksize=2_000_000):
            chunk = chunk[chunk["datetime"].astype(str).str[:10].isin(want)]
            if len(chunk):
                parts.append(chunk)
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df["datetime"] = pd.to_datetime(df["datetime"], format="ISO8601")
    return df.drop_duplicates(["AnimalId", "datetime"]).sort_values(["AnimalId", "datetime"])


# ─────────────────────────────────────────────────────────────────────────────
# 6. Switched tracks, nodes, crowding
# ─────────────────────────────────────────────────────────────────────────────

def switch_flags(T: pd.DataFrame, s) -> np.ndarray:
    """Tracks whose frames form two clean groups, one before and one after a
    point in time (summarize_session's split statistics): likely two cows."""
    return ((T.sw_n_eff >= s.switch_min_eff) & (T.sw_split_gap >= s.switch_min_gap)
            & (T.sw_split_frac >= s.switch_min_frac)
            & (T.sw_split_interleave <= s.switch_max_interleave)
            & (T.sw_split_t > T.t_start) & (T.sw_split_t < T.t_end)).to_numpy()


def build_nodes(T: pd.DataFrame, switched: np.ndarray):
    """The units that get a cow: one per track kept, two (before / after the
    switch point) for a switched track. in_node / out_node: the node a link
    into / out of the track attaches to (-1 for noise tracks)."""
    live = ~T.noise.to_numpy()
    rows = []
    in_node = np.full(len(T), -1, np.int64)
    out_node = np.full(len(T), -1, np.int64)
    ts, te, st = T.t_start.to_numpy(), T.t_end.to_numpy(), T.sw_split_t.to_numpy()
    for k in np.flatnonzero(live):
        if switched[k]:
            in_node[k] = len(rows)
            rows.append((k, "before_switch", ts[k], st[k]))
            out_node[k] = len(rows)
            rows.append((k, "after_switch", st[k], te[k]))
        else:
            in_node[k] = out_node[k] = len(rows)
            rows.append((k, "whole", ts[k], te[k]))
    N = pd.DataFrame(rows, columns=["track", "part", "t0", "t1"])
    N["camera"] = T.camera.to_numpy()[N.track]
    N["chain"] = T.chain.to_numpy()[N.track]
    N.index.name = "node"
    return N, in_node, out_node


def node_at(track: int, t: float, T, switched, in_node, out_node) -> int:
    if switched[track] and t >= T.sw_split_t.iat[track]:
        return int(out_node[track])
    return int(in_node[track])


def crowding(T: pd.DataFrame, X: pd.DataFrame, h) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A box is 'crowded' in a second when at least min_neighbours other boxes
    on the same camera have their centres within near_dist box sizes (boxes
    almost on top of each other are one cow's duplicates and don't count).
    → per track: crowded share over its first / last edge_window_s and overall;
      per camera and minute: crowded share (the huddles table)."""
    noise = T.noise.to_numpy()
    Xl = X[~noise[X.track.to_numpy()]].reset_index(drop=True)
    Xl = Xl.assign(s=np.sqrt(np.clip(Xl.w * Xl.h, 1, None)), i=np.arange(len(Xl)))
    nb = np.zeros(len(Xl), np.int32)
    for _, g in Xl.groupby([Xl.camera, Xl.t // 3600]):
        g = g[["t", "cx", "cy", "s", "i"]]
        m = g.merge(g, on="t", suffixes=("a", "b"))
        m = m[m.ia != m.ib]
        d = np.hypot(m.cxa - m.cxb, m.cya - m.cyb) / ((m.sa + m.sb) / 2)
        close = (d < h.near_dist) & (d >= 0.15)
        nb += np.bincount(m.ia.to_numpy()[close.to_numpy()], minlength=len(Xl)).astype(np.int32)
    Xl["crowded"] = nb >= h.min_neighbours
    ts = T.t_start.to_numpy()[Xl.track.to_numpy()]
    te = T.t_end.to_numpy()[Xl.track.to_numpy()]
    first = Xl.t < ts + h.edge_window_s
    last = Xl.t >= te - h.edge_window_s
    tr = pd.DataFrame({
        "crowd_start": Xl[first].groupby("track").crowded.mean(),
        "crowd_end": Xl[last].groupby("track").crowded.mean(),
        "crowd_all": Xl.groupby("track").crowded.mean(),
    }).reindex(T.index).fillna(0.0)
    hud = (Xl.assign(minute=(Xl.t // 60) * 60)
           .groupby(["camera", "minute"])
           .agg(boxes=("crowded", "size"), crowded_share=("crowded", "mean"))
           .reset_index())
    hud["boxes_per_s"] = hud.boxes / 60.0
    hud["time"] = pd.to_datetime(hud.minute, unit="s")
    return tr, hud.drop(columns="boxes")


def track_zone_shares(T: pd.DataFrame, X: pd.DataFrame) -> dict:
    """{(camera, partner): share of each track's seconds inside their shared zone}."""
    out = {}
    for zp in config.params().camera_topology:
        for cam, partner, poly in ((zp.camera_a, zp.camera_b, zp.zone_a_poly),
                                   (zp.camera_b, zp.camera_a, zp.zone_b_poly)):
            m = (X.camera == cam).to_numpy()
            if m.any():
                inz = _in_poly(X.cx.to_numpy()[m], X.cy.to_numpy()[m], poly)
                out[(cam, partner)] = pd.Series(inz).groupby(X.track.to_numpy()[m]).mean()
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 7. Collar anchors
# ─────────────────────────────────────────────────────────────────────────────

COLLAR_COLS = ["round", "kind", "stretch", "chain", "camera", "t_start", "t_end", "duration_s",
               "n_units", "named_cow", "n_candidates", "best_aid", "best_r", "second_aid", "second_r",
               "margin", "p_value", "n_bins", "offset_s", "accepted", "reason", "named_r", "named_rank",
               "label_cow", "label_n", "label_cows", "label_agrees", "true_r", "true_rank", "status"]


class CollarScorer:
    """Scores a stretch of one camera's per-second positions against the collar
    activity of every cow in the group that day (kinetic_match.py's scoring: per
    collar window, best clock offset, permutation test at the wrong times)."""

    def __init__(self, collar: pd.DataFrame, gl, S):
        import kinetic_match as kmm
        self.kmm, self.km, self.gl, self.pad = kmm, collar_params(S), gl, S.collar.null_pad_s
        self.activity = (kmm.behavior_activity(collar, self.km.behavior_weights)
                         if self.km.signal == "behavior" else kmm.kinetic_activity(collar))
        self.per_day = {}

    def score(self, t, cx, cy, t_start, t_end) -> tuple[dict, pd.DataFrame | None]:
        kmm, km = self.kmm, self.km
        day = day_of(t_start)
        if day not in self.per_day:
            cands = self.gl.cows_on(day) if self.gl is not None else None
            act = self.activity[self.activity.AnimalId.isin(cands)] if cands else self.activity
            self.per_day[day] = kmm.collar_windows(act)
        cw_all = self.per_day[day]
        if len(cw_all.aids) == 0:
            return {"accepted": False, "reason": "no collar windows", "n_candidates": 0}, None
        # collar windows from null_pad_s around the stretch: it covers only part of them
        # (the rest are NaN at the true alignment), and the wrong-time test slides it over
        # all of them — real wrong times, not a few minutes of its own span
        cw = cw_all.subset((cw_all.w1 > t_start - self.pad) & (cw_all.w0 < t_end + self.pad))
        if len(cw.aids) == 0:
            return {"accepted": False, "reason": "no collar data in the stretch's span",
                    "n_candidates": 0}, None
        order = np.argsort(t, kind="stable")
        t, cx, cy = np.asarray(t, float)[order], np.asarray(cx, float)[order], np.asarray(cy, float)[order]
        keep = np.r_[True, np.diff(t) > 0]
        path = kmm.track_path(t[keep], cx[keep], cy[keep], km.step_seconds, km.max_step_gap_s)
        y = kmm._detrend(cw.value, cw.run, km.detrend)
        shifts = kmm.null_shifts(cw.span[1] - cw.span[0], km)
        stat, scores = kmm._score_track(path, cw, y, shifts, km)
        rec = {k: stat[k] for k in ("best_aid", "best_r", "second_aid", "second_r", "margin",
                                    "p_value", "n_bins", "offset_s", "accepted", "reason")}
        rec["n_candidates"] = int(len(cw.aids))
        sc = (pd.DataFrame(scores).sort_values("correlation", ascending=False).reset_index(drop=True)
              if scores else None)
        return rec, sc


def _rank_of(sc: pd.DataFrame | None, cow) -> tuple[float, float]:
    if sc is None or pd.isna(cow):
        return np.nan, np.nan
    hit = sc.index[sc.AnimalId == cow]
    return (float(sc.correlation[hit[0]]), int(hit[0]) + 1) if len(hit) else (np.nan, np.nan)


def _label_fields(labs: pd.DataFrame, sc) -> dict:
    cows = labs.cow_id.value_counts()
    rec = {"label_cow": int(cows.index[0]) if len(cows) else np.nan, "label_n": int(len(labs)),
           "label_cows": int(len(cows))}
    if len(cows):
        rec["true_r"], rec["true_rank"] = _rank_of(sc, rec["label_cow"])
    return rec


def collar_matches(T, ch, X, L, scorer: CollarScorer | None, S) -> pd.DataFrame:
    """Round 0: each long chain (≥ min_chain_s) against the collars. Chains holding
    hand labels also record where the labelled cow ranked (true_r, true_rank): the
    check of whether collars name cows at all."""
    live = ch[~ch.noise & (ch.duration_s >= S.collar.min_chain_s)]
    if scorer is None or live.empty:
        return pd.DataFrame(columns=COLLAR_COLS)
    Xc = X.assign(chain=T.chain.to_numpy()[X.track.to_numpy()])
    Xc = Xc[Xc.chain.isin(live.index)]
    lab = L[L.track.notna()].assign(chain=lambda d: T.chain.to_numpy()[d.track.astype(int)])
    rows = []
    for cid, g in Xc.groupby("chain"):
        r = live.loc[cid]
        rec = {"round": 0, "kind": "chain", "stretch": f"chain:{cid}", "chain": cid, "camera": r.camera,
               "t_start": r.t_start, "t_end": r.t_end, "duration_s": r.duration_s,
               "n_units": int(r.n_tracks)}
        stat, sc = scorer.score(g.t.to_numpy(), g.cx.to_numpy(), g.cy.to_numpy(), r.t_start, r.t_end)
        rows.append(rec | stat | _label_fields(lab[lab.chain == cid], sc))
    M = pd.DataFrame(rows).reindex(columns=COLLAR_COLS)
    M["accepted"] = M.accepted.fillna(False).astype(bool)
    M["label_agrees"] = np.where(M.label_cow.notna() & M.best_aid.notna(),
                                 M.best_aid == M.label_cow, np.nan)
    # a hand label (not a held-out one) in the chain overrules a collar match that disagrees
    anchor_labs = lab[lab.status == "anchor"].groupby("chain").cow_id.agg(set)
    M["status"] = np.where(M.accepted, "anchor", "not_accepted")
    for i in M.index[M.accepted]:
        cows = anchor_labs.get(M.at[i, "chain"])
        if cows and M.at[i, "best_aid"] not in cows:
            M.at[i, "status"] = "overruled_by_label"
    return M


def build_stretches(A: dict, N, edges, S) -> list[dict]:
    """After a spread: (a) each cow's named units on one camera, joined while the
    gap between them is ≤ stretch_gap_s; (b) unnamed units joined along part 1's
    links and the reconnect links (crowded links excluded), as long as no unit is
    named. Only stretches ≥ min_chain_s are kept."""
    c = S.collar
    out = []
    t0, t1, cam = N.t0.to_numpy(), N.t1.to_numpy(), N.camera.to_numpy()
    named = pd.DataFrame([(n, a["cow_id"]) for n, a in A.items()], columns=["node", "cow"])
    if len(named):
        named["camera"], named["t0"], named["t1"] = cam[named.node], t0[named.node], t1[named.node]
        for (cow, cm), g in named.sort_values("t0").groupby(["cow", "camera"]):
            run, end = [], -np.inf
            for r in g.itertuples():
                if run and r.t0 - end > c.stretch_gap_s:
                    out.append({"kind": "named", "cow": int(cow), "nodes": run})
                    run = []
                run.append(int(r.node))
                end = max(end, r.t1) if run[:-1] else r.t1
            if run:
                out.append({"kind": "named", "cow": int(cow), "nodes": run})
    # (b) unnamed components
    e = edges[~edges.crowded & edges.kind.isin(["stitch_short", "stitch_still", "reconnect"])]
    parent = {}

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    for a_, b_ in zip(e.a_node.astype(int), e.b_node.astype(int)):
        if a_ in A or b_ in A:
            continue
        ra, rb = find(a_), find(b_)
        if ra != rb:
            parent[ra] = rb
    comp: dict[int, list[int]] = {}
    for n in set(parent) | set(parent.values()):
        comp.setdefault(find(n), []).append(n)
    for nodes in comp.values():
        out.append({"kind": "unnamed", "cow": None, "nodes": sorted(nodes, key=lambda n: t0[n])})
    keep = []
    chain = N.chain.to_numpy()
    for st in out:
        n = np.asarray(st["nodes"])
        if st["kind"] == "unnamed" and len(set(chain[n])) == 1:
            continue                       # one chain: scored already in round 0
        st["t_start"], st["t_end"] = float(t0[n].min()), float(t1[n].max())
        st["camera"] = cam[n[0]]
        if st["t_end"] - st["t_start"] >= c.min_chain_s:
            keep.append(st)
    return keep


def score_stretches(stretches, rnd, N, X, T, L, A, scorer, seen: dict) -> pd.DataFrame:
    """Collar check of the stretches of one round. A named stretch is
      confirmed      its cow is the collar's best match and the match is accepted
      contradicted   another cow is the accepted match: its spread and appearance names
                     are dropped; units holding a hand label of the cow keep it
                     ('contradicted_label_kept' when there are such units)
      unconfirmed    neither (kept: on 12 Jul labelled chains the true cow ranked first
                     only 4 times in 14, so a missing confirmation says little)
    an unnamed stretch is 'named' when its match is accepted, else not_accepted.
    Stretches already scored in an earlier round (same units, same cow) are skipped."""
    if scorer is None or not stretches:
        return pd.DataFrame(columns=COLLAR_COLS + ["nodes"])
    Xs = X.set_index("track").sort_index()
    nt = N.track.to_numpy()
    lab = L[L.track.notna()]
    rows = []
    for i, st in enumerate(stretches):
        sig = (st["cow"], tuple(st["nodes"]))
        if sig in seen:
            continue
        seen[sig] = rnd
        parts = []
        for n in st["nodes"]:
            k = int(nt[n])
            if k not in Xs.index:
                continue
            x = Xs.loc[[k]]
            parts.append(x[(x.t >= N.t0.iat[n]) & (x.t <= N.t1.iat[n])])
        if not parts:
            continue
        g = pd.concat(parts)
        stat, sc = scorer.score(g.t.to_numpy(), g.cx.to_numpy(), g.cy.to_numpy(), st["t_start"], st["t_end"])
        tracks = set(nt[st["nodes"]])
        labs = lab[lab.track.astype(int).isin(tracks)]
        rec = {"round": rnd, "kind": st["kind"], "stretch": f"r{rnd}:{i}", "chain": np.nan,
               "camera": st["camera"], "t_start": st["t_start"], "t_end": st["t_end"],
               "duration_s": st["t_end"] - st["t_start"], "n_units": len(st["nodes"]),
               "named_cow": st["cow"] if st["cow"] is not None else np.nan, "nodes": list(st["nodes"])}
        rec |= stat | _label_fields(labs, sc)
        rec["named_r"], rec["named_rank"] = _rank_of(sc, rec["named_cow"])
        acc = bool(stat.get("accepted"))
        if st["kind"] == "named":
            if acc and stat["best_aid"] == st["cow"]:
                rec["status"] = "confirmed"
            elif acc:
                held = labs[(labs.status == "anchor") & (labs.cow_id == st["cow"])]
                rec["status"] = "contradicted_label_kept" if len(held) else "contradicted"
            else:
                rec["status"] = "unconfirmed"
        else:
            rec["status"] = "named" if acc else "not_accepted"
        rows.append(rec)
    M = pd.DataFrame(rows)
    if M.empty:
        return pd.DataFrame(columns=COLLAR_COLS + ["nodes"])
    M["accepted"] = M.accepted.fillna(False).astype(bool)
    M["label_agrees"] = np.where(M.label_cow.notna() & M.best_aid.notna(), M.best_aid == M.label_cow, np.nan)
    return M.reindex(columns=COLLAR_COLS + ["nodes"])


def collar_threshold_grid(M: pd.DataFrame) -> list[dict]:
    """Precision / coverage of collar matches on chains with exactly one
    labelled cow, over a grid of thresholds — to choose them, without a re-run."""
    m = M[(M.label_cows == 1) & M.best_r.notna()]
    out = []
    if m.empty:
        return out
    for r in (0.2, 0.25, 0.3, 0.35, 0.45):
        for mg in (0.0, 0.05, 0.1):
            for p in (0.05, 0.01):
                acc = m[(m.best_r >= r) & (m.margin.fillna(1) >= mg) & (m.p_value <= p)]
                out.append({"corr_threshold": r, "min_margin": mg, "max_p": p,
                            "labelled_chains": int(len(m)), "accepted": int(len(acc)),
                            "correct": int((acc.best_aid == acc.label_cow).sum())})
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 7b. Appearance anchors
# ─────────────────────────────────────────────────────────────────────────────

APPEARANCE_COLS = ["node", "track", "key", "camera", "t0", "t1", "n_cows", "best_cow", "best_cos",
                   "second_cow", "second_cos", "margin", "ref_key", "ref_gap_s", "accepted",
                   "label_cow", "label_status"]


def appearance_matches(N, T, L, slots, switched, a) -> pd.DataFrame:
    """Name a unit after the labelled track it looks most like: references are the
    hand-label anchors (never held-out labels) on the same camera within window_s;
    per cow, the score is the highest cosine over the pose slots (camera mode ×
    posture × facing) both tracks have; accepted when the best cow beats the
    runner-up by min_margin. A unit with only one cow nearby is never named: there
    is no runner-up to beat, and a cow with no label nearby gets the name of the
    one that has (12 Jul: 12% of unlabelled cows were named confidently anyway).
    Switched tracks are left out on both sides (their slots mix two cows)."""
    if len(slots.track) == 0:
        return pd.DataFrame(columns=APPEARANCE_COLS)
    good = slots.n_eff >= a.min_eff
    st, sk, sv = slots.track[good], slots.key[good], slots.vec[good]
    refs = L[(L.status == "anchor")].copy()
    refs["track"] = refs.track.astype(int)
    refs = refs[~switched[refs.track.to_numpy()]]
    refs = refs.drop_duplicates("track")
    if refs.empty:
        return pd.DataFrame(columns=APPEARANCE_COLS)
    ref_cow = dict(zip(refs.track, refs.cow_id))
    label_tracks = set(L.loc[L.status == "anchor", "track"].astype(int))
    q_nodes = N[(N.part == "whole") & ~N.track.isin(label_tracks)]
    q_tracks = set(q_nodes.track)
    is_ref = np.isin(st, refs.track.to_numpy())
    is_q = np.isin(st, list(q_tracks))
    ts, te, cam = T.t_start.to_numpy(), T.t_end.to_numpy(), T.camera.to_numpy()

    best: dict[tuple[int, int], float] = {}            # (query track, ref track) → max cos over shared slots
    for k in np.unique(sk[is_ref]):
        qm, rm = is_q & (sk == k), is_ref & (sk == k)
        if not qm.any():
            continue
        qt, rt = st[qm], st[rm]
        C = sv[qm] @ sv[rm].T
        # same camera, within window_s (gap between the two tracks' spans)
        gap = np.maximum.reduce([np.zeros((len(qt), len(rt))), ts[rt][None, :] - te[qt][:, None],
                                 ts[qt][:, None] - te[rt][None, :]])
        ok = (cam[qt][:, None] == cam[rt][None, :]) & (gap <= a.window_s)
        for i, j in zip(*np.nonzero(ok)):
            kk = (int(qt[i]), int(rt[j]))
            if C[i, j] > best.get(kk, -2.0):
                best[kk] = float(C[i, j])
    if not best:
        return pd.DataFrame(columns=APPEARANCE_COLS)
    B = pd.DataFrame([(q, r, c) for (q, r), c in best.items()], columns=["track", "ref", "cos"])
    B["cow"] = B.ref.map(ref_cow)
    B["ref_gap_s"] = np.maximum.reduce([np.zeros(len(B)), ts[B.ref] - te[B.track], ts[B.track] - te[B.ref]])
    B = B.sort_values("cos", ascending=False).drop_duplicates(["track", "cow"])   # per cow: its best reference
    rows = []
    lab = L[L.track.notna()].assign(track=lambda d: d.track.astype(int)).drop_duplicates("track") \
        .set_index("track")
    node_of = dict(zip(q_nodes.track, q_nodes.index))
    for tr, g in B.groupby("track", sort=False):
        g = g.sort_values("cos", ascending=False)
        b = g.iloc[0]
        sec = g.iloc[1] if len(g) > 1 else None
        margin = float(b.cos - sec.cos) if sec is not None else np.nan
        n = node_of[tr]
        rows.append({"node": n, "track": tr, "key": T.key.iat[tr], "camera": cam[tr],
                     "t0": N.t0.iat[n], "t1": N.t1.iat[n], "n_cows": len(g), "best_cow": int(b.cow),
                     "best_cos": float(b.cos), "second_cow": int(sec.cow) if sec is not None else np.nan,
                     "second_cos": float(sec.cos) if sec is not None else np.nan, "margin": margin,
                     "ref_key": T.key.iat[int(b.ref)], "ref_gap_s": float(b.ref_gap_s),
                     "accepted": bool(sec is not None and margin >= a.min_margin),
                     "label_cow": lab.cow_id.get(tr, np.nan), "label_status": lab.status.get(tr, None)})
    return pd.DataFrame(rows).reindex(columns=APPEARANCE_COLS)


# ─────────────────────────────────────────────────────────────────────────────
# 8. Links that propagation may follow
# ─────────────────────────────────────────────────────────────────────────────

EDGE_COLS = ["a_node", "b_node", "a_track", "b_track", "kind", "weight", "crowded",
             "gap_s", "dist", "cos", "n_s"]


def stitch_edges(C, T, in_node, out_node, crowd, S) -> pd.DataFrame:
    """Part 1's accepted links: the next track of one chain."""
    p, h = S.propagation, S.huddle
    l = C[C.decision == "linked"]
    l = l[in_node[l.a.to_numpy()] >= 0]
    a, b = l.a.to_numpy(), l.b.to_numpy()
    crowded = np.maximum(crowd.crowd_end.to_numpy()[a], crowd.crowd_start.to_numpy()[b]) >= h.min_share
    return pd.DataFrame({
        "a_node": out_node[a], "b_node": in_node[b], "a_track": a, "b_track": b,
        "kind": "stitch_" + l.tier.to_numpy(),
        "weight": np.where(l.tier.to_numpy() == "short", p.stitch_weight_short, p.stitch_weight_still),
        "crowded": crowded, "gap_s": l.gap.to_numpy(), "dist": l.dist.to_numpy(),
        "cos": l.cos.to_numpy(), "n_s": np.nan})


def reconnect_edges(T, ch, emb, in_node, out_node, crowd, S) -> pd.DataFrame:
    """A chain that ends, and a later chain on the same camera that starts close
    enough to be reached at walking speed and looks alike (cosine ≥
    reconnect_min_cos). Kept only when each is the other's best match by
    reconnect_margin over every other reachable candidate with an embedding,
    and the jump from one's end to the other's start is at most
    reconnect_max_dist box sizes (applied after the best-match choice, so a far
    best match drops the link and promotes no runner-up; the count dropped is
    in R.attrs["too_far"])."""
    p, c, h, st = S.propagation, S.constraints, S.huddle, S.stitching
    live = ch[~ch.noise]
    first = T[T.chain_pos == 0].set_index("chain").reindex(live.index)["key"]
    idx = pd.Series(T.index.values, index=T.key)
    rows = []
    for cam, g in live.groupby("camera"):
        last_tr = T[T.chain.isin(g.index)].sort_values("chain_pos").groupby("chain").tail(1)
        first_tr = T.loc[idx.reindex(first.reindex(g.index)).to_numpy()]
        first_tr = first_tr.sort_values("t_start")
        fs = first_tr.t_start.to_numpy()
        fi = first_tr.index.to_numpy()
        for e in last_tr.itertuples():
            lo = np.searchsorted(fs, e.t_end - st.max_overlap_s, side="right")
            hi = np.searchsorted(fs, e.t_end + p.reconnect_max_gap_s, side="right")
            if hi <= lo:
                continue
            j = fi[lo:hi]
            j = j[T.chain.to_numpy()[j] != e.chain]
            if not len(j):
                continue
            gap = T.t_start.to_numpy()[j] - e.t_end
            size = (e.end_size + T.start_size.to_numpy()[j]) / 2
            dist = np.hypot(T.start_cx.to_numpy()[j] - e.end_cx, T.start_cy.to_numpy()[j] - e.end_cy) / size
            ok = dist <= c.max_speed_base + c.max_speed_body_per_s * np.clip(gap, 0, None)
            j, gap, dist = j[ok], gap[ok], dist[ok]
            if not len(j):
                continue
            cos = pair_cos(emb, np.full(len(j), e.Index), j, st.min_eff_frames_for_cos)
            for k in range(len(j)):
                rows.append((e.Index, int(j[k]), float(gap[k]), float(dist[k]), float(cos[k])))
    R = pd.DataFrame(rows, columns=["a", "b", "gap_s", "dist", "cos"])
    if R.empty:
        return pd.DataFrame(columns=EDGE_COLS)
    R = R[R.cos.notna()]
    best_a = R.groupby("a").cos.transform("max")
    best_b = R.groupby("b").cos.transform("max")
    second_a = R.groupby("a").cos.transform(lambda v: np.sort(v.to_numpy())[-2] if len(v) > 1 else -1.0)
    second_b = R.groupby("b").cos.transform(lambda v: np.sort(v.to_numpy())[-2] if len(v) > 1 else -1.0)
    keep = ((R.cos >= p.reconnect_min_cos) & (R.cos == best_a) & (R.cos == best_b)
            & (R.cos - second_a >= p.reconnect_margin) & (R.cos - second_b >= p.reconnect_margin))
    R = R[keep]
    far = R.dist > p.reconnect_max_dist
    too_far = int(far.sum())
    R = R[~far]
    a, b = R.a.to_numpy(), R.b.to_numpy()
    crowded = np.maximum(crowd.crowd_end.to_numpy()[a], crowd.crowd_start.to_numpy()[b]) >= h.min_share
    out = pd.DataFrame({"a_node": out_node[a], "b_node": in_node[b], "a_track": a, "b_track": b,
                        "kind": "reconnect", "weight": p.reconnect_weight, "crowded": crowded,
                        "gap_s": R.gap_s.to_numpy(), "dist": R.dist.to_numpy(),
                        "cos": R.cos.to_numpy(), "n_s": np.nan})
    out.attrs["too_far"] = too_far
    return out


CROSS_MIN_PRESENCE_OVERLAP = 0.5   # the two tracks' time in the zone must mostly coincide


def cross_edges(T, X, switched, in_node, out_node, S) -> pd.DataFrame:
    """One cow seen by two cameras in their shared zone: seconds in which exactly
    one kept track is inside the zone on each camera pair the two tracks; a pair
    with ≥ cross_min_s such seconds, whose time in the zone mostly coincides,
    is a link. (Camera clocks may differ by up to the clock tolerance, so this
    is most reliable for cows that stay in the zone a while.)"""
    p = S.propagation
    noise = T.noise.to_numpy()
    Xl = X[~noise[X.track.to_numpy()]]
    rows = []
    for zp in config.params().camera_topology:
        sides = []
        for cam, poly in ((zp.camera_a, zp.zone_a_poly), (zp.camera_b, zp.zone_b_poly)):
            m = Xl[Xl.camera == cam]
            m = m[_in_poly(m.cx.to_numpy(), m.cy.to_numpy(), poly)][["track", "t"]].drop_duplicates()
            sides.append(m)
        A, B = sides
        if A.empty or B.empty:
            continue
        na, nb = A.groupby("t").size(), B.groupby("t").size()
        both = A.merge(B, on="t", suffixes=("_a", "_b"))
        pres = both.groupby(["track_a", "track_b"]).size()
        uniq = both[both.t.map(na).eq(1) & both.t.map(nb).eq(1)]
        u = uniq.groupby(["track_a", "track_b"]).agg(n_s=("t", "size"), t_mid=("t", "median"))
        u = u[u.n_s >= p.cross_min_s]
        if u.empty:
            continue
        in_a, in_b = A.groupby("track").size(), B.groupby("track").size()
        for (ta, tb), r in u.iterrows():
            share = pres[(ta, tb)] / min(in_a[ta], in_b[tb])
            if share < CROSS_MIN_PRESENCE_OVERLAP:
                continue
            rows.append((node_at(ta, r.t_mid, T, switched, in_node, out_node),
                         node_at(tb, r.t_mid, T, switched, in_node, out_node),
                         ta, tb, int(r.n_s)))
    if not rows:
        return pd.DataFrame(columns=EDGE_COLS)
    R = pd.DataFrame(rows, columns=["a_node", "b_node", "a_track", "b_track", "n_s"])
    return R.assign(kind="cross_camera", weight=p.cross_weight, crowded=False,
                    gap_s=0.0, dist=np.nan, cos=np.nan)[EDGE_COLS]


# ─────────────────────────────────────────────────────────────────────────────
# 9. Propagation
# ─────────────────────────────────────────────────────────────────────────────

class CowPlaces:
    """Where each cow has been placed so far, to refuse an assignment that would
    put her in two places at once, or move her faster than a cow walks."""

    def __init__(self, T, N, P, zones, S):
        self.T, self.N, self.c = T, N, S.constraints
        self.dup = set(zip(P.loc[P.duplicate, "chain_a"], P.loc[P.duplicate, "chain_b"])) if len(P) else set()
        self.zones = zones
        self.partners = {(z.camera_a, z.camera_b) for z in config.params().camera_topology}
        self.partners |= {(b, a) for a, b in self.partners}
        self.transit = {}
        for k, v in vars(self.c.transit_s).items() if isinstance(self.c.transit_s, SimpleNamespace) \
                else (self.c.transit_s or {}).items():
            a, _, b = k.partition("|")
            self.transit[(a, b)] = self.transit[(b, a)] = float(v)
        self.places: dict[int, list[int]] = {}

    def _zone(self, track, cam, partner) -> float:
        s = self.zones.get((cam, partner))
        return float(s.get(track, 0.0)) if s is not None else 0.0

    def clash(self, cow: int, node: int) -> str | None:
        N, T, c = self.N, self.T, self.c
        t0, t1, cam, tr = N.t0.iat[node], N.t1.iat[node], N.camera.iat[node], N.track.iat[node]
        for m in self.places.get(cow, ()):
            a0, a1, cam2, tr2 = N.t0.iat[m], N.t1.iat[m], N.camera.iat[m], N.track.iat[m]
            if a1 < t0 - 600 or a0 > t1 + 600 or tr2 == tr:
                continue
            ov = min(t1, a1) - max(t0, a0)
            if cam2 == cam:
                pair = tuple(sorted((int(N.chain.iat[node]), int(N.chain.iat[m]))))
                if ov > c.same_camera_max_overlap_s and pair not in self.dup:
                    return f"same_camera_overlap:{T.key.iat[tr2]}"
                if ov <= 0:
                    early, late = (tr2, tr) if a1 <= t0 else (tr, tr2)
                    gap = max(t0, a0) - min(t1, a1)
                    size = (T.end_size.iat[early] + T.start_size.iat[late]) / 2
                    d = np.hypot(T.start_cx.iat[late] - T.end_cx.iat[early],
                                 T.start_cy.iat[late] - T.end_cy.iat[early]) / size
                    if d > c.max_speed_base + c.max_speed_body_per_s * gap:
                        return f"too_fast:{T.key.iat[tr2]}"
            else:
                if ov > c.camera_clock_tolerance_s:
                    if not ((cam, cam2) in self.partners
                            and self._zone(tr, cam, cam2) >= c.min_zone_share
                            and self._zone(tr2, cam2, cam) >= c.min_zone_share):
                        return f"two_cameras:{T.key.iat[tr2]}"
                elif (cam, cam2) in self.transit and -ov < self.transit[(cam, cam2)]:
                    return f"transit:{T.key.iat[tr2]}"
        return None

    def add(self, cow: int, node: int) -> None:
        self.places.setdefault(cow, []).append(node)


def propagate(N, edges, anchors, T, P, zones, gl, S, blocked: set, banned: set = frozenset()) -> tuple:
    """Best-first spread from every anchor at once: the most confident
    (cow, node) is placed first; each link multiplies the confidence by its
    weight (and by huddle.factor in a crowd). A spread stops below min_conf,
    after max_hops links between chains (reconnect, cross-camera), beyond
    max_reach_s from its anchor, at a cow not in the group that day, and where
    the cow is already placed elsewhere at that time. A node reached by two
    cows within contest_margin is 'contested' (the caller blocks it and runs
    again). banned: (node, cow) pairs a collar check ruled out."""
    import heapq
    p, h = S.propagation, S.huddle
    adj: dict[int, list] = {}
    for e in edges.itertuples(index=False):
        w = e.weight * (h.factor if e.crowded else 1.0)
        hop = e.kind in ("reconnect", "cross_camera")
        adj.setdefault(int(e.a_node), []).append((int(e.b_node), w, hop, e.kind))
        adj.setdefault(int(e.b_node), []).append((int(e.a_node), w, hop, e.kind))
    t0, t1 = N.t0.to_numpy(), N.t1.to_numpy()
    places = CowPlaces(T, N, P, zones, S)
    best = {}                                  # node → assignment dict
    contested: set[int] = set()
    conflicts = []
    stops = {"min_conf": 0, "max_hops": 0, "max_reach_s": 0}
    group_ok: dict = {}
    heap, seq = [], 0
    for a in anchors.itertuples(index=False):
        heapq.heappush(heap, (-a.conf, -a.prio, seq, int(a.node), int(a.cow), a.source, a.anchor_id,
                              0, 0, float(a.at0), float(a.at1), "anchor", -1))
        seq += 1
    while heap:
        nc, npr, _, node, cow, src, aid, hops, links, at0, at1, via, frm = heapq.heappop(heap)
        conf = -nc
        if node in blocked:
            continue
        if (node, cow) in banned:
            conflicts.append((node, cow, conf, src, aid, "collar_contradicted"))
            continue
        if node in best:
            b = best[node]
            if b["cow_id"] != cow and conf >= b["confidence"] - p.contest_margin:
                contested.add(node)
            continue
        d = day_of(t0[node])
        if gl is not None:
            key = (cow, d)
            if key not in group_ok:
                cows = gl.cows_on(d)
                group_ok[key] = cows is None or cow in cows
            if not group_ok[key]:
                conflicts.append((node, cow, conf, src, aid, "cow_not_in_group_that_day"))
                continue
        why = places.clash(cow, node)
        if why:
            conflicts.append((node, cow, conf, src, aid, why))
            continue
        places.add(cow, node)
        best[node] = {"cow_id": cow, "confidence": conf,
                      "source": src if via == "anchor" else "spread", "anchor_source": src,
                      "anchor_id": aid, "hops": hops, "links": links,
                      "reach_s": max(0.0, t0[node] - at1, at0 - t1[node]), "via": via,
                      "from_node": frm}
        for nb, w, hop, kind in adj.get(node, ()):
            if nb in best or nb in blocked:
                continue
            c2, h2 = conf * w, hops + int(hop)
            reach = max(0.0, t0[nb] - at1, at0 - t1[nb])
            if c2 < p.min_conf:
                stops["min_conf"] += 1
            elif h2 > p.max_hops:
                stops["max_hops"] += 1
            elif reach > p.max_reach_s:
                stops["max_reach_s"] += 1
            else:
                heapq.heappush(heap, (-c2, npr, seq, nb, cow, src, aid, h2, links + 1, at0, at1, kind, node))
                seq += 1
    return best, contested, conflicts, stops


def anchor_table(L, M, N, T, ch, switched, in_node, out_node, S, AP=None, MS=None) -> pd.DataFrame:
    """Anchors as (node, cow, confidence): a hand label names the node holding
    the labelled frame (only that side of a switched track); a collar match
    names every node of its chain except the halves of switched tracks; an
    appearance match names its unit; a stretch the collars confirmed or named
    (later rounds) names its units."""
    rows = []
    for r in L[L.status == "anchor"].itertuples():
        k = int(r.track)
        n = node_at(k, r.t_label, T, switched, in_node, out_node)
        rows.append((n, r.cow_id, S.labels.anchor_conf, 1.0, "label", r.key,
                     N.t0.iat[n], N.t1.iat[n]))
    if len(M):
        for r in M[M.status == "anchor"].itertuples():
            tracks = T.index[T.chain == r.chain]
            for k in tracks:
                if switched[k] or in_node[k] < 0:
                    continue
                rows.append((int(in_node[k]), int(r.best_aid), S.collar.anchor_conf, float(r.best_r),
                             "collar", f"chain:{r.chain}", r.t_start, r.t_end))
    if AP is not None and len(AP):
        for r in AP[AP.accepted].itertuples():
            rows.append((int(r.node), int(r.best_cow), S.appearance.anchor_conf, float(r.best_cos),
                         "appearance", f"appearance:{r.ref_key}", r.t0, r.t1))
    if MS is not None and len(MS):
        for r in MS[MS.status.isin(["confirmed", "named"])].itertuples():
            for n in r.nodes:
                rows.append((int(n), int(r.best_aid), S.collar.anchor_conf, float(r.best_r),
                             "collar", f"stretch:{r.stretch}", r.t_start, r.t_end))
    return pd.DataFrame(rows, columns=["node", "cow", "conf", "prio", "source", "anchor_id", "at0", "at1"])


def holdout_check(L, N, A, T, switched, in_node, out_node, by: str = "track") -> tuple[pd.DataFrame, dict]:
    """Held-out labels against what the solve gave them. by = cow: the held-out
    cows have no hand-label anchor at all, so a name on their tracks comes from
    collars or is wrong: 'false_name_rate' = wrong / held-out tracks measures how
    often a cow with no label nearby gets someone else's name."""
    H = L[(L.status == "held_out")].copy()
    if H.empty:
        return H, {"n": 0, "holdout_by": by}
    H["node"] = [node_at(int(r.track), r.t_label, T, switched, in_node, out_node)
                 for r in H.itertuples()]
    a = A.set_index("node")
    H["assigned"] = a.cow_id.reindex(H.node).to_numpy()
    for c in ("confidence", "source", "anchor_source", "anchor_id", "reach_s", "hops", "links", "via"):
        H[c] = a[c].reindex(H.node).to_numpy()
    H["outcome"] = np.where(pd.isna(H.assigned), "none",
                            np.where(H.assigned == H.cow_id, "right", "wrong"))

    def summ(d):
        n_r, n_w = int((d.outcome == "right").sum()), int((d.outcome == "wrong").sum())
        return {"n": int(len(d)), "right": n_r, "wrong": n_w, "none": int((d.outcome == "none").sum()),
                "precision": round(n_r / (n_r + n_w), 3) if n_r + n_w else None,
                "coverage": round((n_r + n_w) / len(d), 3) if len(d) else None}
    out = summ(H)
    out["holdout_by"] = by
    out["held_out_cows"] = int(H.cow_id.nunique())
    out["false_name_rate"] = round(out["wrong"] / out["n"], 3) if out["n"] else None
    out["by_source"] = {s: summ(d) for s, d in H[H.outcome != "none"].groupby("anchor_source")}
    bins = [-1, 0, 60, 300, 1800, np.inf]
    names = ["on_anchor_time", "≤1 min", "1–5 min", "5–30 min", ">30 min"]
    rb = pd.cut(H.reach_s, bins, labels=names)
    out["by_reach"] = {str(k): summ(d) for k, d in H[H.outcome != "none"].groupby(rb, observed=True)}
    return H, out


def _appearance_summary(AP: pd.DataFrame, a) -> dict:
    """Appearance matches, and on held-out labelled units (never references) how
    often the accepted name is right."""
    if not a.enabled:
        return {"enabled": False}
    h = AP[AP.label_status == "held_out"]
    ha = h[h.accepted]
    return {"enabled": True, "units_compared": int(len(AP)), "accepted": int(AP.accepted.sum()),
            "one_cow_nearby": int((AP.n_cows == 1).sum()),
            "held_out_compared": int(len(h)), "held_out_best_right": int((h.best_cow == h.label_cow).sum()),
            "held_out_accepted": int(len(ha)), "held_out_accepted_right": int((ha.best_cow == ha.label_cow).sum())}


def _stretch_summary(MS: pd.DataFrame) -> dict:
    if MS is None or MS.empty:
        return {}
    out = {"by_status": {k: int(v) for k, v in MS.status.value_counts().items()},
           "duration_s": _q(MS.duration_s)}
    one = MS[(MS.label_cows == 1) & MS.best_r.notna()]
    if len(one):
        out["labelled_one_cow"] = int(len(one))
        out["labelled_best_is_label"] = int((one.best_aid == one.label_cow).sum())
        acc = one[one.accepted]
        out["labelled_accepted"] = int(len(acc))
        out["labelled_accepted_right"] = int((acc.best_aid == acc.label_cow).sum())
        nm = one[one.kind == "named"]
        out["labelled_named_cow_right"] = int((nm.named_cow == nm.label_cow).sum())
        out["labelled_named"] = int(len(nm))
    return out


def solve_part2(T, ch, C, X, P, emb, slots, S, L, gl, collar, out: Path, timings: dict) -> dict:
    t0 = time.time()
    switched = switch_flags(T, S.labels)
    N, in_node, out_node = build_nodes(T, switched)
    crowd, huddles = crowding(T, X, S.huddle)
    zones = track_zone_shares(T, X)
    timings["nodes_crowding_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    AP = appearance_matches(N, T, L, slots, switched, S.appearance) if S.appearance.enabled else \
        pd.DataFrame(columns=APPEARANCE_COLS)
    timings["appearance_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    scorer = CollarScorer(collar, gl, S) if (S.collar.enabled and collar is not None and len(collar)) else None
    M = collar_matches(T, ch, X, L, scorer, S)
    timings["collar_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    rec = reconnect_edges(T, ch, emb, in_node, out_node, crowd, S)
    reconnect_too_far = int(rec.attrs.get("too_far", 0))
    if reconnect_too_far:
        log(f"reconnect: {reconnect_too_far} links dropped as jumps > {S.propagation.reconnect_max_dist} box sizes")
    edges = pd.concat([stitch_edges(C, T, in_node, out_node, crowd, S), rec,
                       cross_edges(T, X, switched, in_node, out_node, S)], ignore_index=True)
    edges = edges[(edges.a_node >= 0) & (edges.b_node >= 0)]

    def spread(anchors, banned):
        best, contested, conflicts, stops = propagate(N, edges, anchors, T, P, zones, gl, S, set(), banned)
        first = set(contested)
        if contested:
            best, contested2, conflicts, stops = propagate(N, edges, anchors, T, P, zones, gl, S,
                                                          contested, banned)
            contested |= contested2
        return best, contested, first, conflicts, stops

    # round 0: hand labels, appearance, collar matches of single chains
    anchors = anchor_table(L, M, N, T, ch, switched, in_node, out_node, S, AP)
    best, contested, first_contested, conflicts, stops = spread(anchors, frozenset())
    timings["propagation_s"] = round(time.time() - t0, 1)

    # rounds 1..: the collars check each cow's named stretches and name unnamed ones
    t0 = time.time()
    MS_all, banned, seen, rounds = [], set(), {}, []
    label_nodes = {int(n) for n in anchors.loc[anchors.source == "label", "node"]}
    for rnd in range(1, int(S.collar.stretch_rounds) + 1 if scorer is not None else 1):
        stretches = build_stretches(best, N, edges, S)
        MS = score_stretches(stretches, rnd, N, X, T, L, best, scorer, seen)
        info_r = {"round": rnd, "stretches": int(len(stretches)), "scored": int(len(MS))}
        info_r |= {k: int(v) for k, v in MS.status.value_counts().items()} if len(MS) else {}
        rounds.append(info_r)
        if MS.empty:
            break
        MS_all.append(MS)
        new_bans = {(int(n), int(r.named_cow))
                    for r in MS[MS.status.isin(["contradicted", "contradicted_label_kept"])].itertuples()
                    for n in r.nodes if int(n) not in label_nodes}
        gained = MS.status.isin(["confirmed", "named"]).any()
        if not gained and not (new_bans - banned):
            break
        banned |= new_bans
        anchors = anchor_table(L, M, N, T, ch, switched, in_node, out_node, S, AP, pd.concat(MS_all))
        best, contested, first_contested, conflicts, stops = spread(anchors, banned)
        log(f"collar round {rnd}: {len(MS)} stretches scored — " + ", ".join(
            f"{v} {k}" for k, v in MS.status.value_counts().items()))
    MS_all = pd.concat(MS_all, ignore_index=True) if MS_all else pd.DataFrame(columns=COLLAR_COLS + ["nodes"])
    timings["collar_rounds_s"] = round(time.time() - t0, 1)

    # ── tables ───────────────────────────────────────────────────────────────
    A = N.reset_index()
    A["key"] = T.key.to_numpy()[A.track]
    A["session_id"] = T.session_id.to_numpy()[A.track]
    A["temp_id"] = T.temp_id.to_numpy()[A.track]
    a = pd.DataFrame.from_dict(best, orient="index")
    for c in ("cow_id", "confidence", "source", "anchor_source", "anchor_id", "hops", "links",
              "reach_s", "via", "from_node"):
        A[c] = a[c].reindex(A.node).to_numpy() if len(a) else np.nan
    A["cow_id"] = A.cow_id.astype("Int64")
    A["contested"] = A.node.isin(contested)
    A["from_key"] = A.from_node.map(lambda n: A.key.iat[int(n)] if pd.notna(n) and n >= 0 else None)
    A["duration_s"] = A.t1 - A.t0
    A = A[["node", "key", "session_id", "temp_id", "camera", "chain", "part", "t0", "t1",
           "duration_s", "cow_id", "confidence", "source", "anchor_source", "anchor_id", "hops",
           "links", "reach_s", "via", "from_key", "contested"]]
    A.to_parquet(out / "identity_assignments.parquet", index=False)

    H, hold = holdout_check(L, N, A, T, switched, in_node, out_node, S.labels.holdout_by)
    L.to_parquet(out / "labels.parquet", index=False)
    if len(H):
        H.to_parquet(out / "holdout_check.parquet", index=False)
    Mall = pd.concat([M.assign(nodes=None), MS_all], ignore_index=True) if len(MS_all) else M
    Mall.assign(nodes=Mall.get("nodes", pd.Series(dtype=object)).map(
        lambda v: ",".join(T.key.to_numpy()[N.track.to_numpy()[list(v)]]) if isinstance(v, list) else None)) \
        .rename(columns={"nodes": "unit_keys"}).to_parquet(out / "collar_matches.parquet", index=False)
    AP.to_parquet(out / "appearance_matches.parquet", index=False)
    E = edges.assign(a_key=T.key.to_numpy()[edges.a_track.astype(int)],
                     b_key=T.key.to_numpy()[edges.b_track.astype(int)])
    E.to_parquet(out / "propagation_links.parquet", index=False)
    anchors.assign(key=T.key.to_numpy()[N.track.to_numpy()[anchors.node.astype(int)]]) \
        .to_parquet(out / "anchors.parquet", index=False)
    K = pd.DataFrame(conflicts, columns=["node", "cow_id", "confidence", "anchor_source",
                                         "anchor_id", "reason"])
    K["key"] = T.key.to_numpy()[N.track.to_numpy()[K.node.astype(int)]] if len(K) else []
    K.to_parquet(out / "conflicts.parquet", index=False)
    huddles.to_parquet(out / "huddles.parquet", index=False)

    # ── counts for run.json ──────────────────────────────────────────────────
    total = float(A.duration_s.sum())
    got = A[A.cow_id.notna()]
    lab_ok = M[(M.label_cows == 1) & M.best_r.notna()] if len(M) else M
    info = {
        "nodes": {"tracks_kept": int((~T.noise).sum()), "switched_tracks": int(switched.sum()),
                  "nodes": int(len(N))},
        "labels": {"tracks_labelled": int(len(L)), "cows": int(L.cow_id.nunique()),
                   "by_status": {k: int(v) for k, v in L.status.value_counts().items()}},
        "collar": {
            "enabled": bool(S.collar.enabled), "data_rows": int(len(collar)) if collar is not None else 0,
            "chains_scored": int(M.best_r.notna().sum()) if len(M) else 0,
            "accepted": int(M.accepted.sum()) if len(M) else 0,
            "by_status": {k: int(v) for k, v in M.status.value_counts().items()} if len(M) else {},
            "labelled_chains_one_cow": int(len(lab_ok)),
            "labelled_best_is_label": int((lab_ok.best_aid == lab_ok.label_cow).sum()) if len(lab_ok) else 0,
            "labelled_true_rank": _q(lab_ok.true_rank) if len(lab_ok) else None,
            "labelled_accepted": int(lab_ok.accepted.sum()) if len(lab_ok) else 0,
            "labelled_accepted_correct": int((lab_ok.accepted & (lab_ok.best_aid == lab_ok.label_cow)).sum())
                                         if len(lab_ok) else 0,
            "threshold_grid": collar_threshold_grid(M) if len(M) else [],
            "stretch_rounds": rounds,
            "stretches": _stretch_summary(MS_all),
        },
        "appearance": _appearance_summary(AP, S.appearance),
        "links": {k: int(v) for k, v in edges.kind.value_counts().items()}
                 | {"crowded": int(edges.crowded.sum()), "reconnect_too_far": reconnect_too_far},
        "anchors": {k: int(v) for k, v in anchors.source.value_counts().items()},
        "propagation": {
            "nodes_with_cow": int(len(got)),
            "cow_time_share": round(float(got.duration_s.sum()) / total, 4) if total else 0.0,
            "cow_time_share_by_source": {k: round(float(v) / total, 4)
                                         for k, v in got.groupby("source").duration_s.sum().items()},
            "cows_identified": int(got.cow_id.nunique()),
            "contested_nodes": int(len(contested)), "contested_first_pass": int(len(first_contested)),
            "conflicts": {k: int(v) for k, v in (K.reason.str.split(":").str[0].value_counts().items()
                                                 if len(K) else [])},
            "stopped_by": stops,
            "confidence": _q(got.confidence),
            "reach_s": _q(got.reach_s),
        },
        "huddles": {"crowded_share_of_box_seconds": round(float(
            (huddles.crowded_share * huddles.boxes_per_s).sum() / max(huddles.boxes_per_s.sum(), 1e-9)), 4)},
        "holdout_check": hold,
    }
    return info


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

def _q(x) -> dict | None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not len(x):
        return None
    return {f"p{int(q * 100):02d}": round(float(np.quantile(x, q)), 3)
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)} | {"n": int(len(x))}


def _write_chains(ch: pd.DataFrame, path: Path) -> None:
    d = ch.reset_index()
    cols = {}
    for c in d.columns:
        if c.startswith("embed_"):
            flat = np.stack(d[c].to_numpy()).astype(np.float32).ravel()
            cols[c] = pa.FixedSizeListArray.from_arrays(pa.array(flat), EMBED_DIM)
        else:
            cols[c] = pa.array(d[c].to_numpy())
    pq.write_table(pa.table(cols), path, compression="zstd")


def run(sessions, settings_path: Path, out_root: Path, identities: dict | None = None,
        use_pen_filter: bool = True) -> Path:
    """identities: None → part 1 only; else {"labels", "group_list", "collar_dir",
    "no_collar", "holdout_by"} — where to read the hand labels, group lists and
    collar data (None = Drive), and an override of labels.holdout_by.
    use_pen_filter: False keeps every track (--no-pen-filter)."""
    S, raw = load_settings(settings_path)
    if identities and identities.get("holdout_by"):
        S.labels.holdout_by = raw["labels"]["holdout_by"] = identities["holdout_by"]
    t_all = time.time()
    timings = {}

    t0 = time.time()
    T, emb, X, slots = load_inputs(sessions)
    timings["load_s"] = round(time.time() - t0, 1)
    log(f"{len(sessions)} sessions, {len(T):,} raw tracks, {len(X):,} track-seconds")

    t0 = time.time()
    if use_pen_filter:
        T["pen"], T["zone_share"] = pen_filter(T, X, S.pen_filter)
    else:
        T["pen"], T["zone_share"] = "", 0.0
    pen_stats = pen_filter_stats(T, X)
    timings["pen_filter_s"] = round(time.time() - t0, 1)
    log("pen filter" + ("" if use_pen_filter else " OFF") + ": " + "; ".join(
        f"{cam} {v['excluded_zone']['tracks']:,} in zone ({v['excluded_zone']['track_seconds_share']:.1%} "
        f"of track-s), {v['too_small']['tracks']:,} too small" for cam, v in pen_stats.items()))

    t0 = time.time()
    C = choose_links(stitch_candidates(T[T.pen == ""], emb, S.stitching), T, S.stitching)
    T["chain"], T["chain_pos"] = build_chains(T, C)
    timings["stitch_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    ch = chain_table(T, emb, X, S.noise_filter)
    # set-aside tracks are never stitched, so each is a chain of its own
    ch["excluded"] = (T.pen != "").groupby(T.chain).all().reindex(ch.index).fillna(False).astype(bool)
    ch["noise_only"] = ch.noise & ~ch.excluded
    ch["noise"] = ch.noise | ch.excluded
    T["noise"] = ch.noise.reindex(T.chain).to_numpy()
    timings["chains_s"] = round(time.time() - t0, 1)

    # stitching quality without labels: within a chain, how alike are its tracks?
    m, w = emb["day"]
    ok = (w >= S.stitching.min_eff_frames_for_cos) & ~T.noise.to_numpy()
    mins = []
    for _, g in T[ok].groupby("chain"):
        if len(g) > 1:
            V = m[g.index.to_numpy()]
            mins.append(float((V @ V.T)[np.triu_indices(len(g), 1)].min()))
    mins = np.array(mins)
    consistency = {"chains_with_2plus_embedded_tracks": int(len(mins)),
                   "min_member_cos": _q(mins),
                   "share_min_cos_below_0.7": round(float(np.mean(mins < 0.7)), 4) if len(mins) else None,
                   "note": "different cows (same camera, same time) are below 0.7 about 20% of the "
                           "time, the same cow about 1%: a chain with a wrong link shows up here "
                           "about one time in five"}

    t0 = time.time()
    P = same_camera_pairs(T, X, S.constraints)
    zones = zone_shares(ch, T, X)
    cst = constraint_stats(ch, P, zones, S.constraints)
    timings["constraints_s"] = round(time.time() - t0, 1)

    # ── run folder ───────────────────────────────────────────────────────────
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{stamp}_{hashlib.sha1(json.dumps(raw, sort_keys=True).encode()).hexdigest()[:6]}"
    out = Path(out_root).expanduser() / run_id
    out.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(settings_path, out / "identity.yaml")
    if identities and identities.get("holdout_by"):
        with open(out / "identity.yaml", "a", encoding="utf-8") as f:
            f.write(f"\n# this run: --holdout-by {identities['holdout_by']}\n")
    if not use_pen_filter:
        with open(out / "identity.yaml", "a", encoding="utf-8") as f:
            f.write("\n# this run: --no-pen-filter (pen_filter not applied)\n")

    T[["key", "session_id", "temp_id", "camera", "t_start", "t_end", "duration_s", "n_rows",
       "eff_frames", "size_median", "chain", "chain_pos", "noise", "pen", "zone_share"]] \
        .to_parquet(out / "tracks.parquet", index=False)

    part2 = None
    if identities is not None:
        t0 = time.time()
        gl = load_group_list(identities.get("group_list"))
        if gl is None:
            log("WARNING: no group list — cow ids are not checked against the group, "
                "and collar matching scores every collar")
        L = label_table(load_label_rows(identities.get("labels")), T, gl, S.labels)
        log(f"labels: {len(L)} labelled tracks, " + ", ".join(
            f"{v} {k}" for k, v in L.status.value_counts().items()))
        collar = None
        if S.collar.enabled and not identities.get("no_collar"):
            days = sorted({day_of(v) for v in ch.loc[~ch.noise & (ch.duration_s >= S.collar.min_chain_s),
                                                      "t_start"]})
            collar = load_collar(days, collar_params(S).signal, identities.get("collar_dir"))
            if collar is None:
                log("collar: no collar data for these days — no collar anchors")
            else:
                log(f"collar: {len(collar):,} rows, {collar.AnimalId.nunique()} animals")
        timings["identity_inputs_s"] = round(time.time() - t0, 1)
        part2 = solve_part2(T, ch, C, X, P, emb, slots, S, L, gl, collar, out, timings)
    _write_chains(ch, out / "chains.parquet")
    Ck = C.assign(key_a=T.key.to_numpy()[C.a.to_numpy()], key_b=T.key.to_numpy()[C.b.to_numpy()])
    Ck.to_parquet(out / "stitch_candidates.parquet", index=False)
    P.to_parquet(out / "same_camera_pairs.parquet", index=False)

    linked = Ck[Ck.decision == "linked"]
    audit = linked.sample(min(30, len(linked)), random_state=0) if len(linked) else linked
    if len(audit):
        a = T.loc[audit.a.to_numpy()]
        b = T.loc[audit.b.to_numpy()]
        pd.DataFrame({
            "session_a": a.session_id.to_numpy(), "temp_id_a": a.temp_id.to_numpy(),
            "session_b": b.session_id.to_numpy(), "temp_id_b": b.temp_id.to_numpy(),
            "end_a": [datetime(1970, 1, 1) + timedelta(seconds=float(v)) for v in a.t_end],
            "tier": audit.tier.to_numpy(), "gap_s": audit.gap.round(1).to_numpy(),
            "dist_box": audit.dist.round(2).to_numpy(), "cos": audit.cos.round(3).to_numpy(),
            "verdict": "",
        }).to_csv(out / "audit_stitches.csv", index=False)

    live = ch[~ch.noise]
    secs = X.assign(chain=T.chain.to_numpy()[X.track.to_numpy()])
    secs_live = secs[~T.noise.to_numpy()[X.track.to_numpy()]]
    dur = live.duration_s
    seen_in = lambda th: float(secs_live.chain.map(dur).ge(th).mean()) if len(secs_live) else 0.0  # noqa: E731
    dec = Ck.groupby(["tier", "decision"]).size()
    info = {
        "run_id": run_id, "created": datetime.now().isoformat(timespec="seconds"),
        "part": 2 if part2 is not None else 1,
        "settings_file": str(settings_path),
        "sessions": [{"session_id": sid, "camera": inf["session"]["camera_id"],
                      "start": inf["session"]["start_dt"], "end": inf["session"]["end_dt"],
                      "summary_created": inf["created"]} for sid, _, inf in sessions],
        "funnel": {
            "raw_tracks": int(len(T)),
            "track_seconds": int(len(X)),
            "stitch_links": int(len(linked)),
            "chains": int(len(ch)),
            "excluded_tracks": int((T.pen != "").sum()),
            "excluded_track_seconds_share": round(float(
                (T.pen.to_numpy()[X.track.to_numpy()] != "").mean()) if len(X) else 0.0, 4),
            "noise_chains": int(ch.noise_only.sum()),
            "noise_track_seconds_share": round(float(1 - len(secs_live) / max(len(X), 1)) - (float(
                (T.pen.to_numpy()[X.track.to_numpy()] != "").mean()) if len(X) else 0.0), 4),
            "chains_kept": int(len(live)),
            "raw_tracks_per_kept_chain": round(float((~T.noise).sum() / max(len(live), 1)), 3),
        },
        "pen_filter": {"on": bool(use_pen_filter), "by_camera": pen_stats},
        "stitching": {f"{t}/{d}": int(n) for (t, d), n in dec.items()},
        "chains": {
            "duration_s": _q(dur), "n_tracks": _q(live.n_tracks),
            "track_seconds_in_chains_ge_1min": round(seen_in(60), 4),
            "track_seconds_in_chains_ge_10min": round(seen_in(600), 4),
            "track_seconds_in_chains_ge_1h": round(seen_in(3600), 4),
            "with_day_embedding": int((live.n_eff_day >= S.stitching.min_eff_frames_for_cos).sum()),
            "across_video_files": int((live.sessions > 1).sum()),
        },
        "chain_consistency": consistency,
        "raw_tracks": {"duration_s": _q(T.duration_s)},
        "links": {tier: {"gap_s": _q(linked.loc[linked.tier == tier, "gap"]),
                         "dist_box": _q(linked.loc[linked.tier == tier, "dist"]),
                         "cos": _q(linked.loc[linked.tier == tier, "cos"])}
                  for tier in ("short", "still")},
        "constraints": cst,
        "identities": part2,
        "timings": timings | {"total_s": round(time.time() - t_all, 1)},
    }
    (out / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    f = info["funnel"]
    log(f"stitched {f['raw_tracks']:,} raw tracks into {f['chains']:,} chains "
        f"({f['stitch_links']:,} links); {f['excluded_tracks']:,} tracks set aside by the pen filter, "
        f"{f['noise_chains']:,} noise chains "
        f"({f['noise_track_seconds_share']:.1%} of track-seconds) → {f['chains_kept']:,} chains kept")
    log(f"track-seconds in chains ≥ 10 min: {info['chains']['track_seconds_in_chains_ge_10min']:.1%}, "
        f"≥ 1 h: {info['chains']['track_seconds_in_chains_ge_1h']:.1%}")
    if part2 is not None:
        pr, hc = part2["propagation"], part2["holdout_check"]
        log(f"identities: {pr['nodes_with_cow']:,} tracks named, {pr['cow_time_share']:.1%} of kept "
            f"track-time, {pr['cows_identified']} cows; by source " + ", ".join(
                f"{k} {v:.1%}" for k, v in pr["cow_time_share_by_source"].items()))
        cl = part2["collar"]
        if cl["chains_scored"]:
            log(f"collar: {cl['chains_scored']} chains scored, {cl['accepted']} accepted; on chains with "
                f"one labelled cow: best = label {cl['labelled_best_is_label']}/{cl['labelled_chains_one_cow']}, "
                f"accepted {cl['labelled_accepted']} of which right {cl['labelled_accepted_correct']}")
        ap_ = part2["appearance"]
        if ap_.get("enabled"):
            log(f"appearance: {ap_['accepted']} of {ap_['units_compared']} units named; on held-out labels "
                f"{ap_['held_out_accepted_right']}/{ap_['held_out_accepted']} accepted right")
        st_ = cl.get("stretches") or {}
        if st_:
            log("collar stretches: " + ", ".join(f"{v} {k}" for k, v in st_["by_status"].items())
                + (f"; labelled: named cow right {st_.get('labelled_named_cow_right')}/{st_.get('labelled_named')},"
                   f" accepted right {st_.get('labelled_accepted_right')}/{st_.get('labelled_accepted')}"
                   if st_.get("labelled_one_cow") else ""))
        if hc.get("n"):
            log(f"held-out labels (by {hc['holdout_by']}): {hc['n']} — right {hc['right']}, wrong {hc['wrong']}, "
                f"none {hc['none']} (precision {hc['precision']}, coverage {hc['coverage']}"
                + (f", false-name rate {hc['false_name_rate']}" if hc['holdout_by'] == 'cow' else "") + ")")
    log(f"run folder: {out}  ({info['timings']['total_s']} s)")
    return out


def upload_run(out: Path) -> bool:
    import drive_manager as dmod
    r = subprocess.run(["rclone", "copy", str(out), f"{dmod.DRIVE_ROOT}/identity/runs/{out.name}"],
                       capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        log(f"WARNING: upload failed: {(r.stderr or '').strip()[-300:]}")
        return False
    log(f"uploaded to identity/runs/{out.name}/")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", nargs="+", metavar="YYYY-MM-DD", help="only sessions on these days")
    ap.add_argument("--summaries", default=str(DEFAULT_SUMMARIES),
                    help="folder of <sid>/summary/ folders (default %(default)s)")
    ap.add_argument("--sync", action="store_true", help="first copy new summaries from Drive")
    ap.add_argument("--settings", default=str(DEFAULT_CONFIG), help="identity.yaml (default %(default)s)")
    ap.add_argument("--out", default=str(DEFAULT_RUNS), help="runs folder (default %(default)s)")
    ap.add_argument("--upload", action="store_true", help="copy the run folder to Drive")
    ap.add_argument("--params", default=None, help="params.yaml (camera topology, collar matcher)")
    ap.add_argument("--stitch-only", action="store_true",
                    help="part 1 only: no labels, collar matching or propagation")
    ap.add_argument("--labels", default=None, metavar="DIR",
                    help="hand labels from a local folder of <session_id>.csv (default: Drive)")
    ap.add_argument("--group-list", default=None, metavar="FILE",
                    help="daily group list CSV, or a folder of them (default: Drive)")
    ap.add_argument("--collar-dir", default=None, metavar="DIR",
                    help="collar CSVs (behavior_data_*.csv / kinetic_data_*.csv) from a local folder "
                         "(default: Drive, via drive_manager's day cache)")
    ap.add_argument("--no-collar", action="store_true", help="skip collar matching")
    ap.add_argument("--no-pen-filter", action="store_true",
                    help="keep tracks in the exclusion zones and tiny boxes (to compare)")
    ap.add_argument("--holdout-by", choices=["track", "cow"], default=None,
                    help="held-out labels by track or by whole cow (overrides labels.holdout_by)")
    args = ap.parse_args()
    config.init(args.params)
    root = Path(args.summaries).expanduser()
    if args.sync and not sync_summaries(root):
        return 1
    sessions = find_sessions(root, args.days)
    if not sessions:
        log(f"no session summaries in {root}" + (f" for {args.days}" if args.days else "")
            + " — run with --sync, or summarize_session.py first")
        return 1
    ident = None if args.stitch_only else {"labels": args.labels, "group_list": args.group_list,
                                           "collar_dir": args.collar_dir, "no_collar": args.no_collar,
                                           "holdout_by": args.holdout_by}
    out = run(sessions, Path(args.settings), Path(args.out), ident, use_pen_filter=not args.no_pen_filter)
    if args.upload:
        upload_run(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
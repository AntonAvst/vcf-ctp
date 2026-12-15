#!/usr/bin/env python3
"""
solve_identities.py — the identity solve over all session summaries.

Works only on what summarize_session.py wrote (outputs/<sid>/summary/, a few
MB per session), never on the raw per-frame data, so a run over every session
takes minutes and can be repeated freely while settings are tuned.

PART 1 (this file, so far) — the track graph, no identities yet:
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
PART 2 (next) — anchors (hand labels, collar matches) and propagation.

Each run writes a folder (default ~/thesis_workspace/identity/runs/<run_id>/):
  tracks.parquet            every raw track: its chain, position in it
  chains.parquet            one row per stitched chain: camera, time span, size,
                            noise flag, embedding per camera mode
  stitch_candidates.parquet every candidate link and what was decided (linked,
                            ambiguous, rival_better, taken, appearance_veto,
                            no_appearance)
  same_camera_pairs.parquet chain pairs seen together on one camera: shared
                            seconds, box overlap, duplicate or not
  audit_stitches.csv        random accepted links to check by eye in display_tracks.py
  identity.yaml             the settings used
  run.json                  inputs, counts at every step, constraint statistics, timings

Usage (from scripts/):
    python3 solve_identities.py --sync                      # fetch new summaries from Drive, all days
    python3 solve_identities.py --days 2026-06-30           # one day, summaries already fetched
    python3 solve_identities.py --summaries ~/summaries     # summaries from a local folder
    python3 solve_identities.py --upload                    # also copy the run folder to Drive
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
    "noise_filter": ["min_duration_s", "min_rows"],
    "constraints": ["same_camera_max_overlap_s", "duplicate_iou", "duplicate_share",
                    "max_speed_body_per_s", "max_speed_base", "camera_clock_tolerance_s",
                    "min_zone_share", "transit_s"],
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
    (day / night matrices + effective frames), per-second rows."""
    T, E, X = [], [], []
    for sid, d, info in sessions:
        cam = info["session"]["camera_id"]
        s = pd.read_parquet(d / "track_summary.parquet")
        s["camera"] = cam
        T.append(s)
        e = pd.read_parquet(d / "track_embeds.parquet", filters=[("kind", "=", "track")])
        e["session_id"] = sid
        E.append(e)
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
    return T, emb, X[["track", "camera", "t", "cx", "cy", "w", "h"]]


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
        "first_key": g.apply(lambda d: d.sort_values("t_start").key.iloc[0]),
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


def run(sessions, settings_path: Path, out_root: Path) -> Path:
    S, raw = load_settings(settings_path)
    t_all = time.time()
    timings = {}

    t0 = time.time()
    T, emb, X = load_inputs(sessions)
    timings["load_s"] = round(time.time() - t0, 1)
    log(f"{len(sessions)} sessions, {len(T):,} raw tracks, {len(X):,} track-seconds")

    t0 = time.time()
    C = choose_links(stitch_candidates(T, emb, S.stitching), T, S.stitching)
    T["chain"], T["chain_pos"] = build_chains(T, C)
    timings["stitch_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    ch = chain_table(T, emb, X, S.noise_filter)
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

    T[["key", "session_id", "temp_id", "camera", "t_start", "t_end", "duration_s", "n_rows",
       "eff_frames", "chain", "chain_pos", "noise"]].to_parquet(out / "tracks.parquet", index=False)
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
        "part": 1,
        "settings_file": str(settings_path),
        "sessions": [{"session_id": sid, "camera": inf["session"]["camera_id"],
                      "start": inf["session"]["start_dt"], "end": inf["session"]["end_dt"],
                      "summary_created": inf["created"]} for sid, _, inf in sessions],
        "funnel": {
            "raw_tracks": int(len(T)),
            "track_seconds": int(len(X)),
            "stitch_links": int(len(linked)),
            "chains": int(len(ch)),
            "noise_chains": int(ch.noise.sum()),
            "noise_track_seconds_share": round(float(1 - len(secs_live) / max(len(X), 1)), 4),
            "chains_kept": int(len(live)),
            "raw_tracks_per_kept_chain": round(float((~T.noise).sum() / max(len(live), 1)), 3),
        },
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
        "timings": timings | {"total_s": round(time.time() - t_all, 1)},
    }
    (out / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
    f = info["funnel"]
    log(f"stitched {f['raw_tracks']:,} raw tracks into {f['chains']:,} chains "
        f"({f['stitch_links']:,} links); {f['noise_chains']:,} noise chains "
        f"({f['noise_track_seconds_share']:.1%} of track-seconds) → {f['chains_kept']:,} chains kept")
    log(f"track-seconds in chains ≥ 10 min: {info['chains']['track_seconds_in_chains_ge_10min']:.1%}, "
        f"≥ 1 h: {info['chains']['track_seconds_in_chains_ge_1h']:.1%}")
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
    ap.add_argument("--params", default=None, help="params.yaml (camera topology)")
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
    out = run(sessions, Path(args.settings), Path(args.out))
    if args.upload:
        upload_run(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())

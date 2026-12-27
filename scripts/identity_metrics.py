#!/usr/bin/env python3
"""
identity_metrics.py — thesis numbers and figures for one identity solve run.

Reads only a run folder written by solve_identities.py (no summaries, no
collars), so it takes seconds and can be pointed at any run, old or new.

1. HELD-OUT LABEL TEST (the labels the solve never used as anchors)
   - precision and coverage, with 95% intervals (Wilson; and a bootstrap over
     cows, because one cow's tracks are not independent)
   - by anchor source (label spread, appearance, collar), by camera
   - against time from the nearest hand label of the same cow on the same
     camera: how far a name carries before it is lost or goes wrong
   - against the spread's own reach (time from the anchor that named it)
   - precision / coverage if names below a confidence were dropped
   - held-out track-time named right / wrong / not named
   - every wrong name traced back along the links it came by to its anchor;
     the link that carried the wrong cow is the one between the last labelled
     unit that still agrees with the anchor and the first that doesn't
2. LINK ERROR RATE (replaces checking audit_stitches.csv by eye)
   - every link the spread may follow (stitch_short, stitch_still, reconnect,
     cross_camera) whose two units are both hand-labelled: right when the
     labels agree, wrong when they don't; by kind, crowded or not, gap,
     distance and appearance
   - the weight each kind would have if it equalled its measured share of
     right links, next to identity.yaml's weight
   - stitch candidates the solve turned down (ambiguous, rival_better, taken,
     appearance_veto, no_appearance) with both tracks labelled: how often
     they would have been right
   - chain purity: chains holding two or more labelled units, and how many
     mix cows
3. WHAT IF (--what-if): this run's names re-scored with stricter link settings
   (lower weights, a huddle factor, a min_conf, a longest reconnect jump),
   without re-running the solve — to choose settings before a real re-run.
   Caveat for the thesis: labels are not a random sample of links. The
   labeller chose long tracks and labelled both sides of swaps she noticed,
   so wrong links are probably over-represented here.

Writes <run>/metrics/:
  metrics.json                 every number above
  holdout_detail.parquet       held-out labels with time to the nearest label, track-time
  wrong_names.csv              each wrong held-out name: path back to the anchor, blamed link
  link_check.parquet           labelled links with right / wrong
  rejected_check.parquet       turned-down stitch candidates with both tracks labelled
  chain_purity.parquet         chains with ≥ 2 labelled units
  holdout_by_label_distance.png, link_error_by_kind.png, precision_vs_confidence.png

Usage (from scripts/):
    python3 identity_metrics.py                       # newest run in ~/thesis_workspace/identity/runs
    python3 identity_metrics.py 20261223_231557_23f049
    python3 identity_metrics.py /path/to/run_folder
    python3 identity_metrics.py RUN_ID --from-drive   # copy the run from Drive first (identity/runs/)
    python3 identity_metrics.py RUN_ID --upload       # copy metrics/ back next to the run on Drive
    python3 identity_metrics.py RUN_A --compare RUN_B # key numbers of two runs side by side
    python3 identity_metrics.py RUN --what-if "reconnect_max_dist=2" --what-if "stitch_weight_short=0.9"
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

DEFAULT_RUNS = Path("~/thesis_workspace/identity/runs").expanduser()
LINK_KINDS = ["stitch_short", "stitch_still", "reconnect", "cross_camera"]
WEIGHT_KEYS = {"stitch_short": "stitch_weight_short", "stitch_still": "stitch_weight_still",
               "reconnect": "reconnect_weight", "cross_camera": "cross_weight"}
# time from the nearest hand label of the same cow, same camera
DIST_BINS = [-1, 60, 300, 1800, 7200, np.inf]
DIST_NAMES = ["≤ 1 min", "1–5 min", "5–30 min", "30 min–2 h", "> 2 h"]
REACH_BINS = [-1, 0, 60, 300, 1800, np.inf]
REACH_NAMES = ["on the anchor", "≤ 1 min", "1–5 min", "5–30 min", "> 30 min"]
CONF_STEPS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0]
BOOT = 2000

# colours (default validated palette, light): slot 1 blue, slot 2 orange, neutral grey
C_RIGHT, C_WRONG, C_NONE = "#257de0", "#f47230", "#c8c8c8"
C_TEXT, C_TEXT2, C_GRID = "#191919", "#666666", "#e6e6e6"


def log(msg: str) -> None:
    print(f"[metrics] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Small statistics helpers
# ─────────────────────────────────────────────────────────────────────────────

def wilson(k: int, n: int, z: float = 1.96) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0.0, c - h), 3), round(min(1.0, c + h), 3)


def outcome_summary(d: pd.DataFrame) -> dict:
    """right / wrong / none counts, precision and coverage with Wilson intervals."""
    r, w = int((d.outcome == "right").sum()), int((d.outcome == "wrong").sum())
    n = int(len(d))
    out = {"n": n, "right": r, "wrong": w, "none": n - r - w,
           "precision": round(r / (r + w), 3) if r + w else None,
           "precision_ci": list(wilson(r, r + w)),
           "coverage": round((r + w) / n, 3) if n else None,
           "coverage_ci": list(wilson(r + w, n))}
    return out


def cow_bootstrap(d: pd.DataFrame, seed: int = 0) -> dict:
    """95% interval of precision and coverage resampling whole cows."""
    if d.empty:
        return {}
    rng = np.random.default_rng(seed)
    g = d.groupby("cow_id").outcome.agg(right=lambda s: (s == "right").sum(),
                                        wrong=lambda s: (s == "wrong").sum(), n="size")
    R, W, N = g.right.to_numpy(), g.wrong.to_numpy(), g.n.to_numpy()
    idx = rng.integers(0, len(g), size=(BOOT, len(g)))
    r, w, n = R[idx].sum(1), W[idx].sum(1), N[idx].sum(1)
    prec = np.where(r + w > 0, r / np.maximum(r + w, 1), np.nan)
    cov = (r + w) / n
    q = lambda x: [round(float(np.nanquantile(x, 0.025)), 3), round(float(np.nanquantile(x, 0.975)), 3)]  # noqa: E731
    return {"cows": int(len(g)), "precision_ci": q(prec), "coverage_ci": q(cov)}


def link_summary(d: pd.DataFrame) -> dict:
    n, w = int(len(d)), int((d.verdict == "wrong").sum())
    return {"n": n, "wrong": w, "error_rate": round(w / n, 3) if n else None,
            "error_ci": list(wilson(w, n))}


# ─────────────────────────────────────────────────────────────────────────────
# Loading
# ─────────────────────────────────────────────────────────────────────────────

def resolve_run(arg: str | None, runs_root: Path) -> Path:
    if arg:
        p = Path(arg).expanduser()
        if p.is_dir():
            return p
        p = runs_root / arg
        if p.is_dir():
            return p
        raise SystemExit(f"no run folder {arg} (looked in {runs_root}; --from-drive to fetch it)")
    runs = sorted(d for d in runs_root.glob("*") if (d / "run.json").exists()) if runs_root.is_dir() else []
    if not runs:
        raise SystemExit(f"no runs in {runs_root}")
    return runs[-1]


def fetch_from_drive(run_id: str, runs_root: Path) -> Path:
    """Copy a run folder from Drive (identity/runs/<run_id>), without chains.parquet
    (large, not needed here)."""
    import drive_manager as dmod
    dest = runs_root / run_id
    dest.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["rclone", "copy", f"{dmod.DRIVE_ROOT}/identity/runs/{run_id}", str(dest),
                        "--exclude", "chains.parquet"], capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise SystemExit(f"could not copy the run from Drive: {(r.stderr or '').strip()[-300:]}")
    log(f"copied identity/runs/{run_id} → {dest}")
    return dest


def upload_metrics(run: Path) -> None:
    import drive_manager as dmod
    r = subprocess.run(["rclone", "copy", str(run / "metrics"),
                        f"{dmod.DRIVE_ROOT}/identity/runs/{run.name}/metrics"],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        log(f"WARNING: upload failed: {(r.stderr or '').strip()[-300:]}")
    else:
        log(f"uploaded to identity/runs/{run.name}/metrics/")


def load_run(run: Path) -> dict:
    need = ["run.json", "tracks.parquet", "labels.parquet", "identity_assignments.parquet",
            "propagation_links.parquet", "stitch_candidates.parquet"]
    missing = [f for f in need if not (run / f).exists()]
    if missing:
        raise SystemExit(f"{run.name}: missing {', '.join(missing)} — a part-2 run is needed "
                         "(solve_identities.py without --stitch-only)")
    R = {"info": json.loads((run / "run.json").read_text(encoding="utf-8"))}
    for f in need[1:] + ["holdout_check.parquet"]:
        p = run / f
        R[f.split(".")[0]] = pd.read_parquet(p) if p.exists() else pd.DataFrame()
    y = run / "identity.yaml"
    R["settings"] = yaml.safe_load(y.read_text(encoding="utf-8")) if y.exists() else {}
    return R


# ─────────────────────────────────────────────────────────────────────────────
# Labels on units
# ─────────────────────────────────────────────────────────────────────────────

def label_nodes(L: pd.DataFrame, A: pd.DataFrame) -> pd.DataFrame:
    """The unit (node) each usable label names: the side of the track holding the
    labelled frame (a switched track has two units). Labels on tracks the solve
    did not keep (noise, pen filter, session not loaded) have no unit."""
    L = L[L.status.isin(["anchor", "held_out"])].copy()
    nodes = A[["node", "key", "t0", "t1", "camera", "chain"]]
    m = L.merge(nodes, on="key", how="inner")
    m["inside"] = (m.t_label >= m.t0 - 1e-6) & (m.t_label <= m.t1 + 1e-6)
    m["off"] = np.where(m.inside, 0.0, np.minimum((m.t_label - m.t0).abs(), (m.t_label - m.t1).abs()))
    m = m.sort_values(["key", "off"]).drop_duplicates("key")
    return m[["node", "key", "cow_id", "status", "t_label", "camera", "chain"]].reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Held-out test
# ─────────────────────────────────────────────────────────────────────────────

def nearest_label_gaps(H: pd.DataFrame, LN: pd.DataFrame) -> pd.DataFrame:
    """Per held-out label: time to the nearest anchor label of the same cow on the
    same camera (dt_same_cow_s; inf if none that day), and to the nearest anchor
    label of any cow on the same camera (dt_any_label_s)."""
    anc = LN[LN.status == "anchor"]
    same, anyc = [], []
    for r in H.itertuples():
        a = anc[anc.camera == r.camera]
        s = a[a.cow_id == r.cow_id]
        same.append(float(np.abs(s.t_label - r.t_label).min()) if len(s) else np.inf)
        anyc.append(float(np.abs(a.t_label - r.t_label).min()) if len(a) else np.inf)
    return H.assign(dt_same_cow_s=same, dt_any_label_s=anyc)


def trace_path(node: int, A: pd.DataFrame, key_nodes: dict, adj: dict) -> list[tuple[int, str]]:
    """From a unit back to its anchor along from_key: [(node, kind of the link into it)],
    the anchor first."""
    via = A.via.to_numpy()
    fk = A.from_key.to_numpy()
    path, cur, seen = [], int(node), set()
    while cur not in seen and len(seen) < 500:
        seen.add(cur)
        path.append((cur, via[cur]))
        if via[cur] == "anchor" or not isinstance(fk[cur], str):
            break
        cands = key_nodes.get(fk[cur], [])
        nxt = [c for c in cands if (c, via[cur]) in adj.get(cur, set())]
        if not (nxt or cands):
            break
        cur = (nxt or cands)[0]
    return path[::-1]


def wrong_name_paths(H: pd.DataFrame, A: pd.DataFrame, E: pd.DataFrame, LN: pd.DataFrame) -> pd.DataFrame:
    """Each wrong held-out name traced back to its anchor. The blamed links lie
    between the last labelled unit on the path that agrees with the anchor's cow
    and the first labelled unit that doesn't (the held-out unit itself, if no
    other labelled unit is on the way)."""
    key_nodes = A.groupby("key").node.apply(list).to_dict()
    adj: dict[int, set] = {}
    for a, b, k in zip(E.a_node.astype(int), E.b_node.astype(int), E.kind):
        adj.setdefault(a, set()).add((b, k))
        adj.setdefault(b, set()).add((a, k))
    lab = dict(zip(LN.node, LN.cow_id))
    rows = []
    for r in H[H.outcome == "wrong"].itertuples():
        path = trace_path(int(r.node), A, key_nodes, adj)
        cow = A.cow_id.iat[path[0][0]]
        labels = [lab.get(n) for n, _ in path]
        labels[-1] = r.cow_id                     # the held-out label itself
        last_ok, first_bad = 0, len(path) - 1
        for i, l in enumerate(labels):
            if l is None:
                continue
            if l == cow:
                last_ok = i
            else:
                first_bad = i
                break
        blamed = path[last_ok + 1:first_bad + 1]
        rows.append({
            "key": r.key, "camera": r.camera, "label_cow": int(r.cow_id), "named_cow": int(r.assigned),
            "source": r.anchor_source, "confidence": r.confidence, "reach_s": r.reach_s,
            "anchor_key": A.key.iat[path[0][0]], "links_on_path": len(path) - 1,
            "kinds_on_path": ",".join(k for _, k in path[1:]),
            "labelled_on_path": sum(l is not None for l in labels[1:-1]),
            "blamed_kinds": ",".join(k for _, k in blamed) if blamed else
                            ("appearance_anchor" if r.anchor_source == "appearance" else
                             "collar_anchor" if r.anchor_source == "collar" else "anchor"),
            "blamed_links": len(blamed),
            "blamed_keys": " → ".join(A.key.iat[n] for n, _ in path[max(last_ok, 0):first_bad + 1]),
        })
    return pd.DataFrame(rows)


def holdout_metrics(R: dict, LN: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    H, A, T = R["holdout_check"], R["identity_assignments"], R["tracks"]
    if H.empty:
        return {"n": 0}, H, pd.DataFrame()
    H = H.copy()
    H["camera"] = A.camera.to_numpy()[H.node.astype(int)]
    H["unit_s"] = A.duration_s.to_numpy()[H.node.astype(int)]
    H["track_s"] = T.duration_s.to_numpy()[H.track.astype(int)]
    H = nearest_label_gaps(H, LN)
    by = H.attrs.get("holdout_by") or R["info"].get("identities", {}).get("holdout_check", {}).get("holdout_by")

    out = outcome_summary(H)
    out["holdout_by"] = by
    out["held_out_cows"] = int(H.cow_id.nunique())
    out["cow_bootstrap"] = cow_bootstrap(H)
    if by == "cow":
        out["false_name_rate"] = round(out["wrong"] / out["n"], 3) if out["n"] else None
    named = H[H.outcome != "none"]
    out["by_source"] = {s: outcome_summary(d) for s, d in named.groupby("anchor_source")}
    out["by_camera"] = {c: outcome_summary(d) for c, d in H.groupby("camera")}
    fin = H[np.isfinite(H.dt_same_cow_s)]
    db = pd.cut(fin.dt_same_cow_s, DIST_BINS, labels=DIST_NAMES)
    out["by_time_to_same_cow_label"] = {str(k): outcome_summary(d) for k, d in fin.groupby(db, observed=False)}
    out["by_time_to_same_cow_label"]["no label of the cow on this camera"] = \
        outcome_summary(H[np.isinf(H.dt_same_cow_s)])
    rb = pd.cut(named.reach_s, REACH_BINS, labels=REACH_NAMES)
    out["named_by_reach"] = {str(k): outcome_summary(d) for k, d in named.groupby(rb, observed=True)}

    sweep = []
    for th in CONF_STEPS:
        d = H.assign(outcome=np.where((H.outcome != "none") & (H.confidence.fillna(0) >= th - 1e-9),
                                      H.outcome, "none"))
        s = outcome_summary(d)
        sweep.append({"min_conf": th, "right": s["right"], "wrong": s["wrong"],
                      "precision": s["precision"], "coverage": s["coverage"]})
    out["confidence_sweep"] = sweep

    tot = float(H.unit_s.sum())
    out["track_time"] = {k: round(float(H.loc[H.outcome == k, "unit_s"].sum()) / tot, 3) if tot else None
                         for k in ("right", "wrong", "none")}
    out["track_time"]["held_out_hours"] = round(tot / 3600, 2)
    for k in ("right", "wrong", "none"):
        out["track_time"][f"median_track_s_{k}"] = (round(float(H.loc[H.outcome == k, "unit_s"].median()), 1)
                                                    if (H.outcome == k).any() else None)

    W = wrong_name_paths(H, A, R["propagation_links"], LN)
    if len(W):
        kinds = W.blamed_kinds.str.split(",").explode()
        out["wrong_names"] = {"n": int(len(W)),
                              "came_from_anchor": {k: int(v) for k, v in W.source.value_counts().items()},
                              "links_on_unchecked_stretch": {k: int(v) for k, v in kinds.value_counts().items()},
                              "note": "links between the last labelled unit agreeing with the anchor and the "
                                      "first disagreeing one: one of them carried the wrong cow"}
    return out, H, W


# ─────────────────────────────────────────────────────────────────────────────
# 2. Link error rate
# ─────────────────────────────────────────────────────────────────────────────

def link_metrics(R: dict, LN: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    E, C, A = R["propagation_links"], R["stitch_candidates"], R["identity_assignments"]
    lab = pd.Series(LN.cow_id.to_numpy(), index=LN.node.to_numpy())
    E = E.copy()
    E["cow_a"] = lab.reindex(E.a_node.astype(int)).to_numpy()
    E["cow_b"] = lab.reindex(E.b_node.astype(int)).to_numpy()
    K = E[E.cow_a.notna() & E.cow_b.notna()].copy()
    K["verdict"] = np.where(K.cow_a == K.cow_b, "right", "wrong")
    K["held_out_end"] = K.a_node.isin(LN.node[LN.status == "held_out"]) | \
        K.b_node.isin(LN.node[LN.status == "held_out"])

    prop = R["settings"].get("propagation", {})
    factor = R["settings"].get("huddle", {}).get("factor", 1.0)
    min_conf = prop.get("min_conf", 0.0)
    out = {"links_total": {k: int(v) for k, v in E.kind.value_counts().items()},
           "labelled_links": int(len(K)), "by_kind": {}}
    for kind in LINK_KINDS:
        d = K[K.kind == kind]
        s = link_summary(d)
        n_all = int((E.kind == kind).sum())
        s["links_total"] = n_all
        s["share_labelled"] = round(len(d) / n_all, 4) if n_all else None
        s["expected_wrong_links"] = round(s["error_rate"] * n_all) if s["error_rate"] is not None else None
        s["crowded"] = link_summary(d[d.crowded.astype(bool)])
        s["not_crowded"] = link_summary(d[~d.crowded.astype(bool)])
        cur = prop.get(WEIGHT_KEYS[kind])
        s["weight_now"] = cur
        s["weight_now_crowded"] = round(cur * factor, 3) if cur is not None else None
        s["followed_when_crowded"] = bool(cur is not None and cur * factor >= min_conf)
        # a link's weight should be the chance it joins one cow: measure it on the links the
        # spread can follow (crowded ones only if crowded weight ≥ min_conf), Laplace-smoothed
        f = d if s["followed_when_crowded"] else d[~d.crowded.astype(bool)]
        if len(f):
            nr = int((f.verdict == "right").sum())
            s["weight_measured"] = round((nr + 1) / (len(f) + 2), 3)
            lo, hi = wilson(nr, len(f))
            s["weight_measured_ci"] = [lo, hi]
            s["advice"] = "lower the weight" if cur is not None and hi < cur else "keep"
        out["by_kind"][kind] = s

    # stitch links in more detail
    st = K[K.kind.str.startswith("stitch")]
    if len(st):
        out["stitch_by_gap"] = {str(k): link_summary(d) for k, d in st.groupby(
            pd.cut(st.gap_s, [-np.inf, 1, 5, 15, 60, np.inf],
                   labels=["≤ 1 s", "1–5 s", "5–15 s", "15–60 s", "> 60 s"]), observed=True)}
        out["stitch_by_dist"] = {str(k): link_summary(d) for k, d in st.groupby(
            pd.cut(st.dist, [-np.inf, 0.05, 0.1, 0.25, np.inf],
                   labels=["≤ 0.05 box", "0.05–0.1", "0.1–0.25", "> 0.25"]), observed=True)}
        cosb = pd.cut(st.cos, [-np.inf, 0.85, 0.9, 0.95, np.inf], labels=["< 0.85", "0.85–0.9", "0.9–0.95", "≥ 0.95"])
        out["stitch_by_cos"] = {str(k): link_summary(d) for k, d in st.groupby(cosb, observed=True)}
        out["stitch_by_cos"]["no embedding"] = link_summary(st[st.cos.isna()])
    out["by_camera"] = {c: link_summary(d) for c, d in K.groupby(A.camera.to_numpy()[K.a_node.astype(int)])}
    out["note"] = ("labels are not a random sample: long tracks were labelled first and both sides "
                   "of noticed swaps were labelled, so the error rates are likely upper estimates")

    # candidates the solve turned down, labelled on both tracks (track level, switch sides ignored)
    tl = LN.drop_duplicates("key").set_index("key").cow_id
    Cr = C[C.decision != "linked"].copy()
    Cr["cow_a"], Cr["cow_b"] = tl.reindex(Cr.key_a).to_numpy(), tl.reindex(Cr.key_b).to_numpy()
    Cr = Cr[Cr.cow_a.notna() & Cr.cow_b.notna()]
    Cr["verdict"] = np.where(Cr.cow_a == Cr.cow_b, "right", "wrong")
    out["turned_down_candidates"] = {
        f"{t}/{dcs}": {"n": int(len(d)), "would_be_right": int((d.verdict == "right").sum())}
        for (t, dcs), d in Cr.groupby(["tier", "decision"])}

    # chain purity: chains with ≥ 2 labelled units
    g = LN.groupby("chain")
    P = pd.DataFrame({"labelled_units": g.size(), "cows": g.cow_id.nunique(),
                      "labels": g.cow_id.apply(lambda s: ",".join(map(str, s)))})
    P = P[P.labelled_units >= 2]
    ch_dur = A.groupby("chain").duration_s.sum()
    P["duration_s"] = ch_dur.reindex(P.index).to_numpy()
    P["mixed"] = P.cows > 1
    out["chain_purity"] = {"chains_with_2plus_labels": int(len(P)), "mixed": int(P.mixed.sum()),
                           "mixed_share": round(float(P.mixed.mean()), 3) if len(P) else None,
                           "mixed_ci": list(wilson(int(P.mixed.sum()), int(len(P)))),
                           "mixed_time_share": round(float(P.loc[P.mixed, "duration_s"].sum()
                                                           / max(P.duration_s.sum(), 1e-9)), 3)}
    return out, K, Cr, P.reset_index()


# ─────────────────────────────────────────────────────────────────────────────
# 3. What if: stricter link settings, re-scored on this run's names
# ─────────────────────────────────────────────────────────────────────────────

WHATIF_KEYS = ["stitch_weight_short", "stitch_weight_still", "reconnect_weight", "cross_weight",
               "factor", "min_conf", "reconnect_max_dist"]


def parse_what_if(text: str) -> dict:
    out = {}
    for part in text.split(","):
        k, _, v = part.strip().partition("=")
        if k not in WHATIF_KEYS:
            raise SystemExit(f"--what-if: unknown setting {k!r} (one of {', '.join(WHATIF_KEYS)})")
        out[k] = float(v)
    return out


def what_if(R: dict, H: pd.DataFrame, changes: dict) -> dict:
    """Re-score this run's names with stricter link settings, without re-running the
    solve: each spread name's confidence is recomputed along the path it came by
    (anchor confidence × the new weights, × huddle factor on crowded links); a name
    falling below min_conf is dropped, and so is everything spread on from it.
    reconnect_max_dist drops reconnect links longer than that many box sizes.
    Only makes settings stricter: names the solve never reached, and a cow that
    might win a unit once a rival's name is dropped, are not modelled."""
    A, E, S = R["identity_assignments"], R["propagation_links"], R["settings"]
    prop, factor = S.get("propagation", {}), S.get("huddle", {}).get("factor", 1.0)
    w = {k: prop.get(WEIGHT_KEYS[k], 1.0) for k in LINK_KINDS}
    for kind, key in WEIGHT_KEYS.items():
        if key in changes:
            w[kind] = changes[key]
    factor = changes.get("factor", factor)
    min_conf = changes.get("min_conf", prop.get("min_conf", 0.0))
    max_d = changes.get("reconnect_max_dist", np.inf)

    edge = {}
    for a, b, k, c, d in zip(E.a_node.astype(int), E.b_node.astype(int), E.kind, E.crowded.astype(bool), E.dist):
        edge[(a, b, k)] = edge[(b, a, k)] = (c, d)
    key_nodes = A.groupby("key").node.apply(list).to_dict()
    named = A[A.cow_id.notna()].sort_values("links")
    new: dict[int, float] = {}
    unresolved = 0
    for r in named.itertuples():
        n = int(r.node)
        if r.via == "anchor":
            new[n] = float(r.confidence)
            continue
        par = [p for p in key_nodes.get(r.from_key, []) if (n, p, r.via) in edge]
        if not par:
            unresolved += 1
            new[n] = float(r.confidence)
            continue
        crowded, dist = edge[(n, par[0], r.via)]
        wt = w[r.via] * (factor if crowded else 1.0)
        if r.via == "reconnect" and pd.notna(dist) and dist > max_d:
            wt = 0.0
        c = new.get(par[0], 0.0) * wt
        new[n] = c if c >= min_conf - 1e-9 else 0.0
    kept = {n for n, c in new.items() if c > 0}

    Hn = H.assign(outcome=np.where(H.outcome.ne("none") & ~H.node.astype(int).isin(kept), "none", H.outcome))
    s = outcome_summary(Hn)
    tot = float(A.duration_s.sum())
    got = A[A.node.isin(kept)]
    return {"changes": changes, "held_out": {k: s[k] for k in ("right", "wrong", "none", "precision", "coverage")},
            "named_track_time_share": round(float(got.duration_s.sum()) / tot, 4) if tot else None,
            "units_named": int(len(kept)), "units_dropped": int(len(named) - len(kept)),
            "paths_not_resolved": unresolved}


# ─────────────────────────────────────────────────────────────────────────────
# Figures
# ─────────────────────────────────────────────────────────────────────────────

def _axes_style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=C_GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figures(hold: dict, links: dict, out: Path, run_id: str) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "text.color": C_TEXT, "axes.labelcolor": C_TEXT2})
    made = []

    # 1. held-out outcome by time to the nearest label of the same cow
    if hold.get("n"):
        d = hold["by_time_to_same_cow_label"]
        names = list(d.keys())
        names = [n if n != "no label of the cow on this camera" else "no label\nof the cow" for n in names]
        rows = list(d.values())
        fig, ax = plt.subplots(figsize=(7.6, 3.8))
        x = np.arange(len(rows))
        bottom = np.zeros(len(rows))
        for key, col, lab in (("right", C_RIGHT, "right"), ("wrong", C_WRONG, "wrong"), ("none", C_NONE, "not named")):
            v = np.array([r[key] for r in rows], float)
            ax.bar(x, v, 0.62, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=2)
            bottom += v
        for i, r in enumerate(rows):
            if r["n"]:
                p = f"{r['precision']:.0%}" if r["precision"] is not None else "–"
                ax.text(i, bottom[i] + max(bottom) * 0.02, f"n {r['n']}\nprec. {p}", ha="center",
                        va="bottom", fontsize=8, color=C_TEXT2)
        ax.set_xticks(x, names, fontsize=8.5)
        ax.set_ylim(0, max(bottom) * 1.25 if max(bottom) else 1)
        ax.set_ylabel("held-out labelled tracks")
        ax.set_xlabel("time from the nearest hand label of the same cow, same camera")
        _axes_style(ax)
        ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=3)
        ax.set_title(f"Held-out labels: named right, wrong or not, by distance to a label  ({run_id})",
                     fontsize=10, loc="left")
        fig.tight_layout()
        f = out / "holdout_by_label_distance.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        made.append(f.name)

    # 2. link error rate by kind, crowded or not, with Wilson intervals
    kinds = [k for k in LINK_KINDS if links["by_kind"].get(k, {}).get("n")]
    if kinds:
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        top = 0.3
        for i, k in enumerate(kinds):
            for j, (part, col, lab) in enumerate((("not_crowded", C_RIGHT, "not crowded"),
                                                   ("crowded", C_WRONG, "crowded"))):
                s = links["by_kind"][k][part]
                if not s["n"]:
                    continue
                y = i + (j - 0.5) * 0.36
                lo, hi = s["error_ci"]
                top = max(top, hi)
                ax.plot([lo, hi], [y, y], color=col, linewidth=2, solid_capstyle="round")
                ax.plot([s["error_rate"]], [y], "o", color=col, markersize=8, markeredgecolor="white",
                        markeredgewidth=2, label=lab if i == 0 else None)
                ax.text(hi + 0.012, y, f"{s['wrong']} of {s['n']}", va="center", fontsize=8.5, color=C_TEXT2)
        ax.set_yticks(range(len(kinds)), [k.replace("_", " ") for k in kinds])
        ax.invert_yaxis()
        ax.set_xlim(0, min(1.0, top + 0.12))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("share of labelled links joining two different cows (95% interval)")
        _axes_style(ax)
        ax.yaxis.grid(False)
        ax.xaxis.grid(True, color=C_GRID, linewidth=0.8)
        ax.legend(frameon=False, fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
        ax.set_title("Link error rate, links with both ends hand-labelled", fontsize=10, loc="left")
        fig.tight_layout()
        f = out / "link_error_by_kind.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        made.append(f.name)

    # 3. precision and coverage if lower-confidence names were dropped
    if hold.get("n"):
        sw = pd.DataFrame(hold["confidence_sweep"])
        fig, ax = plt.subplots(figsize=(6.4, 3.4))
        ax.plot(sw.min_conf, sw.precision, color=C_RIGHT, linewidth=2, marker="o", markersize=5)
        ax.plot(sw.min_conf, sw.coverage, color=C_WRONG, linewidth=2, marker="o", markersize=5)
        ax.text(sw.min_conf.iat[0] - 0.01, sw.precision.iat[0], "precision", ha="right", va="center",
                fontsize=9, color=C_TEXT)
        ax.text(sw.min_conf.iat[0] - 0.01, sw.coverage.iat[0], "coverage", ha="right", va="center",
                fontsize=9, color=C_TEXT)
        ax.axhline(0.85, color=C_TEXT2, linewidth=0.8, linestyle=(0, (3, 3)))
        ax.text(0.62, 0.83, "85% target", ha="left", va="top", fontsize=8, color=C_TEXT2)
        ax.set_xlim(sw.min_conf.iat[0] - 0.12, sw.min_conf.iat[-1] + 0.02)
        ax.set_ylim(0, 1.02)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("names kept only at confidence ≥")
        _axes_style(ax)
        ax.set_title("Held-out labels: precision and coverage by confidence cut", fontsize=10, loc="left")
        fig.tight_layout()
        f = out / "precision_vs_confidence.png"
        fig.savefig(f, dpi=150)
        plt.close(fig)
        made.append(f.name)
    return made


# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

def _pct(x) -> str:
    return "–" if x is None else f"{x:.0%}"


def _ci(c) -> str:
    return "" if not c or c[0] is None else f" [{c[0]:.0%}–{c[1]:.0%}]"


def compute(run: Path, make_figures: bool = True, what_ifs: list[dict] | None = None) -> dict:
    R = load_run(run)
    A = R["identity_assignments"]
    LN = label_nodes(R["labels"], A)
    hold, H, W = holdout_metrics(R, LN)
    links, K, Cr, P = link_metrics(R, LN)
    ident = R["info"].get("identities") or {}
    out_dir = run / "metrics"
    out_dir.mkdir(exist_ok=True)
    M = {"run_id": R["info"].get("run_id", run.name),
         "created": datetime.now().isoformat(timespec="seconds"),
         "days": sorted({s["start"][:10] for s in R["info"].get("sessions", [])}),
         "sessions": len(R["info"].get("sessions", [])),
         "labels": {"usable_on_units": int(len(LN)),
                    "anchors": int((LN.status == "anchor").sum()),
                    "held_out": int((LN.status == "held_out").sum()),
                    "cows": int(LN.cow_id.nunique()),
                    "by_status": ident.get("labels", {}).get("by_status")},
         "named_track_time_share": ident.get("propagation", {}).get("cow_time_share"),
         "named_by_source": ident.get("propagation", {}).get("cow_time_share_by_source"),
         "holdout": hold, "links": links}
    if len(H):
        M["what_if"] = [what_if(R, H, {})] + [what_if(R, H, c) for c in (what_ifs or [])]
    (out_dir / "metrics.json").write_text(json.dumps(M, indent=2, ensure_ascii=False, default=str))
    if len(H):
        H.drop(columns=[c for c in ("labelled_at",) if c in H]).to_parquet(out_dir / "holdout_detail.parquet", index=False)
    if len(W):
        W.to_csv(out_dir / "wrong_names.csv", index=False)
    K.to_parquet(out_dir / "link_check.parquet", index=False)
    Cr.to_parquet(out_dir / "rejected_check.parquet", index=False)
    P.to_parquet(out_dir / "chain_purity.parquet", index=False)
    if make_figures:
        M["figures"] = figures(hold, links, out_dir, M["run_id"])
    report(M)
    log(f"written to {out_dir}")
    return M


def report(M: dict) -> None:
    h, lk = M["holdout"], M["links"]
    log(f"run {M['run_id']}: {', '.join(M['days'])}, {M['sessions']} sessions; "
        f"{M['labels']['anchors']} anchor labels, {M['labels']['held_out']} held out, {M['labels']['cows']} cows")
    if h.get("n"):
        b = h.get("cow_bootstrap", {})
        log(f"held-out (by {h.get('holdout_by')}): {h['n']} — right {h['right']}, wrong {h['wrong']}, "
            f"none {h['none']}; precision {_pct(h['precision'])}{_ci(h['precision_ci'])}"
            f" (by cow{_ci(b.get('precision_ci'))}), coverage {_pct(h['coverage'])}{_ci(h['coverage_ci'])}")
        log("  by time to a label of the same cow: " + "; ".join(
            f"{k.split(' on ')[0]} {v['right']}/{v['wrong']}/{v['none']}" for k, v in h["by_time_to_same_cow_label"].items()
            if v["n"]) + "  (right/wrong/none)")
        log("  by source: " + ", ".join(f"{k} {v['right']}/{v['right'] + v['wrong']}" for k, v in h["by_source"].items()))
        if h.get("wrong_names"):
            wn = h["wrong_names"]
            log(f"  {wn['n']} wrong names, from " + ", ".join(f"{v} {k}" for k, v in wn["came_from_anchor"].items())
                + "; links on their unchecked stretches: "
                + ", ".join(f"{v} {k}" for k, v in wn["links_on_unchecked_stretch"].items()))
    log(f"labelled links: {lk['labelled_links']}")
    for k, s in lk["by_kind"].items():
        if s.get("n"):
            log(f"  {k}: {s['wrong']} of {s['n']} wrong ({_pct(s['error_rate'])}{_ci(s['error_ci'])}); "
                f"crowded {s['crowded']['wrong']}/{s['crowded']['n']}, not {s['not_crowded']['wrong']}/{s['not_crowded']['n']}; "
                f"weight {s['weight_now']} → measured {s.get('weight_measured')}{_ci(s.get('weight_measured_ci'))} "
                f"on links the spread follows ({s.get('advice')}); "
                f"≈ {s['expected_wrong_links']} wrong of {s['links_total']} in the run")
        else:
            log(f"  {k}: no labelled link ({s['links_total']} in the run)")
    for wi in M.get("what_if", []):
        h2 = wi["held_out"]
        name = ", ".join(f"{k}={v:g}" for k, v in wi["changes"].items()) or "as run (check: should equal the run)"
        log(f"what if {name}: held-out {h2['right']}/{h2['wrong']}/{h2['none']}, precision {_pct(h2['precision'])}, "
            f"coverage {_pct(h2['coverage'])}; named track-time {wi['named_track_time_share']:.1%}"
            + (f" ({wi['paths_not_resolved']} paths not traced)" if wi["paths_not_resolved"] else ""))
    cp = lk["chain_purity"]
    log(f"chains with ≥ 2 labelled units: {cp['chains_with_2plus_labels']}, mixed {cp['mixed']} "
        f"({_pct(cp['mixed_share'])}; {_pct(cp['mixed_time_share'])} of their time)")


COMPARE_ROWS = [
    ("named track-time", lambda M: _pct(M.get("named_track_time_share"))),
    ("held-out right / wrong / none", lambda M: f"{M['holdout'].get('right')} / {M['holdout'].get('wrong')} / {M['holdout'].get('none')}"),
    ("precision", lambda M: _pct(M["holdout"].get("precision"))),
    ("coverage", lambda M: _pct(M["holdout"].get("coverage"))),
    ("stitch_short wrong", lambda M: f"{M['links']['by_kind']['stitch_short'].get('wrong')}/{M['links']['by_kind']['stitch_short'].get('n')}"),
    ("stitch_still wrong", lambda M: f"{M['links']['by_kind']['stitch_still'].get('wrong')}/{M['links']['by_kind']['stitch_still'].get('n')}"),
    ("reconnect wrong", lambda M: f"{M['links']['by_kind']['reconnect'].get('wrong')}/{M['links']['by_kind']['reconnect'].get('n')}"),
    ("mixed chains", lambda M: f"{M['links']['chain_purity']['mixed']}/{M['links']['chain_purity']['chains_with_2plus_labels']}"),
]


def compare(a: dict, b: dict) -> None:
    w = max(len(r[0]) for r in COMPARE_ROWS)
    print(f"{'':{w}}  {a['run_id']:>24}  {b['run_id']:>24}")
    for name, f in COMPARE_ROWS:
        print(f"{name:{w}}  {f(a):>24}  {f(b):>24}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="run id or run folder (default: newest in --runs)")
    ap.add_argument("--runs", default=str(DEFAULT_RUNS), help="runs folder (default %(default)s)")
    ap.add_argument("--from-drive", action="store_true", help="copy the run folder from Drive first")
    ap.add_argument("--upload", action="store_true", help="copy metrics/ to the run's folder on Drive")
    ap.add_argument("--compare", metavar="RUN", help="a second run: print both side by side")
    ap.add_argument("--what-if", action="append", default=[], metavar="K=V,...",
                    help="re-score the names with stricter settings, e.g. "
                         "'stitch_weight_short=0.9,reconnect_max_dist=2' (repeatable; keys: "
                         + ", ".join(WHATIF_KEYS) + ")")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    root = Path(args.runs).expanduser()
    if args.from_drive:
        if not args.run:
            raise SystemExit("--from-drive needs a run id")
        fetch_from_drive(Path(args.run).name, root)
    run = resolve_run(args.run, root)
    wis = [parse_what_if(t) for t in args.what_if]
    M = compute(run, not args.no_figures, wis)
    if args.upload:
        upload_metrics(run)
    if args.compare:
        other = Path(args.compare).expanduser()
        if not other.is_dir():
            if args.from_drive and not (root / args.compare).is_dir():
                fetch_from_drive(args.compare, root)
            other = resolve_run(args.compare, root)
        print()
        compare(M, compute(other, not args.no_figures, wis))
    return 0


if __name__ == "__main__":
    sys.exit(main())

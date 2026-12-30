#!/usr/bin/env python3
"""
group_state.py — what the whole pen is doing, and its copy on every cow's timeline.

Proof of concept. When (nearly) every cow the cameras see is lying, or nearly every
one is up, the event is written to every cow of the group for that window, named or
not. No identity is used to decide the event.

Per window (the cow timeline's, 5 min), from the sessions' track_seconds.parquet
after the solve's pen filter (other pens and tiny boxes are dropped):
  grp_seen         cows with a clear posture per second, summed over the cameras
                   (a cow on two cameras counts twice)
  grp_cams         cameras with a clear posture, mean per second
  grp_lying_share  share of them lying, mean over the seconds
  grp_walk_share   share of tracked cows that moved ≥ walk_box box sizes in 5 s
  grp_event        all_lying / all_up / all_walking / ''  (rule: RULE below)

Added to every cow's row of the cow timeline, plus:
  lying_share_filled   her own lying_share where she was named, else 1 / 0 from the event
  lying_source         own / group / ''

The input timeline is never changed; the result is a new file, and nothing goes to Drive.

Usage (from scripts/):
    python3 group_state.py --timeline cow_timeline.parquet --out DIR
    python3 group_state.py --timeline ... --summaries DIR --days 2026-07-12 2026-07-24
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
EPOCH = pd.Timestamp("1970-01-01")

RULE = {
    "all_share": 0.9,      # event when at least this share of the seen cows does it
    "min_seen": 8,         # cows with a clear posture per second, over all cameras
    "min_cams": 1.8,       # one camera is not the pen: camera 33 looks at standing cows most of the day
    "min_seconds": 60,     # seconds of the window with any clear posture
    "walk_box": 0.5,       # box sizes moved in walk_s seconds
    "walk_s": 5,
}
COLS = ["temp_id", "t", "cx", "cy", "w", "h", "n_lying", "n_standing"]


def log(msg: str) -> None:
    print(f"[group] {msg}", flush=True)


def camera_of(folder: Path, sid: str) -> str:
    info = folder / "session_summary.json"
    if info.exists():
        return json.loads(info.read_text(encoding="utf-8"))["session"]["camera_id"]
    import config
    code = sid.split("_")[0]
    return {v: k for k, v in config.params().camera_codes.items()}.get(code, code)


def load_seconds(summaries: Path, days: set[str] | None, pf) -> pd.DataFrame:
    """Per camera and second: cows with a clear posture, how many of them lie, cows
    whose movement is known, how many of them walk. Pen filter applied."""
    from solve_identities import pen_filter
    parts = []
    for f in sorted(summaries.glob("*/summary/track_seconds.parquet")):
        sid = f.parent.parent.name
        x = pd.read_parquet(f, columns=COLS)
        x["date"] = (EPOCH + pd.to_timedelta(x.t, unit="s")).dt.strftime("%Y-%m-%d")
        if days is not None and not x.date.isin(days).any():
            continue
        x["camera"], x["track"] = camera_of(f.parent, sid), x.temp_id
        x["size"] = np.sqrt(np.clip(x.w * x.h, 1, None))
        T = x.groupby("track").agg(camera=("camera", "first"), size_median=("size", "median"))
        zones = {c: p for c, p in pf["exclusion_zones"].items() if c == x.camera.iloc[0]}
        reason, _ = pen_filter(T, x, SimpleNamespace(**{**pf, "exclusion_zones": zones}))
        x = x[~x.track.isin(T.index[reason != ""])].sort_values(["track", "t"])
        k = RULE["walk_s"]
        ok = (x.track == x.track.shift(k)) & (x.t - x.t.shift(k) == k)
        d = np.hypot(x.cx - x.cx.shift(k), x.cy - x.cy.shift(k)) / x["size"]
        x["walk"] = (d >= RULE["walk_box"]).astype(float).where(ok)
        x["lying"] = np.where(x.n_lying > x.n_standing, 1.0,
                              np.where(x.n_standing > x.n_lying, 0.0, np.nan))
        if days is not None:
            x = x[x.date.isin(days)]
        # per-second counts of this camera, so that many days fit in memory
        g = x.groupby("t")
        p = pd.DataFrame({"n": g.lying.count(), "lying": g.lying.sum(),
                          "walk_n": g.walk.count(), "walk": g.walk.sum()}).reset_index()
        parts.append(p.assign(camera=x.camera.iloc[0] if len(x) else ""))
        log(f"{sid}: {len(p):,} seconds")
    if not parts:
        raise SystemExit(f"no track_seconds.parquet for these days under {summaries}")
    return pd.concat(parts, ignore_index=True)


def group_table(X: pd.DataFrame, window_s: int) -> pd.DataFrame:
    X = X.groupby(["camera", "t"], as_index=False).sum()
    s = X[X.n > 0].groupby("t").agg(n=("n", "sum"), lying=("lying", "sum"), cams=("camera", "size"))
    s["share"], s["win"] = s.lying / s.n, s.index // window_s * window_s
    G = s.groupby("win").agg(grp_lying_share=("share", "mean"), grp_seen=("n", "mean"),
                             grp_cams=("cams", "mean"), secs=("n", "size"))
    w = X.groupby("t")[["walk", "walk_n"]].sum()
    w = w[w.walk_n > 0]
    G["grp_walk_share"] = (w.walk / w.walk_n).groupby(w.index // window_s * window_s).mean().reindex(G.index)
    ok = ((G.grp_seen >= RULE["min_seen"]) & (G.grp_cams >= RULE["min_cams"])
          & (G.secs >= RULE["min_seconds"]))
    G["grp_event"] = ""
    G.loc[ok & (G.grp_lying_share <= 1 - RULE["all_share"]), "grp_event"] = "all_up"
    G.loc[ok & (G.grp_lying_share >= RULE["all_share"]), "grp_event"] = "all_lying"
    G.loc[ok & (G.grp_walk_share >= RULE["all_share"]), "grp_event"] = "all_walking"
    return G.drop(columns="secs")


def add_to_timeline(T: pd.DataFrame, G: pd.DataFrame) -> pd.DataFrame:
    win = ((T.window_start - EPOCH) / pd.Timedelta(seconds=1)).astype("int64")
    out = T.join(G, on=win.rename("win"))
    out["grp_event"] = out.grp_event.fillna("")
    own = out.lying_share.notna()
    group = out.grp_event.map({"all_lying": 1.0, "all_up": 0.0, "all_walking": 0.0})
    out["lying_share_filled"] = out.lying_share.where(own, group).astype(np.float32)
    out["lying_source"] = np.where(own, "own", np.where(group.notna(), "group", ""))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--timeline", required=True, help="cow_timeline.parquet")
    ap.add_argument("--summaries", default="~/thesis_workspace/identity/summaries")
    ap.add_argument("--settings", default=str(SCRIPTS_DIR / "config" / "identity.yaml"))
    ap.add_argument("--days", nargs="+", default=None, metavar="YYYY-MM-DD")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    T = pd.read_parquet(Path(a.timeline).expanduser())
    window_s = int(T.window_s.iloc[0])
    pf = yaml.safe_load(Path(a.settings).read_text(encoding="utf-8"))["pen_filter"]
    X = load_seconds(Path(a.summaries).expanduser(), set(a.days) if a.days else None, pf)
    G = group_table(X, window_s)
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    R = add_to_timeline(T, G)
    G.reset_index().assign(window_start=lambda g: EPOCH + pd.to_timedelta(g.win, unit="s")) \
        .drop(columns="win").to_parquet(out / "group_state.parquet", index=False)
    R.to_parquet(out / "cow_timeline_group.parquet", index=False, compression="zstd")
    ev = G.grp_event.value_counts().drop("", errors="ignore").to_dict()
    log(f"{len(G)} windows with video, events: {ev or 'none'}; cow-windows with a posture: "
        f"{(R.lying_source == 'own').sum():,} own, {(R.lying_source == 'group').sum():,} added by the group")
    return 0


if __name__ == "__main__":
    sys.exit(main())

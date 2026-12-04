#!/usr/bin/env python3
"""
match_identity.py — standalone CLI: match camera temp_ids to collar AnimalIds
by correlating track movement with collar activity, from exported CSVs.

The matching itself is kinetic_match.match() — the same code reconcile.py's
Kinetic Matcher runs, so results are identical for the same tracks, collar
data, candidates and params. This script only adds CSV I/O and printing.

Scope: the one script that intentionally does NOT go through drive_manager.py
and never touches the database — an ad-hoc debugging tool for any exported
tracks.csv plus collar CSVs (see the Databases section of the README).

Signal and thresholds come from config/params.yaml (kinetic_match:).
Use --params to try other values.

Usage:
    python3 match_identity.py \\
        --tracks     tracks.csv \\
        --behavior   behavior_data_farm350_20260617_0600-0800.csv \\
        [--kinetics  kinetic_data_farm350_20260617_0600-0800.csv] \\
        [--candidates 8361,8446,...  |  --candidates roster.txt] \\
        --output     tracks_identified.csv \\
        [--scores_json scores.json] [--params my_params.yaml]

tracks.csv needs:    frame_index, frame_datetime, temp_id, cx, cy
behavior CSV needs:  AnimalId, datetime, f_1_2, f_2_3, v     (signal: behavior)
kinetics CSV needs:  AnimalId, datetime, KineticsCountR      (signal: kinetic)
roster.txt:          one AnimalId per line
"""

import argparse
from pathlib import Path

import pandas as pd

import config
import kinetic_match


def log(msg):
    print(f"[match] {msg}", flush=True)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks",   required=True, help="tracks.csv with frame_datetime column")
    ap.add_argument("--behavior", default="", help="behavior_data_*.csv (signal: behavior)")
    ap.add_argument("--kinetics", default="", help="kinetic_data_*.csv (signal: kinetic)")
    ap.add_argument("--candidates", default="",
                    help="AnimalIds that can be in view: comma list or a file with one per "
                         "line. Omitted → every collar in the CSV")
    ap.add_argument("--output",   required=True, help="output CSV path")
    ap.add_argument("--scores_json", default="",
                    help="Optional path to write the full score table as JSON")
    config.add_params_arg(ap)
    return ap.parse_args()


def read_candidates(arg):
    if not arg:
        return None
    p = Path(arg)
    text = p.read_text() if p.exists() else arg
    return [int(t) for t in text.replace(",", "\n").split() if t.strip()]


def read_inputs(tracks_path, kinetics_path="", behavior_path=""):
    tracks = pd.read_csv(tracks_path, parse_dates=["frame_datetime"])
    kinetics = pd.read_csv(kinetics_path, parse_dates=["datetime"]) if kinetics_path else None
    behavior = pd.read_csv(behavior_path, parse_dates=["datetime"]) if behavior_path else None
    return tracks, kinetics, behavior


def run(tracks_path, kinetics_path="", behavior_path="", candidates=None):
    """Library entry point. Returns (assignment {temp_id -> AnimalId}, scores DataFrame)."""
    tracks, kinetics, behavior = read_inputs(tracks_path, kinetics_path, behavior_path)
    res = kinetic_match.match(tracks, kinetics, behavior, candidates)
    return res.assignment, res.scores


def main():
    args = parse_args()
    config.init(args.params)
    km = config.params().kinetic_match
    if km.signal == "behavior" and not args.behavior:
        raise SystemExit("kinetic_match.signal is behavior: pass --behavior")
    if km.signal == "kinetic" and not args.kinetics:
        raise SystemExit("kinetic_match.signal is kinetic: pass --kinetics")

    log(f"Loading tracks:   {args.tracks}")
    tracks, kinetics, behavior = read_inputs(args.tracks, args.kinetics, args.behavior)
    candidates = read_candidates(args.candidates)

    res = kinetic_match.match(tracks, kinetics, behavior, candidates)

    log(f"Signal: {res.signal}   candidates scored: {res.n_candidates}")
    log(f"Stable temp_ids (>={km.min_temp_id_frames*100:.0f}% frames): {sorted(res.stable_tids)}")
    for w in res.warnings:
        log(f"WARNING: {w}.")

    print("\n=== Per temp_id: best candidate vs runner-up and permutation test ===")
    print(f"accept: r >= {km.corr_threshold}, margin >= {km.min_margin}, p <= {km.max_p}")
    if not res.track_stats.empty:
        print(res.track_stats.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print()
    print("=== Top 10 candidates per temp_id ===")
    if not res.scores.empty:
        top = (res.scores.sort_values("correlation", ascending=False)
               .groupby("temp_id").head(10).sort_values(["temp_id", "correlation"],
                                                         ascending=[True, False]))
        print(top.to_string(index=False))
    print()

    print("=== Assignments ===")
    if res.assignment:
        for tid, aid in sorted(res.assignment.items()):
            s = res.track_stats[res.track_stats["temp_id"] == tid].iloc[0]
            print(f"  temp_id {tid:>5}  →  AnimalId {aid}  (r={s['best_r']:.3f}, "
                  f"margin={s['margin']:.3f}, p={s['p_value']:.3f}, n={int(s['n_bins'])})")
    else:
        print("  No confident assignments.")
    if res.unmatched:
        print(f"  Unmatched temp_ids: {res.unmatched}")
    print()

    out = tracks.copy()
    out["animal_id"] = out["temp_id"].map(res.assignment).astype("Int64")
    out_path = Path(args.output)
    out.to_csv(out_path, index=False)
    n_assigned = int(out["animal_id"].notna().sum())
    log(f"Saved: {out_path}  ({n_assigned} rows assigned)")
    if len(out):
        log(f"Coverage: {n_assigned / len(out) * 100:.1f}% of rows assigned an animal_id")

    if args.scores_json:
        res.scores.to_json(args.scores_json, orient="records", indent=2)
        log(f"Scores saved to: {args.scores_json}")


if __name__ == "__main__":
    main()
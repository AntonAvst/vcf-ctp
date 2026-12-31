#!/usr/bin/env python3
"""
cosine_thresholds.py: identity.yaml for a new appearance embedding.

The solve's thresholds on cosines were set on today's embedding. Another network spreads its
cosines differently, so the same numbers mean something else. This script moves each threshold to
the value that does the same job on the new vectors, and changes nothing else in the file:

  still_min_cos, reconnect_min_cos, veto_cos
      the value that lets through the same share of true pairs (two tracks of one cow) as today.
      The gain of the new embedding is then all in the false pairs that no longer pass.
  appearance.min_margin
      the lowest lead over the second cow at which evaluate.precision of the names are right.
  reconnect_margin
      the lead at which as many names are right as with today's value on today's embedding;
      never below 0.01.
  switch_min_gap
      the value that cuts as many tracks as today (needs the summaries of embed_tracks.py).

The first four are read from the test on cows never seen in training (the fold vectors of
train_lora.py, same camera, tracks at most evaluate.window_s apart). The final network has seen the
anchor tracks, so its own cosines on them are too good to set thresholds with. Held-out tracks are
not used at all: judge the result with the solve's held-out report.

Usage:
    python3 cosine_thresholds.py --reid DATA/reid --run first --outputs DATA/outputs \\
        --summaries DATA/reid/summaries/first
Writes <reid>/runs/<run>/identity_<method>.yaml and thresholds_<method>.json.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import reid_common as rc
from reid_common import log


def fold_similarities(run: Path, method: str, T: pd.DataFrame, stamp: str, cfg: dict):
    """(similarities today, new, allowed pairs) of the new_cows test."""
    def load(name):
        with np.load(run / f"z_{name}.npz", allow_pickle=False) as z:
            if str(z["stamp"]) != stamp:
                raise SystemExit(f"z_{name}.npz was made from other crops than those in crops/")
            return z["Z"]
    cow, held = T.cow_id.to_numpy(), T.held_out.to_numpy(bool)
    Z0 = load("current")
    new, allowed = np.zeros((len(T), len(T))), np.zeros((len(T), len(T)), bool)
    for k, fold in enumerate(rc.cow_folds(cow, cfg["split"]["folds"], cfg["split"]["seed"])):
        test = np.isin(cow, fold) & ~held
        block = np.outer(test, test)
        allowed |= block
        Z = load(f"{method}_fold{k}")
        new[block] = (Z @ Z.T)[block]
    return Z0 @ Z0.T, new, allowed


def precision_at(Q: pd.DataFrame, margin: float) -> tuple[float, float]:
    """(share right among the named, share named)"""
    n = Q.margin >= margin
    return (float(Q.right[n].mean()) if n.any() else float("nan")), float(n.mean())


def margin_for(Q: pd.DataFrame, precision: float) -> float:
    """Lowest margin at which at least `precision` of the names are right."""
    Q = Q.sort_values("margin", ascending=False)
    ok = np.flatnonzero(Q.right.to_numpy().cumsum() / np.arange(1, len(Q) + 1) >= precision)
    if not len(ok):
        raise SystemExit(f"no margin gives {precision:.0%} right names: this embedding is not usable for naming")
    return float(Q.margin.iloc[ok[-1]])


def switch_gap(outputs: Path, summaries: Path, s: dict) -> tuple[float | None, dict]:
    def read(p):
        E = pd.read_parquet(p, columns=["temp_id", "kind", "n_eff", "split_gap", "split_frac", "split_interleave"])
        E = E[E.kind == "track"].sort_values("n_eff").drop_duplicates("temp_id", keep="last")
        ok = ((E.n_eff >= s["switch_min_eff"]) & (E.split_frac >= s["switch_min_frac"])
              & (E.split_interleave <= s["switch_max_interleave"]))
        return E.split_gap[ok].to_numpy(), len(E)
    old, new, tracks, sids = [], [], 0, []
    for d in sorted(summaries.glob("*/summary/track_embeds.parquet")):
        sid = d.parent.parent.name
        a, n = read(outputs / sid / "summary" / "track_embeds.parquet")
        old.append(a)
        new.append(read(d)[0])
        tracks += n
        sids.append(sid)
    if not sids:
        raise SystemExit(f"no summaries in {summaries}: run embed_tracks.py first")
    old, new = np.concatenate(old), np.sort(np.concatenate(new))[::-1]
    n = int((old >= s["switch_min_gap"]).sum())
    info = {"sessions": len(sids), "tracks": tracks, "cut_today": n}
    if n == 0 or len(new) <= n:
        return None, info
    return float((new[n - 1] + new[n]) / 2), info


def set_value(text: str, section: str, key: str, value: float) -> str:
    """Change one number in identity.yaml, leaving its comments as they are."""
    m = re.search(rf"^{section}:.*?(?=^\S|\Z)", text, re.S | re.M)
    body, n = re.subn(rf"^(  {key}:\s*)[-\d.]+", lambda k: f"{k[1]}{value:g}", m[0], flags=re.M)
    if n != 1:
        raise SystemExit(f"identity.yaml: {section}.{key} not found")
    return text[:m.start()] + body + text[m.end():]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reid", required=True, type=Path, help="the folder with crops/ and runs/")
    ap.add_argument("--run", required=True)
    ap.add_argument("--method", default="lora-dinov2")
    ap.add_argument("--outputs", type=Path, help="DATA/outputs, for the switch threshold")
    ap.add_argument("--summaries", type=Path, help="--out of embed_tracks.py, for the switch threshold")
    ap.add_argument("--settings", type=Path, default=rc.IDENTITY_CONFIG)
    a = ap.parse_args()
    if bool(a.outputs) != bool(a.summaries):
        ap.error("--outputs and --summaries go together")
    from train_lora import crops_stamp, track_table
    run = a.reid / "runs" / a.run
    cfg = rc.load_config(run / "reid.yaml")
    cols = ["key", "cow_id", "camera", "night", "held_out", "t_start", "t_end", "q", "frame_index"]
    files = sorted((a.reid / "crops").glob("*.parquet"))
    C = pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)
    T = track_table(C)
    old, new, allowed = fold_similarities(run, a.method, T, crops_stamp(C), cfg)
    text = a.settings.read_text(encoding="utf-8")
    S = yaml.safe_load(text)

    near, same_cam = rc.pair_mask(T, cfg["evaluate"]["window_s"])
    cow = T.cow_id.to_numpy()
    pairs = np.triu(near & same_cam & allowed, 1)
    same = (cow[:, None] == cow[None])[pairs]
    s0, s1 = old[pairs], new[pairs]
    q0, q1 = (rc.score(s, T, allowed, cfg, True)["queries"]["same_camera"] for s in (old, new))
    log(f"{len(T)} tracks, {int(same.sum()):,} true and {int((~same).sum()):,} false pairs, {len(q1)} names")
    rows = {}
    for sec, key in (("stitching", "still_min_cos"), ("propagation", "reconnect_min_cos"), ("stitching", "veto_cos")):
        x0 = S[sec][key]
        keep = float((s0[same] >= x0).mean())
        x1 = round(float(np.quantile(s1[same], 1 - keep)), 2)
        rows[f"{sec}.{key}"] = {"today": x0, "new": x1,
                                "true_pairs_passing": [keep, float((s1[same] >= x1).mean())],
                                "false_pairs_passing": [float((s0[~same] >= x0).mean()), float((s1[~same] >= x1).mean())],
                                "false_pairs_passing_if_unchanged": float((s1[~same] >= x0).mean()),
                                "true_pairs_passing_if_unchanged": float((s1[same] >= x0).mean())}
    for sec, key, want in (("appearance", "min_margin", cfg["evaluate"]["precision"]),
                           ("propagation", "reconnect_margin", None)):
        x0 = S[sec][key]
        want = want or precision_at(q0, x0)[0]
        x1 = max(0.01, float(np.ceil(margin_for(q1, want) * 1000) / 1000))
        rows[f"{sec}.{key}"] = {"today": x0, "new": x1, "right": [precision_at(q0, x0)[0], precision_at(q1, x1)[0]],
                                "named": [precision_at(q0, x0)[1], precision_at(q1, x1)[1]]}
    if a.summaries:
        x1, info = switch_gap(a.outputs, a.summaries, S["labels"])
        if x1 is None:
            log(f"switch_min_gap: kept, too few cut tracks to set it with ({info})")
        else:
            rows["labels.switch_min_gap"] = {"today": S["labels"]["switch_min_gap"], "new": round(x1, 3)} | info
    else:
        log("switch_min_gap: NOT adapted (give --outputs and --summaries); do not solve with this file yet")

    for name, r in rows.items():
        sec, key = name.split(".")
        text = set_value(text, sec, key, r["new"])
    changed = ", ".join(f"{k} {r['today']:g} -> {r['new']:g}" for k, r in rows.items())
    text = (f"# FOR THE EMBEDDING {a.method} OF RUN {a.run} ONLY (cosine_thresholds.py, commit {rc.git_commit()}).\n"
            f"# Use with --summaries of embed_tracks.py. Changed: {changed}.\n"
            f"# Comments below about cosine values describe today's embedding.\n#\n") + text
    check = yaml.safe_load(text)
    for name, r in rows.items():
        sec, key = name.split(".")
        assert check[sec][key] == r["new"], name
        S[sec][key] = r["new"]
    assert check == S, "something else changed in identity.yaml"
    out = run / f"identity_{a.method}.yaml"
    out.write_text(text, encoding="utf-8")
    (run / f"thresholds_{a.method}.json").write_text(json.dumps(rows, indent=1))
    pc = lambda v: " -> ".join(f"{x:.0%}" for x in v)          # noqa: E731
    for name, r in rows.items():
        why = (f"true pairs passing {pc(r['true_pairs_passing'])}, false {pc(r['false_pairs_passing'])}"
               if "true_pairs_passing" in r else
               f"names right {pc(r['right'])}, tracks named {pc(r['named'])}" if "right" in r else
               f"{r['cut_today']} of {r['tracks']:,} tracks cut, as today")
        log(f"{name}: {r['today']:g} -> {r['new']:g}   ({why})")
    log(f"written to {out}")


if __name__ == "__main__":
    main()

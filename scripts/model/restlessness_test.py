#!/usr/bin/env python3
"""
restlessness_test.py: does switching between active and quiet more often than
usual, in the last hours before calving, say anything about an assisted or twin
calving that the herd record and the collar averages miss?

The models so far read averages over the last hours. A cow that keeps getting up
and settling again can have the same average as a calm one, so the switches are
counted here. The collar measures activity, not lying: a switch is a change in
activity, not a counted lie-down.

The count, for a cutoff and the last H hours before it (H = 6, 12, 24):
  activity   v − f_2_3 per 5-minute window, each scaled by the cow's own earlier days
  state      active above the 60th percentile of her earlier days, quiet below the
             40th; in between she keeps the state she had, so noise around one
             threshold isn't counted
  rate       changes of state per hour with data
  score      the rate minus her mean rate at the same clock hours on days 4 to 7
             before the cutoff
Nothing after the cutoff is used, and the outcomes play no part in the count.
A score needs data in half the hours, now and on at least 2 of the 4 earlier days.

Models, on the folds and settings of baselines_calving.py:
  B1   herd record                    B1R  B1 + the 3 restlessness scores
  B2   herd record + collar averages  B2R  B2 + the 3 restlessness scores
  R    the 3 restlessness scores alone

The settings below were fixed before any outcome was looked at. The main question
is B1R against B1 for assisted calvings at 2 h; everything else is background.

Output (default <run>/restlessness/):
  summary.md      everything below, readable
  scores.csv      the count of every calving at every cutoff
  metrics.csv, differences.csv, single.csv, preds/, fig_restlessness.png and .pdf

Usage (from scripts/model/), about a minute, no GPU:
    python3 restlessness_test.py                  # the newest windows file
    python3 restlessness_test.py --run first      # that run's own windows
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from baselines_calving import collar_summaries, fit_predict
from evaluate_calving_model import INK2, OUT_COLOR, Preds, auroc, ci, metrics, plt
from model_common import (CLASSES, DEFAULT_CONFIG, HEADS, PER_HOUR, Scaler, find_run, get_windows, git_commit,
                          load_config, log, make_folds, sha, usable_cutoffs)
from record_only_model import table

HOURS = (6, 12, 24)
LOW, HIGH = 40, 60          # percentiles of her own earlier days
MAX_GAP = 2                 # a state is carried over at most this many windows without data
MIN_SHARE = 0.5             # of the hours must have data, now and on an earlier day
MIN_DAYS = 2                # earlier days needed
SHIFTS = (3, 4, 5, 6)       # days back: the 4 days just before the 72 h window
F23, V = 1, 2               # columns of the stored measures
NAMES = [f"restless_{h}h" for h in HOURS]
PAIRS = [("B1R", "B1"), ("B2R", "B2"), ("B1R", "B2")]
ABOUT = {"B1": "herd record", "B1R": "herd record + restlessness", "B2": "herd record + collar averages",
         "B2R": "herd record + collar averages + restlessness", "R": "restlessness alone"}


def switches(x: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """[B, T] activity -> [B, T]: 1 where the state changed, 0 where it didn't, NaN without data."""
    B, T = x.shape
    out = np.full((B, T), np.nan)
    state, since = np.zeros(B, int), np.zeros(B, int)       # 0 = not known
    for t in range(T):
        ok = np.isfinite(x[:, t])
        since = np.where(ok, 0, since + 1)
        state[since > MAX_GAP] = 0
        new = np.where(ok & (x[:, t] > hi), 1, np.where(ok & (x[:, t] < lo), -1, state))
        out[ok, t] = ((new != state) & (state != 0))[ok]
        state = new
    return out


def rate(s: np.ndarray) -> np.ndarray:
    """Switches per hour with data; NaN when too few windows have any."""
    n = np.isfinite(s).sum(1)
    r = np.nansum(s, 1) / np.maximum(n, 1) * PER_HOUR
    return np.where(n >= MIN_SHARE * s.shape[1], r, np.nan)


def restlessness(W, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(score [n, 3], rate now [n, 3]) at h hours before calving, NaN where not known."""
    end = W.n_stored - int(h * PER_HOUR)
    day, base = 24 * PER_HOUR, W.C["n_baseline"]
    X = W.collar[:, end - W.C["n_input"]:end].astype(np.float64)
    B = X[:, :base]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # a cow without earlier days gives NaN
        z = (X - np.nanmean(B, 1, keepdims=True)) / np.nanstd(B, 1, keepdims=True)
        a = z[..., V] - z[..., F23]
        a[~np.isfinite(a)] = np.nan
        lo, hi = np.nanpercentile(a[:, :base], [LOW, HIGH], axis=1)
        s = switches(a, lo, hi)
        T, now, usual = s.shape[1], [], []
        for H in HOURS:
            k = H * PER_HOUR
            now.append(rate(s[:, T - k:]))
            past = np.stack([rate(s[:, T - d * day - k:T - d * day]) for d in SHIFTS], 1)
            usual.append(np.where(np.isfinite(past).sum(1) >= MIN_DAYS, np.nanmean(past, 1), np.nan))
    now, usual = np.stack(now, 1), np.stack(usual, 1)
    return now - usual, now


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run", default=None, help="use this run's own windows and write into its folder")
    ap.add_argument("--out", default=None, help="output folder")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run = find_run(cfg, args.run) if args.run else None
    if run and (run / "calving_windows.npz").exists():
        cfg["paths"]["windows"] = str(run / "calving_windows.npz")
    W = get_windows(cfg)
    out = Path(args.out).expanduser() if args.out else (run or Path(cfg["paths"]["work"]) / "runs") / "restlessness"
    (out / "preds").mkdir(parents=True, exist_ok=True)
    for old in (out / "preds").glob("*.parquet"):
        old.unlink()                                         # only this script writes here
    t, c = cfg["train"], cfg["cutoffs"]
    y, y3, n = np.asarray(W.y), np.asarray(W.y3), len(W.cow_id)
    folds = make_folds(y3, t["repeats"], t["folds"], t["seed"])

    parts, rows = {}, []
    for h in c["eval_h"]:
        b = W.get_batch(np.arange(n), np.full(n, int(h * 60)))
        use = usable_cutoffs(b, c)
        score, now = restlessness(W, h)
        for i in np.flatnonzero(use):
            rows.append({"event": i, "cow_id": W.cow_id[i], "type": CLASSES[y3[i]], "assisted": y[i, 0],
                         "twin": y[i, 1], "cutoff_h": h, **dict(zip(NAMES, score[i].round(3))),
                         **{f"switches_per_h_{H}h": round(v, 3) for H, v in zip(HOURS, now[i])}})
        S, _ = collar_summaries(b["collar"])
        X = {"B1": b["herd"], "B2": np.concatenate([b["herd"], S], 1), "R": score}
        X["B1R"], X["B2R"] = (np.concatenate([X[k], score], 1) for k in ("B1", "B2"))
        for r in range(t["repeats"]):
            for f in range(t["folds"]):
                tr, te = np.flatnonzero(use & (folds[r] != f)), np.flatnonzero(use & (folds[r] == f))
                if not len(te):
                    continue
                for k, x in X.items():
                    sc = Scaler(x[tr], ~np.isfinite(x).all(0), cfg["model"]["input_clip"])
                    A, B = sc(x[tr]), sc(x[te])
                    p = [fit_predict("B1", cfg, A, y[tr, j], B, t["seed"]) for j in range(len(HEADS))]
                    parts.setdefault((k, r), []).append(pd.DataFrame({
                        "variant": k, "repeat": r, "fold": f, "event": te, "h_min": int(h * 60),
                        "score_assisted": p[0], "score_twin": p[1]}))
        log(f"{h:g} h before calving: {int(use.sum())} calvings, restlessness known for "
            f"{int(np.isfinite(score[use]).all(1).sum())}")
    for (k, r), q in parts.items():
        pd.concat(q, ignore_index=True).to_parquet(out / "preds" / f"{k}_r{r}.parquet", index=False)
    R = pd.DataFrame(rows)

    # calvings drawn with replacement, the same draws for every model
    rng = np.random.default_rng(cfg["evaluate"]["seed"])
    draws = np.stack([np.bincount(rng.integers(0, n, n), minlength=n)
                      for _ in range(cfg["evaluate"]["bootstrap"])]).astype(float)
    one, P = np.ones((1, n)), Preds(out, n)
    M, D, Q, C = metrics(P, y, draws, cfg), [], [], []
    for h in c["eval_h"]:
        g = R[R.cutoff_h == h]
        for name, H in zip(NAMES, HOURS):
            v = np.full(n, np.nan)
            v[g.event] = g[name]
            k = np.isfinite(v)
            q = v[k & (y3 == 0)]
            m = q[rng.integers(0, len(q), (2000, len(q)))].mean(1)
            C.append({"cutoff_h": h, "last_h": H, "unassisted": len(q), "extra_switches_per_h": q.mean(),
                      "lo": ci(m)[0], "hi": ci(m)[1]})
            for j, head in enumerate(HEADS):
                Q.append({"outcome": head, "cutoff_h": h, "last_h": H, "n": int(k.sum()),
                          "positives": int(y[k, j].sum()), "auroc": auroc(v[None], y[:, j], one)[0],
                          **dict(zip(("lo", "hi"), ci(auroc(v[None], y[:, j], draws))))})
        for a, b in PAIRS:
            for j, head in enumerate(HEADS):
                f = lambda w: auroc(P.at(a, h, j), y[:, j], w, P.fold[a]) - auroc(P.at(b, h, j), y[:, j], w, P.fold[b])
                lo, hi = ci(f(draws))
                D.append({"outcome": head, "cutoff_h": h, "model": a, "against": b,
                          "auroc_difference": f(one)[0], "lo": lo, "hi": hi})
    D, Q, C = pd.DataFrame(D), pd.DataFrame(Q), pd.DataFrame(C)
    R.to_csv(out / "scores.csv", index=False)
    M.to_csv(out / "metrics.csv", index=False)
    D.to_csv(out / "differences.csv", index=False)
    Q.to_csv(out / "single.csv", index=False)
    C.to_csv(out / "before_calving.csv", index=False)

    main_h = 2
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2), sharey=True)
    g, jit = R[R.cutoff_h == main_h], np.random.default_rng(0)
    for x, name, H in zip(ax, NAMES, HOURS):
        for i, k in enumerate(CLASSES):
            v = g[g.type == k][name].dropna()
            x.scatter(i + jit.uniform(-0.18, 0.18, len(v)), v, s=16 if i == 0 else 30, color=OUT_COLOR[k],
                      edgecolors="white", linewidths=0.4, zorder=3)
            if len(v):
                x.plot([i - 0.28, i + 0.28], [v.median()] * 2, color="#191919", lw=1.5, zorder=4)
        x.axhline(0, color=INK2, lw=0.8, ls="--")
        x.set_xticks(range(3), [f"{k}\n(n={int(g[g.type == k][name].notna().sum())})" for k in CLASSES])
        x.set_title(f"Last {H} h")
    ax[0].set_ylabel("Extra switches per hour\n(against her own earlier days)")
    fig.suptitle(f"Restlessness {main_h} h before calving; line = median", x=0.01, ha="left", fontsize=9, color=INK2)
    fig.tight_layout()
    for e in ("png", "pdf"):
        fig.savefig(out / f"fig_restlessness.{e}")

    (out / "info.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "windows": cfg["paths"]["windows"], "windows_sha256": sha(cfg["paths"]["windows"]),
        "hours": HOURS, "percentiles": [LOW, HIGH], "models": ABOUT}, indent=2), encoding="utf-8")
    d = D[(D.outcome == "assisted") & (D.cutoff_h == main_h) & (D.model == "B1R") & (D.against == "B1")].iloc[0]
    order = {k: i for i, k in enumerate(("B1", "B1R", "B2", "B2R", "R"))}
    M = M.sort_values(["outcome", "cutoff_h", "variant"], key=lambda s: s.map(order) if s.name == "variant" else s)
    text = ["# Restlessness test", "",
            f"**Main question.** Adding restlessness to the herd record changes the AUROC for assisted calvings "
            f"{main_h} h before calving by {d.auroc_difference:+.2f} (95% interval {d.lo:+.2f} to {d.hi:+.2f}).", "",
            f"{n} calvings, {y[:, 0].sum()} assisted, {y[:, 1].sum()} twin. Restlessness is how many more times per "
            "hour she switches between active and quiet than at the same hours on her own earlier days.", "",
            *(f"- **{k}** {ABOUT[k]}" for k in order), "",
            "## Do cows get more restless before calving?", "",
            "Unassisted calvings only, so this checks the count itself and not the outcomes. Above 0 = more switches "
            "than on her earlier days.", "", table(C), "",
            "## Each score alone", "", "Above 0.5 = more restless cows have the outcome more often. "
            f"{len(Q)} values are listed, so one or two outside their interval by chance are expected.", "", table(Q), "",
            "## Models", "", table(M[["outcome", "cutoff_h", "variant", "n", "positives", "auroc", "auroc_lo",
                                      "auroc_hi", "avg_precision", "sensitivity"]]), "",
            "## Paired differences", "", table(D), "",
            "The 1 h cutoff is only background: staff may already be with the cow.", ""]
    (out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    log(f"assisted at {main_h} h, B1R against B1: {d.auroc_difference:+.2f} ({d.lo:+.2f} to {d.hi:+.2f})")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

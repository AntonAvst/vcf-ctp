#!/usr/bin/env python3
"""
baselines_calving.py: the simple models the calving-type model has to beat, on
the same folds and cutoffs. Each one is refitted at every cutoff.

  B0  the outcome's rate in the training calvings
  B1  logistic regression on the herd record
  B2  logistic regression on the herd record + 8 collar summaries (activity R and
      v: level and change against the cow's own normal, last 6 h and last 24 h)
  B3  gradient boosting (depth 2) on the same inputs as B2

Output: <run>/preds/<baseline>_r<repeat>.parquet, as train_calving_model.py
writes them. Takes a few minutes.

Usage (from scripts/model/):
    python3 baselines_calving.py                    # a new run folder
    python3 baselines_calving.py --run 20261228_090000    # into a training run
"""
from __future__ import annotations

import argparse
import inspect
import warnings

import numpy as np
import pandas as pd

from model_common import (DEFAULT_CONFIG, HEADS, N_MEASURES, PER_HOUR, Scaler, get_windows, load_config,
                          log, make_folds, new_run, usable_cutoffs)

LEVEL = {"v": 2, "kin_r": 6}


def collar_summaries(collar: np.ndarray) -> tuple[np.ndarray, list[str]]:
    cols, names = [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # a window with no data gives NaN
        for m, j in LEVEL.items():
            for kind, off in (("level", 0), ("change", N_MEASURES)):
                for h in (6, 24):
                    cols.append(np.nanmean(collar[:, -h * PER_HOUR:, j + off], 1))
                    names.append(f"{m}_{kind}_{h}h")
    return np.stack(cols, 1), names


def fit_predict(kind: str, cfg, Xtr, ytr, Xte, seed: int) -> np.ndarray:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    if kind == "B0" or ytr.min() == ytr.max():
        return np.full(len(Xte), ytr.mean())
    b = cfg["baselines"]
    # scikit-learn 1.10 renamed the L2 setting: alpha = 1 / C
    l2 = ({"alpha": 1 / b["logistic_c"]} if "alpha" in inspect.signature(LogisticRegression).parameters
          else {"C": b["logistic_c"]})
    m = (GradientBoostingClassifier(random_state=seed, **b["boosting"]) if kind == "B3"
         else LogisticRegression(max_iter=2000, **l2))
    return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    W = get_windows(cfg)
    run = new_run(cfg, args.config, args.run, {"windows": cfg["paths"]["windows"]}, W)
    (run / "preds").mkdir(exist_ok=True)
    t, c = cfg["train"], cfg["cutoffs"]
    folds = make_folds(W.y3, t["repeats"], t["folds"], t["seed"])
    y, n = np.asarray(W.y), len(W.cow_id)
    out = {}
    for h in c["eval_h"]:
        b = W.get_batch(np.arange(n), np.full(n, int(h * 60)))
        use = usable_cutoffs(b, c)
        S, _ = collar_summaries(b["collar"])
        X = {"B1": b["herd"], "B2": np.concatenate([b["herd"], S], 1)}
        X["B0"], X["B3"] = X["B1"], X["B2"]
        for r in range(t["repeats"]):
            for f in range(t["folds"]):
                tr, te = np.flatnonzero(use & (folds[r] != f)), np.flatnonzero(use & (folds[r] == f))
                if not len(te):
                    continue
                for k in ("B0", "B1", "B2", "B3"):
                    sc = Scaler(X[k][tr], ~np.isfinite(X[k]).all(0), cfg["model"]["input_clip"])
                    A, B = sc(X[k][tr]), sc(X[k][te])
                    p = [fit_predict(k, cfg, A, y[tr, j], B, t["seed"]) for j in range(len(HEADS))]
                    out.setdefault((k, r), []).append(pd.DataFrame({
                        "variant": k, "repeat": r, "fold": f, "event": te,
                        "cow_id": np.asarray(W.cow_id)[te], "h_min": int(h * 60),
                        "score_assisted": p[0], "score_twin": p[1]}))
        log(f"{h:g} h before calving: {int(use.sum())} calvings, "
            f"{int(y[use, 0].sum())} assisted, {int(y[use, 1].sum())} twin")
    for (k, r), parts in out.items():
        pd.concat(parts, ignore_index=True).to_parquet(run / "preds" / f"{k}_r{r}.parquet", index=False)
    log(f"finished: {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

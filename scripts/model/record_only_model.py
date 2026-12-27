#!/usr/bin/env python3
"""
record_only_model.py: assisted and twin risk from the herd record alone, on every
calving in the ledger, with or without collar data. About five times the positives
of the collar dataset, so it says how much the record can really tell, and it is
the bar that collars and video have to clear.

  R1  logistic regression on the herd record (the same inputs and settings as B1)
  R2  R1 without days pregnant and days dry. Both are fixed only by the calving
      date itself, so R2 is what the farm could know weeks ahead; R1 is what it
      knows once calving has begun
  R3  gradient boosting on the R1 inputs (settings as B3)
  R4  logistic regression on parity alone

Settings come from model.yaml and are not tuned here. Cross-validation: a cow's
calvings always share a fold, and bootstrap intervals draw cows, not calvings.
"forward" is a separate check: trained on the calvings before --split, tested on
the later ones.

AUROC compares calvings of the same fold only. Each fold's model has its own base
risk, which is lower when more of the positives are held out, so ranking calvings
across folds pushes AUROC below its true value. metrics.csv keeps that figure too
(auroc_pooled). evaluate_calving_model.py scores the training runs the same way.

Output (default <work>/runs/record_only/):
  summary.md        everything below, readable
  metrics.csv       per model, outcome and group of calvings: AUROC etc.
  differences.csv   paired AUROC differences between models
  coefficients.csv  R1 fitted on all calvings, per scaled input, with intervals
  predictions.csv   out-of-fold risk of every calving, averaged over repeats

Usage (from scripts/model/):
    python3 record_only_model.py                  # newest ledger on Drive
    python3 record_only_model.py --ledger FILE    # a local file; under a minute
"""
from __future__ import annotations

import argparse
import inspect
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import build_training_windows as btw
import collar_features as cf
from baselines_calving import fit_predict
from evaluate_calving_model import auroc, avg_precision, ci, sens_at_spec
from model_common import DEFAULT_CONFIG, HEADS, Scaler, git_commit, load_config, log, make_folds, sha

NAMES = btw.HERD_NAMES
LATE = ("days_pregnant", "days_dry")
MODELS = {"R1": ("B1", NAMES), "R2": ("B1", [n for n in NAMES if n not in LATE]),
          "R3": ("B3", NAMES), "R4": ("B1", [n for n in NAMES if n.startswith("parity")])}
ABOUT = {"R1": "herd record", "R2": "herd record without days pregnant and days dry",
         "R3": "herd record, gradient boosting", "R4": "parity only"}
PAIRS = [("R1", "R4"), ("R1", "R2"), ("R2", "R4"), ("R3", "R1")]


def risks(model: str, cfg, H, y, tr, te) -> np.ndarray:
    """[te, 2]: risk of each outcome for the calvings te, fitted on tr."""
    kind, names = MODELS[model]
    X = H[:, [NAMES.index(n) for n in names]]
    sc = Scaler(X[tr], ~np.isfinite(X).all(0), cfg["model"]["input_clip"])
    A, B = sc(X[tr]), sc(X[te])
    return np.stack([fit_predict(kind, cfg, A, y[tr, j], B, cfg["train"]["seed"]) for j in range(2)], 1)


def cow_folds(cow: np.ndarray, y3: np.ndarray, t: dict) -> np.ndarray:
    """[repeats, calvings]: folds dealt out by cow, a cow counting as her rarer outcome."""
    ids, ix = np.unique(cow, return_inverse=True)
    top = np.zeros(len(ids), np.int64)
    np.maximum.at(top, ix, y3)
    return make_folds(top, t["repeats"], t["folds"], t["seed"])[:, ix]


def cow_draws(cow: np.ndarray, n: int, seed: int) -> np.ndarray:
    """[n, calvings]: how often each calving counts when cows are drawn with replacement."""
    ids, ix = np.unique(cow, return_inverse=True)
    rng = np.random.default_rng(seed)
    return np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
                     for _ in range(n)])[:, ix].astype(float)


def table(D: pd.DataFrame) -> str:
    f = lambda v: "" if isinstance(v, float) and np.isnan(v) else f"{v:.3f}" if isinstance(v, float) else str(v)
    rows = [list(D.columns), ["---"] * D.shape[1]] + [[f(v) for v in r] for r in D.itertuples(index=False)]
    return "\n".join("| " + " | ".join(r) + " |" for r in rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ledger", default=None, metavar="FILE",
                    help="calving ledger: local path or name on Drive (default: the newest on Drive)")
    ap.add_argument("--farm", default="gazit")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--settings", default=str(cf.DEFAULT_SETTINGS), help="dataset.yaml (default %(default)s)")
    ap.add_argument("--split", default="2026-09-01", metavar="YYYY-MM-DD", help="the forward check's first test day")
    ap.add_argument("--out", default=None, help="output folder (default <work>/runs/record_only)")
    args = ap.parse_args()
    cfg, S = load_config(args.config), cf.load_settings(Path(args.settings))
    t, spec = cfg["train"], cfg["evaluate"]["specificity"]

    ledger = btw.get_ledger(args.ledger, args.farm, S)
    # the dataset's own reader, so labels and record are the same; one period = every calving.
    # Calvings without a time stay in: nothing here uses the time
    L = btw.read_ledger(ledger, args.farm, {**S, "periods": {"all": ["1990-01-01", "2100-01-01"]}}, None)
    H = btw.herd_record(L).astype(np.float64)
    y, cow = L[["assisted", "twin"]].to_numpy(), L.cow_id.to_numpy()
    n, first = len(L), (L.parity == 1).to_numpy(bool)
    collar = np.zeros(n, bool)
    for a, b in S["periods"].values():
        collar |= ((L.calving_dt >= pd.Timestamp(a)) & (L.calving_dt < pd.Timestamp(b) + pd.Timedelta(days=1))).to_numpy()
    log(f"{ledger.name}: {n} calvings of {len(set(cow))} cows, {y[:, 0].sum()} assisted, {y[:, 1].sum()} twin")

    folds = cow_folds(cow, np.where(y[:, 1] == 1, 2, y[:, 0]), t)
    P = {m: np.full((t["repeats"], n, 2), np.nan) for m in MODELS}
    for m in MODELS:
        for r in range(t["repeats"]):
            for f in range(t["folds"]):
                tr, te = np.flatnonzero(folds[r] != f), np.flatnonzero(folds[r] == f)
                P[m][r, te] = risks(m, cfg, H, y, tr, te)
    late = (L.calving_dt >= pd.Timestamp(args.split)).to_numpy()
    seen = np.isin(cow, cow[~late])               # a cow in both parts would be known to the model
    fwd = late & ~seen
    F = {m: np.full((1, n, 2), np.nan) for m in MODELS}
    for m in MODELS:
        F[m][0, fwd] = risks(m, cfg, H, y, np.flatnonzero(~late), np.flatnonzero(fwd))

    W, one = cow_draws(cow, cfg["evaluate"]["bootstrap"], cfg["evaluate"]["seed"]), np.ones((1, n))
    whole = np.zeros((1, n), int)                 # the forward check has one model, so one fold
    groups = {"all": (P, folds, np.ones(n, bool)), "first calving": (P, folds, first),
              "later calvings": (P, folds, ~first), "collar periods": (P, folds, collar),
              f"forward from {args.split}": (F, whole, fwd)}
    M, D = [], []
    for g, (Q, fo, ok) in groups.items():
        for j, head in enumerate(HEADS):
            pos = int(y[ok, j].sum())
            if pos < 2:                           # e.g. no twins at a first calving
                continue
            at = {m: np.where(ok, Q[m][..., j], np.nan) for m in MODELS}
            for m, s in at.items():
                lo, hi = ci(auroc(s, y[:, j], W, fo))
                M.append({"calvings": g, "outcome": head, "model": m, "n": int(ok.sum()), "positives": pos,
                          "auroc": auroc(s, y[:, j], one, fo)[0], "auroc_lo": lo, "auroc_hi": hi,
                          "auroc_pooled": auroc(s, y[:, j], one)[0],
                          "avg_precision": np.mean([avg_precision(x, y[:, j]) for x in s]),
                          "prevalence": pos / ok.sum(),
                          "brier": np.nanmean((s - y[:, j]) ** 2),
                          "brier_rate_only": pos / ok.sum() * (1 - pos / ok.sum()),
                          "sensitivity": np.mean([sens_at_spec(x, y[:, j], spec) for x in s])})
            for a, b in PAIRS:
                f = lambda w: auroc(at[a], y[:, j], w, fo) - auroc(at[b], y[:, j], w, fo)
                lo, hi = ci(f(W))
                D.append({"calvings": g, "outcome": head, "model": a, "against": b,
                          "auroc_difference": f(one)[0], "lo": lo, "hi": hi})
    M, D = pd.DataFrame(M), pd.DataFrame(D)

    # what R1 uses: its weights on all calvings, and how far they move when cows are redrawn
    from sklearn.linear_model import LogisticRegression
    gaps = ~np.isfinite(H).all(0)
    X = Scaler(H, gaps, cfg["model"]["input_clip"])(H)
    cols = NAMES + [f"{x}_missing" for x, k in zip(NAMES, gaps) if k]
    # scikit-learn 1.10 renamed the L2 setting: alpha = 1 / C
    c = cfg["baselines"]["logistic_c"]
    l2 = {"alpha": 1 / c} if "alpha" in inspect.signature(LogisticRegression).parameters else {"C": c}
    C = []
    for j, head in enumerate(HEADS):
        fit = lambda w: LogisticRegression(max_iter=2000, **l2).fit(
            X, y[:, j], sample_weight=w).coef_[0]
        full, B = fit(np.ones(n)), np.stack([fit(w) for w in W[:300]])
        C += [{"outcome": head, "input": name, "weight": full[i], "lo": ci(B[:, i])[0], "hi": ci(B[:, i])[1]}
              for i, name in enumerate(cols)]
    C = pd.DataFrame(C)

    out = Path(args.out).expanduser() if args.out else Path(cfg["paths"]["work"]) / "runs" / "record_only"
    out.mkdir(parents=True, exist_ok=True)
    M.to_csv(out / "metrics.csv", index=False)
    D.to_csv(out / "differences.csv", index=False)
    C.to_csv(out / "coefficients.csv", index=False)
    R = L[["cow_id", "calving_dt", "parity", "assisted", "twin"]].copy()
    for m in MODELS:
        for j, head in enumerate(HEADS):
            R[f"{m}_{head}"] = P[m][..., j].mean(0).round(4)
    R.to_csv(out / "predictions.csv", index=False)
    (out / "info.json").write_text(json.dumps({
        "created": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
        "ledger": ledger.name, "ledger_sha256": sha(ledger), "calvings": n, "models": ABOUT,
        "split": args.split}, indent=2), encoding="utf-8")
    show = ["calvings", "outcome", "model", "n", "positives", "auroc", "auroc_lo", "auroc_hi",
            "avg_precision", "prevalence", "sensitivity"]
    text = ["# Record-only model, every calving in the ledger", "",
            f"{ledger.name}: {n} calvings of {len(set(cow))} cows; {y[:, 0].sum()} assisted, {y[:, 1].sum()} twin. "
            f"Out-of-fold, cows kept together; AUROC compares calvings of the same fold; "
            f"95% intervals from redrawing cows.", "",
            *(f"- **{m}** {a}" for m, a in ABOUT.items()), "",
            f"Sensitivity is at {spec:.0%} specificity. \"Collar periods\" are the calvings the collar models are "
            f"tested on, here predicted by models trained on the whole ledger. \"Forward\" trains on calvings before "
            f"{args.split} and tests on later ones.", "", "## Results", "", table(M[show]), "",
            "## Paired differences", "", table(D), "",
            "## Weights of R1", "", "Per scaled input (above 0 = higher risk), shrunk by the model's penalty.", "",
            table(C), ""]
    (out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    for r in M[M.calvings == "all"].itertuples():
        log(f"{r.outcome:>8} {r.model}: AUROC {r.auroc:.2f} ({r.auroc_lo:.2f}–{r.auroc_hi:.2f})  {ABOUT[r.model]}")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

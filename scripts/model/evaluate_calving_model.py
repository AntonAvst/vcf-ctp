#!/usr/bin/env python3
"""
evaluate_calving_model.py: tables and figures from a run's out-of-fold
predictions (train_calving_model.py and baselines_calving.py).

Metrics are computed per cross-validation repeat and averaged. Intervals are 95%
bootstrap intervals over calvings; every model is resampled with the same draws,
so differences between two models are paired. They cover the sampling of
calvings, not the retraining of the models.

AUROC compares calvings of the same fold only. Each fold's model has its own base
risk, which is lower when more of the positives are held out, so ranking calvings
across folds pushes AUROC below its true value when positives are few. metrics.csv
keeps that older figure as auroc_pooled. The other metrics use all folds together.

Output: <run>/eval/
  metrics.csv        per model, outcome and cutoff: AUROC (interval), average precision,
                     Brier score, sensitivity at 80% specificity
  differences.csv    paired AUROC differences between models
  three_class.csv    macro-F1, balanced accuracy and the 3 × 3 counts
  vision_effect.csv  A5: log-loss and risk with and without vision, per calving
  transfer_july.csv  A10: rank of July's assisted and twin calvings, against A3
  earliest_call.csv  first cutoff at which the alarm fires and stays on
  importance.csv     change in risk per hour removed
  fig_*.png, fig_*.pdf, summary.md

Usage (from scripts/model/):
    python3 evaluate_calving_model.py                      # the latest run
    python3 evaluate_calving_model.py --run 20261228_090000
    python3 evaluate_calving_model.py --run NEW --compare OLD   # before / after a bigger timeline
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from model_common import CLASSES, DEFAULT_CONFIG, HEADS, find_run, get_windows, load_config, log, sha  # noqa: E402

NAMES = {"B0": "Outcome rate", "B1": "Logistic, herd record", "B2": "Logistic, herd + collar",
         "B3": "Boosting, herd + collar", "A1": "Herd record only", "A2": "Collar only",
         "A3": "Herd record + collar", "A4": "Full model", "A6": "Other network",
         "A7": "Token network, no pretraining", "A8": "Levels only", "A9": "No unseen hours"}
PAIRS = [("A4", "B1"), ("A4", "B2"), ("A4", "B3"), ("A3", "B1"), ("A3", "B2"), ("A3", "B3"), ("A4", "A3"),
         ("A3", "A1"), ("A3", "A2"), ("A4", "A6"), ("A6", "A7"), ("A4", "A8"), ("A4", "A9")]
P_CLIP = 0.01            # log-loss: risks are kept within 1–99%
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
OUT_COLOR = {"unassisted": "#c2c2c2", "assisted": ORANGE, "twin": BLUE}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "axes.titlesize": 10, "axes.titleweight": "bold",
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight", "figure.facecolor": "white"})


class Preds:
    """score[variant] = array [repeats, calvings, cutoffs, 2], NaN where not predicted."""

    def __init__(self, run: Path, n: int):
        files = sorted((run / "preds").glob("*.parquet"))
        if not files:
            raise SystemExit(f"no predictions in {run / 'preds'}")
        T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        self.h = np.sort(T.h_min.unique())
        self.score, self.fold = {}, {}
        for v, g in T.groupby("variant"):
            R = np.sort(g["repeat"].unique())
            a = np.full((len(R), n, len(self.h), 2), np.nan)
            fo = np.full((len(R), n), -1)
            r, c = np.searchsorted(R, g["repeat"]), np.searchsorted(self.h, g.h_min)
            a[r, g.event, c] = g[["score_assisted", "score_twin"]].to_numpy()
            fo[r, g.event] = g.fold
            self.score[v], self.fold[v] = a, fo
        counts = {v: len(a) for v, a in self.score.items() if v not in ("A5", "A10")}
        if len(set(counts.values())) > 1:
            log(f"WARNING: not every model has all repeats yet: {counts}")

    def at(self, v: str, h: float, head: int) -> np.ndarray:
        """[repeats, calvings]"""
        return self.score[v][:, :, np.searchsorted(self.h, int(h * 60)), head]

    def has(self, v: str, h: float) -> bool:
        m = int(h * 60)
        return v in self.score and m in self.h and np.isfinite(self.at(v, h, 0)).any()


def auroc(s: np.ndarray, y: np.ndarray, W: np.ndarray, folds: np.ndarray | None = None) -> np.ndarray:
    """AUROC of scores [repeats, n] for each row of weights W [B, n] (how often a
    calving was drawn), averaged over repeats. With folds [repeats, n], only pairs
    of calvings from the same fold count."""
    out = []
    for r, x in enumerate(s):
        ok = np.isfinite(x)
        p, q = ok & (y == 1), ok & (y == 0)
        S = (x[p][:, None] > x[q][None]) + 0.5 * (x[p][:, None] == x[q][None])
        a, b = W[:, p], W[:, q]
        with np.errstate(invalid="ignore", divide="ignore"):
            if folds is None:
                out.append(((a @ S) * b).sum(1) / (a.sum(1) * b.sum(1)))
            else:
                same = (folds[r][p][:, None] == folds[r][q][None]).astype(float)
                out.append(((a @ (S * same)) * b).sum(1) / ((a @ same) * b).sum(1))
    return np.mean(out, 0)


def ci(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, [2.5, 97.5])) if len(x) else (np.nan, np.nan)


def avg_precision(x, y) -> float:
    from sklearn.metrics import average_precision_score
    ok = np.isfinite(x)
    return average_precision_score(y[ok], x[ok])


def sens_at_spec(x, y, spec: float) -> float:
    """Share of positives above the lowest threshold that keeps at least `spec` of the negatives below."""
    ok = np.isfinite(x)
    neg = np.sort(x[ok & (y == 0)])
    return float((x[ok & (y == 1)] > neg[int(np.ceil(spec * len(neg))) - 1]).mean())


def metrics(P: Preds, y, W, cfg) -> pd.DataFrame:
    rows, one = [], np.ones((1, y.shape[0]))
    for v in P.score:
        if v in ("A5", "A10"):              # reported in their own tables
            continue
        for h in cfg["cutoffs"]["eval_h"]:
            if not P.has(v, h):
                continue
            for j, head in enumerate(HEADS):
                s, t = P.at(v, h, j), y[:, j]
                ok = np.isfinite(s[0])
                if not 0 < t[ok].sum() < ok.sum():
                    continue
                rate_only = v == "B0"       # one constant per fold: ranking means nothing
                lo, hi = (np.nan, np.nan) if rate_only else ci(auroc(s, t, W, P.fold[v]))
                rows.append({
                    "variant": v, "outcome": head, "cutoff_h": h,
                    "flagged": h in cfg["cutoffs"]["flagged_h"], "n": int(ok.sum()),
                    "positives": int(t[ok].sum()), "prevalence": t[ok].mean(),
                    "auroc": np.nan if rate_only else auroc(s, t, one, P.fold[v])[0], "auroc_lo": lo, "auroc_hi": hi,
                    "auroc_pooled": np.nan if rate_only else auroc(s, t, one)[0],
                    "avg_precision": t[ok].mean() if rate_only else np.mean([avg_precision(x, t) for x in s]),
                    "brier": np.nanmean((np.clip(s, 0, 1) - t) ** 2),
                    "sensitivity": np.nan if rate_only else
                    np.mean([sens_at_spec(x, t, cfg["evaluate"]["specificity"]) for x in s])})
    return pd.DataFrame(rows)


def differences(P: Preds, y, W, cfg) -> pd.DataFrame:
    rows, one = [], np.ones((1, y.shape[0]))
    for a, b in PAIRS:
        for h in cfg["cutoffs"]["eval_h"]:
            if not (P.has(a, h) and P.has(b, h)):
                continue
            for j, head in enumerate(HEADS):
                sa, sb = P.at(a, h, j), P.at(b, h, j)
                f = lambda w: auroc(sa, y[:, j], w, P.fold[a]) - auroc(sb, y[:, j], w, P.fold[b])
                lo, hi = ci(f(W))
                rows.append({"model": a, "against": b, "outcome": head, "cutoff_h": h,
                             "auroc_difference": f(one)[0], "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def thresholds(P: Preds, v: str, y, cfg, h=None) -> np.ndarray:
    """[repeats, calvings, 2]: the alarm threshold for each calving, set on the
    calvings of the other folds only: the given share of their negatives stays
    below it. The model doesn't know the cutoff, so all cutoffs from 2 h up share
    one threshold; a baseline is refitted per cutoff and gets one for each (h)."""
    S, fold = P.score[v], P.fold[v]
    use = P.h >= 120 if h is None else P.h == int(h * 60)
    out = np.full((*S.shape[:2], 2), np.nan)
    for r in range(len(S)):
        for f in np.unique(fold[r][fold[r] >= 0]):
            other = (fold[r] >= 0) & (fold[r] != f)
            for j in range(2):
                neg = S[r][other & (y[:, j] == 0)][:, use, j]
                out[r, fold[r] == f, j] = np.nanquantile(neg, cfg["evaluate"]["specificity"])
    return out


def three_class(P: Preds, y, y3, cfg) -> pd.DataFrame:
    rows = []
    for v in P.score:
        if v in ("A5", "A10", "B0"):
            continue
        for h in cfg["cutoffs"]["eval_h"]:
            if not P.has(v, h):
                continue
            T = thresholds(P, v, y, cfg, h if v.startswith("B") else None)
            M = []
            for r in range(len(P.score[v])):
                s = np.stack([P.at(v, h, j)[r] for j in range(2)], 1)
                ok = np.isfinite(s[:, 0])
                hot = s > T[r]
                pred = np.where(hot[:, 1], 2, np.where(hot[:, 0], 1, 0))
                M.append(np.histogram2d(y3[ok], pred[ok], bins=[range(4), range(4)])[0])
            f1, ba = [], []
            for m in M:
                tp, true, said = np.diag(m), m.sum(1), m.sum(0)
                there = true > 0
                f1.append(np.mean((2 * tp / np.maximum(true + said, 1))[there]))
                ba.append(np.mean((tp / np.maximum(true, 1))[there]))
            m = np.mean(M, 0)
            rows.append({"variant": v, "cutoff_h": h, "macro_f1": np.mean(f1), "balanced_accuracy": np.mean(ba),
                         **{f"{CLASSES[a]}_called_{CLASSES[b]}": round(m[a, b], 2)
                            for a in range(3) for b in range(3)}})
    return pd.DataFrame(rows)


def log_loss(p, t):
    p = np.clip(p, P_CLIP, 1 - P_CLIP)
    return -(t * np.log(p) + (1 - t) * np.log(1 - p))


def vision_effect(P: Preds, y, y3, cow, cfg, rng) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for h in cfg["cutoffs"]["eval_h"]:
        if not (P.has("A5", h) and P.has("A4", h)):
            continue
        for j, head in enumerate(HEADS):
            full, blind = P.at("A4", h, j), P.at("A5", h, j)
            for e in np.flatnonzero(np.isfinite(blind[0])):
                rows.append({"cow_id": cow[e], "type": CLASSES[y3[e]], "outcome": head, "cutoff_h": h,
                             "risk_with_vision": np.clip(full[:, e], 0, 1).mean(),
                             "risk_without": np.clip(blind[:, e], 0, 1).mean(),
                             "log_loss_with": log_loss(full[:, e], y[e, j]).mean(),
                             "log_loss_without": log_loss(blind[:, e], y[e, j]).mean()})
    T = pd.DataFrame(rows)
    S = []
    for (head, h), g in (T.groupby(["outcome", "cutoff_h"]) if len(T) else ()):
        d = (g.log_loss_with - g.log_loss_without).to_numpy()
        b = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        S.append({"outcome": head, "cutoff_h": h, "calvings": len(d),
                  "mean_risk_change": (g.risk_with_vision - g.risk_without).abs().mean(),
                  "log_loss_difference": d.mean(), "lo": ci(b)[0], "hi": ci(b)[1]})
    return T, pd.DataFrame(S)


def transfer(P: Preds, y, period, cow, cfg) -> pd.DataFrame:
    """Where July's few positives rank among July calvings, 1 = highest risk."""
    rows = []
    for h in cfg["cutoffs"]["eval_h"]:
        if not (P.has("A10", h) and P.has("A3", h)):
            continue
        for j, head in enumerate(HEADS):
            a, b = P.at("A10", h, j).mean(0), P.at("A3", h, j).mean(0)
            ok = np.isfinite(a) & np.isfinite(b) & (period == "jul")
            for e in np.flatnonzero(ok & (y[:, j] == 1)):
                rows.append({"cow_id": cow[e], "outcome": head, "cutoff_h": h, "july_calvings": int(ok.sum()),
                             "rank_trained_on_autumn": int((a[ok] > a[e]).sum()) + 1,
                             "rank_cross_validated": int((b[ok] > b[e]).sum()) + 1})
    return pd.DataFrame(rows)


def earliest(P: Preds, v: str, y, y3, cow, cfg) -> pd.DataFrame:
    T, S, rows = thresholds(P, v, y, cfg), P.score[v], []
    for r in range(len(S)):
        for e in range(S.shape[1]):
            ok = np.isfinite(S[r, e, :, 0])
            if not ok.any():
                continue
            for j, head in enumerate(HEADS):
                on = S[r, e, ok, j] > T[r, e, j]          # from 1 h before calving backwards
                k = len(on) if on.all() else int(np.argmin(on))
                rows.append({"repeat": r, "cow_id": cow[e], "type": CLASSES[y3[e]], "outcome": head,
                             "is_positive": bool(y[e, j]), "longest_seen_h": P.h[ok].max() / 60,
                             "alarm_from_h": P.h[ok][k - 1] / 60 if k else np.nan})
    return pd.DataFrame(rows)


# ── figures ──────────────────────────────────────────────────────────────────

def save(fig, out: Path, name: str):
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_{name}.{ext}")
    plt.close(fig)


def fig_lead_time(M: pd.DataFrame, main: str, out: Path):
    shown = [v for v in (main, "B1", "B3") if v in set(M.variant)]
    hs = sorted(M.cutoff_h.unique(), reverse=True)
    fig, ax = plt.subplots(2, 2, figsize=(8, 5.4), sharex=True, sharey="row", constrained_layout=True)
    for c, head in enumerate(HEADS):
        for k, v in enumerate(shown):
            g = M[(M.variant == v) & (M.outcome == head)].set_index("cutoff_h").reindex(hs)
            x, col = np.arange(len(hs)) + (k - (len(shown) - 1) / 2) * 0.13, (BLUE, ORANGE, AQUA)[k]
            for r, m in enumerate(("auroc", "avg_precision")):
                ax[r, c].plot(x, g[m], color=col, lw=2, marker="o", ms=5.5, mec="white", mew=1, label=NAMES[v])
                fl = g.flagged.fillna(False).to_numpy(bool)
                ax[r, c].plot(x[fl], g[m][fl], "o", ms=5.5, mfc="white", mec=col, mew=1.5, ls="none")
            ax[0, c].vlines(x, g.auroc_lo, g.auroc_hi, color=col, lw=1, alpha=0.6)
        g = M[(M.outcome == head) & (M.variant == shown[0])]
        ax[0, c].axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax[1, c].axhline(g.prevalence.mean(), color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax[0, c].set_title(f"{head.capitalize()} ({g.positives.max()} of {g.n.max()} calvings)")
        ax[1, c].set_xticks(range(len(hs)), [f"{h:g}" for h in hs])
        ax[1, c].set_xlabel("Hours before calving")
    ax[0, 0].set_ylim(0, 1.02)
    ax[1, 0].set_ylim(0, None)
    ax[0, 0].set_ylabel("AUROC, 95% interval")
    ax[1, 0].set_ylabel("Average precision")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper left", ncols=3)
    fig.supxlabel("Dashed: no skill (0.5; the outcome's rate). Hollow: 1 h, staff may already be with the cow.",
                  fontsize=8, color=INK2)
    save(fig, out, "lead_time")


def fig_paths(P: Preds, v: str, y, y3, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.4), sharex=True, constrained_layout=True)
    x = P.h / 60
    for j, head in enumerate(HEADS):
        R = np.clip(P.score[v][..., j], 0, 1).mean(0) * 100
        for e in np.argsort(y[:, j], kind="stable"):
            on = y[e, j] == 1
            ax[j].plot(x, R[e], color=OUT_COLOR[head] if on else AXIS, lw=1.6 if on else 0.6, alpha=1 if on else 0.6)
        ax[j].plot([], [], color=OUT_COLOR[head], lw=1.6, label=head.capitalize())
        ax[j].plot([], [], color=AXIS, lw=1, label="Other calvings")
        ax[j].legend(loc="upper left", fontsize=8)
        ax[j].set_title(f"Predicted risk: {head}")
        ax[j].set_ylim(0, None)
        ax[j].set_xlabel("Hours before calving")
        ax[j].set_xlim(24, 1)
        ax[j].set_xticks([24, 18, 12, 6, 4, 2, 1])
    ax[0].set_ylabel("Risk (%)")
    save(fig, out, "risk_paths")


def fig_importance(I: pd.DataFrame, y, out: Path):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [BLUE, "#efefef", "#ec4647"])
    cmap.set_bad("white")
    hs = sorted(I.h_min.unique())
    fig, ax = plt.subplots(len(hs), 2, figsize=(8, 1.2 + 1.25 * len(hs)), constrained_layout=True,
                           sharex=True, sharey=True, squeeze=False)
    rows, lab = [], []
    for inp in ("collar", "vision"):
        for pos in (True, False):
            rows.append((inp, pos))
            lab.append(f"{inp.capitalize()}, {'this outcome' if pos else 'others'}")
    Z = {}
    for a, h in enumerate(hs):
        for j, head in enumerate(HEADS):
            z = np.full((4, 72), np.nan)
            for k, (inp, pos) in enumerate(rows):
                g = I[(I.h_min == h) & (I.input == inp) & (y[I.event, j] == int(pos))]
                m = g.groupby("hours_before_cutoff")[f"d_{head}"].mean()
                z[k, m.index] = -m.to_numpy() * 100          # what the hour adds
            Z[a, j] = z
    top = max(np.nanmax(np.abs(z)) for z in Z.values()) or 1
    for (a, j), z in Z.items():
        im = ax[a, j].imshow(z, aspect="auto", cmap=cmap, vmin=-top, vmax=top, extent=[-0.5, 71.5, 3.5, -0.5],
                             interpolation="nearest")
        ax[a, j].set_yticks(range(4), lab)
        ax[a, j].grid(False)
        ax[a, j].set_xlim(71.5, -0.5)
        ax[a, j].set_xticks([72 - 0.5, 48, 24, 12, 0], ["72", "48", "24", "12", "0"])
        ax[a, j].set_title(f"{HEADS[j].capitalize()} risk, {hs[a] / 60:g} h before")
        if a == len(hs) - 1:
            ax[a, j].set_xlabel("Hours before the cutoff")
    fig.colorbar(im, ax=ax, shrink=0.8, label="Risk this hour adds\n(percentage points)")
    save(fig, out, "hours_that_matter")


def fig_ablations(M: pd.DataFrame, out: Path):
    vs = [v for v in NAMES if v in set(M.variant) and v != "B0"]
    fig, ax = plt.subplots(1, 2, figsize=(8, 0.9 + 0.32 * len(vs)), sharey=True, sharex=True, constrained_layout=True)
    for j, head in enumerate(HEADS):
        for k, (h, col) in enumerate(((24, AQUA), (2, BLUE))):
            g = M[(M.outcome == head) & (M.cutoff_h == h)].set_index("variant").reindex(vs)
            yy = np.arange(len(vs)) + (k - 0.5) * 0.3
            ax[j].hlines(yy, g.auroc_lo, g.auroc_hi, color=col, lw=1.2, alpha=0.6)
            ax[j].plot(g.auroc, yy, "o", color=col, ms=6, mec="white", mew=1, label=f"{h} h before calving")
        ax[j].axvline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax[j].set_title(head.capitalize())
        ax[j].set_xlabel("AUROC, 95% interval")
        ax[j].grid(axis="x")
        ax[j].grid(False, axis="y")
        ax[j].set_xlim(0, 1.02)
    ax[0].set_yticks(range(len(vs)), [f"{NAMES[v]} ({v})" for v in vs])
    ax[0].invert_yaxis()
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper left", ncols=2)
    save(fig, out, "ablations")


def fig_confusion(C: pd.DataFrame, main: str, out: Path):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#84b9f3", "#1b64be"])
    g = C[(C.variant == main) & C.cutoff_h.isin([24, 6, 2])].sort_values("cutoff_h", ascending=False)
    fig, ax = plt.subplots(1, len(g), figsize=(2.8 * len(g) + 0.6, 2.9), sharey=True, constrained_layout=True,
                           squeeze=False)
    for a, (_, r) in zip(ax[0], g.iterrows()):
        m = np.array([[r[f"{t}_called_{p}"] for p in CLASSES] for t in CLASSES])
        share = m / np.maximum(m.sum(1, keepdims=True), 1e-9)
        a.imshow(share, cmap=cmap, vmin=0, vmax=1)
        for i in range(3):
            for k in range(3):
                a.text(k, i, f"{m[i, k]:.1f}".removesuffix(".0"), ha="center", va="center",
                       color="white" if share[i, k] > 0.6 else INK)
        a.set_xticks(range(3), [c.capitalize() for c in CLASSES], fontsize=8)
        a.set_yticks(range(3), [c.capitalize() for c in CLASSES])
        a.grid(False)
        a.spines[:].set_visible(False)
        a.tick_params(length=0)
        a.set_title(f"{r.cutoff_h:g} h before calving")
        a.set_xlabel("Called")
    ax[0, 0].set_ylabel("True type")
    save(fig, out, "confusion")


def fig_earliest(E: pd.DataFrame, out: Path):
    G = E.groupby(["outcome", "cow_id", "type", "is_positive"], as_index=False).agg(
        h=("alarm_from_h", lambda x: x.fillna(0).median()))
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(1, 2, figsize=(8, 2.6), sharey=True, constrained_layout=True)
    for j, head in enumerate(HEADS):
        for k, pos in enumerate((True, False)):
            g = G[(G.outcome == head) & (G.is_positive == pos)]
            called = g[g.h > 0]
            ax[j].plot(called.h, k + rng.uniform(-0.22, 0.22, len(called)), "o", ms=6, mec="white", mew=0.8,
                       color=OUT_COLOR[head] if pos else "#9c9c9c")
            ax[j].text(0.02, k + 0.42, f"{len(called)} of {len(g)} called", fontsize=8, color=INK2,
                       transform=ax[j].get_yaxis_transform())
        ax[j].set_title(f"Alarm: {head}")
        ax[j].set_xlim(25, 0)
        ax[j].set_ylim(1.6, -0.5)
        ax[j].set_xticks([24, 18, 12, 6, 2])
        ax[j].set_xlabel("Alarm on from (hours before calving)")
        ax[j].grid(axis="x")
        ax[j].grid(False, axis="y")
    ax[0].set_yticks([0, 1], ["This outcome", "Others"])
    save(fig, out, "earliest_call")


# ── main ─────────────────────────────────────────────────────────────────────

def md_table(df: pd.DataFrame) -> str:
    f = lambda x: "" if isinstance(x, float) and np.isnan(x) else f"{x:.3f}" if isinstance(x, float) else str(x)
    return "\n".join(["| " + " | ".join(df.columns) + " |", "|" + " --- |" * df.shape[1]]
                     + ["| " + " | ".join(f(x) for x in r) + " |" for r in df.itertuples(index=False)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="used only to find the runs and the windows")
    ap.add_argument("--run", default=None)
    ap.add_argument("--compare", default=None, metavar="RUN", help="an earlier, already evaluated run")
    args = ap.parse_args()
    here = load_config(args.config)
    run = find_run(here, args.run)
    cfg = load_config(run / "model.yaml")          # the settings the run was made with
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    if sha(cfg["paths"]["windows"]) != info["inputs"]["windows"]["sha256"]:
        raise SystemExit(f"{cfg['paths']['windows']} has changed since this run was made: "
                         "evaluate a run before rebuilding the windows, or put the old file back")
    W = get_windows(cfg)
    y, y3, cow, period = np.asarray(W.y), np.asarray(W.y3), np.asarray(W.cow_id), np.asarray(W.period)
    NAMES["A6"] = {"summary": "Token network", "token": "Summary network"}[cfg["main"]]
    if cfg["main"] == "token":                     # A7 is then the full model without pretraining
        PAIRS[PAIRS.index(("A6", "A7"))] = ("A4", "A7")
    P = Preds(run, len(y))
    out = run / "eval"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(cfg["evaluate"]["seed"])
    B = rng.multinomial(len(y), np.full(len(y), 1 / len(y)), cfg["evaluate"]["bootstrap"]).astype(float)

    M, D = metrics(P, y, B, cfg), differences(P, y, B, cfg)
    C = three_class(P, y, y3, cfg)
    V, VS = vision_effect(P, y, y3, cow, cfg, rng)
    tables = {"metrics": M, "differences": D, "three_class": C, "vision_effect": V,
              "transfer_july": transfer(P, y, period, cow, cfg)}
    main_v = next((v for v in ("A4", "A3") if v in P.score), None)
    if main_v:
        tables["earliest_call"] = earliest(P, main_v, y, y3, cow, cfg)
    imp = [pd.read_parquet(f) for f in sorted(run.glob("importance_r*.parquet"))]
    if imp:
        I = pd.concat(imp)
        tables["importance"] = I.assign(positive_assisted=y[I.event, 0], positive_twin=y[I.event, 1]).groupby(
            ["h_min", "input", "hours_before_cutoff"], as_index=False).agg(
                d_assisted=("d_assisted", "mean"), d_twin=("d_twin", "mean"), calvings=("d_twin", "count"))
        fig_importance(I, y, out)
    for k, t in tables.items():
        if len(t):
            t.to_csv(out / f"{k}.csv", index=False, float_format="%.5g")
    fig_lead_time(M, main_v or "B2", out)
    fig_ablations(M, out)
    if main_v:
        fig_paths(P, main_v, y, y3, out)
        fig_confusion(C, main_v, out)
        fig_earliest(tables["earliest_call"], out)

    show = M[M.cutoff_h.isin([24, 6, 2])]
    text = [f"# Calving-type model, run {run.name}", "",
            f"{len(y)} calvings: {int(y[:, 0].sum())} assisted, {int(y[:, 1].sum())} twin. "
            f"Windows file {info['inputs']['windows']['sha256']}, vision from "
            f"{(info.get('windows_meta') or {}).get('timeline') or 'no timeline'}, code {info.get('git_commit')}.", "",
            "With this few positives the intervals are wide; read a difference between two models only "
            "from differences.csv, where it is paired. AUROC compares calvings of the same fold.", ""]
    for head in HEADS:
        g = show[show.outcome == head]
        text += [f"## {head.capitalize()}", "", md_table(g[["variant", "cutoff_h", "n", "positives", "auroc",
                 "auroc_lo", "auroc_hi", "avg_precision", "prevalence", "brier", "sensitivity"]]), ""]
    text += ["## Three classes", "", md_table(C[C.cutoff_h.isin([24, 6, 2])][["variant", "cutoff_h", "macro_f1",
                                                                             "balanced_accuracy"]]), ""]
    if len(VS):
        text += ["## Vision removed (A5)", "", "Same calvings with and without their vision. Risk change is absolute; "
                 "a log-loss difference below 0 means vision helped.", "", md_table(VS), ""]
    if args.compare:
        old = find_run(here, args.compare)
        O = pd.read_csv(old / "eval" / "metrics.csv")
        N, note = M, []
        if "auroc_pooled" not in O:               # evaluated before AUROC was scored within folds
            N = M.assign(auroc=M.auroc_pooled)
            note = [f"Run {old.name} was evaluated before AUROC was scored within folds, so both runs' AUROC here "
                    "is the pooled one, usually lower than in the tables above.", ""]
        J = N.merge(O, on=["variant", "outcome", "cutoff_h"], suffixes=("", "_old"))
        J["auroc_change"] = J.auroc - J.auroc_old
        J["brier_change"] = J.brier - J.brier_old
        J = J[["variant", "outcome", "cutoff_h", "n_old", "n", "auroc_old", "auroc", "auroc_change",
               "brier_old", "brier", "brier_change"]]
        J.to_csv(out / f"compare_{old.name}.csv", index=False, float_format="%.5g")
        text += [f"## Against run {old.name}", "", *note, md_table(J[J.cutoff_h.isin([24, 6, 2]) & J.variant.isin(["A3", "A4"])]), ""]
    (out / "summary.md").write_text("\n".join(text), encoding="utf-8")
    log(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
plot_feature_clusters.py: every input feature of the calving-type model, one dot
per calving, coloured by outcome. Shows whether the outcomes form clusters.

  herd     one column of dots per outcome for each herd-record value
  collar   per channel: the average over the last 72 h (x) against the last 6 h (y)
           before the cutoff. On the dashed line = no change; the model reads the
           same averages
  vision   one column per outcome: averages over the 5-minute windows where she was named
  overall  all features of a group squeezed into two axes (principal components)
  risks    the model's two predicted risks against each other

A calving that is both assisted and twin counts as twin, as in training. The
number in a panel is the AUROC of that single value against the unassisted
calvings: 0.5 = no separation, 0 or 1 = complete. It describes these calvings
and is not a prediction result; with this many panels some are far from 0.5 by chance.

Output: <run>/eval/fig_features_*.png and .pdf, features.csv (one row per calving)

Usage (from scripts/model/):
    python3 plot_feature_clusters.py --run first              # features and predictions of a run
    python3 plot_feature_clusters.py --run first --hours 6    # what was known 6 h before calving
    ... --ledger FILE     # also the herd record of every calving in the ledger
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import build_training_windows as btw
import collar_features as cf
from evaluate_calving_model import INK, INK2, ORANGE, BLUE, plt, save
from model_common import CLASSES, DEFAULT_CONFIG, PER_HOUR, Scaler, find_run, get_windows, load_config, log, \
    usable_cutoffs

LONG, SHORT = 72, 6           # hours averaged on the x and y axis of the collar panels
STYLE = {"unassisted": dict(color="#a6a6a6", marker="o", s=16, alpha=0.6, lw=0.3, zorder=2),
         "assisted": dict(color=ORANGE, marker="^", s=40, alpha=0.95, lw=0.6, zorder=4),
         "twin": dict(color=BLUE, marker="s", s=30, alpha=0.95, lw=0.6, zorder=3)}
HERD_TITLE = {"days_pregnant": "Days pregnant", "days_dry": "Days dry", "days_in_milk": "Days in milk",
              "milk_at_dryoff": "Milk at dry-off"}
MEASURE = {"f12_mean": "f12", "f23_mean": "f23", "v_mean": "v", "kin_x": "Kinetic X", "kin_y": "Kinetic Y",
           "kin_z": "Kinetic Z", "kin_r": "Kinetic R"}
VISION_TITLE = {"vis_s": "Seconds seen per 5 min", "lying_share": "Share of time lying", "lie_downs": "Lie-downs per 5 min",
                "stand_ups": "Stand-ups per 5 min", "move_rate": "Movement rate", "id_conf": "Identity confidence"}


def dots(ax, x, y, y3):
    for c, name in enumerate(CLASSES):
        k = y3 == c
        ax.scatter(x[k], y[k], edgecolors="white", linewidths=STYLE[name]["lw"],
                   **{a: b for a, b in STYLE[name].items() if a != "lw"})


def separation(v, y3) -> str:
    """AUROC of one value, each rare outcome against the unassisted calvings."""
    out = []
    for c in (1, 2):
        a, b = v[(y3 == c) & np.isfinite(v)], v[(y3 == 0) & np.isfinite(v)]
        if len(a) >= 3 and len(b) >= 3:
            d = a[:, None] - b[None]
            out.append(f"{CLASSES[c]} {((d > 0) + 0.5 * (d == 0)).mean():.2f}")
    return "AUROC: " + ", ".join(out) if out else ""


def swarm(v, half=0.36, bins=40) -> np.ndarray:
    """Sideways offsets that keep dots of similar value apart."""
    x = np.zeros(len(v))
    span = np.ptp(v) or 1.0
    b = np.floor((v - v.min()) / span * bins).astype(int)
    most = max(np.bincount(b).max(), 12)
    for i in np.unique(b):
        k = np.flatnonzero(b == i)
        k = k[np.argsort(v[k], kind="stable")]
        side = np.arange(len(k)) - (len(k) - 1) / 2
        x[k] = side * 2 * half / most
    return x


def legend(fig, y3, note: str):
    h = [plt.Line2D([], [], ls="", marker=STYLE[n]["marker"], color=STYLE[n]["color"], ms=6,
                    label=f"{n.capitalize()} ({(y3 == c).sum()})") for c, n in enumerate(CLASSES)]
    fig.legend(handles=h, loc="outside upper left", ncols=3)
    fig.supxlabel(note, fontsize=8, color=INK2, x=0.01, ha="left")


def columns(ax, v, y3):
    """One column of dots per outcome, with its median."""
    for c in range(3):
        k = np.flatnonzero((y3 == c) & np.isfinite(v))
        if not len(k):
            continue
        dots(ax, c + swarm(v[k]), v[k], y3[k])
        ax.hlines(np.median(v[k]), c - 0.4, c + 0.4, color=INK, lw=1.4, zorder=5)
    ax.set_xticks(range(3), [n.capitalize() for n in CLASSES])
    ax.set_xlim(-0.55, 2.55)


def fig_herd(H, y3, out: Path, name: str, who: str):
    H = pd.DataFrame(H, columns=btw.HERD_NAMES)
    parity = H.parity_1 * 1 + H.parity_2 * 2 + H.parity_3plus * 3
    fig, ax = plt.subplots(2, 3, figsize=(10, 6.6), constrained_layout=True)
    ax = ax.ravel()
    rng = np.random.default_rng(0)
    for c in range(3):
        k = np.flatnonzero(y3 == c)
        dots(ax[0], c + rng.uniform(-0.34, 0.34, len(k)), parity.to_numpy()[k] + rng.uniform(-0.3, 0.3, len(k)), y3[k])
    ax[0].set_xticks(range(3), [n.capitalize() for n in CLASSES])
    ax[0].set_yticks([1, 2, 3], ["1st", "2nd", "3rd+"])
    ax[0].grid(False)
    ax[0].set_title("Calving number", pad=16)
    ax[0].text(0, 1.02, separation(parity.to_numpy(float), y3), transform=ax[0].transAxes, fontsize=8, color=INK2)
    later = parity.to_numpy() > 1
    for a, f in zip(ax[1:5], HERD_TITLE):
        v = H[f].to_numpy(float).copy()
        title = HERD_TITLE[f]
        if f != "days_pregnant":            # a first calving has no earlier lactation
            v[~later] = np.nan
            title += " (later calvings only)"
        columns(a, v, y3)
        a.set_title(title, pad=16)
        a.text(0, 1.02, separation(v, y3), transform=a.transAxes, fontsize=8, color=INK2)
    a = ax[5]
    for c in range(3):
        k = np.flatnonzero((y3 == c) & H.prior_twin.notna().to_numpy())
        if len(k):
            dots(a, c + rng.uniform(-0.3, 0.3, len(k)), H.prior_twin.to_numpy(float)[k] + rng.uniform(-0.15, 0.15, len(k)), y3[k])
    a.set_xticks(range(3), [n.capitalize() for n in CLASSES])
    a.set_xlim(-0.55, 2.55)
    a.set_yticks([0, 1], ["No", "Yes"])
    a.set_ylim(-0.6, 1.6)
    if not H.prior_twin.notna().any():
        a.text(0.5, 0.5, "no data", transform=a.transAxes, ha="center", color=INK2)
    a.grid(False)
    a.set_title("Twins at the previous calving", pad=16)
    a.text(0, 1.02, f"known for {int(H.prior_twin.notna().sum())} calvings; previous assisted: "
           f"{int(np.nansum(H.prior_assisted))} yes", transform=a.transAxes, fontsize=8, color=INK2)
    legend(fig, y3, f"{who}. One dot per calving, black line = median. AUROC 0.5 = no separation from unassisted.")
    save(fig, out, name)


def mean_last(x, hours):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)             # no data gives NaN
        return np.nanmean(x[:, -hours * PER_HOUR:], 1)


def fig_pairs(X, Y, titles, y3, out: Path, name: str, note: str, unit: str, ncols: int = 4):
    n = len(titles)
    rows = -(-n // ncols)
    fig, ax = plt.subplots(rows, ncols, figsize=(2.75 * ncols, 2.95 * rows + 0.5), constrained_layout=True, squeeze=False)
    for j, a in enumerate(ax.ravel()):
        if j >= n:
            a.axis("off")
            continue
        x, y = X[:, j], Y[:, j]
        k = np.isfinite(x) & np.isfinite(y)
        a.set_title(titles[j], pad=16)
        a.grid(True, axis="both")
        if not k.any():
            a.text(0.5, 0.5, "no data", transform=a.transAxes, ha="center", color=INK2)
            continue
        dots(a, x[k], y[k], y3[k])
        lo, hi = min(x[k].min(), y[k].min()), max(x[k].max(), y[k].max())
        a.plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=(0, (4, 3)), zorder=1)
        a.text(0, 1.02, separation(y, y3), transform=a.transAxes, fontsize=7.5, color=INK2)
    fig.supylabel(f"Last {SHORT} h{unit}", fontsize=9, color=INK2)
    legend(fig, y3, note)
    save(fig, out, name)


def two_axes(X, clip):
    """First two principal components of the scaled columns; missing values at the median."""
    X = X[:, np.isfinite(X).any(0)]
    Z = Scaler(X, np.zeros(X.shape[1], bool), clip)(X, flags=False).astype(float)
    Z -= Z.mean(0)
    U, s, _ = np.linalg.svd(Z, full_matrices=False)
    return U[:, :2] * s[:2], s[:2] ** 2 / (s ** 2).sum()


def fig_overall(groups: dict, y3, clip, out: Path, name: str, who: str):
    fig, ax = plt.subplots(1, len(groups), figsize=(4.2 * len(groups), 4.3), constrained_layout=True, squeeze=False)
    for a, (title, X) in zip(ax[0], groups.items()):
        P, share = two_axes(X, clip)
        dots(a, P[:, 0], P[:, 1], y3)
        a.grid(True, axis="both")
        a.set_title(title)
        a.set_xlabel(f"Component 1 ({share[0]:.0%} of the variation)")
        a.set_ylabel(f"Component 2 ({share[1]:.0%})")
    legend(fig, y3, f"{who}. Dots close together = calvings with similar features.")
    save(fig, out, name)


def fig_risks(R, y3, out: Path, name: str, what: str):
    """R [calvings, 2]: predicted risk of assisted and twin."""
    R = np.clip(R, 0, 1) * 100
    k = np.isfinite(R).all(1)
    fig, ax = plt.subplots(figsize=(5.4, 4.8), constrained_layout=True)
    dots(ax, R[k, 0], R[k, 1], y3[k])
    ax.grid(True, axis="both")
    ax.set_xlabel("Predicted risk: assisted (%)")
    ax.set_ylabel("Predicted risk: twin (%)")
    ax.set_title("Model output")
    legend(fig, y3[k], what)
    save(fig, out, name)


def mean_scores(files, n: int, h_min: int) -> np.ndarray:
    T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    T = T[T.h_min == h_min].groupby("event")[["score_assisted", "score_twin"]].mean()
    return T.reindex(range(n)).to_numpy()


def ledger_record(path, farm: str, S: dict):
    """(herd record, outcome) of every calving in the ledger."""
    L = btw.read_ledger(btw.get_ledger(path, farm, S), farm, {**S, "periods": {"all": ["1990-01-01", "2100-01-01"]}}, None)
    return L, btw.herd_record(L).astype(float), np.where(L.twin == 1, 2, L.assisted)


def fig_vision(V, names, y3, h: float, out: Path):
    """V [calvings, features]: averages over the named windows, NaN without video."""
    seen = np.isfinite(V).any(1)
    F = [j for j in range(len(names)) if np.isfinite(V[:, j]).any()]
    ncols = 3
    rows = -(-len(F) // ncols)
    fig, ax = plt.subplots(rows, ncols, figsize=(10, 3.1 * rows + 0.4), constrained_layout=True, squeeze=False)
    for a in ax.ravel()[len(F):]:
        a.axis("off")
    for j, a in zip(F, ax.ravel()):
        columns(a, V[:, j], y3)
        a.set_title(VISION_TITLE.get(names[j], names[j]))
    legend(fig, y3[seen], f"Only the {seen.sum()} calvings with named video: too few to compare outcomes. "
           f"Average over the last {LONG} h, data up to {h:g} h before calving.")
    save(fig, out, "features_vision")


def fig_window_features(b: dict, W, y3, h: float, clip: float, out: Path) -> pd.DataFrame:
    """Collar, vision and overall figures from a get_batch(); returns the table of values."""
    ch, M = list(W.collar_channels), list(cf.MEASURES)
    c_long, c_short = mean_last(b["collar"], LONG), mean_last(b["collar"], SHORT)
    who = f"{len(y3)} calvings, data up to {h:g} h before calving"
    for kind, unit, note in (("level", " (1 = the spread between all cows)", "Level against all cows"),
                             ("change", " (1 = her own usual spread)", "Change against the cow's own normal")):
        ix = [ch.index(f"{m}_{kind}") for m in M]
        fig_pairs(c_long[:, ix], c_short[:, ix], [MEASURE[m] for m in M], y3, out, f"features_collar_{kind}",
                  f"{note}. x: average over the last {LONG} h; y: last {SHORT} h. Dashed: no difference. {who}. "
                  "AUROC is for the y value.", unit)
    table = {"cow_id": np.asarray(W.cow_id), "outcome": [CLASSES[c] for c in y3]}
    table |= dict(zip(W.herd_names, b["herd"].T))
    for j, name in enumerate(ch):
        if name.startswith("tod") or name == "no_history":
            continue
        table |= {f"{name}_{LONG}h": c_long[:, j], f"{name}_{SHORT}h": c_short[:, j]}
    groups = {"Herd record": b["herd"], "Collar (all channels)": np.concatenate(
        [c_long[:, :2 * len(M)], c_short[:, :2 * len(M)]], 1)}
    groups["Herd record + collar"] = np.concatenate(list(groups.values()), 1)
    fig_overall(groups, y3, clip, out, "features_overall", who)

    named = np.where((b["vision_state"] == btw.NAMED)[..., None], b["vision"], np.nan)
    seen = np.isfinite(named).any((1, 2))
    if seen.any():
        v_long = mean_last(named, LONG)
        table |= {f"{f}_{LONG}h": v_long[:, j] for j, f in enumerate(W.vision_features)}
        fig_vision(v_long, W.vision_features, y3, h, out)
    return pd.DataFrame(table)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--run", default=None, help="run folder or name (default: the newest)")
    ap.add_argument("--hours", type=float, default=2, help="hours before calving at which the data ends (default 2)")
    ap.add_argument("--variant", default="A4", help="model whose predicted risks are drawn (default A4)")
    ap.add_argument("--ledger", default=None, metavar="FILE", help="also draw every calving in this ledger")
    ap.add_argument("--farm", default="gazit")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run = find_run(cfg, args.run)
    out = run / "eval"
    out.mkdir(exist_ok=True)
    if (run / "calving_windows.npz").exists():                # Colab keeps each run's own windows
        cfg["paths"]["windows"] = str(run / "calving_windows.npz")
    W = get_windows(cfg)
    h_min = int(round(args.hours * 60))
    b = W.get_batch(np.arange(len(W.cow_id)), np.full(len(W.cow_id), h_min))
    use = usable_cutoffs(b, cfg["cutoffs"])
    y3 = np.asarray(W.y3)
    log(f"{use.sum()} of {len(use)} calvings usable {args.hours:g} h before calving")

    class Sub:                                                # the usable calvings only
        cow_id, herd_names = np.asarray(W.cow_id)[use], W.herd_names
        collar_channels, vision_features = W.collar_channels, list(W.vision_features)
    bu = {k: v[use] for k, v in b.items()}
    fig_herd(bu["herd"], y3[use], out, "features_herd", f"{use.sum()} calvings with collar data")
    T = fig_window_features(bu, Sub, y3[use], args.hours, cfg["model"]["input_clip"], out)
    T.to_csv(out / "features.csv", index=False, float_format="%.5g")
    files = sorted((run / "preds").glob(f"{args.variant}_r*.parquet"))
    if files:
        R = mean_scores(files, len(y3), h_min)
        fig_risks(R, y3, out, "features_risks", f"{args.variant}, {args.hours:g} h before calving; each calving predicted\n"
                  "by networks that never saw it.")
    if args.ledger:
        L, H, z = ledger_record(args.ledger, args.farm, cf.load_settings(cf.DEFAULT_SETTINGS))
        fig_herd(H, z, out, "features_herd_ledger", f"All {len(L)} calvings in the ledger")
    log(f"wrote {out}/fig_features_*.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

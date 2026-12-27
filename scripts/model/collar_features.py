#!/usr/bin/env python3
"""
collar_features.py — every collar on the 5-minute grid, and the 18 model inputs.

Runs the cow timeline's own sensor functions (build_cow_timeline.build_day) over
every collar in the exports instead of only the cows listed in the group that
day. The training windows and the collar pretraining both read the result, and
both turn it into model inputs with the same function (collar_channels).

Output (default ~/thesis_workspace/model/):
  collar_grid.parquet   one row per collar per window on each day it has data:
                        AnimalId, window_start, f12_mean, f23_mean, v_mean,
                        kin_x, kin_y, kin_z, kin_r (counts per whole window),
                        kin_lag (windows until the reading that completes the
                        kinetic counts; −1 = no counts). One row group per day.
  collar_grid.npz       all-collar statistics, no labels involved: median and
                        IQR per measure, and median and spread across collars
                        per window (used when a cow has no history of her own)
  collar_grid.json      settings, days, counts
All three are then copied to Drive (dataset.yaml drive_output_folder).

Times are naive local time, as in the exports and the timeline.

Usage (from scripts/):
    python3 model/collar_features.py                    # exports from Drive (day cache)
    python3 model/collar_features.py --collar-dir DIR   # local copies of the CSVs
    ... --no-upload                                     # keep the output on this machine
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

WORK = Path("~/thesis_workspace/model").expanduser()
DEFAULT_SETTINGS = SCRIPTS_DIR / "config" / "dataset.yaml"
DEFAULT_GRID = WORK / "collar_grid.parquet"

MEASURES = ["f12_mean", "f23_mean", "v_mean", "kin_x", "kin_y", "kin_z", "kin_r"]
KIN = slice(3, 7)
COLLAR_CHANNELS = ([f"{m}_level" for m in MEASURES] + [f"{m}_change" for m in MEASURES]
                   + ["coverage", "tod_sin", "tod_cos", "no_history"])
MIN = np.timedelta64(1, "m")


def log(msg: str) -> None:
    print(f"[collar] {msg}", flush=True)


def load_settings(path: Path = DEFAULT_SETTINGS) -> dict:
    """dataset.yaml plus the window settings of identity.yaml's timeline section."""
    import build_cow_timeline as bct
    S = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    S["timeline"] = bct.load_settings(bct.DEFAULT_CONFIG, None)
    W = S["timeline"]["window_s"] // 60
    if S["timeline"]["window_s"] % 60:
        raise SystemExit("timeline.window_min must be a whole number of minutes")
    S["window_min"] = W
    S["per_day"] = 1440 // W
    S["n_context"] = S["context_days"] * S["per_day"]
    S["n_baseline"] = S["baseline_days"] * S["per_day"]
    S["n_input"] = S["n_context"] + S["n_baseline"]
    S["smooth"] = int(S["slot_smooth_min"] // W)
    if S["smooth"] % 2 == 0:
        raise SystemExit("dataset.yaml: slot_smooth_min must be an odd number of windows")
    P = {}
    for name, (a, b) in S["periods"].items():
        a, b = (x if isinstance(x, date) else date.fromisoformat(str(x)) for x in (a, b))
        P[name] = (a, b)
    S["periods"] = P
    return S


def period_days(S: dict) -> list[date]:
    return sorted({a + timedelta(days=i) for a, b in S["periods"].values()
                   for i in range((b - a).days + 1)})


# ─────────────────────────────────────────────────────────────────────────────
# Drive
# ─────────────────────────────────────────────────────────────────────────────

def rclone(*args: str, size: int = 0) -> tuple[bool, str]:
    """Run rclone; (ok, its output or the error). size: bytes to move, for the time limit."""
    import drive_manager as dm
    try:
        r = subprocess.run(["rclone", *args], capture_output=True, text=True,
                           timeout=dm._transfer_timeout(size))
    except FileNotFoundError:
        return False, "rclone is not installed"
    except subprocess.TimeoutExpired:
        return False, "timed out"
    return r.returncode == 0, r.stdout if r.returncode == 0 else (r.stderr or "").strip()[-400:]


def drive_path(relative: str) -> str:
    import drive_manager as dm
    return f"{dm.DRIVE_ROOT}/{relative.strip('/')}"


def grid_files(path: Path) -> list[Path]:
    return [path, path.with_suffix(".npz"), path.with_suffix(".json")]


def upload(files: list[Path], S: dict) -> bool:
    """Copy outputs to Drive. rclone skips files that are already there unchanged."""
    dest = drive_path(S["drive_output_folder"])
    failed = []
    for f in files:
        log(f"to Drive: {f.name} ({f.stat().st_size / 1e6:,.1f} MB)")
        ok, msg = rclone("copyto", str(f), f"{dest}/{f.name}", size=f.stat().st_size)
        if not ok:
            failed.append(f.name)
            log(f"WARNING: {f.name} not uploaded: {msg}")
    if failed:
        log(f"WARNING: {len(failed)} of {len(files)} files are only in {files[0].parent}. "
            f"Run build_training_windows.py again to retry; it uploads the grid too")
    else:
        log(f"on Drive: {dest}")
    return not failed


# ─────────────────────────────────────────────────────────────────────────────
# The model inputs of a batch
# ─────────────────────────────────────────────────────────────────────────────

def transform_settings(S: dict) -> dict:
    """The settings collar_channels needs, in a form that can be stored."""
    return {k: S[k] for k in ("window_min", "per_day", "n_context", "n_baseline", "n_input",
                              "smooth", "min_baseline_h", "spread_floor", "clip")}


def own_normal(base: np.ndarray, level: np.ndarray, C: dict):
    """
    The cow's own normal from the baseline windows base [B, n_baseline, 7]:
    mean per time-of-day slot [B, per_day, 7] (over the days and ± half the
    smoothing width), one spread per measure [B, 7], and whether the baseline
    holds enough data [B].
    """
    B, nb, M = base.shape
    D = C["per_day"]
    base = base.reshape(B, nb // D, D, M)
    ok = ~np.isnan(base)
    own = ok.any(3).sum((1, 2)) * C["window_min"] / 60 >= C["min_baseline_h"]
    s, c = np.where(ok, base, 0).sum(1, dtype=np.float64), ok.sum(1).astype(np.float64)
    r = C["smooth"] // 2
    if r:
        def smooth(a):
            a = np.concatenate([a[:, -r:], a, a[:, :r]], axis=1)
            a = np.concatenate([np.zeros((B, 1, M)), a.cumsum(1)], axis=1)
            return a[:, 2 * r + 1:] - a[:, :-(2 * r + 1)]
        s, c = smooth(s), np.rint(smooth(c))
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(c > 0, s / c, np.nan)
        res2 = np.where(ok, (base - mean[:, None]) ** 2, 0)
        sd = np.sqrt(np.nansum(res2, axis=(1, 2)) / ok.sum((1, 2)))
    return mean.astype(np.float32), np.fmax(sd, _floor(level, C)).astype(np.float32), own


def _floor(level, C):
    return C["spread_floor"] * level[1] / 1.349


def collar_channels(ctx: np.ndarray, lag: np.ndarray, slot0: np.ndarray, normal: tuple,
                    herd_med: np.ndarray, herd_spread: np.ndarray, level: np.ndarray,
                    C: dict) -> tuple[np.ndarray, np.ndarray]:
    """
    The 18 inputs per window (COLLAR_CHANNELS) for a batch of cutoffs.

    ctx          [B, n_context, 7]  measures of the context windows, the last one ending at
                                    the cutoff; kinetic already log(1 + x)
    lag          [B, n_context]     kin_lag of the same windows
    slot0        [B]                time-of-day slot of the first window
    normal       own_normal() of the n_baseline windows just before
    herd_med,
    herd_spread  [B, n_context, 7]  all-collar median and spread of the context windows
    level        [2, 7]             all-collar median and IQR per measure
    C            transform_settings()

    Returns (inputs [B, n_context, 18] float32, NaN where a measure is missing;
    hours of the context with any collar data [B]).

    Kinetic counts between two readings are known only once the second one is
    in, so windows whose closing reading comes after the cutoff are emptied.
    """
    B, nc, M = ctx.shape
    D, clip = C["per_day"], C["clip"]
    ctx = ctx.astype(np.float32)                          # a copy
    tail = min(nc, 60)                                    # lags are far shorter than this
    late = np.arange(nc - tail, nc)[None, :] + 1 + lag[:, -tail:] > nc
    ctx[:, -tail:, KIN][late] = np.nan
    med, iqr = level.astype(np.float32)
    mean, sd, own = normal

    out = np.empty((B, nc, 2 * M + 4), np.float32)
    out[..., :M] = (ctx - med) / iqr
    # the context starts a whole number of days after the baseline: same slots
    out[..., M:2 * M] = (ctx.reshape(B, nc // D, D, M) - mean[:, None]).reshape(B, nc, M) / sd[:, None]
    if not own.all():
        no = ~own
        out[no, :, M:2 * M] = (ctx[no] - herd_med[no]) / np.fmax(herd_spread[no], _floor(level, C))
    np.clip(out[..., :2 * M], -clip, clip, out=out[..., :2 * M])
    seen = (~np.isnan(ctx)).sum(2)
    out[..., 2 * M] = seen / np.float32(M)                # share of the 7 measures present
    ang = 2 * np.pi * np.arange(D) / D
    slot = (slot0[:, None] + np.arange(nc)) % D
    out[..., 2 * M + 1], out[..., 2 * M + 2] = np.sin(ang)[slot], np.cos(ang)[slot]
    out[..., 2 * M + 3] = ~own[:, None]
    return out, (seen > 0).sum(1) * C["window_min"] / 60


class Grid:
    """
    Every collar on one regular grid from the first to the last day; days
    outside the periods are simply not covered.

    animal_id [A], window_start [T], covered [A, T], X [A, T, 7] (kinetic as
    log(1 + x)), lag [A, T], herd_med / herd_spread [T, 7], level [2, 7]
    """

    collar_channels = COLLAR_CHANNELS

    def __init__(self, animal_id, window_start, X, lag, herd_med, herd_spread, level, C):
        self.animal_id, self.window_start = animal_id, window_start
        self.X, self.lag = X, lag
        self.herd_med, self.herd_spread, self.level, self.C = herd_med, herd_spread, level, C
        self.covered = np.zeros(X.shape[:2], bool)
        for i in range(len(X)):
            self.covered[i] = ~np.isnan(X[i]).all(1)

    def get_batch(self, animal_idx, end_idx) -> np.ndarray:
        """Inputs [B, 864, 18] of the 72 h that end just before window end_idx."""
        a, e = np.asarray(animal_idx), np.asarray(end_idx)
        n, nc = self.C["n_input"], self.C["n_context"]
        if e.min() < nc or e.max() > len(self.window_start):
            raise IndexError(f"end_idx must be in {nc}..{len(self.window_start)}")
        pos = e[:, None] - n + np.arange(n)
        before = pos < 0                                  # before the grid starts: no data
        p = np.maximum(pos, 0)
        X, lag = self.X[a[:, None], p], self.lag[a[:, None], p]
        X[before], lag[before] = np.nan, -1
        ctx = pos[:, -nc:]
        return collar_channels(X[:, -nc:], lag[:, -nc:], ctx[:, 0] % self.C["per_day"],
                               own_normal(X[:, :-nc], self.level, self.C), self.herd_med[ctx],
                               self.herd_spread[ctx], self.level, self.C)[0]


def _dense(path: Path, animals=None):
    """collar_grid.parquet → (animal ids, window starts, X, lag)."""
    import pyarrow.parquet as pq
    f = pq.ParquetFile(path)
    ids, days = set(), []
    for g in range(f.num_row_groups):
        t = f.read_row_group(g, columns=["AnimalId", "window_start"]).to_pandas()
        ids.update(t.AnimalId.unique().tolist())
        days.append(t.window_start.min().normalize())
        per_day = t.window_start.nunique()
    ids = np.array(sorted(ids if animals is None else ids & {int(a) for a in animals}), np.int64)
    n_days = (max(days) - min(days)).days + 1
    step = np.timedelta64(1440 // per_day, "m")
    starts = np.datetime64(min(days), "m") + np.arange(n_days * per_day) * step
    X = np.full((len(ids), len(starts), len(MEASURES)), np.nan, np.float32)
    lag = np.full((len(ids), len(starts)), -1, np.int8)
    for g, d in enumerate(days):
        t = f.read_row_group(g).to_pandas()
        t = t[t.AnimalId.isin(ids)]
        i = np.searchsorted(ids, t.AnimalId.to_numpy())
        j = ((t.window_start.to_numpy().astype("datetime64[m]") - starts[0]) / step).astype(int)
        x = t[MEASURES].to_numpy(np.float32, copy=True)
        x[:, KIN] = np.log1p(x[:, KIN])
        X[i, j], lag[i, j] = x, t.kin_lag.to_numpy()
    return ids, starts, X, lag


def load_grid(path=DEFAULT_GRID, animals=None) -> Grid:
    """The grid with its statistics. animals: only these AnimalIds (all by default;
    about 0.8 GB for both exports)."""
    path = Path(path).expanduser()
    ids, starts, X, lag = _dense(path, animals)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as z:
        if not np.array_equal(z["window_start"], starts):
            raise SystemExit(f"{path.with_suffix('.npz')} does not belong to {path.name}: rebuild both")
        return Grid(ids, starts, X, lag, z["herd_med"], z["herd_spread"], z["level"],
                    json.loads(str(z["settings"])))


# ─────────────────────────────────────────────────────────────────────────────
# Building the grid
# ─────────────────────────────────────────────────────────────────────────────

class AllCollars:
    """Every collar's rows for one day ±1 h, from drive_manager's day cache.
    With collar_dir, the cache is built from the CSVs in that folder."""

    def __init__(self, collar_dir: str | None):
        import drive_manager as dm
        self.dm, self.local = dm, None
        if collar_dir:
            self.local = {k: [] for k in dm.COLLAR_KINDS}
            for f in sorted(Path(collar_dir).expanduser().glob("*_data_*.csv")):
                info = dm.parse_collar_filename(f.name)
                if info is None:
                    continue
                cache, size = WORK / "collar_cache" / f.stem, f.stat().st_size
                if not dm._cache_is_current(cache, size):
                    log(f"splitting {f.name} by day")
                    cache.parent.mkdir(parents=True, exist_ok=True)
                    if not dm._build_day_cache(f, info["kind"], cache, size):
                        continue
                self.local[info["kind"]].append(cache)
        self._last: dict = {}

    def day(self, kind: str, d: date) -> pd.DataFrame | None:
        if self._last.get(kind, (None,))[0] == d:
            return self._last[kind][1]
        lo = datetime.combine(d, datetime.min.time()) - timedelta(hours=1)
        hi = lo + timedelta(hours=26)
        if self.local is None:
            df = self.dm.load_collar_data(lo, hi, kind=kind)
        else:
            files = [c / f"{d + timedelta(days=i)}.parquet" for c in self.local[kind] for i in (-1, 0, 1)]
            parts = [pd.read_parquet(f) for f in files if f.exists()]
            df = pd.concat(parts, ignore_index=True) if parts else None
        if df is not None:
            df = df[(df.datetime >= lo) & (df.datetime < hi)]
            df = df.drop_duplicates(["AnimalId", "datetime"]).sort_values(["AnimalId", "datetime"])
            df = df if len(df) else None
        self._last[kind] = (d, df)
        return df


def _kin_lag_and_resets(k: pd.DataFrame, cows: np.ndarray, wins: np.ndarray, S: dict):
    """Per cow and window: windows until the reading that completes its counts
    (the first at or after its end; 0 if that one is too far from the reading
    before it to be used), and whether a counter reset touches the window."""
    import build_cow_timeline as bct
    W = S["timeline"]["window_s"]
    cols = bct.KINETIC_COLS[2:]
    lag = np.zeros((len(cows), len(wins)), np.int16)
    reset = np.zeros((len(cows), len(wins)), bool)
    t_all = bct.epoch_s(k.datetime) - float(S["timeline"]["collar_offset_s"])
    row = {c: i for i, c in enumerate(cows)}
    for cow, ix in k.groupby("AnimalId").indices.items():
        i, t = row.get(cow), t_all[ix]
        if i is None:
            continue
        p = np.searchsorted(t, wins + W)
        has = (p < len(t)) & (p > 0)
        has[has] = t[p[has]] - t[p[has] - 1] <= float(S["timeline"]["kinetic_max_gap_s"])
        lag[i, has] = np.ceil((t[p[has]] - wins[has] - W) / W)
        down = (np.diff(k[cols].to_numpy()[ix], axis=0) < 0).any(1) & (np.diff(t) >= S["reset_min_s"])
        for j in np.flatnonzero(down):
            reset[i] |= (wins < t[j + 1]) & (wins + W > t[j])
    return lag, reset


def build_day(d: date, src: AllCollars, S: dict) -> pd.DataFrame | None:
    import build_cow_timeline as bct
    raw = {k: src.day(k, d) for k in ("behavior", "kinetic")}
    lo = pd.Timestamp(d)
    cows = sorted({int(a) for r in raw.values() if r is not None
                   for a in r.AnimalId[(r.datetime >= lo) & (r.datetime < lo + pd.Timedelta(days=1))].unique()})
    if not cows:
        return None
    T = bct.build_day(d, cows, S["timeline"], src, None)      # cows × windows, in order
    for c in MEASURES + ["kin_cover"]:
        if c not in T:
            T[c] = np.nan
    n = S["per_day"]
    wins = bct.epoch_s(T.window_start.iloc[:n])
    kin = MEASURES[KIN]
    lag = np.full(len(T), -1, np.int16)
    if raw["kinetic"] is not None:
        L, reset = _kin_lag_and_resets(raw["kinetic"], np.array(cows), wins, S)
        lag, reset = L.ravel(), reset.ravel()
        good = (T.kin_cover.fillna(0) >= S["min_kin_cover"]).to_numpy() & ~reset
        T[kin] = T[kin].div(T.kin_cover, axis=0).where(pd.Series(good, index=T.index))
        lag = np.where(good, lag, -1)
    out = T[["cow_id", "window_start"]].rename(columns={"cow_id": "AnimalId"})
    out["window_start"] = out.window_start.astype("datetime64[ms]")
    out[MEASURES] = T[MEASURES].astype(np.float32)
    out["kin_lag"] = lag.astype(np.int8)
    return out


def _quantiles0(a: np.ndarray, qs) -> tuple[np.ndarray, np.ndarray]:
    """Quantiles over axis 0 ignoring NaN, and the number of values."""
    a = np.sort(a, axis=0)                                # NaN sorts last
    n = (~np.isnan(a)).sum(0)
    out = []
    for q in qs:
        p = np.maximum(n - 1, 0) * q
        lo = np.floor(p).astype(int)
        hi = np.minimum(lo + 1, np.maximum(n - 1, 0))
        x0 = np.take_along_axis(a, lo[None], 0)[0]
        x1 = np.take_along_axis(a, hi[None], 0)[0]
        out.append(x0 + (x1 - x0) * (p - lo))
    return np.stack(out), n


def statistics(path: Path, S: dict) -> dict:
    """All-collar statistics of a finished grid (written next to it)."""
    ids, starts, X, _ = _dense(path)
    D = S["per_day"]
    med = np.full((len(starts), len(MEASURES)), np.nan, np.float32)
    spread = med.copy()
    for a in range(0, len(starts), D):
        x = X[:, a:a + D]
        if np.isnan(x).all():
            continue
        (q1, q2, q3), n = _quantiles0(x, (.25, .5, .75))
        few = n < S["herd_min_cows"]
        med[a:a + D] = np.where(few, np.nan, q2)
        spread[a:a + D] = np.where(few, np.nan, (q3 - q1) / 1.349)
    level = np.empty((2, len(MEASURES)))
    for m in range(len(MEASURES)):
        x = X[..., m]
        q1, q2, q3 = np.percentile(x[~np.isnan(x)], (25, 50, 75))
        level[:, m] = q2, q3 - q1
    if not (level[1] > 0).all():
        raise SystemExit(f"a measure does not vary: IQR {dict(zip(MEASURES, level[1]))}")
    np.savez_compressed(path.with_suffix(".npz"), window_start=starts, herd_med=med, herd_spread=spread,
                        level=level, measures=np.array(MEASURES),
                        settings=json.dumps(transform_settings(S)))
    cov = ~np.isnan(X).all(2)
    return {"animals": len(ids), "windows": len(starts), "animal_days": round(float(cov.sum() / D), 1),
            "present": {m: round(float((~np.isnan(X[..., i]))[cov].mean()), 4) for i, m in enumerate(MEASURES)},
            "level_median": dict(zip(MEASURES, level[0].round(4).tolist())),
            "level_iqr": dict(zip(MEASURES, level[1].round(4).tolist()))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--collar-dir", default=None, metavar="DIR", help="local collar CSVs (default Drive)")
    ap.add_argument("--settings", default=str(DEFAULT_SETTINGS))
    ap.add_argument("--out", default=str(DEFAULT_GRID), help="output parquet (default %(default)s)")
    ap.add_argument("--no-upload", action="store_true", help="don't copy the output to Drive")
    args = ap.parse_args()
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    S = load_settings(Path(args.settings))
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".building")
    src = AllCollars(args.collar_dir)
    writer, done, empty = None, [], []
    try:
        for d in period_days(S):
            T = build_day(d, src, S)
            if T is None:
                empty.append(d.isoformat())
                continue
            tb = pa.Table.from_pandas(T, preserve_index=False)
            writer = writer or pq.ParquetWriter(tmp, tb.schema, compression="zstd")
            writer.write_table(tb, row_group_size=len(T))
            done.append(d.isoformat())
            log(f"{d}: {T.AnimalId.nunique()} collars ({time.time() - t0:.0f} s)")
    finally:
        if writer:
            writer.close()
    if not done:
        raise SystemExit("no collar data on any day of the periods in dataset.yaml")
    if empty:
        log(f"WARNING: no collar data on {len(empty)} day(s) of the periods: {empty}")
    tmp.replace(out)
    info = {"created": datetime.now().isoformat(timespec="seconds"), "days": done, "days_without_data": empty,
            **statistics(out, S), "settings": {k: v for k, v in S.items() if k != "periods"},
            "periods": {k: [str(a), str(b)] for k, (a, b) in S["periods"].items()}}
    out.with_suffix(".json").write_text(json.dumps(info, indent=2, default=str))
    log(f"wrote {out}: {info['animals']} collars, {len(done)} days, {info['animal_days']:,} collar-days "
        f"({time.time() - t0:.0f} s)")
    if not args.no_upload and not upload(grid_files(out), S):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

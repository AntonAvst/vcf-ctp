"""
kinetic_match.py — match camera temp_ids to collar AnimalIds by correlating
each track's movement with each collar's activity signal over time.

The ONE implementation of the collar matcher. Used by:
  reconcile.py       — Kinetic Matcher step, Stage 2 identity (DB-backed)
  match_identity.py  — standalone CLI over exported CSVs

Signal (params.yaml kinetic_match.signal)
  behavior  ~90 s collar samples. activity = Σ weight × feature, each of
            f_1_2 / f_2_3 / v z-scored per animal over the data given.
            The features are per-window values, NOT cumulative counters.
  kinetic   ~15 min samples. activity = ΔKineticsCountR between readings.

Strategy
  1. Stable temp_ids: present in ≥ min_temp_id_frames of the session's frames.
  2. Track movement: centroids median-pooled into step_seconds steps; path
     length and covered time are accumulated step by step (gaps longer than
     max_step_gap_s are not motion).
  3. Collar windows are PER ANIMAL: sample i covers (t[i-1], t[i]]. The
     track's speed (path / covered time) is measured over exactly that window,
     so there is no shared bin grid — this removes the old matcher's phase
     error (readings are not aligned to :00/:15) and its dropped first bin
     (no reading before the session start). A window counts only if the track
     covers ≥ min_window_coverage of it.
  4. Per (temp_id, AnimalId): Pearson r of speed vs activity over the paired
     windows, after detrend ("diff": sample-to-sample changes — removes the
     slow herd-wide trend and the strong autocorrelation of levels), best over
     camera↔collar clock offsets −max_offset_s..+max_offset_s. Needs
     ≥ min_samples pairs. (On the labelled June 17 tracks the true cow's r
     peaked 60–75 s off zero and fell to ~0 or below half a window away, so
     whole-sample lags were too coarse.)
  5. Per temp_id, accept the best AnimalId only if
       r ≥ corr_threshold,
       r − runner-up r ≥ min_margin, and
       permutation p ≤ max_p: the same track compared at the WRONG time
       (n_null circular time shifts ≥ min_null_shift_minutes), taking the max
       over every candidate and offset each time — exactly what was done for the
       real alignment, so the test is corrected for the number of candidates.
  6. Greedy one-to-one over accepted pairs, highest r first.

Candidates: pass the pen roster as `candidates`. Without it every collar in
the data is scored (928 on farm 350) — still statistically valid thanks to the
permutation test, but the true cow has to beat far more chance correlations.

Thresholds come from config/params.yaml (kinetic_match:).
Nothing here logs or prints — callers decide what to show.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config

SCORE_COLUMNS = ["temp_id", "AnimalId", "correlation", "n_bins", "offset_s",
                 "p_value", "note"]
TRACK_COLUMNS = ["temp_id", "best_aid", "best_r", "n_bins", "offset_s", "second_aid",
                 "second_r", "margin", "p_value", "n_scored", "accepted", "reason"]
BEHAVIOR_FEATURES = ("f_1_2", "f_2_3", "v")


# ─────────────────────────────────────────────────────────────────────────────
# Track side
# ─────────────────────────────────────────────────────────────────────────────

def stable_temp_ids(tracks: pd.DataFrame, min_frac: float) -> list:
    """temp_ids present in at least min_frac of the session's distinct frames."""
    total_frames = tracks["frame_index"].nunique()
    if total_frames == 0:
        return []
    counts = tracks.groupby("temp_id")["frame_index"].nunique()
    return counts[counts / total_frames >= min_frac].index.tolist()


def _to_seconds(ts) -> np.ndarray:
    """datetime-like → float seconds since the epoch (tz-naive wall clock)."""
    return pd.to_datetime(ts).to_numpy().astype("datetime64[ns]").astype(np.int64) / 1e9


@dataclass
class TrackPath:
    """Step ends and running totals of path length (px) and covered time (s)."""
    step_end: np.ndarray    # (k,) seconds
    cum_len: np.ndarray     # (k+1,) cum_len[j] = length of the first j steps
    cum_dt: np.ndarray      # (k+1,)


def track_path(t: np.ndarray, cx: np.ndarray, cy: np.ndarray,
               step_seconds: float, max_step_gap_s: float) -> TrackPath:
    order = np.argsort(t)
    t, cx, cy = t[order], cx[order], cy[order]
    bucket = np.floor((t - t[0]) / step_seconds).astype(np.int64)
    g = (pd.DataFrame({"b": bucket, "t": t, "x": cx, "y": cy})
         .groupby("b").median())
    tb, xb, yb = g["t"].to_numpy(), g["x"].to_numpy(), g["y"].to_numpy()
    if len(tb) < 2:
        z = np.zeros(1)
        return TrackPath(np.empty(0), z, z)
    dt = np.diff(tb)
    ln = np.hypot(np.diff(xb), np.diff(yb))
    ok = dt <= max_step_gap_s
    dt, ln = np.where(ok, dt, 0.0), np.where(ok, ln, 0.0)
    return TrackPath(step_end=tb[1:],
                     cum_len=np.concatenate([[0.0], np.cumsum(ln)]),
                     cum_dt=np.concatenate([[0.0], np.cumsum(dt)]))


def window_speed(path: TrackPath, w0: np.ndarray, w1: np.ndarray,
                 min_coverage: float) -> np.ndarray:
    """Speed (px/s) over each window (w0, w1]; NaN where the track covers less
    than min_coverage of the window. A step belongs to the window its end time
    falls in."""
    if path.step_end.size == 0:
        return np.full(w0.shape, np.nan)
    i0 = np.searchsorted(path.step_end, w0, side="right")
    i1 = np.searchsorted(path.step_end, w1, side="right")
    length = path.cum_len[i1] - path.cum_len[i0]
    covered = path.cum_dt[i1] - path.cum_dt[i0]
    with np.errstate(invalid="ignore", divide="ignore"):
        speed = length / covered
    return np.where((covered > 0) & (covered >= min_coverage * (w1 - w0)), speed, np.nan)


# ─────────────────────────────────────────────────────────────────────────────
# Collar side
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CollarWindows:
    """All animals' windows, flattened and grouped by animal (contiguous)."""
    aids: np.ndarray        # (A,) AnimalIds
    animal: np.ndarray      # (N,) index into aids
    run: np.ndarray         # (N,) id of a run of back-to-back windows
    w0: np.ndarray          # (N,) window start, seconds
    w1: np.ndarray          # (N,) window end, seconds
    value: np.ndarray       # (N,) activity signal

    @property
    def span(self) -> tuple[float, float]:
        return float(self.w0.min()), float(self.w1.max())

    def subset(self, keep: np.ndarray) -> "CollarWindows":
        """Keep some windows; drop animals left without any, re-index the rest."""
        used, animal = np.unique(self.animal[keep], return_inverse=True)
        return CollarWindows(self.aids[used], animal, self.run[keep],
                             self.w0[keep], self.w1[keep], self.value[keep])


def behavior_activity(behavior: pd.DataFrame, weights) -> pd.DataFrame:
    """[AnimalId, datetime, value]: Σ weight × per-animal z-score of each feature."""
    df = behavior[["AnimalId", "datetime", *BEHAVIOR_FEATURES]].dropna()
    df = df.sort_values(["AnimalId", "datetime"]).copy()
    value = np.zeros(len(df))
    for f in BEHAVIOR_FEATURES:
        w = getattr(weights, f)
        if w == 0:
            continue
        g = df.groupby("AnimalId")[f]
        sd = g.transform("std")
        z = (df[f] - g.transform("mean")) / sd.where(sd > 0)
        value += w * z.to_numpy()
    df["value"] = value
    return df[["AnimalId", "datetime", "value"]]


def kinetic_activity(kinetics: pd.DataFrame) -> pd.DataFrame:
    """[AnimalId, datetime, value]: ΔKineticsCountR since the previous reading
    (the first reading of each animal has none → NaN; resets → NaN)."""
    df = kinetics[["AnimalId", "datetime", "KineticsCountR"]].dropna()
    df = df.sort_values(["AnimalId", "datetime"]).copy()
    d = df.groupby("AnimalId")["KineticsCountR"].diff()
    df["value"] = d.where(d >= 0)
    return df[["AnimalId", "datetime", "value"]]


def collar_windows(activity: pd.DataFrame) -> CollarWindows:
    """Each sample i covers (t[i-1], t[i]] of its own animal. Windows longer
    than 2× the animal's median cadence are collar gaps and dropped; a run is
    a stretch of back-to-back kept windows."""
    df = activity.sort_values(["AnimalId", "datetime"]).reset_index(drop=True)
    df["t1"] = _to_seconds(df["datetime"])
    df["t0"] = df.groupby("AnimalId")["t1"].shift()
    dur = df["t1"] - df["t0"]
    med = dur.groupby(df["AnimalId"]).transform("median")
    keep = dur.notna() & (dur > 0) & (dur <= 2 * med) & df["value"].notna()
    prev_keep = keep.groupby(df["AnimalId"]).shift(fill_value=False).astype(bool)
    df["run"] = (keep & ~prev_keep).cumsum()
    df = df[keep]
    aids, animal = np.unique(df["AnimalId"].to_numpy(), return_inverse=True)
    return CollarWindows(aids=aids, animal=animal, run=df["run"].to_numpy(),
                         w0=df["t0"].to_numpy(), w1=df["t1"].to_numpy(),
                         value=df["value"].to_numpy(dtype=float))


# ─────────────────────────────────────────────────────────────────────────────
# Correlation
# ─────────────────────────────────────────────────────────────────────────────

def _shift_in_run(x: np.ndarray, run: np.ndarray, k: int) -> np.ndarray:
    """y[i] = x[i+k] when i+k is in the same run of back-to-back windows."""
    if k == 0:
        return x
    y = np.full_like(x, np.nan)
    if k > 0:
        y[:-k] = np.where(run[k:] == run[:-k], x[k:], np.nan)
    else:
        k = -k
        y[k:] = np.where(run[:-k] == run[k:], x[:-k], np.nan)
    return y


def _detrend(x: np.ndarray, run: np.ndarray, how: str) -> np.ndarray:
    if how == "none":
        return x
    return x - _shift_in_run(x, run, -1)          # x[i] − x[i−1], same run only


def _grouped_pearson(x: np.ndarray, y: np.ndarray, group: np.ndarray,
                     n_groups: int) -> tuple[np.ndarray, np.ndarray]:
    """Pearson r and n per group over pairs where both are finite."""
    m = np.isfinite(x) & np.isfinite(y)
    g, x, y = group[m], x[m], y[m]
    n = np.bincount(g, minlength=n_groups).astype(float)
    sx, sy = np.bincount(g, x, n_groups), np.bincount(g, y, n_groups)
    sxx, syy = np.bincount(g, x * x, n_groups), np.bincount(g, y * y, n_groups)
    sxy = np.bincount(g, x * y, n_groups)
    vx, vy = n * sxx - sx * sx, n * syy - sy * sy
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (n * sxy - sx * sy) / np.sqrt(vx * vy)
    r[(vx <= 1e-12) | (vy <= 1e-12)] = np.nan
    return r, n.astype(int)


def score_alignment(path: TrackPath, cw: CollarWindows, y_detr: np.ndarray,
                    shift_s: float, km) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For one time shift of the track: per animal, the best r over clock
    offsets −max_offset_s..+max_offset_s in offset_step_s steps (−inf where
    < min_samples pairs), its n and its offset (s). The track is read at
    (window − shift − offset), wrapped circularly over the collar span, so
    every shift sees the same amount of track."""
    lo, hi = cw.span
    dur = cw.w1 - cw.w0
    A = len(cw.aids)
    best_r = np.full(A, -np.inf)
    best_n = np.zeros(A, dtype=int)
    best_off = np.zeros(A)
    for off in offsets(km):
        w0 = lo + np.mod(cw.w0 - shift_s - off - lo, hi - lo)
        w1 = w0 + dur
        speed = window_speed(path, w0, w1, km.min_window_coverage)
        speed[w1 > hi] = np.nan                     # window straddles the wrap
        x = _detrend(speed, cw.run, km.detrend)
        r, n = _grouped_pearson(x, y_detr, cw.animal, A)
        r = np.where((n >= km.min_samples) & np.isfinite(r), r, -np.inf)
        better = r > best_r
        best_r = np.where(better, r, best_r)
        best_n = np.where(better, n, best_n)
        best_off = np.where(better, off, best_off)
    return best_r, best_n, best_off


def offsets(km) -> np.ndarray:
    """Clock offsets (s) tried between camera and collar timestamps."""
    k = int(np.floor(km.max_offset_s / km.offset_step_s + 1e-9))
    return np.arange(-k, k + 1) * km.offset_step_s


def null_shifts(span_s: float, km) -> np.ndarray:
    m = km.min_null_shift_minutes * 60.0
    if span_s <= 2 * m:
        return np.empty(0)
    return np.linspace(m, span_s - m, km.n_null)


# ─────────────────────────────────────────────────────────────────────────────
# Whole match
# ─────────────────────────────────────────────────────────────────────────────

def greedy_assign(track_stats: pd.DataFrame) -> dict:
    """One-to-one over accepted tracks: highest r first."""
    assignment, used = {}, set()
    acc = track_stats[track_stats["accepted"].astype(bool)]
    for _, row in acc.sort_values("best_r", ascending=False).iterrows():
        if row["best_aid"] in used:
            continue
        assignment[row["temp_id"]] = row["best_aid"]
        used.add(row["best_aid"])
    return assignment


@dataclass
class KineticMatchResult:
    assignment: dict                      # {temp_id -> AnimalId}
    corr: dict                            # {temp_id -> r that produced its assignment}
    scores: pd.DataFrame                  # every scored pair (SCORE_COLUMNS)
    stable_tids: list                     # temp_ids that passed min_temp_id_frames
    track_stats: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=TRACK_COLUMNS))
    signal: str = ""
    n_candidates: int = 0
    bins: pd.DatetimeIndex | None = None  # no shared bin grid any more; always None
    warnings: list = field(default_factory=list)

    @property
    def unmatched(self) -> list:
        return sorted(set(self.stable_tids) - set(self.assignment))

    def matrix(self) -> pd.DataFrame:
        """temp_id × AnimalId correlation pivot (empty if nothing was scored)."""
        if self.scores.empty:
            return pd.DataFrame()
        return self.scores.pivot_table(index="temp_id", columns="AnimalId",
                                       values="correlation", aggfunc="first")


def _score_track(path: TrackPath, cw: CollarWindows, y_detr: np.ndarray,
                 shifts: np.ndarray, km) -> tuple[dict, list]:
    r, n, off = score_alignment(path, cw, y_detr, 0.0, km)
    ok = np.isfinite(r)
    rows = [{"AnimalId": cw.aids[i], "correlation": round(float(r[i]), 4),
             "n_bins": int(n[i]), "offset_s": float(off[i]), "p_value": np.nan, "note": "ok"}
            for i in np.flatnonzero(ok)]
    stat = {c: np.nan for c in TRACK_COLUMNS}
    stat.update(n_scored=int(ok.sum()), accepted=False)
    if not ok.any():
        stat["reason"] = f"no candidate with ≥ {km.min_samples} paired windows"
        return stat, rows
    order = np.argsort(np.where(ok, r, -np.inf))[::-1]
    b = order[0]
    stat.update(best_aid=cw.aids[b], best_r=float(r[b]), n_bins=int(n[b]), offset_s=float(off[b]))
    if ok.sum() > 1:
        s = order[1]
        stat.update(second_aid=cw.aids[s], second_r=float(r[s]), margin=float(r[b] - r[s]))
    if shifts.size:
        null_best = np.array([score_alignment(path, cw, y_detr, sh, km)[0].max()
                              for sh in shifts])
        stat["p_value"] = float((1 + np.sum(null_best >= r[b])) / (1 + shifts.size))

    reasons = []
    if r[b] < km.corr_threshold:
        reasons.append(f"r {r[b]:.3f} < {km.corr_threshold}")
    if np.isfinite(stat["margin"]) and stat["margin"] < km.min_margin:
        reasons.append(f"margin {stat['margin']:.3f} < {km.min_margin}")
    if not np.isfinite(stat["p_value"]):
        reasons.append("no permutation p")
    elif stat["p_value"] > km.max_p:
        reasons.append(f"p {stat['p_value']:.3f} > {km.max_p}")
    stat["accepted"] = not reasons
    stat["reason"] = "; ".join(reasons) if reasons else "ok"
    for row in rows:
        if row["AnimalId"] == stat["best_aid"]:
            row["p_value"] = stat["p_value"]
    return stat, rows


def match(tracks: pd.DataFrame, kinetics: pd.DataFrame | None = None,
          behavior: pd.DataFrame | None = None,
          candidates=None) -> KineticMatchResult:
    """
    tracks     : frame_index, frame_datetime (datetime64), temp_id, cx, cy
    kinetics   : AnimalId, datetime (datetime64), KineticsCountR   (signal: kinetic)
    behavior   : AnimalId, datetime (datetime64), f_1_2, f_2_3, v  (signal: behavior)
    candidates : AnimalIds that can be in view (pen roster); None → all collars
    """
    km = config.params().kinetic_match
    empty = pd.DataFrame(columns=SCORE_COLUMNS)
    warnings = []

    def done(**kw):
        return KineticMatchResult(signal=km.signal, warnings=warnings, **kw)

    stable = stable_temp_ids(tracks, km.min_temp_id_frames)
    if not stable:
        warnings.append("no stable temp_ids")
        return done(assignment={}, corr={}, scores=empty, stable_tids=[])

    data = behavior if km.signal == "behavior" else kinetics
    if data is None or data.empty:
        warnings.append(f"signal is {km.signal} but no {km.signal} data given")
        return done(assignment={}, corr={}, scores=empty, stable_tids=stable)
    activity = (behavior_activity(data, km.behavior_weights) if km.signal == "behavior"
                else kinetic_activity(data))

    if candidates is not None:
        cand = set(candidates)
        missing = cand - set(activity["AnimalId"])
        if missing:
            warnings.append(f"{len(missing)} candidate(s) have no collar data: "
                            f"{sorted(missing)[:10]}")
        activity = activity[activity["AnimalId"].isin(cand)]
    else:
        warnings.append("no candidate roster given — scoring every collar in the data")

    cw = collar_windows(activity)
    if len(cw.aids):
        # the session's time span only, so the null shifts wrap over it
        s_lo, s_hi = _to_seconds(pd.Series([tracks["frame_datetime"].min(),
                                            tracks["frame_datetime"].max()]))
        cw = cw.subset((cw.w1 > s_lo) & (cw.w0 < s_hi))
    if len(cw.aids) == 0:
        warnings.append("no collar windows overlap the session — no matches possible")
        return done(assignment={}, corr={}, scores=empty, stable_tids=stable)
    if len(cw.aids) < 2:
        warnings.append("only one candidate — no runner-up, min_margin not checked")

    y_detr = _detrend(cw.value, cw.run, km.detrend)
    shifts = null_shifts(cw.span[1] - cw.span[0], km)
    if shifts.size == 0:
        warnings.append("session shorter than 2 × min_null_shift_minutes — "
                        "no permutation test, nothing can be accepted")

    score_rows, stat_rows = [], []
    for tid, g in tracks[tracks["temp_id"].isin(stable)].groupby("temp_id"):
        path = track_path(_to_seconds(g["frame_datetime"]), g["cx"].to_numpy(float),
                          g["cy"].to_numpy(float), km.step_seconds, km.max_step_gap_s)
        stat, rows = _score_track(path, cw, y_detr, shifts, km)
        stat["temp_id"] = tid
        stat_rows.append(stat)
        score_rows += [{"temp_id": tid, **r} for r in rows]

    scores = pd.DataFrame(score_rows, columns=SCORE_COLUMNS)
    track_stats = pd.DataFrame(stat_rows, columns=TRACK_COLUMNS)
    assignment = greedy_assign(track_stats)
    for tid in track_stats.loc[track_stats["accepted"].astype(bool), "temp_id"]:
        if tid not in assignment:
            warnings.append(f"temp_id {tid} passed, but its AnimalId went to a "
                            f"higher-r track")
    corr = {tid: float(track_stats.loc[track_stats["temp_id"] == tid, "best_r"].iloc[0])
            for tid in assignment}
    return done(assignment=assignment, corr=corr, scores=scores, stable_tids=stable,
                track_stats=track_stats, n_candidates=len(cw.aids))
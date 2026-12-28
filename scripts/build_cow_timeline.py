#!/usr/bin/env python3
"""
build_cow_timeline.py — the cow × window table the calving model reads.

One row per cow of the group per window (identity.yaml timeline.window_min,
default 5 min), on every day that has collar data or video. Each row carries:

  sensor columns   from the collar exports: behaviour features (f_1_2, f_2_3, v,
                   averaged as they are: they are per-sample values, not counters)
                   and kinetic counts (the cumulative counters' increase, shared
                   out over the windows by time; gaps longer than
                   kinetic_max_gap_s stay empty instead of carrying values over)
  vision columns   from the cow's named tracks in a solve run
                   (identity_assignments.parquet) joined with the sessions'
                   per-second summaries (track_seconds.parquet): seconds seen,
                   lying share, lie-downs / stand-ups, movement, and how sure the
                   identity is (confidence, seconds per source)
  modality_mask    bit 1 sensor_ok, bit 2 vision_ok, bit 4 reid_ok (vision_ok and
                   identity confidence ≥ reid_min_conf), as in reconcile's
                   resolved_cow_timeline

Features come from a registry (FEATURES below). Adding one = one function that
takes the source's rows (with cow_id and win columns) and returns columns
indexed by (cow_id, win), registered with @feature("<source>", "<name>"), and
its name added to identity.yaml timeline.sensor_features / vision_features.
Sources: behavior, kinetic, vision. The per-second vision rows hold every
track_seconds column (box, det_conf, q, night, posture and facing counts) plus
the unit's camera, key, confidence, source and contested flag.

Times: everything is in epoch seconds of the cameras' local clock, as in the
summaries (a naive local datetime read as UTC). Collar times are shifted by
collar_offset_s (collar clock − camera clock) before use.

Output (default <run folder>/timeline/):
  cow_timeline.parquet   cow_id, date, window_start, window_s, modality_mask, features
  timeline.json          inputs, days, counts, coverage per modality, settings used

The one timeline on Drive (identity/runs/timeline_all_days/) is then amended with
the days just built, so solving a few more days never loses the ones before:
  a day Drive doesn't have        is added
  a day Drive has                 is replaced, unless Drive's version was made from
                                  more video (its solve run covered more of that day)
  every other day on Drive        stays as it is
--overwrite-days replaces every day that was built. The folder is laid out like a
solve run and its name sorts after all of them, so build_training_windows.py and the
Colab notebook pick it as the newest timeline. Its run.json says which run each day
comes from and when there was video. Not amended: builds without collar data
(--no-sensor) or with another window length.

Usage (from scripts/):
    python3 build_cow_timeline.py                           # latest solve run, all its days + collar days
    python3 build_cow_timeline.py --run 20261223_225839_5be40e
    python3 build_cow_timeline.py --from 2026-07-11 --to 2026-07-30
    python3 build_cow_timeline.py --window-min 15           # override identity.yaml
    python3 build_cow_timeline.py --sensor-only --from 2026-09-01 --to 2026-10-21   # no run needed
    python3 build_cow_timeline.py --no-upload               # leave the timeline on Drive alone
    # local copies instead of Drive:
    python3 build_cow_timeline.py --collar-dir DIR --group-list FILE
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

WORK = Path("~/thesis_workspace/identity").expanduser()
DEFAULT_SUMMARIES = WORK / "summaries"
DEFAULT_RUNS = WORK / "runs"
DEFAULT_CONFIG = SCRIPTS_DIR / "config" / "identity.yaml"
EPOCH = pd.Timestamp("1970-01-01")
DRIVE_TIMELINE = "identity/runs/timeline_all_days"    # must sort after the run ids (dates)

DEFAULTS = {
    "window_min": 5,
    "sensor_features": ["behavior", "kinetic"],
    "vision_features": ["seen", "posture", "movement", "identity"],
    "collar_offset_s": 0,
    "kinetic_max_gap_s": 2700,
    "posture_min_run_s": 60,
    "posture_max_gap_s": 60,
    "move_max_gap_s": 2,
    "min_vis_share": 0.2,
    "min_kin_cover": 0.5,
    "min_beh_samples": 1,
    "reid_min_conf": 0.85,
}
BEHAVIOR_COLS = ["AnimalId", "datetime", "f_1_2", "f_2_3", "v"]
KINETIC_COLS = ["AnimalId", "datetime", "KineticsCountX", "KineticsCountY",
                "KineticsCountZ", "KineticsCountR"]
SECONDS_COLS = ["temp_id", "t", "cx", "cy", "w", "h", "n", "det_conf", "q", "night", "n_kps",
                "n_standing", "n_lying", "n_left", "n_right", "n_toward", "n_away"]
KEY = ["cow_id", "win"]


def log(msg: str) -> None:
    print(f"[timeline] {msg}", flush=True)


def epoch_s(dt) -> np.ndarray:
    """Naive datetimes → epoch seconds of the same clock (as the summaries)."""
    return ((pd.to_datetime(dt) - EPOCH) / pd.Timedelta(seconds=1)).to_numpy(np.float64)


# ─────────────────────────────────────────────────────────────────────────────
# Feature registry
# ─────────────────────────────────────────────────────────────────────────────
#
# A feature function gets (rows, S): rows = the source's rows with cow_id and win
# (window start, epoch s) columns, S = the timeline settings (dict, plus
# window_s). It returns a DataFrame indexed by (cow_id, win), one column per value.
# Windows it has nothing for are simply missing (they become NaN).

FEATURES: dict[str, dict[str, callable]] = {"behavior": {}, "kinetic": {}, "vision": {}}


def feature(source: str, name: str):
    def reg(fn):
        FEATURES[source][name] = fn
        return fn
    return reg


@feature("behavior", "behavior")
def f_behavior(b: pd.DataFrame, S) -> pd.DataFrame:
    """Mean of each behaviour feature in the window, and the number of samples.
    The values are used as they are: each sample describes its own ~90 s."""
    g = b.groupby(KEY)
    out = g[["f_1_2", "f_2_3", "v"]].mean().rename(
        columns={"f_1_2": "f12_mean", "f_2_3": "f23_mean", "v": "v_mean"})
    out["beh_n"] = g.size()
    return out


@feature("kinetic", "kinetic")
def f_kinetic(k: pd.DataFrame, S) -> pd.DataFrame:
    """Kinetic counts per window. The counters are cumulative: between two
    readings the increase is spread evenly over the time between them, and each
    window gets the part that falls inside it. Pairs of readings further apart
    than kinetic_max_gap_s, or where a counter went down (reset), count as no
    data; kin_cover = share of the window covered by usable pairs.
    k: the readings (not windowed) with cow_id and t; the grid's windows come in
    S["grid"] (cow_id → array of window starts)."""
    W, max_gap = S["window_s"], float(S["kinetic_max_gap_s"])
    axes = {"KineticsCountX": "kin_x", "KineticsCountY": "kin_y",
            "KineticsCountZ": "kin_z", "KineticsCountR": "kin_r"}
    parts = []
    for cow, g in k.sort_values("t").groupby("cow_id"):
        wins = S["grid"].get(cow)
        if wins is None or len(g) < 2:
            continue
        t = g["t"].to_numpy()
        dt = np.diff(t)
        ok = (dt > 0) & (dt <= max_gap)
        edges = np.r_[wins, wins[-1] + W]
        cover = np.r_[0, np.cumsum(np.where(ok, dt, 0))]          # usable seconds, cumulative
        res = {"cow_id": cow, "win": wins,
               "kin_cover": np.diff(np.interp(edges, t, cover)) / W}
        for col, name in axes.items():
            d = np.diff(g[col].to_numpy(np.float64))
            okc = ok & (d >= 0) & np.isfinite(d)
            cum = np.r_[0, np.cumsum(np.where(okc, d, 0))]
            res[name] = np.diff(np.interp(edges, t, cum))
        r = pd.DataFrame(res)
        r.loc[r.kin_cover <= 0, list(axes.values())] = np.nan
        parts.append(r)
    if not parts:
        return pd.DataFrame(columns=["kin_cover", *axes.values()],
                            index=pd.MultiIndex.from_arrays([[], []], names=KEY))
    return pd.concat(parts).set_index(KEY)


@feature("vision", "seen")
def f_seen(v: pd.DataFrame, S) -> pd.DataFrame:
    """Seconds the cow was seen (once per second, even on two cameras at once),
    cameras and tracks she was seen on, and the share of IR (night) frames."""
    g = v.groupby(KEY)
    out = pd.DataFrame({"vis_s": v.drop_duplicates(KEY + ["t"]).groupby(KEY).size(),
                        "vis_cameras": g["camera"].nunique(),
                        "vis_tracks": g["key"].nunique(),
                        "night_share": g["night"].mean()})
    return out


@feature("vision", "posture")
def f_posture(v: pd.DataFrame, S) -> pd.DataFrame:
    """lying_share: confident lying frames / confident posture frames.
    posture_s: seconds with a confident posture. lie_downs / stand_ups: changes
    between lying and standing runs within one track, runs shorter than
    posture_min_run_s ignored, not across unseen gaps longer than
    posture_max_gap_s; counted in the window where the new posture starts."""
    pos = v["n_lying"] + v["n_standing"]
    g = v.assign(pos=pos, has=(pos > 0)).groupby(KEY)
    lying, posn = g["n_lying"].sum(), g["pos"].sum()
    out = pd.DataFrame({"lying_share": (lying / posn).where(posn > 0),
                        "posture_s": g["has"].sum().astype(np.int32)})
    p = v[pos > 0][["key", "cow_id", "t", "n_lying", "n_standing"]].copy()
    p = p[p.n_lying != p.n_standing]
    if len(p):
        p["lying"] = p.n_lying > p.n_standing
        p = p.sort_values(["key", "t"])
        brk = ((p.key != p.key.shift()) | (p.lying != p.lying.shift())
               | (p.t - p.t.shift() > S["posture_max_gap_s"]))
        p["run"] = brk.cumsum()
        R = p.groupby("run").agg(key=("key", "first"), cow_id=("cow_id", "first"),
                                 lying=("lying", "first"), t0=("t", "min"), t1=("t", "max"))
        R = R[R.t1 - R.t0 + 1 >= S["posture_min_run_s"]].sort_values(["key", "t0"])
        same = (R.key == R.key.shift()) & (R.t0 - R.t1.shift() <= S["posture_max_gap_s"])
        ch = R[same & (R.lying != R.lying.shift())]
        ch = ch.assign(win=(ch.t0 // S["window_s"]) * S["window_s"])
        cnt = ch.groupby(KEY + ["lying"]).size().unstack("lying")
        out["lie_downs"] = cnt.get(True, pd.Series(dtype=float)).reindex(out.index)
        out["stand_ups"] = cnt.get(False, pd.Series(dtype=float)).reindex(out.index)
    else:
        out["lie_downs"] = np.nan
        out["stand_ups"] = np.nan
    has_pos = out.posture_s > 0
    out[["lie_downs", "stand_ups"]] = out[["lie_downs", "stand_ups"]].fillna(0).where(has_pos)
    return out


@feature("vision", "movement")
def f_movement(v: pd.DataFrame, S) -> pd.DataFrame:
    """move: box-centre path length, in box sizes (sqrt(w·h)), between seconds
    of one track at most move_max_gap_s apart. move_rate: move per minute of
    such steps."""
    m = v[["key", "cow_id", "win", "t", "cx", "cy", "w", "h"]].sort_values(["key", "t"])
    same = (m.key == m.key.shift()) & (m.t - m.t.shift() <= S["move_max_gap_s"])
    size = np.sqrt(np.clip(m.w * m.h, 1, None))
    step = np.hypot(m.cx.diff(), m.cy.diff()) / ((size + size.shift()) / 2)
    m = m.assign(step=step.where(same), dt=(m.t - m.t.shift()).where(same))[same]
    g = m.groupby(KEY)
    out = pd.DataFrame({"move": g["step"].sum(), "move_s": g["dt"].sum()})
    out["move_rate"] = (out.move / out.move_s * 60).where(out.move_s > 0)
    return out.drop(columns="move_s")


@feature("vision", "identity")
def f_identity(v: pd.DataFrame, S) -> pd.DataFrame:
    """How sure the name is: id_conf = mean confidence over the cow's seconds;
    id_s_<source> = seconds named by each source (label, appearance, spread,
    collar); id_contested_s = seconds on tracks marked contested."""
    g = v.groupby(KEY)
    out = pd.DataFrame({"id_conf": g["confidence"].mean(),
                        "id_conf_min": g["confidence"].min()})
    u = v.drop_duplicates(KEY + ["t", "source"])
    by = u.groupby(KEY + ["source"]).size().unstack("source")
    for s in ("label", "appearance", "spread", "collar"):
        out[f"id_s_{s}"] = by.get(s, pd.Series(dtype=float)).reindex(out.index).fillna(0)
    out["id_contested_s"] = v[v.contested].drop_duplicates(KEY + ["t"]).groupby(KEY).size() \
        .reindex(out.index).fillna(0)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Settings and inputs
# ─────────────────────────────────────────────────────────────────────────────

def load_settings(path: Path, window_min: float | None) -> dict:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    S = dict(DEFAULTS)
    tl = raw.get("timeline") or {}
    unknown = set(tl) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"{path}: timeline: unknown {sorted(unknown)}")
    S.update(tl)
    if window_min is not None:
        S["window_min"] = window_min
    S["window_s"] = int(round(float(S["window_min"]) * 60))
    if S["window_s"] <= 0 or 86400 % S["window_s"]:
        raise SystemExit(f"window_min {S['window_min']}: a day must hold a whole number of windows")
    for src, names in (("sensor", S["sensor_features"]), ("vision", S["vision_features"])):
        for n in names:
            if not any(n in FEATURES[s] for s in (["behavior", "kinetic"] if src == "sensor" else ["vision"])):
                raise SystemExit(f"timeline.{src}_features: no feature named {n!r} "
                                 f"(known: {sorted(set().union(*FEATURES.values()))})")
    return S


def find_run(arg: str | None, runs: Path) -> Path:
    if arg:
        p = Path(arg).expanduser()
        p = p if p.is_dir() else runs / arg
        if not (p / "identity_assignments.parquet").exists():
            raise SystemExit(f"{p}: no identity_assignments.parquet (a part-2 solve run is needed)")
        return p
    cands = sorted(d for d in runs.glob("*") if (d / "identity_assignments.parquet").exists())
    if not cands:
        raise SystemExit(f"no solve run with identity_assignments.parquet in {runs} (or use --sensor-only)")
    return cands[-1]


def load_group_list(path: str | None, ledger: str | None = None):
    """The daily group lists: from a local file or folder, else from Drive. Cows
    are kept in the group on their calving day (group_list.keep_until_calving)."""
    import group_list
    if path:
        return group_list.load_local(path, ledger, log=log)
    import config
    return group_list.load(pattern=config.cli().display_tracks.group_list_pattern, log=log, ledger=ledger)


def collar_days(collar_dir: str | None) -> set[date]:
    """Days covered by any collar file, from the file names (Drive or local)."""
    import drive_manager as dmod
    if collar_dir:
        names = [p.name for p in Path(collar_dir).expanduser().glob("*_data_*.csv")]
    else:
        listing = dmod._list_drive_collar_files()
        if listing is None:
            log("WARNING: Drive not reachable — no collar days known")
            return set()
        names = list(listing)
    out = set()
    for n in names:
        info = dmod.parse_collar_filename(n)
        if info is None:
            continue
        d = info["start"].date()
        while datetime.combine(d, datetime.min.time()) < info["end"]:
            out.add(d)
            d += timedelta(days=1)
    return out


class Collars:
    """Collar rows for one day at a time (±1 h so kinetic pairs can straddle
    midnight). From Drive's day cache (drive_manager) or a local folder of
    <kind>_data_*.csv; a local file is read once and kept in memory."""

    def __init__(self, collar_dir: str | None, cows: set[int]):
        self.dir = Path(collar_dir).expanduser() if collar_dir else None
        self.cows = cows
        self.local: dict[str, pd.DataFrame] = {}

    def _local(self, kind: str) -> pd.DataFrame | None:
        if kind not in self.local:
            cols = BEHAVIOR_COLS if kind == "behavior" else KINETIC_COLS
            parts = []
            for f in sorted(self.dir.glob(f"{kind}_data_*.csv")):
                for ch in pd.read_csv(f, usecols=cols, chunksize=2_000_000):
                    ch = ch[ch.AnimalId.isin(self.cows)]
                    if len(ch):
                        parts.append(ch)
            df = None
            if parts:
                df = pd.concat(parts, ignore_index=True)
                df["datetime"] = pd.to_datetime(df["datetime"], format="ISO8601")
                df = df.drop_duplicates(["AnimalId", "datetime"]).sort_values(["AnimalId", "datetime"])
            self.local[kind] = df
        return self.local[kind]

    def day(self, kind: str, d: date) -> pd.DataFrame | None:
        lo = datetime.combine(d, datetime.min.time()) - timedelta(hours=1)
        hi = lo + timedelta(hours=26)
        if self.dir is not None:
            df = self._local(kind)
            if df is None:
                return None
            df = df[(df.datetime >= lo) & (df.datetime < hi)]
        else:
            import drive_manager as dmod
            df = dmod.load_collar_data(lo, hi, kind=kind)
            if df is None:
                return None
            df = df[df.AnimalId.isin(self.cows) & (df.datetime >= lo) & (df.datetime < hi)]
        return df if len(df) else None


def load_vision(run: Path, summaries: Path) -> pd.DataFrame:
    """One row per (named unit, second): the track's per-second summary inside
    the unit's time span, with the unit's cow, camera, key, confidence, source,
    contested flag."""
    A = pd.read_parquet(run / "identity_assignments.parquet")
    A = A[A.cow_id.notna()].copy()
    A["cow_id"] = A.cow_id.astype(np.int64)
    if A.empty:
        log("WARNING: the run names no track")
        return pd.DataFrame()
    parts, missing = [], []
    for sid, a in A.groupby("session_id"):
        f = summaries / sid / "summary" / "track_seconds.parquet"
        if not f.exists():
            missing.append(sid)
            continue
        x = pd.read_parquet(f, columns=SECONDS_COLS, filters=[("temp_id", "in", sorted(set(a.temp_id)))])
        x = x.merge(a[["temp_id", "key", "cow_id", "camera", "t0", "t1", "confidence",
                       "source", "contested"]], on="temp_id")
        x = x[(x.t >= np.floor(x.t0)) & (x.t <= x.t1)]
        parts.append(x.drop(columns=["temp_id", "t0", "t1"]))
    if missing:
        log(f"WARNING: no track_seconds for {len(missing)} session(s) of the run "
            f"(--summaries / solve --sync?): {missing[:4]}")
    if not parts:
        return pd.DataFrame()
    V = pd.concat(parts, ignore_index=True)
    V["t"] = V.t.astype(np.int64)
    V["contested"] = V.contested.fillna(False).astype(bool)
    log(f"vision: {A.cow_id.nunique()} cows, {len(A):,} named units, "
        f"{V.drop_duplicates(['cow_id', 't']).shape[0] / 3600:,.1f} named cow-hours")
    return V


# ─────────────────────────────────────────────────────────────────────────────
# One day
# ─────────────────────────────────────────────────────────────────────────────

def build_day(d: date, cows: list[int], S: dict, collars: Collars | None,
              V: pd.DataFrame | None) -> pd.DataFrame:
    W = S["window_s"]
    day0 = float(epoch_s([datetime.combine(d, datetime.min.time())])[0])
    wins = day0 + np.arange(0, 86400, W, dtype=np.float64)
    grid = pd.DataFrame({"cow_id": np.repeat(np.asarray(cows, np.int64), len(wins)),
                         "win": np.tile(wins, len(cows))}).set_index(KEY)
    Sx = dict(S, grid={c: wins for c in cows})
    cols = []

    def add(src: str, names: list[str], rows: pd.DataFrame | None):
        for n in names:
            if n not in FEATURES[src]:
                continue
            if rows is None or rows.empty:
                continue
            f = FEATURES[src][n](rows, Sx)
            f = f[~f.index.duplicated()]
            cols.append(f.reindex(grid.index))

    off = float(S["collar_offset_s"])
    if collars is not None:
        b = collars.day("behavior", d) if "behavior" in S["sensor_features"] else None
        if b is not None:
            b = b.assign(cow_id=b.AnimalId.astype(np.int64), t=epoch_s(b.datetime) - off)
            b = b[(b.t >= day0) & (b.t < day0 + 86400)]
            b["win"] = day0 + ((b.t - day0) // W) * W
        add("behavior", S["sensor_features"], b)
        k = collars.day("kinetic", d) if "kinetic" in S["sensor_features"] else None
        if k is not None:
            k = k.assign(cow_id=k.AnimalId.astype(np.int64), t=epoch_s(k.datetime) - off)
        add("kinetic", S["sensor_features"], k)
    if V is not None and len(V):
        v = V[(V.t >= day0) & (V.t < day0 + 86400) & V.cow_id.isin(cows)]
        if len(v):
            v = v.assign(win=day0 + ((v.t - day0) // W) * W)
        add("vision", S["vision_features"], v)

    out = pd.concat([grid] + cols, axis=1) if cols else grid
    # modality mask
    def col(c):
        return out[c] if c in out else pd.Series(np.nan, index=out.index)
    beh_n = col("beh_n").fillna(0)
    sensor_ok = ((beh_n > 0) & (beh_n >= S["min_beh_samples"])) \
        | (col("kin_cover").fillna(0) >= S["min_kin_cover"])
    vision_ok = col("vis_s").fillna(0) >= S["min_vis_share"] * W
    reid_ok = vision_ok & (col("id_conf").fillna(0) >= S["reid_min_conf"])
    out.insert(0, "modality_mask", (sensor_ok * 1 + vision_ok * 2 + reid_ok * 4).astype(np.int8))
    out = out.reset_index()
    out.insert(1, "date", d.isoformat())
    out.insert(2, "window_start", EPOCH + pd.to_timedelta(out.win, unit="s"))
    out.insert(3, "window_s", np.int32(W))
    return out.drop(columns="win")


# ─────────────────────────────────────────────────────────────────────────────
# The timeline on Drive
# ─────────────────────────────────────────────────────────────────────────────

def sessions_by_day(run_json: Path | None, days: list[str]) -> dict[str, list[dict]]:
    """The run's videos per day, cut at midnight. {day: []} for a day without video."""
    out = {d: [] for d in days}
    if run_json is None:
        return out
    for s in json.loads(run_json.read_text(encoding="utf-8"))["sessions"]:
        a, b = pd.Timestamp(s["start"]), pd.Timestamp(s["end"])
        for d in days:
            lo = pd.Timestamp(d)
            x, y = max(a, lo), min(b, lo + pd.Timedelta(days=1))
            if x < y:
                out[d].append({"session_id": s["session_id"], "camera": s.get("camera"),
                               "start": x.isoformat(), "end": y.isoformat()})
    return out


def video_hours(sessions: list[dict]) -> float:
    return sum((pd.Timestamp(s["end"]) - pd.Timestamp(s["start"])).total_seconds()
               for s in sessions) / 3600


def amend_drive(folder: Path, run: Path | None, overwrite: bool = False) -> bool:
    """Put the days of a built timeline (folder with cow_timeline.parquet, run =
    its solve run's folder) into the one on Drive. True if Drive is up to date."""
    import drive_manager as dmod
    root = f"{dmod.DRIVE_ROOT}/{DRIVE_TIMELINE}"
    files = ("timeline/cow_timeline.parquet", "run.json")

    def rclone(*args: str) -> str:
        try:
            r = subprocess.run(["rclone", *args], capture_output=True, text=True, timeout=1800)
        except (FileNotFoundError, subprocess.TimeoutExpired) as e:
            raise RuntimeError(str(e)) from e
        if r.returncode:
            raise RuntimeError((r.stderr or "").strip()[-300:])
        return r.stdout

    T = pd.read_parquet(folder / "cow_timeline.parquet")
    if "beh_n" not in T and "kin_cover" not in T:
        log("Drive timeline left as it is: this build has no collar data")
        return False
    days = sorted(T.date.unique())
    vids = sessions_by_day(run / "run.json" if run is not None else None, days)
    built = datetime.fromtimestamp((folder / "cow_timeline.parquet").stat().st_mtime)
    source = {"run": run.name if run is not None else folder.name,
              "built": built.isoformat(timespec="seconds")}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "timeline").mkdir()
            # listing the parent tells "not there yet" from "Drive can't be reached":
            # a failed read must never end in overwriting what is there
            there = set(rclone("lsf", "-R", "--files-only", "--include", f"/{Path(DRIVE_TIMELINE).name}/**",
                               root.rsplit("/", 1)[0]).splitlines())
            have = [f"{Path(DRIVE_TIMELINE).name}/{f}" in there for f in files]
            if any(have) and not all(have):
                raise RuntimeError(f"{root} is incomplete (needs {' and '.join(files)})")
            old, info = None, {"run_id": Path(DRIVE_TIMELINE).name, "days": {}, "sessions": []}
            if all(have):
                for f in files:
                    rclone("copyto", f"{root}/{f}", str(tmp / f))
                old = pd.read_parquet(tmp / files[0])
                info = json.loads((tmp / "run.json").read_text(encoding="utf-8"))
                if set(old.window_s) != set(T.window_s):
                    log(f"Drive timeline left as it is: it has windows of {sorted(set(old.window_s))} s, "
                        f"this build {sorted(set(T.window_s))} s")
                    return False
            old_vids = {d: [] for d in info["days"]}
            for s in info["sessions"]:
                old_vids[s["start"][:10]].append(s)
            # 10% slack: a corrected video length must not block a newer solve
            keep = [d for d in days if d in old_vids and not overwrite
                    and video_hours(vids[d]) < 0.9 * video_hours(old_vids[d])]
            put = [d for d in days if d not in keep]
            added = [d for d in put if d not in old_vids]
            if keep:
                log(f"kept Drive's version of {len(keep)} day(s) made from more video: {', '.join(keep)} "
                    f"(--overwrite-days replaces them)")
            if not put:
                log("Drive timeline unchanged")
                return True
            new = T[T.date.isin(put)]
            if old is not None:
                new = pd.concat([old[~old.date.isin(put)], new], ignore_index=True)
            new = new.sort_values(["date", "cow_id", "window_start"], ignore_index=True)
            for d in put:
                old_vids[d] = vids[d]
                info["days"][d] = {**source, "video_h": round(video_hours(vids[d]), 2)}
            info["days"] = dict(sorted(info["days"].items()))
            info["sessions"] = [s for d in sorted(old_vids) for s in old_vids[d]]
            info["updated"] = datetime.now().isoformat(timespec="seconds")
            new.to_parquet(tmp / files[0], index=False, compression="zstd")
            (tmp / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
            for f in files:
                rclone("copyto", "--retries", "5", str(tmp / f), f"{root}/{f}")
    except RuntimeError as e:
        log(f"WARNING: the timeline on Drive was not (fully) updated: {e}")
        log(f"  this build is safe in {folder}; run the same command again to retry")
        return False
    filmed = sum(1 for d in info["days"].values() if d["video_h"])
    log(f"Drive timeline amended: {len(added)} day(s) added, {len(put) - len(added)} replaced; "
        f"now {len(info['days'])} days, {filmed} with video, {len(new):,} rows → {root}/")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def summarize(T: pd.DataFrame, S: dict) -> dict:
    m = T.modality_mask
    info = {"rows": int(len(T)), "cows": int(T.cow_id.nunique()), "days": int(T.date.nunique()),
            "share_rows": {"sensor_ok": round(float((m & 1 > 0).mean()), 4),
                           "vision_ok": round(float((m & 2 > 0).mean()), 4),
                           "reid_ok": round(float((m & 4 > 0).mean()), 4),
                           "sensor_and_vision": round(float(((m & 3) == 3).mean()), 4)},
            "mask_counts": {int(k): int(v) for k, v in m.value_counts().sort_index().items()}}
    if "vis_s" in T:
        seen = T[T.vis_s > 0]
        info["vision"] = {"cow_windows_seen": int(len(seen)),
                          "cow_hours_seen": round(float(T.vis_s.sum()) / 3600, 2),
                          "window_fill_median": round(float((seen.vis_s / S["window_s"]).median()), 3)
                          if len(seen) else None,
                          "cows_seen": int(seen.cow_id.nunique())}
        per_day = T.groupby("date").apply(lambda g: int((g.modality_mask & 2 > 0).sum()),
                                          include_groups=False)
        info["vision_ok_windows_per_day"] = {k: v for k, v in per_day.items() if v}
    if "kin_cover" in T or "beh_n" in T:
        info["sensor"] = {"behavior_samples": int(T.get("beh_n", pd.Series(0)).fillna(0).sum()),
                          "kinetic_cover_mean": round(float(T.get("kin_cover", pd.Series(0)).fillna(0).mean()), 4)}
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=None, help="solve run folder or run_id (default: the latest)")
    ap.add_argument("--runs", default=str(DEFAULT_RUNS), help="runs folder (default %(default)s)")
    ap.add_argument("--summaries", default=str(DEFAULT_SUMMARIES),
                    help="session summaries (default %(default)s)")
    ap.add_argument("--settings", default=str(DEFAULT_CONFIG), help="identity.yaml (default %(default)s)")
    ap.add_argument("--from", dest="date_from", default=None, metavar="YYYY-MM-DD")
    ap.add_argument("--to", dest="date_to", default=None, metavar="YYYY-MM-DD")
    ap.add_argument("--days", nargs="+", default=None, metavar="YYYY-MM-DD", help="only these days")
    ap.add_argument("--window-min", type=float, default=None, help="override timeline.window_min")
    ap.add_argument("--sensor-only", action="store_true", help="no vision columns (no solve run needed)")
    ap.add_argument("--no-sensor", action="store_true", help="no collar columns")
    ap.add_argument("--collar-dir", default=None, metavar="DIR", help="local collar CSVs (default Drive)")
    ap.add_argument("--group-list", default=None, metavar="FILE", help="local group list (default Drive)")
    ap.add_argument("--ledger", default=None, metavar="FILE",
                    help="local calving ledger, for the cows' calving days (default: newest on Drive)")
    ap.add_argument("--out", default=None, help="output folder (default <run>/timeline)")
    ap.add_argument("--no-upload", action="store_true", help="don't amend the timeline on Drive")
    ap.add_argument("--overwrite-days", action="store_true",
                    help="replace the built days on Drive even if they were made from more video")
    args = ap.parse_args()

    t_start = time.time()
    S = load_settings(Path(args.settings), args.window_min)
    run = None if args.sensor_only else find_run(args.run, Path(args.runs).expanduser())
    gl = load_group_list(args.group_list, args.ledger)
    if gl is None:
        raise SystemExit("no group list: the timeline's cows come from it")

    V, video_days = None, set()
    if run is not None:
        log(f"run: {run}")
        V = load_vision(run, Path(args.summaries).expanduser())
        if len(V):
            video_days = {d.date() for d in (EPOCH + pd.to_timedelta(
                np.unique(V.t // 86400 * 86400), unit="s"))}
    cdays = set() if args.no_sensor else collar_days(args.collar_dir)

    if args.days:
        days = {date.fromisoformat(x) for x in args.days}
    else:
        days = cdays | video_days
        if args.date_from:
            days = {d for d in days if d >= date.fromisoformat(args.date_from)}
        if args.date_to:
            days = {d for d in days if d <= date.fromisoformat(args.date_to)}
    no_list = sorted(d for d in days if gl.cows_on(d) is None)
    if no_list:
        log(f"WARNING: {len(no_list)} day(s) not in the group list, skipped: {[d.isoformat() for d in no_list[:5]]}")
    days = sorted(d for d in days if gl.cows_on(d) is not None)
    if not days:
        raise SystemExit("no days to build (collar days ∪ video days, within --from/--to, on the group list)")
    log(f"{len(days)} days ({days[0]} – {days[-1]}), window {S['window_s'] // 60:g} min, "
        f"{len(cdays & set(days))} with collar files, {len(video_days & set(days))} with video")

    all_cows = set().union(*(gl.cows_on(d) for d in days))
    collars = None if args.no_sensor else Collars(args.collar_dir, all_cows)
    if V is not None and len(V):
        off = set(V.cow_id.unique()) - all_cows
        if off:
            log(f"WARNING: named cows not in the group list on these days, left out: {sorted(off)[:8]}")

    parts = []
    for d in days:
        t0 = time.time()
        cows = sorted(gl.cows_on(d))
        D = build_day(d, cows, S, collars, V)
        m = D.modality_mask
        log(f"{d}: {len(cows)} cows, {len(D):,} windows — sensor {int((m & 1 > 0).sum()):,}, "
            f"vision {int((m & 2 > 0).sum()):,}, reid {int((m & 4 > 0).sum()):,} "
            f"({time.time() - t0:.1f} s)")
        parts.append(D)
    T = pd.concat(parts, ignore_index=True)
    for c in T.columns:                               # keep the file small
        if T[c].dtype == np.float64 and c not in ("move", "move_rate"):
            T[c] = T[c].astype(np.float32)

    out = Path(args.out).expanduser() if args.out else (
        run / "timeline" if run is not None else
        WORK / "timelines" / f"sensor_{datetime.now():%Y%m%d_%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    T.to_parquet(out / "cow_timeline.parquet", index=False, compression="zstd")
    info = {"created": datetime.now().isoformat(timespec="seconds"),
            "run": str(run) if run else None,
            "settings_file": str(args.settings),
            "settings": {k: v for k, v in S.items() if k != "grid"},
            "days": [d.isoformat() for d in days],
            "collar_days": len(cdays & set(days)), "video_days": len(video_days & set(days)),
            "columns": list(T.columns), **summarize(T, S),
            "seconds": round(time.time() - t_start, 1)}
    (out / "timeline.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy(args.settings, out / "identity.yaml")
    sr = info["share_rows"]
    log(f"wrote {out / 'cow_timeline.parquet'}: {len(T):,} rows, {info['cows']} cows, "
        f"{info['days']} days — sensor_ok {sr['sensor_ok']:.1%}, vision_ok {sr['vision_ok']:.1%}, "
        f"both {sr['sensor_and_vision']:.1%}")

    if not args.no_upload and not amend_drive(out, run, args.overwrite_days):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
build_training_windows.py — one record per calving, aligned to the calving time.

For every calving of the ledger that falls in a collar period (dataset.yaml):
  collar   8 days of 5-minute windows ending at the calving, from collar_grid
           (every collar, so also the days a cow isn't on the group list)
  vision   the same windows from the cow timeline, where a solve run named her
  herd     what the farm knew before the calving
  labels   assisted, twin

The last window ends at the calving time, rounded down to 5 minutes. 8 days hold
every cutoff up to 24 h: 72 h of input + the 4 days before for the cow's own
normal. Windows.get_batch cuts out what was known at a cutoff; nothing after the
cutoff can reach it.

Output (default ~/thesis_workspace/model/):
  calving_windows.npz   the dataset; read it with load_windows()
  calvings.csv          every calving in the periods: used or why not, hours of
                        collar data and of named vision in the 72 h per cutoff
Both, and the collar grid if Drive doesn't have it yet, are then copied to Drive
(dataset.yaml drive_output_folder).

Usage (from scripts/, after model/collar_features.py):
    python3 model/build_training_windows.py
        # the newest ledger in Drive's drive_ledger_folder, vision from the newest solve run
        # that has a timeline (this machine or Drive); re-run after each new one
    ... --ledger FILE                                    # a given ledger: a local path, or a
                                                         #   file name in the Drive folder
    ... --timeline RUN/timeline/cow_timeline.parquet     # a given timeline
    ... --no-vision                                      # herd record + collar only
    ... --no-upload                                      # keep the output on this machine
    ... --times corrected_times.csv                      # calving times read off the video:
                                                         #   cow_id,calving_dt,corrected_dt
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collar_features as cf  # noqa: E402  (also puts scripts/ on the path)

DEFAULT_OUT = cf.WORK / "calving_windows.npz"
RUNS = Path("~/thesis_workspace/identity/runs").expanduser()
HERD_NAMES = ["parity_1", "parity_2", "parity_3plus", "days_pregnant", "days_dry", "days_in_milk",
              "milk_at_dryoff", "prior_assisted", "prior_twin"]
NO_VIDEO, NOT_NAMED, NAMED = 0, 1, 2


def log(msg: str) -> None:
    print(f"[windows] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Reading the dataset
# ─────────────────────────────────────────────────────────────────────────────

class Windows:
    """
    cow_id, calving_dt, period [n]; y [n, 2] (assisted, twin); y3 [n] (0
    unassisted, 1 assisted, 2 twin); collar_channels, vision_features, herd_names
    """

    def __init__(self, z):
        meta = json.loads(str(z["meta"]))
        self.meta, self.C = meta, meta["transform"]
        self.collar_channels = meta["collar_channels"]
        self.vision_features = meta["vision_features"]
        self.herd_names = meta["herd_names"]
        for k in ("cow_id", "calving_dt", "period", "y", "y3", "end_dt", "collar", "kin_lag",
                  "herd_med", "herd_spread", "level", "vision", "vision_state", "herd"):
            setattr(self, k, z[k])
        self.n_stored = self.collar.shape[1]
        self._slot0 = ((self.end_dt - self.end_dt.astype("datetime64[D]")) / cf.MIN
                       // self.C["window_min"]).astype(int) - self.n_stored
        # each calving's own normal per cutoff, filled in on first use (about 270 MB when
        # every cutoff has been asked for): training asks for the same ones many times
        m, D = self.n_stored - self.C["n_input"] + 1, self.C["per_day"]
        self._have = np.zeros((len(self.cow_id), m), bool)
        self._mean = np.empty((len(self.cow_id), m, D, len(meta["measures"])), np.float32)
        self._sd = np.empty((len(self.cow_id), m, len(meta["measures"])), np.float32)
        self._own = np.empty((len(self.cow_id), m), bool)

    def __len__(self) -> int:
        return len(self.cow_id)

    def _normal(self, i, k) -> tuple:
        """collar_features.own_normal for calvings i at cutoffs k (in windows)."""
        new = np.unique(np.stack([i, k])[:, ~self._have[i, k]], axis=1)
        if new.size:
            a, b = new
            pos = (self.n_stored - b - self.C["n_input"])[:, None] + np.arange(self.C["n_baseline"])
            self._mean[a, b], self._sd[a, b], self._own[a, b] = cf.own_normal(
                self.collar[a[:, None], pos], self.level, self.C)
            self._have[a, b] = True
        return self._mean[i, k], self._sd[i, k], self._own[i, k]

    def get_batch(self, idx, h_min) -> dict[str, np.ndarray]:
        """
        What was known h_min minutes before the calving, for each calving in idx.
        h_min: whole windows, up to max_cutoff_h. B = len(idx); oldest window first.

          collar        [B, 864, 18]  collar_channels; NaN where a measure is missing
          collar_hours  [B]           hours of the 72 with collar data
          vision        [B, 864, F]   vision_features, raw; NaN where missing
          vision_state  [B, 864]      0 no video, 1 video but not named, 2 named
          vision_s      [B, 864]      seconds seen
          herd          [B, H]        herd_names, raw; NaN where missing
        """
        i, h = np.atleast_1d(np.asarray(idx)), np.atleast_1d(np.asarray(h_min))
        W, n, nc = self.C["window_min"], self.C["n_input"], self.C["n_context"]
        if i.shape != h.shape:
            raise ValueError("idx and h_min must have the same length")
        k = h // W
        if (h % W).any() or h.min() < 0 or (self.n_stored - k < n).any():
            raise ValueError(f"h_min must be 0..{(self.n_stored - n) * W} in steps of {W}")
        k = k.astype(int)
        ctx, row = (self.n_stored - k - nc)[:, None] + np.arange(nc), i[:, None]
        collar, hours = cf.collar_channels(
            self.collar[row, ctx], self.kin_lag[row, ctx], (self._slot0[i] + ctx[:, 0]) % self.C["per_day"],
            self._normal(i, k), self.herd_med[row, ctx], self.herd_spread[row, ctx], self.level, self.C)
        vision = self.vision[row, ctx]
        s = vision[..., self.vision_features.index("vis_s")] if self.vision_features else np.zeros(ctx.shape)
        return {"collar": collar, "collar_hours": hours, "vision": vision,
                "vision_state": self.vision_state[row, ctx], "vision_s": np.nan_to_num(s).astype(np.float32),
                "herd": self._herd(i, h)}

    def _herd(self, i, h) -> np.ndarray:
        """Pregnant and dry days as whole days on the cutoff's date. A fraction
        (gestation − h/24) would tell the model h."""
        H = self.herd[i].copy()
        cut = self.end_dt[i] - h * cf.MIN
        back = (self.calving_dt[i].astype("datetime64[D]") - cut.astype("datetime64[D]")).astype(int)
        first = H[:, self.herd_names.index("parity_1")] == 1
        H[:, self.herd_names.index("days_pregnant")] -= back
        H[:, self.herd_names.index("days_dry")] -= np.where(first, 0, back)     # never dried off: 0
        return H


def load_windows(path=DEFAULT_OUT) -> Windows:
    with np.load(Path(path).expanduser(), allow_pickle=False) as z:
        return Windows(z)


# ─────────────────────────────────────────────────────────────────────────────
# Building it
# ─────────────────────────────────────────────────────────────────────────────

def get_ledger(arg: str | None, farm: str, S: dict) -> Path:
    """The ledger file: a local path, else from Drive (by name, or the newest of the farm)."""
    if arg and Path(arg).expanduser().is_file():
        return Path(arg).expanduser()
    folder, cache = cf.drive_path(S["drive_ledger_folder"]), cf.WORK / "ledger"
    ok, out = cf.rclone("lsf", "--files-only", "--format", "tp", "--separator", "|", folder)
    if not ok:
        raise SystemExit(f"cannot list {folder}: {out}\nGive a local file with --ledger PATH")
    files = sorted(x.split("|", 1) for x in out.splitlines() if x.lower().endswith((".xlsx", ".xls", ".csv")))
    names = [n for _, n in files]
    if arg:
        name = Path(arg).name
        if name not in names:
            raise SystemExit(f"{arg}: not a local file, and not in {folder} (there: {names})")
    else:
        mine = [n for n in names if farm in n.lower()]
        if not mine:
            raise SystemExit(f"no {farm} ledger in {folder} (there: {names})")
        name = mine[-1]                                   # last modified
    cache.mkdir(parents=True, exist_ok=True)
    ok, msg = cf.rclone("copyto", f"{folder}/{name}", str(cache / name))
    if not ok:
        raise SystemExit(f"cannot download {folder}/{name}: {msg}")
    log(f"ledger from Drive: {name}")
    return cache / name


def get_grid(path: Path, S: dict) -> Path:
    """The collar grid; pulled from Drive if this machine doesn't have it."""
    if all(f.exists() for f in cf.grid_files(path)):
        return path
    src = cf.drive_path(S["drive_output_folder"])
    log(f"no {path.name} here: trying {src}")
    path.parent.mkdir(parents=True, exist_ok=True)
    for f in reversed(cf.grid_files(path)):               # the big one last
        ok, msg = cf.rclone("copyto", f"{src}/{f.name}", str(f), size=2_000_000_000)
        if not ok:
            raise SystemExit(f"no collar grid here or on Drive ({msg}): run model/collar_features.py first")
    return path


def read_ledger(path: Path, farm: str, S: dict, times: str | None) -> pd.DataFrame:
    """The periods' calvings with herd record, labels and a `why_not` column."""
    import calving_ledger_ingest as cli
    from adapters import gazit_adapter as ga
    ad = cli.ADAPTERS[farm]()
    L = ad.load_and_parse(str(path))
    L["cow_id"] = pd.to_numeric(L.real_id).astype(np.int64)
    # the adapter turns a missing time into midnight: read which ones are missing
    raw = ad._read_file(str(path))
    raw = raw[raw[ga._COL_TIME].isna() & raw[ga._COL_COW_ID].notna() & raw[ga._COL_DATE].notna()]
    no_time = {(int(c), ga._combine_date_time_flexible(d, None)) for c, d in
               zip(raw[ga._COL_COW_ID], raw[ga._COL_DATE])}
    L["why_not"] = ["no calving time" if (c, t.to_pydatetime()) in no_time else ""
                    for c, t in zip(L.cow_id, L.calving_dt)]
    L = cli._compute_cross_event_features(L.sort_values(["real_id", "calving_dt"]),
                                          pd.DataFrame(columns=["real_id", "calving_dt", "outcome", "n_calves"]))
    L["assisted"] = (L.post_calving_type_raw == ga._RAW_HARD).astype(int)
    L["twin"] = (L.n_calves >= 2).astype(int)
    unknown = set(L.outcome) - {ga.OUTCOME_UNASSISTED, ga.OUTCOME_ASSISTED, ga.OUTCOME_TWIN}
    if unknown:
        log(f"WARNING: outcomes with no class in the model, counted by the assisted/twin rules: {unknown}")

    L["ledger_dt"] = L.calving_dt
    if times:
        C = pd.read_csv(times, parse_dates=["calving_dt", "corrected_dt"])
        L = L.merge(C, on=["cow_id", "calving_dt"], how="left")
        hit = L.corrected_dt.notna()
        if hit.sum() != len(C):
            log(f"WARNING: {len(C) - hit.sum()} corrected time(s) match no ledger row")
        L["calving_dt"] = L.corrected_dt.where(hit, L.calving_dt)
        L.loc[hit, "why_not"] = ""
        log(f"calving times corrected from video: {hit.sum()}")

    L["period"] = ""
    for name, (a, b) in S["periods"].items():
        L.loc[(L.calving_dt >= pd.Timestamp(a)) & (L.calving_dt < pd.Timestamp(b) + pd.Timedelta(days=1)),
              "period"] = name
    return L[L.period != ""].sort_values("calving_dt").reset_index(drop=True)


def herd_record(L: pd.DataFrame) -> np.ndarray:
    first = L.parity == 1
    H = pd.DataFrame({
        "parity_1": first, "parity_2": L.parity == 2, "parity_3plus": L.parity >= 3,
        "days_pregnant": L.gestation_days,
        "days_dry": L.dry_days.astype("Float64").mask(first, 0),
        "days_in_milk": L.days_in_milk.astype("Float64").mask(first, 0),
        "milk_at_dryoff": L.milk_at_dryoff,
        "prior_assisted": (L.prior_outcome == "Assisted").astype(float).where(L.prior_outcome.notna()),
        "prior_twin": (L.prior_n_calves >= 2).astype("Float64").where(L.prior_n_calves.notna()),
    })
    return H[HERD_NAMES].astype("Float64").to_numpy(np.float32, na_value=np.nan)


def find_timeline(arg: str | None) -> Path | None:
    if arg:
        p = Path(arg).expanduser()
        p = p / "cow_timeline.parquet" if p.is_dir() else p
        if not p.exists():
            raise SystemExit(f"{p}: not found")
        return p
    # run folders are named by date and time, so the last name is the newest run
    here = {p.parent.parent.name: p for p in RUNS.glob("*/timeline/cow_timeline.parquet")}
    runs = cf.drive_path("identity/runs")
    ok, out = cf.rclone("lsf", "-R", "--files-only", "--include", "/*/timeline/cow_timeline.parquet", runs)
    if not ok:
        log(f"WARNING: cannot look for newer timelines on Drive: {out}")
    drive = {x.split("/")[0] for x in out.splitlines()} if ok else set()
    if not here and not drive:
        return None
    run = max(set(here) | drive)
    if run in here:
        return here[run]
    log(f"timeline from Drive: run {run}")
    dest = cf.WORK / "timelines" / run
    for f in ("run.json", "timeline/cow_timeline.parquet"):
        (dest / f).parent.mkdir(parents=True, exist_ok=True)
        ok, msg = cf.rclone("copyto", f"{runs}/{run}/{f}", str(dest / f), size=200_000_000)
        if not ok:
            raise SystemExit(f"cannot download {runs}/{run}/{f}: {msg}")
    return dest / "timeline" / "cow_timeline.parquet"


def vision_windows(path: Path, run_json: str | None, cows, end, n: int, S: dict):
    """(features [n_calvings, n, F], state, names) from a cow timeline and the
    video times of its solve run (run.json, one folder up)."""
    W = S["window_min"]
    import pyarrow.parquet as pq
    have = pq.ParquetFile(path).schema_arrow.names
    names = [c for c in S["vision_columns"] + S["vision_planned"] if c in have]
    if "vis_s" not in names:
        raise SystemExit(f"{path}: no vision columns (a --sensor-only timeline?); use --no-vision")
    T = pd.read_parquet(path, columns=["cow_id", "window_start", "window_s"] + names)
    if len(T) and set(T.window_s) != {W * 60}:
        raise SystemExit(f"{path}: windows of {sorted(set(T.window_s))} s, the collar grid has {W * 60} s")
    T = T[(T.vis_s > 0) & T.cow_id.isin(cows)]
    rj = Path(run_json).expanduser() if run_json else path.parent.parent / "run.json"
    if not rj.exists():
        raise SystemExit(f"{rj}: not found. It says when there was video; give it with --run-json")
    V = [(np.datetime64(s["start"], "s"), np.datetime64(s["end"], "s"))
         for s in json.loads(rj.read_text(encoding="utf-8"))["sessions"]]
    X = np.full((len(cows), n, len(names)), np.nan, np.float32)
    state = np.zeros((len(cows), n), np.int8)
    ws = T.window_start.to_numpy().astype("datetime64[m]")
    vals, tc = T[names].to_numpy(np.float32), T.cow_id.to_numpy()
    for i, (c, e) in enumerate(zip(cows, end)):
        start = (e - np.arange(n, 0, -1) * W * cf.MIN).astype("datetime64[s]")
        stop = start + np.timedelta64(W * 60, "s")
        for a, b in V:
            film = (np.minimum(stop, b) - np.maximum(start, a)) / np.timedelta64(W * 60, "s")
            state[i, film >= S["video_min_share"]] = NOT_NAMED
        r = np.flatnonzero(tc == c)
        j = n - ((e - ws[r]) / cf.MIN / W).astype(int)
        ok = (j >= 0) & (j < n)
        X[i, j[ok]], state[i, j[ok]] = vals[r[ok]], NAMED
    return X, state, names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ledger", default=None, metavar="FILE",
                    help="calving ledger: local path or name on Drive (default: the newest on Drive)")
    ap.add_argument("--farm", default="gazit")
    ap.add_argument("--grid", default=str(cf.DEFAULT_GRID), help="collar grid (default %(default)s)")
    ap.add_argument("--timeline", default=None, help="cow_timeline.parquet or its folder (default: newest run)")
    ap.add_argument("--run-json", default=None, help="run.json of the timeline's run (default: one folder up)")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--times", default=None, metavar="CSV", help="calving times corrected from video")
    ap.add_argument("--no-upload", action="store_true", help="don't copy the output to Drive")
    ap.add_argument("--settings", default=str(cf.DEFAULT_SETTINGS))
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="output .npz (default %(default)s)")
    args = ap.parse_args()

    S = cf.load_settings(Path(args.settings))
    W = S["window_min"]
    ledger = get_ledger(args.ledger, args.farm, S)
    L = read_ledger(ledger, args.farm, S, args.times)
    grid = get_grid(Path(args.grid).expanduser(), S)
    G = cf.load_grid(grid, animals=set(L.cow_id))
    if G.C != cf.transform_settings(S):
        raise SystemExit("collar_grid was built with other settings: run model/collar_features.py again")

    # 8 days of the grid per calving, the last window ending at the calving
    n = S["n_input"] + S["max_cutoff_h"] * 60 // W
    end = L.calving_dt.dt.floor(f"{W}min").to_numpy().astype("datetime64[m]")
    e = ((end - G.window_start[0]) / cf.MIN / W).astype(int)
    pos = e[:, None] - n + np.arange(n)
    inside = (pos >= 0) & (pos < len(G.window_start))
    p = np.clip(pos, 0, len(G.window_start) - 1)
    known = np.isin(L.cow_id, G.animal_id)
    a = np.minimum(np.searchsorted(G.animal_id, L.cow_id), len(G.animal_id) - 1)
    good = inside & known[:, None]
    X, lag = G.X[a[:, None], p], G.lag[a[:, None], p]
    X[~good], lag[~good] = np.nan, -1
    hm, hs = G.herd_med[p], G.herd_spread[p]
    hm[~inside], hs[~inside] = np.nan, np.nan
    no_collar = np.isnan(X).all((1, 2)) & (L.why_not == "").to_numpy()
    L.loc[no_collar, "why_not"] = "no collar data in the 8 days before calving"

    tl = None if args.no_vision else find_timeline(args.timeline)
    if tl is None:
        if not args.no_vision:
            log(f"WARNING: no timeline under {RUNS} or on Drive: no vision")
        V, state, names = np.zeros((len(L), n, 0), np.float32), np.zeros((len(L), n), np.int8), []
    else:
        log(f"vision: {tl}")
        V, state, names = vision_windows(tl, args.run_json, L.cow_id.to_numpy(), end, n, S)

    use = (L.why_not == "").to_numpy()
    U = L[use]
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "ledger": ledger.name,
            "grid": str(args.grid), "timeline": str(tl) if tl else None, "transform": G.C,
            "collar_channels": cf.COLLAR_CHANNELS, "vision_features": names, "herd_names": HERD_NAMES,
            "measures": cf.MEASURES, "min_context_h": S["min_context_h"],
            "times_corrected": int((U.calving_dt != U.ledger_dt).sum())}
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, cow_id=U.cow_id.to_numpy(), calving_dt=U.calving_dt.to_numpy().astype("datetime64[s]"),
        end_dt=end[use], period=U.period.to_numpy(dtype=str), y=U[["assisted", "twin"]].to_numpy(),
        y3=np.where(U.twin == 1, 2, U.assisted), collar=X[use], kin_lag=lag[use], herd_med=hm[use],
        herd_spread=hs[use], level=G.level, vision=V[use], vision_state=state[use],
        herd=herd_record(U), meta=json.dumps(meta))

    # what each calving has
    D = load_windows(out)
    R = L[["cow_id", "calving_dt", "ledger_dt", "period", "parity", "assisted", "twin", "why_not"]].copy()
    ix = np.arange(len(D))
    log(f"{len(D)} calvings of {len(L)} in the periods; left out: "
        f"{L[~use].why_not.value_counts().to_dict() or 'none'}")
    for h in S["report_cutoffs_h"]:
        b = D.get_batch(ix, np.full(len(ix), h * 60))
        ok = b["collar_hours"] >= S["min_context_h"]
        R.loc[use, f"collar_h_{h}"] = b["collar_hours"].round(1)
        R.loc[use, f"usable_{h}"] = ok
        R.loc[use, f"named_min_{h}"] = (b["vision_s"].sum(1) / 60).round(1)
        own = b["collar"][:, 0, cf.COLLAR_CHANNELS.index("no_history")] == 0
        log(f"  {h:>2} h before: {ok.sum()} usable ({D.y[ok, 0].sum()} assisted, {D.y[ok, 1].sum()} twin), "
            f"{(ok & own).sum()} with their own baseline, {(ok & (b['vision_s'].sum(1) > 0)).sum()} with named vision")
    R.to_csv(out.with_name("calvings.csv"), index=False)
    log(f"wrote {out} and calvings.csv")
    if not args.no_upload and not cf.upload([out, out.with_name("calvings.csv"), *cf.grid_files(grid)], S):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

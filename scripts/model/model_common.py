"""
model_common.py: what the scripts in scripts/model/ share: settings, the
labelled windows, the cross-validation folds, run folders, and turning a
network's output back into a real risk.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

MODEL_DIR = Path(__file__).resolve().parent
sys.path[:0] = [str(MODEL_DIR), str(MODEL_DIR.parent)]
DEFAULT_CONFIG = MODEL_DIR.parent / "config" / "model.yaml"

HEADS = ("assisted", "twin")
CLASSES = ("unassisted", "assisted", "twin")
N_HOURS = 72          # the model's window
PER_HOUR = 12         # 5-minute windows in an hour
N_COLLAR = 18         # 7 levels, 7 changes, coverage, sin, cos, no_history
N_MEASURES = 7


def log(msg: str) -> None:
    print(f"[model] {msg}", flush=True)


def load_config(path=None) -> dict:
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    ref = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))

    def check(a, b, where):
        if set(a) != set(b):
            raise SystemExit(f"{path}: {where or 'top level'}: missing {sorted(set(b) - set(a))}, "
                             f"unknown {sorted(set(a) - set(b))}")
        for k in b:
            if isinstance(b[k], dict):
                check(a[k], b[k], f"{where}{k}.")
    check(cfg, ref, "")
    if cfg["main"] not in ("summary", "token"):
        raise SystemExit(f"{path}: main must be summary or token")
    cfg["paths"] = {k: str(Path(v).expanduser()) for k, v in cfg["paths"].items()}
    return cfg


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def git_commit() -> str | None:
    r = subprocess.run(["git", "-C", str(MODEL_DIR), "rev-parse", "--short", "HEAD"],
                       capture_output=True, text=True)
    return r.stdout.strip() or None


def get_windows(cfg):
    from build_training_windows import load_windows
    p = Path(cfg["paths"]["windows"])
    if not p.exists():
        raise SystemExit(f"{p} not found: run build_training_windows.py first")
    W = load_windows(p)
    if len(set(np.asarray(W.cow_id).tolist())) != len(W.cow_id):
        raise SystemExit("a cow calves twice in the windows file: the folds must then be grouped by cow")
    if len(W.collar_channels) != N_COLLAR:
        raise SystemExit(f"expected {N_COLLAR} collar channels, got {list(W.collar_channels)}")
    return W


def make_folds(y3, repeats: int, folds: int, seed: int) -> np.ndarray:
    """Fold of every calving, [repeats, n]. Each class is dealt out over the
    folds in turn, continuing where the previous class stopped, so positives
    and fold sizes are both as even as they can be. The baselines and the model
    call this with the same settings, so they share the folds."""
    y3 = np.asarray(y3)
    out = np.empty((repeats, len(y3)), np.int64)
    for r in range(repeats):
        rng = np.random.default_rng([seed, r])
        order = np.concatenate([rng.permutation(np.flatnonzero(y3 == c)) for c in (2, 1, 0)])
        out[r, order] = np.arange(len(y3)) % folds
    return out


def path_cutoffs(cfg) -> np.ndarray:
    """Every cutoff (minutes) that gets predictions: risk-path steps + the evaluation cutoffs."""
    c = cfg["cutoffs"]
    path = np.arange(60, 24 * 60 + 1, c["path_step_min"])
    return np.unique(np.r_[path, [int(h * 60) for h in c["eval_h"]]])


def usable_cutoffs(b: dict, c: dict) -> np.ndarray:
    """Which rows of a get_batch() have enough collar data, recent enough, to be used."""
    recent = int(c["max_collar_gap_h"] * PER_HOUR)
    there = np.isfinite(b["collar"][:, -recent:, :N_MEASURES]).any((1, 2))
    return (b["collar_hours"] >= c["min_collar_hours"]) & there


def pos_weight(y: np.ndarray, cap: float) -> np.ndarray:
    """negatives / positives per head, capped."""
    pos = y.sum(0)
    return np.minimum((len(y) - pos) / np.maximum(pos, 1), cap)


class Scaler:
    """Median / interquartile-range scaling fitted on training rows only. A
    missing value becomes the training median; a column that is ever missing
    (has_gaps) also gets a 0/1 flag. 0/1 columns stay as they are."""

    def __init__(self, train: np.ndarray, has_gaps: np.ndarray, clip: float):
        x = np.asarray(train, np.float64)
        self.clip, self.gaps = clip, np.asarray(has_gaps, bool)
        self.med, self.iqr = np.zeros(x.shape[1]), np.ones(x.shape[1])
        for j in range(x.shape[1]):
            v = x[np.isfinite(x[:, j]), j]
            if not len(v):
                continue
            if np.isin(v, (0, 1)).all():
                self.med[j] = 0.0
                continue
            q1, self.med[j], q3 = np.percentile(v, [25, 50, 75])
            self.iqr[j] = (q3 - q1) or v.std() or 1.0
        self.fill = np.array([np.median(x[np.isfinite(x[:, j]), j]) if np.isfinite(x[:, j]).any() else 0.0
                              for j in range(x.shape[1])])

    def __call__(self, x: np.ndarray, flags: bool = True) -> np.ndarray:
        miss = ~np.isfinite(x)
        z = np.clip((np.where(miss, self.fill, x) - self.med) / self.iqr, -self.clip, self.clip)
        if flags:
            z = np.concatenate([z, miss[..., self.gaps]], -1)
        return z.astype(np.float32)


def undo_weighting(p, w, smoothing: float):
    """The training loss counts a positive w times and smooths the labels, so the
    network's output p is not a risk. Both are undone exactly: for a true risk
    r the loss is lowest at p = w·s / (w·s + 1 − s) with s = r(1 − a) + a/2.
    The result can fall slightly outside 0–1: it is kept as the ranking score,
    and clipped only where a probability is needed."""
    s = p / (p + w * (1 - p))
    return (s - smoothing / 2) / (1 - smoothing)


def new_run(cfg, config_path, name: str | None, inputs: dict, W) -> Path:
    run = Path(cfg["paths"]["work"]) / "runs" / (name or f"{datetime.now():%Y%m%d_%H%M%S}")
    info_f = run / "run_info.json"
    config_text = Path(config_path or DEFAULT_CONFIG).read_text(encoding="utf-8")
    hashes = {k: {"file": str(p), "sha256": sha(p)} for k, p in inputs.items() if Path(p).exists()}
    if info_f.exists():                       # continuing: the inputs must be the same
        old = json.loads(info_f.read_text(encoding="utf-8"))
        for k, v in hashes.items():
            if k in old["inputs"] and old["inputs"][k]["sha256"] != v["sha256"]:
                raise SystemExit(f"run {run.name} was made with a different {k} file: start a new run")
        if (run / "model.yaml").read_text(encoding="utf-8") != config_text:
            raise SystemExit(f"run {run.name} was made with different settings: start a new run")
        old["inputs"].update(hashes)
        info = old
    else:
        run.mkdir(parents=True, exist_ok=True)
        (run / "model.yaml").write_text(config_text, encoding="utf-8")
        info = {"created": datetime.now().isoformat(timespec="seconds"),
                "git_commit": git_commit(), "inputs": hashes,
                "windows_meta": getattr(W, "meta", None)}          # which timeline, ledger and grid
    info_f.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    return run


def find_run(cfg, name: str | None) -> Path:
    root = Path(cfg["paths"]["work"]) / "runs"
    if name:
        p = Path(name).expanduser()
        p = p if p.is_dir() else root / name
        if not p.is_dir():
            raise SystemExit(f"no run folder {p}")
        return p
    c = sorted((d for d in root.glob("*") if (d / "run_info.json").exists()),
               key=lambda d: (d / "run_info.json").stat().st_mtime)
    if not c:
        raise SystemExit(f"no runs in {root}")
    return c[-1]

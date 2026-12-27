#!/usr/bin/env python3
"""
pretrain_collar.py: teaches the collar encoder normal collar behaviour, without
labels (stage 1 of the model design).

Random 72-hour stretches from every collar in the exports; 40% of the 1-hour
patches are hidden and rebuilt from the rest, with the loss only on values that
were observed. 10% of the animals are held out to watch the loss, which is
printed next to two simple guesses: the animal's typical value (zero after
scaling) and the average of the nearest shown hours on each side. An encoder that doesn't
beat the second one has learnt little beyond smoothing.

A second encoder is trained with the change channels blanked, for ablation A8.

Output (model.yaml paths.encoder): {"full": weights, "level": weights, ...}

Usage (from scripts/model/):
    python3 pretrain_collar.py
    python3 pretrain_collar.py --device cuda
"""
from __future__ import annotations

import argparse
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from calving_model import CollarEncoder
from model_common import (DEFAULT_CONFIG, N_COLLAR, N_HOURS, N_MEASURES, PER_HOUR, git_commit,
                          load_config, log, sha)

CHANGE = slice(N_MEASURES, 2 * N_MEASURES)


def prepare(x: np.ndarray, clip: float, level_only: bool):
    """[B,864,18] with NaN → patches [B,72,216], observed mask of the 14 measure
    channels [B,72,12,14], hours with data [B,72]."""
    x = np.array(x, np.float32)
    if level_only:
        x[..., CHANGE] = 0
    seen = np.isfinite(x[..., :2 * N_MEASURES])
    hours = (x[..., 2 * N_MEASURES] > 0).reshape(len(x), N_HOURS, PER_HOUR).any(-1)
    x = np.clip(np.nan_to_num(x, nan=0.0), -clip, clip)
    if level_only:
        seen[..., CHANGE] = False
    return (x.reshape(len(x), N_HOURS, PER_HOUR * N_COLLAR),
            seen.reshape(len(x), N_HOURS, PER_HOUR, 2 * N_MEASURES), hours)


def stretches(G, animals, need_h: int) -> tuple[np.ndarray, np.ndarray]:
    """Every (animal, end) whose last 72 h hold enough covered hours, ends on the
    hour. Stretches that would span the gap between the exports fail by themselves."""
    L = N_HOURS * PER_HOUR
    A, E = [], []
    for a in animals:
        c = np.r_[0, np.cumsum(G.covered[a].astype(np.int64))]
        ends = np.arange(L, G.covered.shape[1] + 1, PER_HOUR)
        ok = ends[c[ends] - c[ends - L] >= need_h * PER_HOUR]
        A.append(np.full(len(ok), a))
        E.append(ok)
    return np.concatenate(A), np.concatenate(E)


def neighbour_guess(target, shown):
    """The mean of the nearest shown hour on each side, per hour."""
    B, H = shown.shape
    idx = torch.arange(H, device=target.device).expand(B, H)
    left = torch.where(shown, idx, -1).cummax(1).values
    right = torch.where(shown, idx, H).flip(1).cummin(1).values.flip(1)
    m = target.mean(2)                                   # hour means, [B,H,14]
    take = lambda i: torch.gather(m, 1, i.clamp(0, H - 1)[..., None].expand(-1, -1, m.shape[-1]))
    l_ok, r_ok = (left >= 0)[..., None], (right < H)[..., None]
    return ((take(left) * l_ok + take(right) * r_ok) / (l_ok.int() + r_ok.int()).clamp(min=1))[:, :, None]


class Pretrainer(nn.Module):
    def __init__(self, m: dict):
        super().__init__()
        self.encoder = CollarEncoder(m["width"], m["dropout_encoder"])
        self.hidden_vec = nn.Parameter(torch.randn(m["width"]) * 0.02)
        self.decoder = nn.Linear(m["width"], PER_HOUR * 2 * N_MEASURES)

    def forward(self, x, hours, hidden):
        z = self.encoder(x, hours, hidden, self.hidden_vec)
        return self.decoder(z).reshape(*z.shape[:2], PER_HOUR, 2 * N_MEASURES)


def pretrain(G, cfg, level_only: bool, device: str) -> dict:
    p, m = cfg["pretrain"], cfg["model"]
    rng = np.random.default_rng(p["seed"])
    torch.manual_seed(p["seed"])
    animals = rng.permutation(len(G.animal_id))
    n_hold = max(1, round(p["holdout_animals"] * len(animals)))
    pools = {"hold": stretches(G, animals[:n_hold], p["min_collar_hours"]),
             "train": stretches(G, animals[n_hold:], p["min_collar_hours"])}
    for k, (a, _) in pools.items():
        if not len(a):
            raise SystemExit(f"no usable 72 h stretch among the {k} animals")
        log(f"  {k}: {len(set(a.tolist()))} animals, {len(a):,} possible stretches")

    def batch(pool, pick, gen):
        x, seen, hours = prepare(G.get_batch(pool[0][pick], pool[1][pick]), m["input_clip"], level_only)
        x, seen, hours = (torch.from_numpy(v).to(device) for v in (x, seen, hours))
        hidden = (torch.rand(hours.shape, generator=gen).to(device) < p["mask_share"]) & hours
        target = x.reshape(len(x), N_HOURS, PER_HOUR, N_COLLAR)[..., :2 * N_MEASURES]
        return x, hours, hidden, target, (seen & hidden[..., None, None]).float()

    gen = torch.Generator().manual_seed(p["seed"])
    hold = [batch(pools["hold"], rng.integers(0, len(pools["hold"][0]), 256), gen) for _ in range(2)]

    def mse(guess, target, w):
        return ((guess - target) ** 2 * w).sum() / w.sum().clamp(min=1)

    with torch.no_grad():
        zero = np.mean([mse(0 * t, t, w).item() for _, _, _, t, w in hold])
        near = np.mean([mse(neighbour_guess(t, h & ~k), t, w).item() for _, h, k, t, w in hold])

    net = Pretrainer(m).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
    steps = p["samples_per_epoch"] // p["batch"]
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, p["epochs"] * steps)
    curve, t0 = [], time.time()
    for ep in range(p["epochs"]):
        net.train()
        tr = 0.0
        for _ in range(steps):
            x, hours, hidden, target, w = batch(
                pools["train"], rng.integers(0, len(pools["train"][0]), p["batch"]), gen)
            loss = mse(net(x, hours, hidden), target, w)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tr += loss.item() / steps
        net.eval()
        with torch.no_grad():
            ho = np.mean([mse(net(x, h, k), t, w).item() for x, h, k, t, w in hold])
        curve.append((tr, float(ho)))
        if ep % 5 == 4 or ep == 0:
            log(f"  epoch {ep + 1:3d}: train {tr:.4f}, held-out animals {ho:.4f} "
                f"(typical value {zero:.4f}, neighbouring hours {near:.4f}; {time.time() - t0:.0f} s)")
    if not math.isfinite(curve[-1][1]):
        raise SystemExit("the loss is not finite: check collar_grid.parquet for extreme values")
    if curve[-1][1] >= near:
        log("  WARNING: the encoder does not beat the neighbouring-hours guess")
    return {"weights": {k: v.cpu() for k, v in net.encoder.state_dict().items()},
            "curve": curve, "loss_typical_value": float(zero), "loss_neighbours": float(near)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    args = ap.parse_args()
    cfg = load_config(args.config)
    from collar_features import load_grid
    path = Path(cfg["paths"]["collar_grid"])
    if not path.exists():
        raise SystemExit(f"{path} not found: run collar_features.py first")
    G = load_grid(path)
    out = {"created": datetime.now().isoformat(timespec="seconds"), "git_commit": git_commit(),
           "collar_grid_sha256": sha(path), "pretrain": cfg["pretrain"], "model": cfg["model"]}
    for name, level_only in (("full", False), ("level", True)):
        log(f"pretraining the {name} encoder" + (" (no change channels)" if level_only else ""))
        out[name] = pretrain(G, cfg, level_only, args.device)
    dst = Path(cfg["paths"]["encoder"])
    dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dst)
    log(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

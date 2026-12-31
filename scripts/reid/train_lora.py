#!/usr/bin/env python3
"""
train_lora.py: LoRA fine-tuning of the appearance embedding on the labelled crops, and its test.

LoRA keeps the pretrained network frozen and trains only small added matrices (3% of DINOv2's
weights, 9% of MobileNet's), which is what 30 cows can support. The loss pulls crops of one cow from different tracks
together and pushes other cows away (supervised contrastive). Crops of the same track are never
used as a pair: they are nearly the same picture.

Two tests, always on the same track pairs for every method:
  new_cows    the cows are split into folds; a fold's cows were never seen in training. This is
              what other days and unlabelled cows look like. Use it to choose settings.
  held_out    the identity solve's held-out tracks against its anchor tracks, with a model trained
              on all anchor tracks. Look at it once, at the end.

Methods:
  current            today's embedding (MobileNetV3-small + frozen projection)
  current+linear     the same, re-weighted by a small matrix fitted on the training cows (no network
                     training: LoRA has to beat this, not only `current`)
  dinov2, dinov2+linear   the same two with a frozen DINOv2 ViT-S/14
  lora-mobilenet     LoRA on today's network
  lora-dinov2        LoRA on DINOv2

Usage:
    python3 train_lora.py --data DATA/reid --run first
    python3 train_lora.py --data DATA/reid --run first --methods current current+linear lora-mobilenet
    python3 train_lora.py --data DATA/reid --run first --final      # + held_out test and final weights
Output in <data>/runs/<run>/: summary.md, results.json, reid.yaml, z_*.npz (track vectors, so a
finished part is not repeated) and, with --final, lora_<backbone>.pt.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import reid_common as rc
from reid_common import log

METHODS = ["current", "current+linear", "dinov2", "dinov2+linear", "lora-mobilenet", "lora-dinov2"]


def track_table(C: pd.DataFrame) -> pd.DataFrame:
    """One row per labelled track, in the order of the rows of z_*.npz."""
    T = (C.groupby("key", sort=True)
         .agg(cow_id=("cow_id", "first"), camera=("camera", "first"), night=("night", "mean"),
              held_out=("held_out", "first"), t_start=("t_start", "first"), t_end=("t_end", "first"),
              crops=("q", "size")).reset_index())
    T["night"] = T.night > 0.5
    return T


def crops_stamp(C: pd.DataFrame) -> str:
    """Tells whether a z_*.npz belongs to these crops."""
    return f"{len(C)}_{int(C.frame_index.sum())}"


def load_crops(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, torch.Tensor]:
    """(crops, tracks, images as uint8 N x 3 x 224 x 224, resized as the tracker does)."""
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    files = sorted((folder / "crops").glob("*.parquet"))
    if not files:
        raise SystemExit(f"no crops in {folder / 'crops'}: run build_crops.py first")
    C = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    jpg = C.pop("jpg").tolist()
    X = torch.empty((len(jpg), 3, 224, 224), dtype=torch.uint8)      # 150 KB a crop, filled in place

    def one(i):
        im = cv2.imdecode(np.frombuffer(jpg[i], np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (224, 224), interpolation=cv2.INTER_LINEAR)
        X[i] = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(one, range(len(jpg))))
    T = track_table(C)
    C["track"] = C.key.map(dict(zip(T.key, T.index)))
    log(f"{len(C):,} crops, {len(T)} tracks ({int(T.held_out.sum())} held out), {T.cow_id.nunique()} cows")
    return C, T, X


def normalise(x: torch.Tensor) -> torch.Tensor:
    mean = x.new_tensor(rc.IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(rc.IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std


def augment(x: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """x in 0..1. Light, colour, distance and partial cover change; never a left-right flip."""
    n, dev = len(x), x.device

    def u(lo, hi, *shape):
        return torch.rand(*shape, generator=g, device=dev) * (hi - lo) + lo
    # zoom, shift and small rotation (one affine warp)
    a, s = u(-0.17, 0.17, n), u(0.75, 1.1, n)
    M = torch.stack([torch.stack([s * a.cos(), -s * a.sin(), u(-0.12, 0.12, n)], 1),
                     torch.stack([s * a.sin(), s * a.cos(), u(-0.12, 0.12, n)], 1)], 1)
    x = F.grid_sample(x, F.affine_grid(M, x.shape, align_corners=False), align_corners=False)
    x = x * u(0.6, 1.4, n, 1, 1, 1)
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * u(0.7, 1.3, n, 1, 1, 1) + mean
    grey = x.mean(1, keepdim=True)                       # less colour, down to none (night cameras)
    k = torch.where(u(0, 1, n, 1, 1, 1) < 0.2, torch.zeros(n, 1, 1, 1, device=dev), u(0.6, 1.3, n, 1, 1, 1))
    x = grey + (x - grey) * k
    if float(u(0, 1, 1)) < 0.5:                          # a cow far from the camera
        small = int(u(48, 128, 1))
        some = u(0, 1, n) < 0.5
        low = F.interpolate(F.interpolate(x, size=small, mode="area"), size=x.shape[-1], mode="bilinear",
                            align_corners=False)
        x = torch.where(some.view(n, 1, 1, 1), low, x)
    for i in torch.nonzero(u(0, 1, n) < 0.4).flatten().tolist():      # partly hidden
        h, w = int(u(30, 90, 1)), int(u(30, 90, 1))
        top, left = int(u(0, x.shape[2] - h, 1)), int(u(0, x.shape[3] - w, 1))
        x[i, :, top:top + h, left:left + w] = 0
    return x.clamp(0, 1)


def sample_batch(C, T, cows: dict, cfg: dict, rng) -> np.ndarray:
    """cows_per_batch cows x crops_per_cow crops, each cow from at least two tracks and, when she
    was labelled on more than one camera, from two cameras."""
    tr = cfg["train"]
    pick = []
    for cow in rng.choice(list(cows), min(tr["cows_per_batch"], len(cows)), replace=False):
        tracks = cows[cow]                               # {track: crop indices}
        ids = rng.permutation(list(tracks))
        first = ids[0]
        far = [t for t in ids[1:] if T.camera.iat[t] != T.camera.iat[first]]
        order = [first] + far[:1] + [t for t in ids[1:] if t not in far[:1]]
        order = order[:max(2, tr["crops_per_cow"] // 2)]
        for i in range(tr["crops_per_cow"]):
            pick.append(rng.choice(tracks[order[i % len(order)]]))
    return np.array(pick)


def contrastive_loss(z, cow, track, temp: float):
    """Supervised contrastive loss; pairs from one track are left out on both sides.
    → (loss, the loss of a network that sees no difference between crops)"""
    sim = z @ z.T / temp
    use = track[:, None] != track[None]
    pos = use & (cow[:, None] == cow[None])
    sim = sim.masked_fill(~use, float("-inf"))
    logp = sim - torch.logsumexp(sim, 1, keepdim=True)
    n = pos.sum(1)
    has = n > 0
    return -(logp.masked_fill(~pos, 0).sum(1)[has] / n[has]).mean(), float(use.sum(1)[has].float().log().mean())


@torch.no_grad()
def embed(model, X, device, batch: int = 128) -> np.ndarray:
    model.eval()
    return np.concatenate([model(normalise(X[i:i + batch].to(device).float() / 255)).float().cpu().numpy()
                           for i in range(0, len(X), batch)])


def train(backbone: str, C, T, X, tracks: np.ndarray, cfg: dict, device, pretrained: bool, seed: int):
    """LoRA on `backbone`, trained on the crops of `tracks` only."""
    torch.manual_seed(seed)
    rng, g = np.random.default_rng(seed), torch.Generator(device=device).manual_seed(seed)
    lo, tr = cfg["lora"], cfg["train"]
    model = rc.build_embedder(backbone, lo["out_dim"], pretrained)
    n = rc.add_lora(model, backbone, lo["rank"], lo["alpha"], lo["dropout"])
    model.to(device)
    cows: dict = {}
    for t, idx in C[C.track.isin(tracks)].groupby("track").groups.items():
        cows.setdefault(int(T.cow_id.iat[t]), {})[t] = idx.to_numpy()
    cows = {k: v for k, v in cows.items() if len(v) >= 2}
    log(f"  {backbone}: {n:,} trained weights of {sum(p.numel() for p in model.parameters()):,}; "
        f"{len(cows)} cows with two or more tracks")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tr["lr"],
                            weight_decay=tr["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tr["warmup"]) * 0.5 * (
        1 + np.cos(np.pi * min(1.0, s / max(1, tr["steps"])))))
    cow_t, track_t = torch.tensor(C.cow_id.to_numpy()), torch.tensor(C.track.to_numpy())
    model.train()
    losses, blind, t0, amp = [], [], time.time(), device == "cuda"
    scaler = torch.amp.GradScaler(device, enabled=amp)
    for step in range(tr["steps"]):
        i = torch.from_numpy(sample_batch(C, T, cows, cfg, rng))
        x = normalise(augment(X[i].to(device).float() / 255, g))
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            z = model(x)
        loss, no_skill = contrastive_loss(z.float(), cow_t[i].to(device), track_t[i].to(device), tr["temperature"])
        opt.zero_grad()
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {loss.item()} at step {step}: lower train.lr")
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        losses.append(loss.item())
        blind.append(no_skill)
        if step + 1 == 200 and np.mean(losses[-50:]) > 0.97 * np.mean(blind[-50:]):
            raise SystemExit(f"{backbone} is not learning: loss {np.mean(losses[-50:]):.2f} after 200 steps, "
                             f"{np.mean(blind[-50:]):.2f} is no skill at all. Lower train.lr and use a new --run.")
        if (step + 1) % 100 == 0 or step + 1 == tr["steps"]:
            log(f"    step {step + 1}: loss {np.mean(losses[-100:]):.3f}, no skill {np.mean(blind[-100:]):.3f} ({time.time() - t0:.0f} s)")
    return model, losses


def fmt(v, d=2):
    return "–" if v is None or not np.isfinite(v) else f"{v:.{d}f}"


def summary(res: dict, cfg: dict) -> str:
    e = cfg["evaluate"]
    names = {"same_camera": "Same camera", "other_camera": "Another camera"}
    tests = {"new_cows": "Cows never seen in training", "held_out": "Held-out tracks of labelled cows"}
    out = [f"# Appearance embedding: run {res['run']}", "",
           f"{res['crops']:,} crops, {res['tracks']} labelled tracks, {res['cows']} cows. Pairs of tracks at most "
           f"{e['window_s'] / 60:.0f} min apart, same camera mode. Differences are against `current`, with 95% "
           f"intervals from redrawing whole cows.", ""]
    for test, title in tests.items():
        if test not in res:
            continue
        for part, pname in names.items():
            rows = {m: r for m, r in res[test].items() if r["parts"][part]["queries"]}
            if not rows:
                continue
            q = next(iter(rows.values()))["parts"][part]
            out += [f"## {title}: {pname.lower()}", "",
                    f"{q['queries']} tracks whose cow has another track to match, {q['pairs']:,} pairs.", "",
                    "| Method | AUC | change | Right cow first | change | "
                    f"Named at {e['precision']:.0%} precision | margin for that |", "|---|---|---|---|---|---|---|"]
            for m, r in rows.items():
                p, d = r["parts"][part], (r.get("vs_current") or {}).get(part)
                ch = lambda k: (f"{d[k][0]:+.2f} ({d[k][1]:+.2f} to {d[k][2]:+.2f})" if d else "")   # noqa: E731
                out.append(f"| {m} | {fmt(p['auc'])} | {ch('auc')} | {fmt(p['top1'])} | {ch('top1')} | "
                           f"{fmt(p.get('share_named'))} | {fmt(p.get('margin_needed'), 3)} |")
            out.append("")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="folder with crops/ (build_crops.py --out)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    ap.add_argument("--final", action="store_true", help="also train on every anchor track and test held_out")
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--random-weights", action="store_true", help="tests only: no pretrained download")
    a = ap.parse_args()
    methods = ["current"] + [m for m in METHODS if m in a.methods and m != "current"]
    out = a.data / "runs" / a.run
    out.mkdir(parents=True, exist_ok=True)
    if not (out / "reid.yaml").exists():
        shutil.copyfile(a.config or rc.DEFAULT_CONFIG, out / "reid.yaml")
    cfg = rc.load_config(out / "reid.yaml")              # a run keeps the settings it started with
    C, T, X = load_crops(a.data)
    q, trk, cow = C.q.to_numpy(float), C.track.to_numpy(), T.cow_id.to_numpy()
    held = T.held_out.to_numpy(bool)
    pre = not a.random_weights
    stamp = crops_stamp(C)                               # a cached part is only for these crops

    def cached(name, fn):
        f = out / f"z_{name}.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as z:
                if str(z["stamp"]) == stamp:
                    return z["Z"]
        Z = fn()
        tmp = out / f"z_{name}.part.npz"
        np.savez(tmp, Z=Z, stamp=stamp)
        os.replace(tmp, f)
        return Z

    def means(model):
        return rc.track_means(embed(model, X, a.device), trk, q, len(T))

    base = {}
    for name, bb in (("current", "mobilenet"), ("dinov2", "dinov2")):
        if any(m.split("+")[0] == name for m in methods):
            log(f"{name}: embedding")
            base[name] = cached(name, lambda bb=bb: means(
                rc.build_embedder(bb, cfg["lora"]["out_dim"], pre).to(a.device)))

    def similarities(method: str, train_tracks: np.ndarray, tag: str, seed: int, keep=None) -> np.ndarray:
        if method in base:
            Z = base[method]
        elif method.endswith("+linear"):
            Z0 = base[method.split("+")[0]]
            Z = rc.whitening(Z0[train_tracks], cow[train_tracks], cfg["evaluate"]["whiten_reg"])(Z0)
        else:
            bb = method.split("-")[1]

            def fit():
                model, losses = train(bb, C, T, X, train_tracks, cfg, a.device, pre, seed)
                if keep:
                    torch.save({"backbone": bb, "lora": rc.lora_state(model), "settings": cfg, "losses": losses,
                                "cows": sorted({int(c) for c in cow[train_tracks]}), "git_commit": rc.git_commit()},
                               keep)
                return means(model)
            Z = cached(f"{method}_{tag}", fit)
        return Z @ Z.T

    res = {"run": a.run, "crops": len(C), "tracks": len(T), "cows": int(T.cow_id.nunique()),
           "git_commit": rc.git_commit(), "config": cfg}

    def report(test, S, allowed, symmetric):
        res[test] = {}
        for m in methods:
            r = rc.score(S[m], T, allowed, cfg, symmetric)
            res[test][m] = {"parts": r["parts"]}
            if m != "current":
                res[test][m]["vs_current"] = rc.compare(S["current"], S[m], T, allowed, cfg, symmetric)

    # new cows: only pairs inside a fold count, and held-out tracks stay out of it altogether
    folds = rc.cow_folds(T.cow_id, cfg["split"]["folds"], cfg["split"]["seed"])
    allowed = np.zeros((len(T), len(T)), bool)
    S = {m: np.zeros((len(T), len(T))) for m in methods}
    for k, fold in enumerate(folds):
        test = np.isin(cow, fold) & ~held
        block = np.outer(test, test)
        allowed |= block
        for m in methods:
            log(f"fold {k + 1}/{len(folds)}: {m}")
            S[m][block] = similarities(m, np.flatnonzero(~np.isin(cow, fold) & ~held), f"fold{k}", k)[block]
    report("new_cows", S, allowed, True)

    if a.final:
        anchors = np.flatnonzero(~held)
        allowed = np.outer(held, ~held)
        S = {}
        for m in methods:
            log(f"final: {m}")
            S[m] = similarities(m, anchors, "final", 0, out / f"{m.replace('-', '_')}.pt" if "lora" in m else None)
        report("held_out", S, allowed, False)

    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    md = summary(res, cfg)
    (out / "summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    log(f"written to {out}")


if __name__ == "__main__":
    main()

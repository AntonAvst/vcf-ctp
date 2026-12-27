#!/usr/bin/env python3
"""
train_calving_model.py: cross-validated training of the calving-type model and
its ablations (stage 2 of the model design).

Every calving is predicted by networks that never saw it: 10 folds, repeated 3
times, 5 seeds per fold (averaged). The folds × seeds of a repeat are trained
side by side, which is several times faster than one after the other.

Variants:
  A1  herd record only            A6  the other network (see model.yaml, main)
  A2  collar only                 A7  token network, no collar pretraining
  A3  herd record + collar        A8  full model, collar levels only (no change channels)
  A4  full model                  A9  full model, no "unseen" vision hours
  A5  A4 with its vision removed when predicting (made with A4, no training)
  A10 trained on Sep–Oct, tested on July (herd record + collar)

Output: <work>/runs/<run>/
  preds/<variant>_r<repeat>.parquet   event, cow_id, fold, h_min, score_assisted, score_twin
  importance_r<repeat>.parquet        change in risk when one hour of an input is removed (A4)
  run_info.json, model.yaml           input files with their hashes, settings
A score is the predicted risk; it can be slightly below 0 (see
model_common.undo_weighting) and is clipped only where a probability is needed.

Stopped runs continue: give the same --run and finished pieces are skipped. For
new inputs (a bigger cow timeline), run again without --run: a new run folder is made.

Usage (from scripts/model/):
    python3 train_calving_model.py                              # everything, new run
    python3 train_calving_model.py --variants A3 A4             # the main results first
    python3 train_calving_model.py --run 20261228_090000        # continue a run
    python3 train_calving_model.py --device cuda
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.func import functional_call, stack_module_state, vmap

from calving_model import SummaryModel, TokenModel, n_params
from model_common import (DEFAULT_CONFIG, N_HOURS, N_MEASURES, PER_HOUR, Scaler, get_windows,
                          load_config, log, make_folds, new_run, path_cutoffs, pos_weight,
                          undo_weighting, usable_cutoffs)
from pretrain_collar import prepare

ALL = ("herd", "collar", "vision")
VARIANTS = {
    "A1": dict(use=("herd",)),
    "A2": dict(use=("collar",)),
    "A3": dict(use=("herd", "collar")),
    "A4": dict(use=ALL),
    "A6": dict(use=ALL, net="other"),
    "A7": dict(use=ALL, net="token", pretrained=False),
    "A8": dict(use=ALL, level_only=True),
    "A9": dict(use=ALL, unseen=False),
    "A10": dict(use=("herd", "collar"), split="period"),
}
ORDER = ["A4", "A3", "A1", "A2", "A10", "A8", "A9", "A6", "A7"]      # main results first


def network(cfg, spec: dict) -> str:
    main = cfg["main"]
    return {"main": main, "other": {"summary": "token", "token": "summary"}[main]}.get(
        spec.get("net", "main"), "token")


def needs_encoder(cfg, spec: dict) -> bool:
    return network(cfg, spec) == "token" and "collar" in spec["use"] and spec.get("pretrained", True)


class Data:
    """Every (calving, cutoff) pair, prepared once and kept in memory
    (about 1 GB for 120 calvings × 269 cutoffs)."""

    def __init__(self, W, cfg, device: str):
        c = cfg["cutoffs"]
        lo, hi = (int(h * 60) for h in c["train_h"])
        self.train_h = np.arange(lo, hi + 1, c["train_step_min"])
        self.h = np.unique(np.r_[self.train_h, path_cutoffs(cfg)])
        self.device, self.n = device, len(W.cow_id)
        n, C = self.n, len(self.h)
        clip = cfg["model"]["input_clip"]
        collar = np.empty((n, C, N_HOURS, PER_HOUR * 18), np.float16)
        ok = np.empty((n, C, N_HOURS), bool)
        hourly, seen = np.empty((n, C, N_HOURS, 18), np.float32), np.empty((n, C, N_HOURS, 18), bool)
        self.usable = np.empty((n, C), bool)
        herd = np.empty((n, C, len(W.herd_names)), np.float32)
        Fv = len(W.vision_features)
        vis = np.zeros((n, C, N_HOURS, Fv), np.float32)
        named, video = np.zeros((n, C, N_HOURS), bool), np.zeros((n, C, N_HOURS), bool)
        for i in range(n):
            b = W.get_batch(np.full(C, i), self.h)
            x, _, ok[i] = prepare(b["collar"], clip, False)
            collar[i], self.usable[i], herd[i] = x, usable_cutoffs(b, c), b["herd"]
            raw = np.clip(b["collar"], -clip, clip).reshape(C, N_HOURS, PER_HOUR, 18)
            there = np.isfinite(raw)
            seen[i] = there.any(2)
            hourly[i] = np.where(there, raw, 0).sum(2) / np.maximum(there.sum(2), 1)
            state = b["vision_state"].reshape(C, N_HOURS, PER_HOUR)
            if state.any():
                video[i], named[i] = (state > 0).any(-1), (state == 2).any(-1)
                v = b["vision"].reshape(C, N_HOURS, PER_HOUR, Fv)
                w = (b["vision_s"].reshape(C, N_HOURS, PER_HOUR) * (state == 2))[..., None]
                w = w * np.isfinite(v)
                tot = w.sum(2)
                with np.errstate(invalid="ignore", divide="ignore"):
                    vis[i] = np.where(tot > 0, (np.nan_to_num(v) * w).sum(2) / tot, np.nan)
        self.herd_raw, self.herd_gaps = herd, ~np.isfinite(herd).all((0, 1))
        self.y = np.asarray(W.y, np.int64)
        # vision tokens, packed: most calvings have none, so carry only as many as the fullest one
        V = max(1, int(video.sum(-1).max()))
        order = np.argsort(~video, -1, kind="stable")[..., :V]
        take = lambda a: np.take_along_axis(a, order, 2)
        self.vis_raw = np.take_along_axis(vis, order[..., None], 2)
        self.vis_named, self.vis_ok = take(named), take(video)
        self.vis_hour = N_HOURS - 1 - order
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
        self.collar, self.collar_ok, self.hourly, self.seen = t(collar), t(ok), t(hourly), t(seen)
        self.t_named, self.t_vok, self.t_vhour = t(self.vis_named), t(self.vis_ok), t(self.vis_hour)
        # usable training cutoffs of each calving, packed left
        tr = np.isin(self.h, self.train_h)
        self.n_cut = (self.usable & tr).sum(1)
        self.cuts = np.argsort(~(self.usable & tr), 1, kind="stable")
        log(f"{n} calvings × {C} cutoffs in memory ({collar.nbytes / 1e9:.1f} GB); "
            f"{int((self.n_cut > 0).sum())} calvings usable for training; "
            f"{int(self.vis_named.any((1, 2)).sum())} have named vision, up to {V} vision hours")


class FoldInputs:
    """Herd and vision inputs scaled with one fold's training calvings."""

    def __init__(self, D: Data, train: np.ndarray, clip: float):
        tr = np.isin(D.h, D.train_h)
        u = D.usable[train][:, tr]
        self.herd = Scaler(D.herd_raw[train][:, tr][u], D.herd_gaps, clip)(D.herd_raw)
        nm = D.vis_named[train][:, tr] & u[..., None]
        rows = D.vis_raw[train][:, tr][nm]
        z = Scaler(rows, np.zeros(D.vis_raw.shape[-1], bool), clip)(D.vis_raw, flags=False)
        z = np.concatenate([z, np.ones((*z.shape[:-1], 1), np.float32)], -1)      # named flag
        self.vision = z * D.vis_named[..., None]


class Ensemble:
    """K networks trained side by side; network k learns from splits[k]."""

    def __init__(self, D: Data, cfg, spec: dict, splits: list, seed: list[int], encoder: dict | None):
        self.D, self.cfg, self.spec = D, cfg, spec
        self.K = len(splits)
        self.folds: list = []                                # distinct (train, test) pairs
        self.fold_of = []
        for s in splits:
            if not any(s is f for f in self.folds):
                self.folds.append(s)
            self.fold_of.append(next(j for j, f in enumerate(self.folds) if f is s))
        dev, clip = D.device, cfg["model"]["input_clip"]
        self.train_idx = [tr[D.n_cut[tr] > 0] for tr, _ in self.folds]
        fi = [FoldInputs(D, tr, clip) for tr in self.train_idx]
        self.herd = torch.from_numpy(np.stack([f.herd for f in fi])).to(dev)
        self.vision = torch.from_numpy(np.stack([f.vision for f in fi]).astype(np.float32)).to(dev)
        self.fold_t = torch.tensor(self.fold_of, device=dev)
        w = np.stack([pos_weight(D.y[tr], cfg["train"]["pos_weight_cap"]) for tr in self.train_idx])
        self.w = w[self.fold_of]
        self.y = torch.from_numpy(D.y).float().to(dev)
        self.rng = np.random.default_rng(seed)
        torch.manual_seed(int(np.random.SeedSequence(seed).generate_state(1)[0]))
        self.kind = network(cfg, spec)
        make, part = (SummaryModel, "summary") if self.kind == "summary" else (TokenModel, "model")
        nets = [make(self.herd.shape[-1], self.vision.shape[-1], cfg[part], spec["use"]).to(dev)
                for _ in range(self.K)]
        self.n_params = n_params(nets[0])
        self.epochs = cfg["summary" if self.kind == "summary" else "train"]["epochs"]
        self.pretrained = needs_encoder(cfg, spec)
        if self.pretrained:
            which = "level" if spec.get("level_only") else "full"
            for m in nets:
                m.collar.load_state_dict(encoder[which]["weights"])
        P, B = stack_module_state(nets)
        self.P = {k: v.detach().clone().requires_grad_(True) for k, v in P.items()}
        self.B, self.net = B, nets[0]
        self.fwd = vmap(lambda p, b, x: functional_call(self.net, (p, b), (x,)), randomness="different")

    def batch(self, i: np.ndarray, c: np.ndarray) -> dict:
        """i, c: [K, B] calving and cutoff positions."""
        D = self.D
        i, c = torch.from_numpy(i).to(D.device), torch.from_numpy(c).to(D.device)
        f = self.fold_t[:, None].expand_as(i)
        b = {}
        if "herd" in self.spec["use"]:
            b["herd"] = self.herd[f, i, c]
        if "collar" in self.spec["use"]:
            if self.kind == "summary":
                x, b["collar_seen"] = D.hourly[i, c], D.seen[i, c]
            else:
                x = D.collar[i, c].float().unflatten(-1, (PER_HOUR, -1))
            if self.spec.get("level_only"):
                x[..., N_MEASURES:2 * N_MEASURES] = 0
            b["collar"], b["collar_ok"] = x if self.kind == "summary" else x.flatten(-2), D.collar_ok[i, c]
        if "vision" in self.spec["use"]:
            b["vision"], b["vision_named"] = self.vision[f, i, c], D.t_named[i, c]
            b["vision_ok"], b["vision_hour"] = D.t_vok[i, c], D.t_vhour[i, c]
            if not self.spec.get("unseen", True):
                b["vision_ok"] = b["vision_ok"] & b["vision_named"]
        return b

    def draws(self) -> tuple[np.ndarray, np.ndarray]:
        """One epoch: [K, steps·batch] calvings and cutoffs. Folds differ in size by
        one calving, so shorter ones are topped up with extra random draws."""
        t = self.cfg["train"]
        per = [np.repeat(self.train_idx[f], t["draws_per_calving"]) for f in self.fold_of]
        size = math.ceil(max(map(len, per)) / t["batch"]) * t["batch"]
        I = np.stack([self.rng.permutation(np.r_[p, self.rng.choice(p, size - len(p))]) for p in per])
        pick = (self.rng.random(I.shape) * self.D.n_cut[I]).astype(np.int64)
        return I, self.D.cuts[I, pick]

    def fit(self, tag: str) -> None:
        t = self.cfg["train"]
        enc = [v for k, v in self.P.items() if k.startswith("collar.")] if self.pretrained else []
        ids = {id(v) for v in enc}
        groups = [{"params": [v for v in self.P.values() if id(v) not in ids], "base": t["lr"]}]
        if enc:
            groups.append({"params": enc, "base": t["lr_encoder"]})
        opt = torch.optim.AdamW(groups, lr=t["lr"], weight_decay=t["weight_decay"])
        w = torch.from_numpy(self.w).float().to(self.D.device)[:, None]
        a, t0, step = t["label_smoothing"], time.time(), 0
        self.net.train()
        for ep in range(self.epochs):
            frozen = ep < t["freeze_epochs"]
            for v in enc:
                v.requires_grad_(not frozen)
            I, C = self.draws()
            n_steps = I.shape[1] // t["batch"]
            total = 0.0
            for s in range(n_steps):
                cos = 0.5 * (1 + math.cos(math.pi * step / (self.epochs * n_steps)))
                for g in opt.param_groups:
                    g["lr"] = g["base"] * cos
                sl = slice(s * t["batch"], (s + 1) * t["batch"])
                b = self.batch(I[:, sl], C[:, sl])
                for k in ("collar_ok", "vision_ok"):
                    if k in b:
                        b[k] = b[k] & (torch.rand(b[k].shape, device=b[k].device) >= t["drop_token"])
                if "vision_ok" in b:
                    b["vision_ok"] = b["vision_ok"] & (
                        torch.rand(*b["vision_ok"].shape[:2], 1, device=b["vision_ok"].device) >= t["drop_vision"])
                y = self.y[torch.from_numpy(I[:, sl]).to(self.D.device)] * (1 - a) + a / 2
                z = self.fwd(self.P, self.B, b)
                loss = -(w * y * F.logsigmoid(z) + (1 - y) * F.logsigmoid(-z)).mean(1).sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()          # the networks share nothing: each gets only its own gradient
                opt.step()
                total += loss.item() / self.K / n_steps
                step += 1
            if ep in (0, 4) or ep % 25 == 24:
                el = time.time() - t0
                log(f"  {tag} epoch {ep + 1:3d}/{self.epochs}: loss {total:.3f}, {el / 60:.1f} min"
                    f", about {el / (ep + 1) * (self.epochs - ep - 1) / 60:.0f} min left")

    @torch.no_grad()
    def predict(self, i: np.ndarray, c: np.ndarray, edit=None, chunk: int = 64) -> np.ndarray:
        """Scores [K, m, 2] for positions i, c [K, m]."""
        self.net.eval()
        out = []
        for s in range(0, i.shape[1], chunk):
            b = self.batch(i[:, s:s + chunk], c[:, s:s + chunk])
            if edit:
                b = edit(b, slice(s, s + chunk))
            out.append(torch.sigmoid(self.fwd(self.P, self.B, b)).double().cpu().numpy())
        return undo_weighting(np.concatenate(out, 1), self.w[:, None], self.cfg["train"]["label_smoothing"])

    def test_rows(self, minutes: np.ndarray) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        """Every usable (test calving, cutoff) of each network, padded to one
        length; the frame says which rows are real."""
        D, cs = self.D, np.searchsorted(self.D.h, minutes)
        rows = []
        for _, te in self.folds:
            e, c = np.meshgrid(te, cs, indexing="ij")
            k = D.usable[e, c]
            rows.append(np.stack([e[k], c[k]]))
        m = max(r.shape[1] for r in rows)
        if not m:
            raise SystemExit("no usable test rows")
        pad = np.zeros((len(rows), 2, m), np.int64)
        meta = []
        for f, r in enumerate(rows):
            pad[f, :, :r.shape[1]] = r
            meta.append(pd.DataFrame({"fold": f, "slot": np.arange(r.shape[1]), "event": r[0],
                                      "h_min": D.h[r[1]]}))
        return pad[self.fold_of, 0], pad[self.fold_of, 1], pd.concat(meta, ignore_index=True)

    def fold_mean(self, score: np.ndarray) -> np.ndarray:
        """Average the seeds: [K, ...] → [folds, ...]."""
        f = np.asarray(self.fold_of)
        return np.stack([score[f == j].mean(0) for j in range(len(self.folds))])


def tidy(meta: pd.DataFrame, score: np.ndarray, cow, variant: str, repeat: int) -> pd.DataFrame:
    s = score[meta.fold, meta.slot]
    return pd.DataFrame({"variant": variant, "repeat": repeat, "fold": meta.fold, "event": meta.event,
                         "cow_id": np.asarray(cow)[meta.event], "h_min": meta.h_min,
                         "score_assisted": s[:, 0], "score_twin": s[:, 1]})


def importance(E: Ensemble, cfg, repeat: int, cow) -> pd.DataFrame:
    """Change in risk when one hour of collar or vision is taken out (A4)."""
    parts = []
    for h in cfg["importance"]["cutoffs_h"]:
        i, c, meta = E.test_rows(np.array([int(h * 60)]))
        full = E.fold_mean(E.predict(i, c))
        n = i.shape[1]
        hrs = np.tile(np.arange(N_HOURS), n)
        I, C = np.repeat(i, N_HOURS, 1), np.repeat(c, N_HOURS, 1)
        ago = torch.from_numpy(hrs).to(E.D.device)
        grid = torch.arange(N_HOURS - 1, -1, -1, device=E.D.device)

        def no_collar(b, s):
            b["collar_ok"] = b["collar_ok"] & (grid[None, None] != ago[s][None, :, None])
            return b

        def no_vision(b, s):
            b["vision_ok"] = b["vision_ok"] & (b["vision_hour"] != ago[s][None, :, None])
            return b
        for name, edit in (("collar", no_collar), ("vision", no_vision)):
            z = E.fold_mean(E.predict(I, C, edit, chunk=256)).reshape(len(E.folds), n, N_HOURS, 2)
            d = z - full[:, :, None]
            for f, slot, ev in zip(meta.fold, meta.slot, meta.event):
                ci = int(np.searchsorted(E.D.h, int(h * 60)))
                if name == "collar":
                    there = E.D.collar_ok[ev, ci].cpu().numpy()[::-1]
                else:
                    there = np.zeros(N_HOURS, bool)
                    there[E.D.vis_hour[ev, ci][E.D.vis_ok[ev, ci]]] = True
                x = np.where(there[:, None], d[f, slot], np.nan)
                parts.append(pd.DataFrame({"repeat": repeat, "event": ev, "cow_id": np.asarray(cow)[ev],
                                           "h_min": int(h * 60), "input": name,
                                           "hours_before_cutoff": np.arange(N_HOURS),
                                           "d_assisted": x[:, 0], "d_twin": x[:, 1]}))
    return pd.concat(parts, ignore_index=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=None)
    ap.add_argument("--run", default=None, help="run name; an existing one is continued")
    ap.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: all)")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    names = args.variants or ORDER
    enc, enc_path = None, Path(cfg["paths"]["encoder"])
    if any(needs_encoder(cfg, VARIANTS[v]) for v in names):
        if not enc_path.exists():
            raise SystemExit(f"{enc_path} not found: run pretrain_collar.py first")
        enc = torch.load(enc_path, map_location="cpu", weights_only=True)
        if enc["model"] != cfg["model"]:
            raise SystemExit("the collar encoder was pretrained with other model settings: run pretrain_collar.py again")
    W = get_windows(cfg)
    run = new_run(cfg, args.config, args.run, {"windows": cfg["paths"]["windows"], "encoder": enc_path}, W)
    log(f"run folder: {run}")
    (run / "preds").mkdir(exist_ok=True)
    D = Data(W, cfg, args.device)
    t = cfg["train"]
    folds = make_folds(W.y3, t["repeats"], t["folds"], t["seed"])
    period = np.asarray(W.period)
    minutes = path_cutoffs(cfg)

    for v in names:
        spec = VARIANTS[v]
        by_period = spec.get("split") == "period"
        for r in range(1 if by_period else t["repeats"]):
            f_out, f_imp = run / "preds" / f"{v}_r{r}.parquet", run / f"importance_r{r}.parquet"
            if f_out.exists():
                log(f"{v} repeat {r + 1}: done already")
                continue
            if by_period:
                splits = [(np.flatnonzero(period == "aut"), np.flatnonzero(period == "jul"))]
            else:
                splits = [(np.flatnonzero(folds[r] != f), np.flatnonzero(folds[r] == f))
                          for f in range(t["folds"])]
            E = Ensemble(D, cfg, spec, [s for s in splits for _ in range(t["seeds"])],
                         [t["seed"], r, list(VARIANTS).index(v)], enc)
            log(f"{v} repeat {r + 1}: {E.K} {E.kind} networks, {E.n_params:,} parameters each")
            E.fit(f"{v} r{r + 1}")
            i, c, meta = E.test_rows(minutes)
            P = tidy(meta, E.fold_mean(E.predict(i, c)), W.cow_id, v, r)
            if v == "A4":
                def blind(b, s):
                    b["vision_ok"] = torch.zeros_like(b["vision_ok"])
                    return b
                Q = tidy(meta, E.fold_mean(E.predict(i, c, blind)), W.cow_id, "A5", r)
                has = D.vis_named[meta.event, np.searchsorted(D.h, meta.h_min)].any(1)
                Q[has].to_parquet(run / "preds" / f"A5_r{r}.parquet", index=False)
                importance(E, cfg, r, W.cow_id).to_parquet(f_imp, index=False)
            tmp = f_out.with_suffix(".tmp")
            P.to_parquet(tmp, index=False)
            tmp.replace(f_out)              # written last, so an interrupted piece is redone
    log(f"finished: {run}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

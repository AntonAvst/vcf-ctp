"""
reid_common.py: what the scripts in scripts/reid/ share: settings, the held-out
rule, the embedders, LoRA layers, and the scoring of an embedding.
"""
from __future__ import annotations

import hashlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REID_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = REID_DIR.parent
sys.path[:0] = [str(REID_DIR), str(SCRIPTS_DIR)]
DEFAULT_CONFIG = SCRIPTS_DIR / "config" / "reid.yaml"
IDENTITY_CONFIG = SCRIPTS_DIR / "config" / "identity.yaml"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def log(msg: str) -> None:
    print(f"[reid] {msg}", flush=True)


def load_config(path=None) -> dict:
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    ref = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    cfg.setdefault("embed", ref["embed"])            # runs from before embed_tracks.py do not have it
    for part in ref:
        if set(cfg.get(part, {})) != set(ref[part]):
            raise SystemExit(f"{path}: {part}: keys differ from {DEFAULT_CONFIG}: "
                             f"{sorted(set(cfg.get(part, {})) ^ set(ref[part]))}")
    return cfg


def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=SCRIPTS_DIR,
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


def is_held_out(keys) -> np.ndarray:
    """The identity solve's own held-out rule for labelled tracks (solve_identities.label_table,
    labels.holdout_by: track). These tracks are never trained on."""
    s = yaml.safe_load(IDENTITY_CONFIG.read_text(encoding="utf-8"))["labels"]

    def share(k):
        h = hashlib.sha1(f"{s['holdout_seed']}|{k}".encode()).hexdigest()[:12]
        return int(h, 16) / float(16 ** 12)
    return np.array([share(k) < s["holdout_share"] for k in keys], dtype=bool)


def cow_folds(cows, n: int, seed: int) -> list[np.ndarray]:
    """Whole cows split into n folds, in a random order fixed by the seed."""
    return np.array_split(np.random.default_rng(seed).permutation(sorted({int(c) for c in cows})), n)


# ── Embedders ─────────────────────────────────────────────────────────────────
# torch is imported lazily so that build_crops.py --plan-only runs without it.

def make_lora(layer, rank: int, alpha: float, dropout: float):
    """layer(x) + scale * B(A(x)). `layer` (Linear or 1x1 Conv2d) stays frozen; B starts at 0,
    so an untrained LoRA network gives exactly the original embedding."""
    import torch.nn as nn

    class LoRA(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = layer
            if isinstance(layer, nn.Linear):
                self.A = nn.Linear(layer.in_features, rank, bias=False)
                self.B = nn.Linear(rank, layer.out_features, bias=False)
            else:
                self.A = nn.Conv2d(layer.in_channels, rank, 1, bias=False)
                self.B = nn.Conv2d(rank, layer.out_channels, 1, bias=False)
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)
            self.drop = nn.Dropout(dropout)
            self.scale = alpha / rank

        def forward(self, x):
            return self.base(x) + self.scale * self.B(self.A(self.drop(x)))

        def merged(self):
            """The original layer with the learned change added to its weights."""
            import torch
            with torch.no_grad():
                d = self.B.weight.flatten(1) @ self.A.weight.flatten(1)
                self.base.weight += self.scale * d.view_as(self.base.weight)
            return self.base
    return LoRA()


def build_embedder(backbone: str, out_dim: int, pretrained: bool = True):
    """mobilenet: today's embedder (MobileNetV3-small + the frozen projection v1).
    dinov2: ViT-S/14 DINOv2 + a linear layer. Both give L2-normalised out_dim vectors."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class Embedder(nn.Module):
        def __init__(self):
            super().__init__()
            if backbone == "mobilenet":
                import torchvision.models as tv
                import embedder_proj
                m = tv.mobilenet_v3_small(
                    weights=tv.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
                self.backbone = nn.Sequential(m.features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1))
                self.proj = nn.Linear(embedder_proj.BACKBONE_DIM, out_dim)
                # regenerates embedder_proj_v1.npz exactly (content sha df3345346241f84a)
                W, b = embedder_proj.generate(embedder_proj.DEFAULT_SEED, out_dim)
                self.proj_sha = embedder_proj.content_sha(W, b)
                with torch.no_grad():
                    self.proj.weight.copy_(torch.from_numpy(W))
                    self.proj.bias.copy_(torch.from_numpy(b))
            elif backbone == "dinov2":
                import timm
                self.backbone = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=pretrained,
                                                  num_classes=0, img_size=224)
                self.proj = nn.Linear(self.backbone.num_features, out_dim)
                g = torch.Generator().manual_seed(0)
                with torch.no_grad():
                    nn.init.orthogonal_(self.proj.weight, generator=g)
                    self.proj.bias.zero_()
            else:
                raise SystemExit(f"unknown backbone {backbone}")

        def forward(self, x):
            return F.normalize(self.proj(self.backbone(x)), dim=1)

        def train(self, mode: bool = True):
            """Batch-norm statistics stay as pretrained: only dropout follows the mode."""
            super().train(mode)
            for m in self.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            return self
    return Embedder()


def add_lora(model, backbone: str, rank: int, alpha: float, dropout: float) -> int:
    """Freeze everything, then put LoRA on the attention and MLP layers (ViT) or the 1x1
    convolutions (MobileNet), and on the final projection. → number of trained weights."""
    import torch.nn as nn
    for p in model.parameters():
        p.requires_grad_(False)
    todo = []
    for name, m in model.named_modules():
        for child_name, c in m.named_children():
            if backbone == "mobilenet":
                hit = isinstance(c, nn.Conv2d) and c.kernel_size == (1, 1) and c.groups == 1
            else:
                hit = isinstance(c, nn.Linear) and child_name in ("qkv", "proj", "fc1", "fc2") and name
            if hit or (m is model and child_name == "proj"):
                todo.append((m, child_name, c))
    for parent, child_name, c in todo:
        setattr(parent, child_name, make_lora(c, rank, alpha, dropout))
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def lora_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".A." in k or ".B." in k}


def merge_lora(model):
    """Fold the LoRA changes into the original weights: same speed and layout as before."""
    for m in list(model.modules()):
        for name, c in list(m.named_children()):
            if type(c).__name__ == "LoRA":
                setattr(m, name, c.merged())
    return model


def load_trained(path, pretrained: bool = True):
    """The network saved by train_lora.py --final, with LoRA merged into its weights."""
    import torch
    d = torch.load(path, map_location="cpu", weights_only=False)
    lo = d["settings"]["lora"]
    model = build_embedder(d["backbone"], lo["out_dim"], pretrained)
    add_lora(model, d["backbone"], lo["rank"], lo["alpha"], lo["dropout"])
    want = set(lora_state(model))
    if want != set(d["lora"]):
        raise SystemExit(f"{path}: its LoRA layers do not fit {d['backbone']} here")
    model.load_state_dict(d["lora"], strict=False)
    return merge_lora(model).eval(), d


# ── Scoring ───────────────────────────────────────────────────────────────────

def track_means(Z: np.ndarray, track: np.ndarray, q: np.ndarray, n: int) -> np.ndarray:
    """Quality-weighted mean embedding per track, L2-normalised."""
    M = np.zeros((n, Z.shape[1]))
    np.add.at(M, track, Z * q[:, None])
    return M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)


def whitening(Z: np.ndarray, cow: np.ndarray, reg: float):
    """Linear re-weighting fitted on labelled tracks: directions that vary within one cow (pose,
    light, camera) are shrunk. → function applied to track means."""
    mu, d = Z.mean(0), Z.shape[1]
    W = np.zeros((d, d))
    for c in np.unique(cow):
        R = Z[cow == c] - Z[cow == c].mean(0)
        W += R.T @ R
    W /= len(Z)
    W += reg * np.trace(W) / d * np.eye(d)
    w, V = np.linalg.eigh(W)
    P = V / np.sqrt(w)

    def apply(X):
        Y = (X - mu) @ P
        return Y / np.maximum(np.linalg.norm(Y, axis=1, keepdims=True), 1e-9)
    return apply


def _auc(y, s, w=None) -> float:
    from sklearn.metrics import roc_auc_score
    if y.all() or not y.any():
        return float("nan")
    return float(roc_auc_score(y, s, sample_weight=w))


def pair_mask(T: pd.DataFrame, window_s: float) -> tuple[np.ndarray, np.ndarray]:
    """(near, same_camera): near = different tracks, same camera mode, at most window_s apart."""
    t0, t1 = T.t_start.to_numpy(float), T.t_end.to_numpy(float)
    gap = np.maximum(t0[None] - t1[:, None], t0[:, None] - t1[None])
    night, cam = T.night.to_numpy(bool), T.camera.to_numpy(object)
    near = (gap <= window_s) & (night[:, None] == night[None])
    np.fill_diagonal(near, False)
    return near, cam[:, None] == cam[None]


def score(S: np.ndarray, T: pd.DataFrame, allowed: np.ndarray, cfg: dict, symmetric: bool) -> dict:
    """How well the similarities S (track x track) tell cows apart.
    allowed[i, j]: track j may be a reference for query i.
      auc           same-cow pairs score above different-cow pairs
      top1          the most alike cow is the right one, among queries whose cow has a reference
      named / right share of those queries named, and right among them, with today's margin rule
      share_named   share named when the margin is set to reach `precision`"""
    e = cfg["evaluate"]
    cow = T.cow_id.to_numpy()
    near, same_cam = pair_mask(T, e["window_s"])
    same = cow[:, None] == cow[None]
    out, queries = {}, {}
    for part, m in (("same_camera", near & same_cam & allowed), ("other_camera", near & ~same_cam & allowed)):
        pairs = np.triu(m, 1) if symmetric else m
        rows = []
        for i in range(len(T)):
            c = np.flatnonzero(m[i])
            if not len(c) or not same[i, c].any():
                continue
            best = {}
            for j in c:
                best[cow[j]] = max(best.get(cow[j], -2.0), S[i, j])
            if len(best) < 2:
                continue
            top = sorted(best.items(), key=lambda kv: -kv[1])
            rows.append((i, cow[i], top[0][0] == cow[i], top[0][1] - top[1][1]))
        Q = pd.DataFrame(rows, columns=["track", "cow", "right", "margin"])
        queries[part] = Q
        r = {"pairs": int(pairs.sum()), "auc": _auc(same[pairs], S[pairs]) if pairs.any() else float("nan"),
             "queries": len(Q), "top1": float(Q.right.mean()) if len(Q) else float("nan")}
        if len(Q):
            named = Q.margin >= e["margin"]
            r["named_today"] = float(named.mean())
            r["right_today"] = float(Q.right[named].mean()) if named.any() else float("nan")
            order = Q.sort_values("margin", ascending=False)
            prec = order.right.to_numpy().cumsum() / np.arange(1, len(Q) + 1)
            ok = np.flatnonzero(prec >= e["precision"])
            r["share_named"] = float((ok[-1] + 1) / len(Q)) if len(ok) else 0.0
            r["margin_needed"] = float(order.margin.iloc[ok[-1]]) if len(ok) else float("nan")
        out[part] = r
    return {"parts": out, "queries": queries}


def compare(S_a, S_b, T, allowed, cfg, symmetric) -> dict:
    """b − a with 95% intervals; whole cows are redrawn, since tracks of a cow are not independent."""
    e = cfg["evaluate"]
    cow = T.cow_id.to_numpy()
    near, same_cam = pair_mask(T, e["window_s"])
    same = cow[:, None] == cow[None]
    qa, qb = (score(S, T, allowed, cfg, symmetric)["queries"] for S in (S_a, S_b))
    cows, inv = np.unique(cow, return_inverse=True)
    rng = np.random.default_rng(0)
    draws = [np.bincount(rng.integers(0, len(cows), len(cows)), minlength=len(cows))
             for _ in range(e["bootstrap"])]
    out = {}
    for part, m in (("same_camera", near & same_cam & allowed), ("other_camera", near & ~same_cam & allowed)):
        pairs = np.triu(m, 1) if symmetric else m
        if not pairs.any():
            continue
        ii, jj = np.nonzero(pairs)
        y, a, b = same[pairs], S_a[pairs], S_b[pairs]
        d_auc, d_top = [], []
        qi = inv[qa[part].track.to_numpy(int)]
        diff = qb[part].right.to_numpy(float) - qa[part].right.to_numpy(float)
        for n in draws:
            # a pair of one cow counts n times, a pair of two cows n1·n2 times
            w = np.where(y, n[inv[ii]], n[inv[ii]] * n[inv[jj]]).astype(float)
            k = w > 0
            if y[k].any() and not y[k].all():
                d_auc.append(_auc(y[k], b[k], w[k]) - _auc(y[k], a[k], w[k]))
            if n[qi].sum():
                d_top.append((diff * n[qi]).sum() / n[qi].sum())
        out[part] = {"auc": [_auc(y, b) - _auc(y, a), *np.percentile(d_auc, [2.5, 97.5])],
                     "top1": [float(diff.mean()), *np.percentile(d_top, [2.5, 97.5])]}
    return out

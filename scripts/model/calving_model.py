"""
calving_model.py: the two networks. Both give two logits (assisted, twin) and
take any mix of inputs, with missing ones left out rather than filled in.

  SummaryModel  averages over the last 1 to 72 hours and one small network per
                input, their outputs added; about 3k parameters
  TokenModel    three encoders and a fusion transformer over hourly tokens;
                about 32k parameters

Attention is written out rather than taken from nn.TransformerEncoder so that
many copies of the network (folds × seeds) can be trained side by side with
torch.func.vmap; one at a time they take several times as long.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model_common import N_COLLAR, N_HOURS, PER_HOUR

HERD, COLLAR, VISION = 0, 1, 2


class CollarEncoder(nn.Module):
    """[B, 72, 12·18] → [B, 72, width]: one linear patch layer, then two dilated
    convolutions, so an hour's token also sees the 3 hours on each side."""

    def __init__(self, width: int, dropout: float):
        super().__init__()
        self.patch = nn.Linear(PER_HOUR * N_COLLAR, width)
        self.conv1 = nn.Conv1d(width, width, 3, padding=1)
        self.conv2 = nn.Conv1d(width, width, 3, padding=2, dilation=2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, present, hidden=None, hidden_vec=None):
        """present: hours with data; the others enter as zeros.
        hidden: hours to rebuild in pretraining; they enter as hidden_vec."""
        x = self.patch(x) * present[..., None]
        if hidden is not None:
            x = torch.where(hidden[..., None], hidden_vec, x)
        x = x.transpose(1, 2)
        x = x + self.drop(F.gelu(self.conv1(x)))
        x = x + self.drop(F.gelu(self.conv2(x)))
        return x.transpose(1, 2)


class Block(nn.Module):
    """Pre-norm transformer layer; tokens with keep = False are never attended to."""

    def __init__(self, width: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.qkv, self.out = nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.f1, self.f2 = nn.Linear(width, ff), nn.Linear(ff, width)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, keep, first_only: bool = False):
        """first_only: compute the output of the first token alone. In the last
        layer only [CLS] is read, so the rest would be thrown away."""
        B, T, D = x.shape
        z = self.n1(x)
        if first_only:
            x = x[:, :1]
        Q = x.shape[1]
        w = self.qkv.weight.reshape(3, D, D)
        c = self.qkv.bias.reshape(3, D)
        split = lambda t: t.reshape(B, -1, self.heads, D // self.heads).transpose(1, 2)
        q, k, v = split(F.linear(z[:, :Q], w[0], c[0])), split(F.linear(z, w[1], c[1])), \
            split(F.linear(z, w[2], c[2]))
        a = q @ k.transpose(-1, -2) / math.sqrt(D // self.heads)
        a = a.masked_fill(~keep[:, None, None, :], -1e9).softmax(-1)
        # no dropout on the attention weights: whole hours are dropped in training
        # already, and drawing T × T random numbers per head took most of the time
        x = x + self.drop(self.out((a @ v).transpose(1, 2).reshape(B, Q, D)))
        return x + self.drop(self.f2(self.drop(F.gelu(self.f1(self.n2(x))))))


def hour_table(width: int) -> torch.Tensor:
    """Sinusoidal embedding of hours before the cutoff, 0 (last) to 72."""
    pos = torch.arange(N_HOURS + 1, dtype=torch.float32)[:, None]
    f = torch.exp(torch.arange(0, width, 2) * (-math.log(1000.0) / width))
    return torch.stack([torch.sin(pos * f), torch.cos(pos * f)], -1).flatten(1)


class SummaryModel(nn.Module):
    """
    Each input goes through its own small network to two logits, and the logits
    are added. An input a calving doesn't have adds nothing, so a calving without
    video is scored on herd record + collar alone.
    """

    def __init__(self, n_herd: int, n_vision: int, s: dict, use=("herd", "collar", "vision")):
        super().__init__()
        self.use, self.spans = tuple(use), tuple(s["hours"])
        self.noise_collar, self.noise_herd = s["noise_collar"], s["noise_herd"]
        S = len(self.spans)
        size = {"herd": n_herd, "collar": S * N_COLLAR, "vision": S * n_vision}
        self.nets = nn.ModuleDict({u: nn.Sequential(nn.Linear(size[u], s["width"]), nn.GELU(),
                                                    nn.Dropout(s["dropout"]), nn.Linear(s["width"], 2))
                                   for u in use})

    def forward(self, b: dict):
        """
        herd [B,H]; collar [B,72,18] hourly means and collar_seen [B,72,18];
        vision [B,V,Fv] (last value = named flag), vision_named, vision_ok, vision_hour [B,V]
        """
        out = 0.0
        if "herd" in self.use:
            h = b["herd"]
            if self.training:
                h = h + self.noise_herd * torch.randn_like(h)
            out = out + self.nets["herd"](h)
        if "collar" in self.use:
            x, w = b["collar"], (b["collar_seen"] & b["collar_ok"][..., None]).to(b["collar"].dtype)
            m = torch.cat([(x[:, -n:] * w[:, -n:]).sum(1) / w[:, -n:].sum(1).clamp(min=1) for n in self.spans], 1)
            there = b["collar_ok"].any(1, keepdim=True)
            out = out + self.nets["collar"](self.shift(m, N_COLLAR)) * there
        if "vision" in self.use:
            x, F_ = b["vision"], b["vision"].shape[-1]
            parts = []
            for n in self.spans:
                on = b["vision_ok"] & (b["vision_hour"] < n)
                w = (on & b["vision_named"]).to(x.dtype)[..., None]
                feats = (x[..., :-1] * w).sum(1) / w.sum(1).clamp(min=1)
                share = w.sum(1) / on.sum(1, keepdim=True).clamp(min=1)       # named hours / filmed hours
                parts.append(torch.cat([feats, share], 1))
            there = b["vision_ok"].any(1, keepdim=True)
            out = out + self.nets["vision"](self.shift(torch.cat(parts, 1), F_)) * there
        return out

    def shift(self, m, channels: int):
        """Training noise: the same random shift for a channel at every time span."""
        if not self.training:
            return m
        return m + self.noise_collar * torch.randn_like(m[:, :channels]).repeat(1, len(self.spans))


class TokenModel(nn.Module):
    """[CLS] + herd-record token + hourly collar and vision tokens through a small
    transformer. use: which inputs the network has."""

    def __init__(self, n_herd: int, n_vision: int, m: dict, use=("herd", "collar", "vision")):
        super().__init__()
        d, de = m["width"], m["dropout_encoder"]
        self.use = tuple(use)
        if "herd" in use:
            self.herd = nn.Sequential(nn.Linear(n_herd, d), nn.GELU(), nn.Dropout(de), nn.Linear(d, d))
        if "collar" in use:
            self.collar = CollarEncoder(d, de)
        if "vision" in use:
            self.vision = nn.Linear(n_vision, d)
            self.unseen = nn.Parameter(torch.randn(d) * 0.02)
        self.kind = nn.Parameter(torch.randn(3, d) * 0.02)
        self.cls = nn.Parameter(torch.randn(d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, m["heads"], m["feedforward"], m["dropout_fusion"])
                                    for _ in range(m["layers"]))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        self.register_buffer("hours", hour_table(d) * 0.1, persistent=False)

    def forward(self, b: dict):
        """
        herd [B,H]; collar [B,72,216]; collar_ok [B,72] hours with data
        vision [B,V,Fv]; vision_named [B,V]; vision_ok [B,V] tokens present;
        vision_hour [B,V] hours before the cutoff
        → logits [B,2]
        """
        tok, keep, ctx = {}, {}, {}
        if "herd" in self.use:
            h = b["herd"]
            tok["herd"] = self.herd(h)[:, None]
            keep["herd"] = torch.ones_like(h[:, :1], dtype=torch.bool)
        if "collar" in self.use:
            tok["collar"] = self.collar(b["collar"], b["collar_ok"])
            keep["collar"] = b["collar_ok"]
            ctx["collar"] = self.hours[torch.arange(N_HOURS - 1, -1, -1, device=self.hours.device)]
        if "vision" in self.use:
            tok["vision"] = torch.where(b["vision_named"][..., None], self.vision(b["vision"]), self.unseen)
            keep["vision"] = b["vision_ok"]
            ctx["vision"] = self.hours[b["vision_hour"]]
        ids = {"herd": HERD, "collar": COLLAR, "vision": VISION}
        x = torch.cat([tok[u] + self.kind[ids[u]] + ctx.get(u, 0.0) for u in self.use], 1)
        k = torch.cat([keep[u] for u in self.use], 1)
        x = torch.cat([self.cls.expand(x.shape[0], 1, -1), x], 1)
        k = torch.cat([torch.ones_like(k[:, :1]), k], 1)
        for j, blk in enumerate(self.blocks):
            x = blk(x, k, first_only=j == len(self.blocks) - 1)
        return self.head(x[:, 0])


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

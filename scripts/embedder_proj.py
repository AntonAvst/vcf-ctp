#!/usr/bin/env python3
"""
embedder_proj.py — the frozen 576 → 128 projection of the appearance embedder.

Why this file exists
────────────────────
Embedder128 = ImageNet MobileNetV3-small backbone (576 pooled features) + one
linear layer 576 → EMBED_DIM, then L2-normalised. That linear layer is not
trained. It used to be created fresh by nn.Linear() every time
track_and_dump.py started, so every run drew a DIFFERENT random projection,
and embeddings written by different runs were in different coordinate
systems: cosine similarity between them meant nothing.

Now the projection is created ONCE, saved as a small .npz file (W, b), and
every run loads that exact file (params.yaml → models.embedder_proj).
track_and_dump.py refuses to start without it; it never generates one itself.
Each session records the projection's content hash, so any two sessions can
be checked for comparable embeddings.

The weights are drawn exactly the way nn.Linear(576, 128) initialises itself
(the old behaviour), under a fixed seed — same distribution as before, just
frozen.

Usage
─────
    python3 embedder_proj.py create ../models/embedder/embedder_proj_v1.npz
    python3 embedder_proj.py show   ../models/embedder/embedder_proj_v1.npz

`create` refuses to overwrite an existing file: replacing the projection
makes every embedding already written incomparable with new ones. A new
projection gets a new file name (…_v2.npz) and a full re-track.

The file is ~300 KB — commit it to git (models/ is in .gitignore, so
`git add -f models/embedder/embedder_proj_v1.npz`) so it can never be lost.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

BACKBONE_DIM = 576        # MobileNetV3-small pooled feature width
DEFAULT_SEED = 20261208   # seed used for embedder_proj_v1


def _embed_dim() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vision_features.schema import EMBED_DIM
    return EMBED_DIM


def content_sha(W: np.ndarray, b: np.ndarray) -> str:
    """Short hash of the projection's numbers (not of the file bytes), so the
    same projection always has the same id however the file was written."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(W, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(b, dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def generate(seed: int, out_dim: int, in_dim: int = BACKBONE_DIM) -> tuple[np.ndarray, np.ndarray]:
    """nn.Linear(in_dim, out_dim)'s own default initialisation, under `seed`."""
    import torch
    import torch.nn as nn
    g_state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        lin = nn.Linear(in_dim, out_dim)
        W = lin.weight.detach().cpu().numpy().astype(np.float32)
        b = lin.bias.detach().cpu().numpy().astype(np.float32)
    finally:
        torch.random.set_rng_state(g_state)
    return W, b


def load(path: str | Path, out_dim: int | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """(W [out_dim, 576], b [out_dim], content sha). Raises with a clear
    message if the file is missing or has the wrong shape."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"embedder projection not found: {path}\n"
            f"  Create it once with:  python3 embedder_proj.py create {path}\n"
            f"  (or point params.yaml → models.embedder_proj at the existing file).")
    out_dim = out_dim or _embed_dim()
    with np.load(path, allow_pickle=False) as z:
        W = z["W"].astype(np.float32)
        b = z["b"].astype(np.float32)
    if W.shape != (out_dim, BACKBONE_DIM) or b.shape != (out_dim,):
        raise ValueError(f"{path}: W {W.shape} / b {b.shape}, expected "
                         f"({out_dim}, {BACKBONE_DIM}) / ({out_dim},)")
    return W, b, content_sha(W, b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("create", help="create the projection file (never overwrites)")
    p.add_argument("path")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p = sub.add_parser("show", help="print a projection file's shape and hash")
    p.add_argument("path")
    args = ap.parse_args()

    path = Path(args.path).expanduser()
    if args.cmd == "create":
        if path.exists():
            W, b, sha = load(path)
            sys.exit(f"[embedder_proj] {path} already exists (sha {sha}) — not overwriting. "
                     f"A new projection needs a new file name and a full re-track.")
        out_dim = _embed_dim()
        W, b = generate(args.seed, out_dim)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, W=W, b=b, seed=np.int64(args.seed))
        tmp.rename(path)
        print(f"[embedder_proj] created {path}  W{W.shape} b{b.shape}  seed {args.seed}  "
              f"sha {content_sha(W, b)}")
        print("[embedder_proj] commit it:  git add -f " + str(path))
    else:
        W, b, sha = load(path)
        with np.load(path, allow_pickle=False) as z:
            seed = int(z["seed"]) if "seed" in z else None
        print(f"[embedder_proj] {path}  W{W.shape} b{b.shape}  seed {seed}  sha {sha}")


if __name__ == "__main__":
    main()

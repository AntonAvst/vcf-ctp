#!/usr/bin/env python3
"""
embed_tracks.py: new appearance vectors for every track of tracked sessions, from a network trained
by train_lora.py --final. No re-tracking: boxes, track numbers and poses are the stored ones.

Per session: one crop per track every embed.every_s seconds, and at least embed.min_crops for every
track and pose slot the identity solve compares; cut from the video exactly as the training crops
were; averaged by summarize_session.py's own code. The result is a copy of the session's summary
folder in which only track_embeds.parquet differs:

    <out>/<sid>/summary/track_embeds.parquet   the same rows as before, with new vectors, cosine
                                               and split statistics. n_eff, n_frames, t0 and t1 stay
                                               those of the full tracks, so the solve's limits on
                                               them keep their meaning
    <out>/<sid>/summary/*                      the other summary files, copied
    <out>/<sid>/summary/session_summary.json   + "reid_embedder": weights, hash, counts

Give <out> to the solve with --summaries, and only together with the settings of
cosine_thresholds.py: the old thresholds do not fit the new vectors. A session that is there is
skipped, so a cut-off run continues where it stopped. The old summaries are not changed.

Usage (DATA = the vcf_ctp_data folder):
    python3 embed_tracks.py --data DATA --weights DATA/reid/runs/first/lora_dinov2.pt \\
        --out DATA/reid/summaries/first --detector best.pt --days 2026-07-12
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

from reid_common import git_commit, load_config, load_trained, log
import appearance_quality as aq
import config
import summarize_session as ss
from build_crops import find_videos, read_crops, yolo_detector

KEYS = ["temp_id", "modality", "kind", "slot", "win"]


def sample(raw: pd.DataFrame, pose: dict, old: pd.DataFrame, vs: dict, e: dict) -> np.ndarray:
    """Positions in raw of the frames to embed."""
    q = aq.frame_weights(raw, vs.get("frame_w"), vs.get("frame_h"))
    # the pose slot of every row, by the rule of summarize_tracks
    lim = float(config.params().vision.min_slot_conf)
    p, f = pose["posture"], pose["facing"]
    sure = (pose["posture_conf"] >= lim) & (pose["facing_conf"] >= lim) & (p > 0) & (f > 0)
    slot = np.where(sure, ss._SLOT_LUT[np.clip(p, 0, 2), np.clip(f, 0, 4)], -1)
    R = pd.DataFrame({"temp_id": raw.temp_id.to_numpy(), "frame": raw.frame_index.to_numpy(),
                      "night": raw.is_night.to_numpy(), "slot": slot,
                      "step": (raw.t.to_numpy() // e["every_s"]).astype(np.int64)})
    R = R[q > 0].sort_values("frame")
    pick = [R.drop_duplicates(["temp_id", "night", "step"]).index.to_numpy()]
    # top up the tracks and slots that are compared but have too few of these
    need = old[(old.n_eff >= e["min_eff"]) & old.kind.isin(["track", "slot"])]
    have = R.loc[pick[0]]
    for kind, by in (("track", ["temp_id", "night"]), ("slot", ["temp_id", "night", "slot"])):
        n = need[need.kind == kind]
        want = pd.MultiIndex.from_arrays([n.temp_id, (n.modality == "night").astype(int)]
                                         + ([n.slot] if kind == "slot" else []))
        got = have.groupby(by).size().reindex(want, fill_value=0)
        short = got[got < e["min_crops"]].index
        r = R[pd.MultiIndex.from_frame(R[by]).isin(short)]
        g = r.groupby(by)
        size, pos = g["frame"].transform("size").to_numpy(), g.cumcount().to_numpy()
        k = np.minimum(size, e["min_crops"])            # min_crops of them, evenly spread
        pick.append(r.index.to_numpy()[pos * k // size != (pos - 1) * k // size])
    return np.unique(np.concatenate(pick))


class Embedder:
    """Crops in, L2-normalised vectors out, in batches."""

    def __init__(self, model, device: str, n: int, batch: int = 128):
        self.model, self.device, self.batch = model.to(device), device, batch
        self.Z = np.full((n, ss.EMBED_DIM), np.nan, np.float32)
        self.X = np.empty((batch, 224, 224, 3), np.uint8)
        self.at: list[int] = []

    def add(self, i: int, crop) -> None:
        import cv2
        im = cv2.resize(crop, (224, 224), interpolation=cv2.INTER_LINEAR)      # as train_lora.load_crops
        self.X[len(self.at)] = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        self.at.append(i)
        if len(self.at) == self.batch:
            self.flush()

    def flush(self) -> None:
        import torch
        from train_lora import embed
        if self.at:
            x = torch.from_numpy(self.X[:len(self.at)]).permute(0, 3, 1, 2)
            with torch.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda"):
                self.Z[self.at] = embed(self.model, x, self.device, self.batch)
            self.at.clear()


def merge_old(new: pd.DataFrame, old: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """New vectors with the amounts of evidence (n_eff, n_frames) and times of the full tracks."""
    new, old = new.copy(), old.copy()
    for d in (new, old):
        d["win"] = np.where(d.kind == "window", d.t0, 0.0)
    keep = ["t0", "t1", "n_eff", "n_frames"]
    out = new.drop(columns=keep).merge(old[KEYS + keep], on=KEYS, how="inner", validate="one_to_one")
    used = old[(old.n_eff >= 10) & old.kind.isin(["track", "slot"])]
    lost = len(used) - len(used[KEYS].merge(out[KEYS], on=KEYS))
    return out.drop(columns="win"), {"rows_before": len(old), "rows": len(out),
                                     "rows_the_solve_uses": len(used), "of_these_without_new_vector": lost}


def session(sid: str, src: Path, video: Path, out: Path, tmp: Path, detector, model, cfg: dict, device: str,
            about: dict) -> None:
    t_all = time.time()
    work = tmp / sid
    work.mkdir(parents=True, exist_ok=True)
    try:
        for f in [src / "tracks.db", *sorted(src.glob("kps_part*.parquet"))]:
            shutil.copyfile(f, work / f.name)       # SQLite over a mounted Drive is very slow
        vs, raw = ss.load_tracks(work / "tracks.db", sid)
        pose = ss.load_pose_labels(work, raw, {})
        old = pd.read_parquet(src / "summary" / "track_embeds.parquet")
        at = sample(raw, pose, old, vs, cfg["embed"])
        P = raw.iloc[at].reset_index(drop=True)
        pose = {k: v[at] for k, v in pose.items()}
        del raw
        log(f"{sid}: {len(P):,} crops of {P.temp_id.nunique():,} tracks from {P.frame_index.nunique():,} frames; "
            f"copying the video ({video.stat().st_size / 1e9:.1f} GB)")
        local = work / f"video{video.suffix}"
        shutil.copyfile(video, local)
        emb, info = Embedder(model, device, len(P)), {}
        for i, crop in read_crops(local, P, detector, cfg["crops"], info):
            emb.add(i, crop)
        emb.flush()
    finally:
        shutil.rmtree(work, ignore_errors=True)
    got = np.isfinite(emb.Z).all(1)
    if got.mean() < 0.5:
        raise SystemExit(f"{sid}: only {got.mean():.0%} of the boxes were found in the video again: "
                         f"is {video.name} the video that was tracked?")
    _, new = ss.summarize_tracks(P, emb.Z, np.where(got, np.arange(len(P)), -1), pose,
                                 vs.get("frame_w"), vs.get("frame_h"))
    new, counts = merge_old(new, old)
    part = out / f"{sid}.part"
    shutil.rmtree(part, ignore_errors=True)
    (part / "summary").mkdir(parents=True)
    for f in ss.FILES:
        if f != "track_embeds.parquet":
            shutil.copyfile(src / "summary" / f, part / "summary" / f)
    ss._write_embeds(new, part / "summary" / "track_embeds.parquet")
    js = part / "summary" / "session_summary.json"
    d = json.loads(js.read_text())
    d["reid_embedder"] = about | counts | {"crops": int(got.sum()), "boxes_not_found": int((~got).sum()),
                                           "settings": cfg["embed"], "seconds": round(time.time() - t_all)}
    js.write_text(json.dumps(d, indent=2, default=str))
    part.rename(out / sid)
    log(f"{sid}: {got.sum():,} crops embedded, {(~got).sum():,} boxes not found again; "
        f"{counts['of_these_without_new_vector']} of the {counts['rows_the_solve_uses']:,} vectors the solve uses "
        f"are missing; {(time.time() - t_all) / 60:.0f} min")


def main() -> None:
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="the vcf_ctp_data folder")
    ap.add_argument("--weights", required=True, type=Path, help="lora_<backbone>.pt of train_lora.py --final")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--detector", required=True, help="the frozen cow_seg/run14 best.pt")
    ap.add_argument("--days", nargs="*", metavar="YYYY-MM-DD", help="only sessions that start on these days")
    ap.add_argument("--sessions", nargs="*", help="only these session ids")
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/reid"), help="fast local disk for copies")
    ap.add_argument("--config", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--random-weights", action="store_true", help="tests only: no pretrained download")
    a = ap.parse_args()
    if not a.days and not a.sessions:
        ap.error("give --days or --sessions")
    cfg = load_config(a.config)
    days = {d.replace("-", "") for d in a.days or []}
    sids = sorted(d.name for d in (a.data / "outputs").iterdir() if "_S" in d.name
                  and (d.name in (a.sessions or []) or d.name.split("_S")[1][:8] in days))
    if not sids:
        raise SystemExit(f"no tracked sessions for that in {a.data / 'outputs'}")
    a.out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(a.weights.read_bytes()).hexdigest()[:16]
    for f in a.out.glob("*/summary/session_summary.json"):
        was = json.loads(f.read_text())["reid_embedder"]["weights_sha"]
        if was != sha:
            raise SystemExit(f"{a.out} holds vectors of other weights ({was}): use another --out")
    videos, missing = find_videos(a.data, sids), []
    model = detector = None
    for n, sid in enumerate(sids, 1):
        src = a.data / "outputs" / sid
        if (a.out / sid).exists():
            log(f"{sid}: already there")
            continue
        lack = [str(f) for f in [src / "tracks.db", *(src / "summary" / f for f in ss.FILES)] if not f.exists()]
        if sid not in videos:
            lack.append("its video in raw_data/videos/")
        if lack:
            log(f"{sid}: SKIPPED, missing {', '.join(lack)}")
            missing.append(sid)
            continue
        log(f"session {n} of {len(sids)}: {sid}")
        if model is None:
            model, d = load_trained(a.weights, not a.random_weights)
            detector = yolo_detector(a.detector)
            about = {"weights": str(a.weights), "weights_sha": sha, "backbone": d["backbone"],
                     "trained_at_commit": d["git_commit"], "git_commit": git_commit()}
        session(sid, src, videos[sid], a.out, a.tmp, detector, model, cfg, a.device, about)
    done = sum((a.out / s).exists() for s in sids)
    log(f"{done} of {len(sids)} sessions done -> {a.out}" + (f"; skipped: {', '.join(missing)}" if missing else ""))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
heal_switches.py — POC: find where a raw track jumps to a different cow, cut it
there, and give each piece back to the right track.

The tracker (ByteTrack) links boxes by overlap only, so two cows that pass close
can swap IDs. summarize_session.py already has a whole-track test (two groups of
frames, one before and one after a point); it needs each cow to hold ≥ 25% of
the track and sees one switch at most. This looks LOCALLY, at every moment of a
track, so it also finds short visits and several switches in one track.

1. Detect. At each moment the frames just before are compared with the frames
   just after (window_s each side, a small guard gap between):
     jump     1 − cosine of the two mean embeddings: the spike
     sharp    how much of that change happens within ~1 s. A tracker switch is a
              step; a cow turning round changes over seconds
     flip     change in the share of left- vs right-facing frames (0–1)
     lasting  the same jump measured over longer windows: a cow walking in front
              for a moment comes back, a switch does not
   A moment is a candidate when jump ≥ min_jump, sharp ≥ min_sharp and
   lasting ≥ min_lasting; step 2 decides. A facing flip lowers the jump needed (flip_bonus),
   never triggers alone: the facing label flickers too often for that.
2. Heal. Around each switch, the pieces that end there and the pieces that start
   there (nearby boxes only) are re-paired by appearance. Keeping the tracker's
   own pairing is the default; another pairing must beat it by min_gain.
     exchange   two tracks swapped cows: their tails are swapped back
     relink     the piece continues in a track that started / ended there
     split      no partner found, jump ≥ split_jump and sharp ≥ split_sharp:
                the track is only cut
     none       no partner and a weaker or gradual jump: left alone, listed for review

The tracks themselves are never changed. Output (<session_dir>/healing/, --out, or
with --from-drive <local_root>/identity/healing/<session_id>/):
    switch_events.csv   one row per detected switch: track, frame, clock time,
                        the four cues, what was done, partner track
    track_pieces.csv    temp_id, t0, t1 → healed_id, for downstream steps
    heal.json           settings and counts

Usage (from scripts/):
    python3 heal_switches.py <session_dir>       # tracks.db, embeds_part*, kps_part*
    python3 heal_switches.py --from-drive <session_id>    # download, run, delete the
                                                          # download (--keep keeps it)
    python3 heal_switches.py <session_dir> --set min_jump=0.12 --set window_s=4
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
LEFT, RIGHT = 1, 2                 # vision_features.schema.Facing


@dataclass
class Settings:
    window_s: float = 5.0          # frames compared on each side of a moment
    long_window_s: float = 15.0    # for `lasting`
    guard_s: float = 0.3           # frames this close to the moment are ignored (mixed crops)
    min_rows: int = 12             # embedded frames needed on each side
    min_jump: float = 0.10         # enough to look for a partner
    split_jump: float = 0.15       # needed to cut the track when no partner is found
    flip_bonus: float = 0.03       # min_jump is lowered by this × flip
    min_sharp: float = 0.0         # to look for a partner: two cows overlapping blur the step
    split_sharp: float = 0.6       # to cut a track with no partner
    min_lasting: float = 0.08
    merge_s: float = 4.0           # one event per track within this
    near_dist: float = 2.5         # partner: box centres within this many box sizes...
    near_s: float = 2.0            # ...within this long of the switch
    min_gain: float = 0.05         # cosine a re-pairing must win by, per pair, over the tracker's


# A track is a dict of arrays in time order: t, E (n×128, unit length), q, cx, cy,
# size, face.

class _Sums:
    """Weighted embedding sums over any time window of a track, in O(1)."""
    def __init__(self, tr):
        self.t = tr["t"]
        w = np.maximum(tr["q"], 0.05)
        self.E = np.vstack([np.zeros((1, tr["E"].shape[1])),
                            np.cumsum(tr["E"].astype(np.float64) * w[:, None], axis=0)])
        f = tr["face"]
        self.L = np.r_[0, np.cumsum(f == LEFT)]
        self.R = np.r_[0, np.cumsum(f == RIGHT)]

    def window(self, a, b):
        i, j = np.searchsorted(self.t, a, "left"), np.searchsorted(self.t, b, "right")
        v = self.E[j] - self.E[i]
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.maximum(n, 1e-9), j - i, self.L[j] - self.L[i], self.R[j] - self.R[i]


def cues(tr: dict, s: Settings) -> pd.DataFrame:
    """The four cues at every moment that has enough frames on both sides."""
    t = tr["t"]
    if len(t) < 2 * s.min_rows:
        return pd.DataFrame(columns=["t", "jump", "sharp", "flip", "lasting"])
    c = (t[:-1] + t[1:]) / 2
    S = _Sums(tr)
    pre, n0, l0, r0 = S.window(c - s.window_s, c - s.guard_s)
    post, n1, l1, r1 = S.window(c + s.guard_s, c + s.window_s)
    ok = (n0 >= s.min_rows) & (n1 >= s.min_rows)
    jump = 1 - (pre * post).sum(1)
    axis = post - pre
    a1, m0, *_ = S.window(c - s.guard_s - 0.8, c - s.guard_s)
    b1, m1, *_ = S.window(c + s.guard_s, c + s.guard_s + 0.8)
    sharp = ((b1 - a1) * axis).sum(1) / np.maximum((axis ** 2).sum(1), 1e-9)
    sharp = np.where((m0 > 0) & (m1 > 0), sharp, 0.0)
    share0 = np.where(l0 + r0 >= 5, l0 / np.maximum(l0 + r0, 1), np.nan)
    share1 = np.where(l1 + r1 >= 5, l1 / np.maximum(l1 + r1, 1), np.nan)
    p2, *_ = S.window(c - s.long_window_s, c - s.guard_s)
    q2, *_ = S.window(c + s.guard_s, c + s.long_window_s)
    return pd.DataFrame({"t": c, "jump": jump, "sharp": sharp,
                         "flip": np.nan_to_num(np.abs(share0 - share1)),
                         "lasting": 1 - (p2 * q2).sum(1)})[ok].reset_index(drop=True)


def detect(tr: dict, s: Settings, cue: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per switch: local peaks of jump × sharp that pass the thresholds."""
    q = cues(tr, s) if cue is None else cue
    ok = q[(q.jump + s.flip_bonus * q.flip >= s.min_jump) & (q.sharp >= s.min_sharp)
           & (q.lasting >= s.min_lasting)]
    out = []
    for i in (ok.jump * ok.sharp.clip(upper=1.2)).sort_values(ascending=False).index:
        if all(abs(q.t[i] - q.t[j]) > s.merge_s for j in out):
            out.append(i)
    return q.loc[sorted(out)].reset_index(drop=True)


def _mean(tr, a, b, s):
    m = (tr["t"] >= a) & (tr["t"] <= b)
    if m.sum() < s.min_rows:
        return None
    v = (tr["E"][m] * np.maximum(tr["q"][m], 0.05)[:, None]).sum(0)
    return v / max(np.linalg.norm(v), 1e-9)


def _box(tr, t, s):
    i = int(np.argmin(np.abs(tr["t"] - t)))
    return (tr["cx"][i], tr["cy"][i], tr["size"][i]) if abs(tr["t"][i] - t) <= s.near_s else None


def heal(T: dict, s: Settings, events: pd.DataFrame | None = None):
    """→ (events with action / partner / gain, pieces with healed_id)."""
    if events is None:
        ev = [detect(tr, s).assign(temp_id=k) for k, tr in T.items()]
        ev = [e for e in ev if len(e)]
        events = pd.concat(ev, ignore_index=True) if ev else pd.DataFrame(
            columns=["t", "jump", "sharp", "flip", "lasting", "temp_id"])
    events = events.sort_values("jump", ascending=False).reset_index(drop=True)
    cuts = {k: [] for k in T}               # cut times per track
    joins = []                              # (left track, right track, t): left's tail → right's
    used = []
    act, partner, gain = [], [], []
    for e in events.itertuples():
        k, t = int(e.temp_id), float(e.t)
        if any(k in ks and abs(t - u) <= s.merge_s for ks, u in used):
            act.append("same_event"); partner.append(-1); gain.append(np.nan)
            continue
        A = T[k]
        a0, a1 = _mean(A, t - s.window_s, t - s.guard_s, s), _mean(A, t + s.guard_s, t + s.window_s, s)
        here = _box(A, t, s)
        # options: swap tails with one track, or (independently) give the first piece
        # a track that starts here and the second piece a track that ends here
        best = {"exchange": (0.0, -1), "relink_after": (0.0, -1), "relink_before": (0.0, -1)}
        for j, B in T.items():
            if j == k or B["t"][0] > t + s.near_s or B["t"][-1] < t - s.near_s:
                continue
            bx = _box(B, t, s)
            if bx is None or here is None:
                continue
            d = np.hypot(bx[0] - here[0], bx[1] - here[1]) / max((bx[2] + here[2]) / 2, 1)
            if d > s.near_dist:
                continue
            b0 = _mean(B, t - s.window_s, t - s.guard_s, s)
            b1 = _mean(B, t + s.guard_s, t + s.window_s, s)
            ends, starts = B["t"][-1] <= t + s.near_s, B["t"][0] >= t - s.near_s
            if b0 is not None and b1 is not None and not ends and not starts:
                g = ((a0 @ b1 + b0 @ a1) - (a0 @ a1 + b0 @ b1)) / 2
                kind = "exchange"
            elif starts and b1 is None:
                b1 = _mean(B, B["t"][0], B["t"][0] + s.window_s, s)
                g, kind = (-1, "") if b1 is None else (a0 @ b1 - a0 @ a1, "relink_after")
            elif starts:
                g, kind = a0 @ b1 - a0 @ a1, "relink_after"
            elif ends:
                b0 = _mean(B, B["t"][-1] - s.window_s, B["t"][-1], s) if b0 is None else b0
                g, kind = (-1, "") if b0 is None else (b0 @ a1 - a0 @ a1, "relink_before")
            else:
                continue
            if kind and g >= s.min_gain and g > best[kind][0]:
                best[kind] = (float(g), j)
        (gx, jx), (ga, ja), (gb, jb) = best.values()
        if gx > 0 and gx >= max(ga, gb):
            kind, j, g = "exchange", jx, gx
            cuts[k].append(t)
            cuts[jx].append(t)
            joins += [(k, jx, t), (jx, k, t)]
        elif ga > 0 or gb > 0:
            kind, j, g = "relink", ja if ga >= gb else jb, max(ga, gb)
            cuts[k].append(t)
            if ga > 0:
                joins.append((k, ja, t))
            if gb > 0:
                joins.append((jb, k, t))
        else:
            kind, j, g = ("split" if e.jump >= s.split_jump and e.sharp >= s.split_sharp
                          else "none"), -1, 0.0
            if kind == "split":
                cuts[k].append(t)
        used.append(({k, j} - {-1}, t))
        act.append(kind); partner.append(j); gain.append(g)
    events = events.assign(action=act, partner=partner, gain=gain)

    # pieces, then follow joins and uncut continuations
    P = []
    for k, tr in T.items():
        edge = [tr["t"][0]] + sorted(cuts[k]) + [tr["t"][-1]]
        P += [(k, edge[i], edge[i + 1]) for i in range(len(edge) - 1)]
    P = pd.DataFrame(P, columns=["temp_id", "t0", "t1"])
    parent = list(range(len(P)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    left = {(k, round(t1, 3)): i for i, (k, t1) in enumerate(zip(P.temp_id, P.t1))}
    right = {(k, round(t0, 3)): i for i, (k, t0) in enumerate(zip(P.temp_id, P.t0))}
    for a, b, t in joins:
        i = left.get((a, round(t, 3)), left.get((a, round(T[a]["t"][-1], 3))))
        j = right.get((b, round(t, 3)), right.get((b, round(T[b]["t"][0], 3))))
        if i is not None and j is not None and root(i) != root(j):
            parent[max(root(i), root(j))] = min(root(i), root(j))
    P["healed_id"] = [root(i) for i in range(len(P))]
    return events.sort_values("t").reset_index(drop=True), P


def load_session(session_dir: Path):
    sys.path.insert(0, str(SCRIPTS_DIR))
    import appearance_quality as aq
    import config
    import summarize_session as ss
    st: dict = {}
    vs, raw = ss.load_tracks(session_dir / "tracks.db", None)
    emb, idx = ss.load_embeds(session_dir, raw, st)
    pose = ss.load_pose_labels(session_dir, raw, st)
    raw["q"] = aq.frame_weights(raw, vs.get("frame_w"), vs.get("frame_h"))
    raw["cx"], raw["cy"] = (raw.x1 + raw.x2) / 2, (raw.y1 + raw.y2) / 2
    raw["size"] = np.sqrt(np.clip((raw.x2 - raw.x1) * (raw.y2 - raw.y1), 0, None))
    conf = config.params().vision.aggregate_min_conf
    raw["face"] = np.where(pose["facing_conf"] >= conf, pose["facing"], 0)
    raw["row"] = idx
    raw = raw[idx >= 0].sort_values(["temp_id", "t"])
    T = {}
    for k, g in raw.groupby("temp_id", sort=True):
        E = emb[g.row.to_numpy()].astype(np.float32)
        ok = np.isfinite(E).all(1)
        if ok.any():
            T[int(k)] = {c: g[c].to_numpy()[ok] for c in
                         ("t", "q", "cx", "cy", "size", "face", "frame_index")} | {"E": E[ok]}
    return vs["session_id"], T


def download(sid: str) -> tuple[Path, Path]:
    """Copy one session's raw outputs from Drive → (its folder, output folder)."""
    sys.path.insert(0, str(SCRIPTS_DIR))
    import drive_manager as dmod
    import summarize_session as ss
    files = ss.drive_list(f"outputs/{sid}")
    if not files or "tracks.db" not in files:
        raise SystemExit(f"[heal] {sid}: no tracked session in outputs/ on Drive "
                         f"(or Drive is not reachable)")
    want = {n: b for n, b in files.items()
            if n == "tracks.db" or (n.endswith(".parquet")
                                    and n.split("_part")[0] in ("embeds", "kps"))}
    work = Path(dmod.LOCAL_ROOT) / "heal_work" / sid
    print(f"[heal] {sid}: downloading {len(want)} files ({sum(want.values()) / 1e9:.1f} GB)",
          flush=True)
    for n, b in sorted(want.items()):
        if (work / n).exists() and (work / n).stat().st_size == b:
            continue
        if not ss.drive_download(f"outputs/{sid}/{n}", work / n, b):
            raise SystemExit(f"[heal] {sid}: download of {n} failed; run again to continue")
    return work, Path(dmod.LOCAL_ROOT) / "identity" / "healing" / sid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir", type=Path, nargs="?")
    ap.add_argument("--from-drive", metavar="SESSION_ID")
    ap.add_argument("--keep", action="store_true", help="keep the files --from-drive downloads")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    s = Settings()
    types = {f.name: type(getattr(s, f.name)) for f in fields(s)}
    for kv in a.set:
        k, _, v = kv.partition("=")
        if k not in types:
            ap.error(f"unknown setting {k!r}; one of {', '.join(types)}")
        setattr(s, k, types[k](v))
    if bool(a.session_dir) == bool(a.from_drive):
        ap.error("give a session folder or --from-drive SESSION_ID")
    if a.from_drive:
        folder, out = download(a.from_drive)
    else:
        folder = a.session_dir.expanduser()
        out = folder / "healing"
    out = a.out or out
    sid, T = load_session(folder)
    ev, P = heal(T, s)
    ev.insert(0, "session_id", sid)
    ev["frame_index"] = [int(T[k]["frame_index"][np.searchsorted(T[k]["t"], t)])
                         for k, t in zip(ev.temp_id, ev.t)]
    ev["clock"] = pd.to_datetime(ev.t, unit="s").dt.strftime("%Y-%m-%d %H:%M:%S")
    out.mkdir(parents=True, exist_ok=True)
    ev.round(4).to_csv(out / "switch_events.csv", index=False)
    P.round(3).to_csv(out / "track_pieces.csv", index=False)
    hours = sum(tr["t"][-1] - tr["t"][0] for tr in T.values()) / 3600
    info = {"session_id": sid, "settings": asdict(s), "tracks": len(T),
            "track_hours": round(hours, 2), "events": int(len(ev)),
            "actions": ev.action.value_counts().to_dict()}
    (out / "heal.json").write_text(json.dumps(info, indent=2))
    print(f"[heal] {sid}: {len(T)} tracks, {hours:.1f} track-hours, {len(ev)} switches "
          f"{info['actions']} → {out}")
    if a.from_drive and not a.keep:
        shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    main()

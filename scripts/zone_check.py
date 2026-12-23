#!/usr/bin/env python3
"""
zone_check.py — does a cow seen in two cameras' shared zone link the two
tracks? Tested against the hand labels, before any cross-camera link is built
on it.

For every pair of cameras with a shared zone (params.yaml camera_topology) and
every pair of their sessions that overlap in time:

  1. Seen together: seconds in which a labelled track is inside the zone on
     each camera (box centre, as the solve uses). How often the two are the
     same cow, by seconds together; with the solve's current rule (≥ 30 s in
     which each camera has exactly one track in the zone); and a scan of the
     camera clock offset (−120 … +120 s), since the clocks are not synced.
  2. Position map: the zones overlap on the ground, so a cow's spot on one
     camera should map to her spot on the other. A homography (bottom-middle of
     the box, RANSAC) is fitted on same-cow seconds of half the labelled cows
     and tested on the other half: each test track's spot is mapped to the
     other camera and the nearest track there, voted over the seconds, is
     compared with the label.
  3. Handover: a labelled track ends inside the zone on one camera and a track
     starts inside the zone on the other within −30 … +120 s.

Read-only; writes nothing. Uses the summaries from solve_identities.py --sync.

    python3 zone_check.py --days 2026-07-12
    python3 zone_check.py --days 2026-07-12 --labels ~/labels --summaries ~/summaries
"""
import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from matplotlib.path import Path as Poly

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
import config                                        # noqa: E402
import solve_identities as si                        # noqa: E402

OFFSETS = list(range(-120, 121, 5))
MIN_TOGETHER_S = 30     # seconds together for a pair to count
VOTE_MIN_S = 10         # seconds a mapped track must win to be named
MAP_RADIUS_PX = 80      # mapped spot must be this close to a track on the other camera


def say(msg=""):
    print(msg, flush=True)


def load_labels(path):
    rows = pd.DataFrame(si.load_label_rows(path))
    if rows.empty:
        return {}
    rows["temp_id"] = rows.temp_id.astype(int)
    rows = rows.sort_values("labelled_at")
    sets = rows[rows.action == "set"]
    n = sets.groupby(["session_id", "temp_id"]).cow_id.nunique()
    mixed = set(n[n > 1].index)
    last = rows.groupby(["session_id", "temp_id"]).tail(1)
    last = last[last.action == "set"]
    return {(r.session_id, r.temp_id): str(r.cow_id) for r in last.itertuples()
            if (r.session_id, r.temp_id) not in mixed and str(r.cow_id).strip()}


def cow_half(cow):  # stable split of cows into fit / test halves
    return int(hashlib.sha1(str(cow).encode()).hexdigest()[:8], 16) % 2


def in_zone(df, poly):
    return Poly(poly).contains_points(np.c_[df.cx.to_numpy(), df.cy.to_numpy()])


def seconds(d, sid):
    x = pd.read_parquet(d / "track_seconds.parquet", columns=["temp_id", "t", "cx", "cy", "w", "h"])
    x["bx"], x["by"] = x.cx, x.cy + x.h / 2          # bottom-middle: the cow's spot on the ground
    return x


def together(A, B, off, lab, sa, sb):
    Bo = B.assign(t=B.t + off)
    na, nb = A.groupby("t").size(), Bo.groupby("t").size()
    both = A.merge(Bo, on="t", suffixes=("_a", "_b"))
    both["cow_a"] = [lab.get((sa, x)) for x in both.temp_id_a]
    both["cow_b"] = [lab.get((sb, x)) for x in both.temp_id_b]
    both["uniq"] = both.t.map(na).eq(1).to_numpy() & both.t.map(nb).eq(1).to_numpy()
    lb = both.dropna(subset=["cow_a", "cow_b"])
    g = lb.groupby(["temp_id_a", "temp_id_b"]).agg(
        n_s=("t", "size"), n_uniq=("uniq", "sum"), cow_a=("cow_a", "first"), cow_b=("cow_b", "first"))
    g["same"] = g.cow_a == g.cow_b
    return g, lb, na, nb


def test_seen_together(A, B, lab, sa, sb):
    scan = []
    for off in OFFSETS:
        g, *_ = together(A, B, off, lab, sa, sb)
        scan.append((off, (g.n_s * g.same).sum() / max(g.n_s.sum(), 1), int(g.n_s.sum())))
    S = pd.DataFrame(scan, columns=["off", "same_share", "lab_s"])
    best = int(S.loc[S.same_share.idxmax(), "off"]) if S.lab_s.max() > 0 else 0
    say(f"  labelled seconds together: {S[S.off == 0].lab_s.iloc[0]} at offset 0;"
        f" same-cow share by offset (second camera's clock +off):")
    say("    " + "  ".join(f"{int(r.off):+d}:{r.same_share:.0%}" for r in S.iloc[::3].itertuples()))
    say(f"  best offset {best:+d} s")
    for off in sorted({0, best}):
        g, lb, na, nb = together(A, B, off, lab, sa, sb)
        one = np.mean(na.reindex(nb.index).eq(1).to_numpy() & nb.eq(1).to_numpy()) if len(nb) else 0
        say(f"  -- offset {off:+d} s: tracks in the zone at once, median {na.median():.0f} / {nb.median():.0f};"
            f" seconds with exactly one on each camera {one:.1%}")
        for lo in (10, 30, 60, 120):
            w = g[g.n_s >= lo]
            say(f"     labelled pairs together ≥ {lo:3d} s: {len(w):4d}, same cow {int(w.same.sum()):4d}"
                f" ({w.same.mean() if len(w) else float('nan'):.0%})")
        w = g[g.n_uniq >= MIN_TOGETHER_S]
        say(f"     solve's rule (≥ {MIN_TOGETHER_S} s alone on both cameras): {len(w)} pairs, same cow {int(w.same.sum())}")
    return best


def test_position_map(A, B, off, lab, sa, sb):
    Bo = B.assign(t=B.t + off)
    both = A.merge(Bo, on="t", suffixes=("_a", "_b"))
    both["cow_a"] = [lab.get((sa, x)) for x in both.temp_id_a]
    both["cow_b"] = [lab.get((sb, x)) for x in both.temp_id_b]
    same = both[both.cow_a.notna() & (both.cow_a == both.cow_b)]
    fit = same[[cow_half(c) == 0 for c in same.cow_a]]
    if len(fit) < 30 or fit.cow_a.nunique() < 3:
        say(f"  position map: too few same-cow seconds to fit ({len(fit)} s, {fit.cow_a.nunique()} cows)")
        return
    H, inl = cv2.findHomography(fit[["bx_a", "by_a"]].to_numpy(np.float32),
                                fit[["bx_b", "by_b"]].to_numpy(np.float32), cv2.RANSAC, 25.0)
    if H is None:
        say("  position map: homography fit failed")
        return
    test = same[[cow_half(c) == 1 for c in same.cow_a]]
    if len(test):
        pt = cv2.perspectiveTransform(test[["bx_a", "by_a"]].to_numpy(np.float32)[None], H)[0]
        err = np.hypot(pt[:, 0] - test.bx_b.to_numpy(), pt[:, 1] - test.by_b.to_numpy())
        say(f"  position map: fitted on {len(fit)} s / {fit.cow_a.nunique()} cows ({int(inl.sum())} inliers);"
            f" error on {test.cow_a.nunique()} other cows: median {np.median(err):.0f} px, p90 {np.percentile(err, 90):.0f} px")
    # naming test: test-half labelled tracks on camera A, every track in the zone on camera B
    At = A[[lab.get((sa, x)) is not None and cow_half(lab[(sa, x)]) == 1 for x in A.temp_id]]
    if At.empty:
        return
    pt = cv2.perspectiveTransform(At[["bx", "by"]].to_numpy(np.float32)[None], H)[0]
    At = At.assign(mx=pt[:, 0], my=pt[:, 1])
    m = At.merge(Bo[["t", "temp_id", "bx", "by"]], on="t", suffixes=("", "_b"))
    m["d"] = np.hypot(m.mx - m.bx_b, m.my - m.by_b)
    m = m.sort_values("d")
    first = m.groupby(["temp_id", "t"]).head(1)
    sec_d = m.groupby(["temp_id", "t"]).d.nth(1)
    first = first[first.d <= MAP_RADIUS_PX]
    votes = first.groupby(["temp_id", "temp_id_b"]).size().rename("v").reset_index()
    votes = votes.sort_values("v", ascending=False).groupby("temp_id").head(1)
    votes = votes[votes.v >= VOTE_MIN_S]
    votes["cow_a"] = [lab[(sa, x)] for x in votes.temp_id]
    votes["cow_b"] = [lab.get((sb, x)) for x in votes.temp_id_b]
    k = votes.dropna(subset=["cow_b"])
    say(f"  position map naming: {At.temp_id.nunique()} test tracks in the zone, {len(votes)} matched"
        f" (≥ {VOTE_MIN_S} s within {MAP_RADIUS_PX} px); match labelled: {len(k)},"
        f" same cow {int((k.cow_a == k.cow_b).sum())} ({(k.cow_a == k.cow_b).mean() if len(k) else float('nan'):.0%})")
    if len(first):
        amb = (sec_d.reindex(first.set_index(['temp_id', 't']).index).to_numpy() < 1.5 * first.d.to_numpy()).mean()
        say(f"     seconds where the runner-up track is within 1.5× the nearest's distance: {amb:.0%}")


def test_handover(Sa, Sb, lab, sa, sb, poly_a, poly_b, ca, cb):
    out = []
    for F, T_, s_from, s_to, pf, pt, cf, ct in ((Sa, Sb, sa, sb, poly_a, poly_b, ca, cb),
                                                 (Sb, Sa, sb, sa, poly_b, poly_a, cb, ca)):
        F = F[(F.duration_s >= 5)]
        T_ = T_[(T_.duration_s >= 5)]
        F = F[Poly(pf).contains_points(np.c_[F.end_cx, F.end_cy])]
        T_ = T_[Poly(pt).contains_points(np.c_[T_.start_cx, T_.start_cy])]
        for r in F.itertuples():
            cow = lab.get((s_from, r.temp_id))
            if cow is None:
                continue
            c = T_[(T_.t_start >= r.t_end - 30) & (T_.t_start <= r.t_end + 120)]
            if c.empty:
                continue
            c = c.assign(gap=(c.t_start - r.t_end).abs()).sort_values("gap")
            near = lab.get((s_to, int(c.temp_id.iloc[0])))
            out.append((f"{cf}→{ct}", len(c), near is not None, near == cow))
    H = pd.DataFrame(out, columns=["dir", "n_cand", "near_lab", "near_right"])
    if H.empty:
        say("  handover: none")
        return
    for d, h in H.groupby("dir"):
        k = h[h.near_lab]
        say(f"  handover {d}: {len(h)} labelled exits with a start nearby (median {h.n_cand.median():.0f} candidates);"
            f" nearest labelled {len(k)}, same cow {int(k.near_right.sum())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--summaries", default=str(si.DEFAULT_SUMMARIES))
    ap.add_argument("--labels", default=None, metavar="DIR", help="local label CSVs (default: Drive)")
    ap.add_argument("--days", nargs="*", default=None)
    args = ap.parse_args()

    sessions = si.find_sessions(Path(args.summaries), args.days)
    if not sessions:
        raise SystemExit(f"no summaries in {args.summaries}")
    lab = load_labels(args.labels)
    say(f"{len(sessions)} sessions, {len(lab)} single-cow labelled tracks")
    info = {}
    for sid, d, inf in sessions:
        s = inf["session"]
        info[sid] = dict(d=d, cam=s["camera_id"], t0=pd.Timestamp(s["start_dt"]),
                         t1=pd.Timestamp(s.get("end_dt") or s["start_dt"]))

    for zp in config.params().camera_topology:
        for sa, ia in info.items():
            if ia["cam"] != zp.camera_a:
                continue
            for sb, ib in info.items():
                if ib["cam"] != zp.camera_b or ia["t1"] <= ib["t0"] or ib["t1"] <= ia["t0"]:
                    continue
                ov = (min(ia["t1"], ib["t1"]) - max(ia["t0"], ib["t0"])).total_seconds() / 3600
                say(f"\n=== {sa}  ↔  {sb}  (overlap {ov:.1f} h) ===")
                Xa, Xb = seconds(ia["d"], sa), seconds(ib["d"], sb)
                A = Xa[in_zone(Xa, zp.zone_a_poly)]
                B = Xb[in_zone(Xb, zp.zone_b_poly)]
                say(f"  zone-seconds: {A.t.nunique()} s with a track in the zone on the first camera,"
                    f" {B.t.nunique()} on the second")
                Ad = A.drop_duplicates(["temp_id", "t"])
                Bd = B.drop_duplicates(["temp_id", "t"])
                off = test_seen_together(Ad[["temp_id", "t"]], Bd[["temp_id", "t"]], lab, sa, sb)
                test_position_map(Ad, Bd, off, lab, sa, sb)
                Sa = pd.read_parquet(ia["d"] / "track_summary.parquet")
                Sb = pd.read_parquet(ib["d"] / "track_summary.parquet")
                test_handover(Sa, Sb, lab, sa, sb, zp.zone_a_poly, zp.zone_b_poly, sa[:5], sb[:5])


if __name__ == "__main__":
    main()

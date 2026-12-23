#!/usr/bin/env python3
"""
zone_check.py — does a cow seen in two cameras' shared zone link the two
tracks? Tested against the hand labels, before any cross-camera link is built
on it.

For every pair of cameras with a shared zone (params.yaml camera_topology) and
every pair of their sessions that overlap in time:

  0. Overlap: seconds in which the SAME labelled cow is visible on both
     cameras, anywhere in the picture, by clock offset (−15 … +15 min). The
     peak gives the clock offset; where those points fall shows the area the
     cameras really share, and how much of it the shared zones cover.
  1. Seen together: seconds in which a labelled track is inside the zone on
     each camera (box centre, as the solve uses). How often the two are the
     same cow, by seconds together; with the solve's current rule (≥ 30 s in
     which each camera has exactly one track in the zone); at offset 0 and at
     the offset found in step 0.
  2. Position map: the zones overlap on the ground, so a cow's spot on one
     camera should map to her spot on the other. A homography (bottom-middle of
     the box, RANSAC) is fitted on the seconds in which one labelled cow is on
     both cameras. Clock offset (−10 … +10 min) = where a map fitted on the other
     cows places each cow's moving seconds best (still cows fit any offset). Then, leaving one cow out at a time,
     each of her tracks inside the zone is mapped to the other camera and the
     nearest track there (within one box size), voted over the seconds, is
     compared with the label, both ways; 'clear' = ≥ 2× the runner-up.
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

OFFSETS = list(range(-900, 901, 10))   # camera clocks are not synced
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


def labelled(X, lab, sid):
    c = [lab.get((sid, x)) for x in X.temp_id]
    X = X.assign(cow=c)
    return X[X.cow.notna()].drop_duplicates(["temp_id", "t"])


def test_overlap(Xa, Xb, lab, sa, sb, poly_a, poly_b):
    """Same labelled cow visible on both cameras at once, anywhere → clock offset and
    the shared area. Returns (best offset, same-cow rows at that offset)."""
    La, Lb = labelled(Xa, lab, sa), labelled(Xb, lab, sb)
    common = set(La.cow) & set(Lb.cow)
    say(f"  overlap: {La.temp_id.nunique()} / {Lb.temp_id.nunique()} labelled tracks, {len(common)} cows labelled on both cameras")
    if not common:
        return 0, pd.DataFrame()
    La, Lb = La[La.cow.isin(common)], Lb[Lb.cow.isin(common)]
    scan = []
    for off in OFFSETS:
        m = La[["t", "cow"]].merge(Lb[["t", "cow"]].assign(t=Lb.t + off), on=["t", "cow"])
        scan.append((off, len(m)))
    S = pd.DataFrame(scan, columns=["off", "same_s"])
    say("  same-cow seconds on both cameras by offset (second camera's clock +off):")
    say("    " + "  ".join(f"{int(r.off):+d}:{r.same_s}" for r in S.iloc[::6].itertuples()))
    top = S.loc[S.same_s.idxmax()]
    med = max(S.same_s.median(), 1)
    if top.same_s >= 1.5 * med:
        best = int(top.off)
        say(f"  clear peak at {best:+d} s: {top.same_s} s against a median of {med:.0f} s → clock offset")
    else:
        best = 0
        say(f"  no clear peak (best {int(top.off):+d} s: {top.same_s} s, median {med:.0f} s): long still tracks"
            f" coincide at any offset, so the clock offset can't be read here; using 0")
    m = La.merge(Lb.assign(t=Lb.t + best), on=["t", "cow"], suffixes=("_a", "_b"))
    if m.empty:
        return best, m
    ex = (m.groupby(["cow", "temp_id_a", "temp_id_b"])
          .agg(n_s=("t", "size"), t0=("t", "min"), cxa=("cx_a", "median"), cya=("cy_a", "median"),
               cxb=("cx_b", "median"), cyb=("cy_b", "median"))
          .sort_values("n_s", ascending=False).head(8).reset_index())
    say("  longest same-cow pairs on both cameras at once (check in display_tracks.py with Go to track:"
        " same cow, same moment?):")
    for r in ex.itertuples():
        say(f"    cow {r.cow}: {sa[:5]} track {r.temp_id_a} at ({r.cxa:.0f},{r.cya:.0f})  +  {sb[:5]} track"
            f" {r.temp_id_b} at ({r.cxb:.0f},{r.cyb:.0f}); {r.n_s} s from"
            f" {pd.Timestamp(r.t0, unit='s'):%H:%M:%S}")
    ina = Poly(poly_a).contains_points(np.c_[m.cx_a, m.cy_a]).mean()
    inb = Poly(poly_b).contains_points(np.c_[m.cx_b, m.cy_b]).mean()
    q = lambda v: f"{np.percentile(v, 5):.0f}–{np.percentile(v, 95):.0f}"
    say(f"  where (5–95%): first camera x {q(m.cx_a)}, y {q(m.cy_a)}; second camera x {q(m.cx_b)}, y {q(m.cy_b)}"
        f"  ({m.cow.nunique()} cows)")
    say(f"  share of those seconds inside the shared zone: first camera {ina:.0%}, second camera {inb:.0%}")
    return best, m


def test_seen_together(A, B, lab, sa, sb, best):
    say("  seen together in the shared zones:")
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


def _map(H, x, y):
    p = cv2.perspectiveTransform(np.c_[x, y].astype(np.float32)[None], H)[0]
    return p[:, 0], p[:, 1]


def _size(X):
    return np.sqrt(np.clip(X.w.to_numpy() * X.h.to_numpy(), 1, None))


def _moving(L):
    """Seconds in which the cow moves ≥ 0.3 box over ±5 s (still cows fit any offset)."""
    L = L.sort_values(["temp_id", "t"])
    g = L.groupby("temp_id")
    d = np.hypot(g.bx.shift(-5) - g.bx.shift(5), g.by.shift(-5) - g.by.shift(5)) / _size(L)
    return L.assign(moving=(d >= 0.3).to_numpy())


def _fit(m, src, dst):
    if len(m) < 30 or m.cow.nunique() < 2:
        return None
    thr = 0.5 * float(np.median(m[f"sz_{dst}"]))
    H, _ = cv2.findHomography(m[[f"bx_{src}", f"by_{src}"]].to_numpy(np.float32),
                              m[[f"bx_{dst}", f"by_{dst}"]].to_numpy(np.float32), cv2.RANSAC, thr)
    return H


def _pairs(La, Lb, off):
    m = La.merge(Lb.assign(t=Lb.t + off), on=["t", "cow"], suffixes=("_a", "_b"))
    m["sz_a"] = np.sqrt(np.clip(m.w_a * m.h_a, 1, None))
    m["sz_b"] = np.sqrt(np.clip(m.w_b * m.h_b, 1, None))
    return m


def test_position_map(Xa, Xb, lab, sa, sb, poly_a, poly_b):
    """Position map between the two pictures. Clock offset = the offset at which a
    map fitted on the other cows places each cow's MOVING seconds best. Then, leaving one
    cow out at a time: map that cow's tracks (inside the shared zone) onto the
    other camera and name the nearest track there (within one box size), voted
    over the seconds; 'clear' = the winner has ≥ 2× the runner-up's seconds."""
    La, Lb = _moving(labelled(Xa, lab, sa)), _moving(labelled(Xb, lab, sb))
    common = set(La.cow) & set(Lb.cow)
    La, Lb = La[La.cow.isin(common)], Lb[Lb.cow.isin(common)]
    if len(common) < 3:
        say("  position map: fewer than 3 cows labelled on both cameras")
        return
    curve = []
    for off in range(-600, 601, 20):
        m = _pairs(La, Lb, off)
        mv = m[m.moving_a | m.moving_b]
        errs = []
        for cow, g in mv.groupby("cow"):            # each cow's moving seconds, map fitted on the others
            if len(g) < 5:
                continue
            H = _fit(m[m.cow != cow], "a", "b")
            if H is None:
                continue
            x, y = _map(H, g.bx_a, g.by_a)
            errs.append(np.hypot(x - g.bx_b, y - g.by_b) / g.sz_b)
        if len(errs) < 3:
            continue
        e = np.concatenate(errs)
        curve.append((off, float(np.median(e)), len(e)))
    if not curve:
        say("  position map: too few moving same-cow seconds at any offset")
        return
    C = pd.DataFrame(curve, columns=["off", "err", "n"])
    say("  position map, error of moving cows (box sizes) by offset:")
    say("    " + "  ".join(f"{int(r.off):+d}:{r.err:.2f}" for r in C.iloc[::3].itertuples()))
    best = int(C.loc[C.err.idxmin(), "off"])
    say(f"  best offset {best:+d} s (error {C.err.min():.2f} box on {int(C.loc[C.err.idxmin(), 'n'])} moving s;"
        f" at 0: {C[C.off == 0].err.iloc[0] if (C.off == 0).any() else float('nan'):.2f})")

    m = _pairs(La, Lb, best)
    Xbs = Xb.assign(t=Xb.t + best)                       # second camera on the first camera's clock
    for src, dst, Xs, Xd, ss, sd, poly in (("a", "b", Xa, Xbs, sa, sb, poly_a), ("b", "a", Xbs, Xa, sb, sa, poly_b)):
        res = []
        Xs_z = Xs[in_zone(Xs, poly)]
        Xd_ = Xd.drop_duplicates(["temp_id", "t"]).assign(sz=_size(Xd.drop_duplicates(["temp_id", "t"])))
        for cow in sorted(common):
            H = _fit(m[m.cow != cow], src, dst)
            if H is None:
                continue
            tr = [t for (s_, t), c in lab.items() if s_ == ss and c == cow]
            S = Xs_z[Xs_z.temp_id.isin(tr)].drop_duplicates(["temp_id", "t"])
            if S.empty:
                continue
            x, y = _map(H, S.bx, S.by)
            S = S.assign(mx=x, my=y)
            S = S[(S.mx >= 0) & (S.mx < 720) & (S.my >= 0) & (S.my < 576)]
            j = S[["temp_id", "t", "mx", "my"]].merge(Xd_[["temp_id", "t", "bx", "by", "sz"]], on="t", suffixes=("", "_d"))
            if j.empty:
                continue
            j["d"] = np.hypot(j.mx - j.bx, j.my - j.by) / j.sz
            j = j.sort_values("d").groupby(["temp_id", "t"]).head(1)
            j = j[j.d <= 1.0]
            for tid, g in j.groupby("temp_id"):
                v = g.temp_id_d.value_counts()
                if v.iloc[0] < VOTE_MIN_S:
                    continue
                clear = len(v) == 1 or v.iloc[0] >= 2 * v.iloc[1]
                got = lab.get((sd, int(v.index[0])))
                res.append((cow, tid, got, clear))
        R = pd.DataFrame(res, columns=["cow", "tid", "got", "clear"])
        if R.empty:
            say(f"  naming {ss[:5]}→{sd[:5]}: nothing matched")
            continue
        k = R[R.got.notna()]
        kc = k[k.clear]
        say(f"  naming {ss[:5]}→{sd[:5]} (leave one cow out, {R.cow.nunique()} cows): {len(R)} tracks matched,"
            f" match labelled {len(k)}: right {int((k.got == k.cow).sum())} ({(k.got == k.cow).mean() if len(k) else float('nan'):.0%});"
            f" clear {len(kc)}: right {int((kc.got == kc.cow).sum())} ({(kc.got == kc.cow).mean() if len(kc) else float('nan'):.0%})")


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
                off, same = test_overlap(Xa, Xb, lab, sa, sb, zp.zone_a_poly, zp.zone_b_poly)
                test_seen_together(Ad[["temp_id", "t"]], Bd[["temp_id", "t"]], lab, sa, sb, off)
                test_position_map(Xa, Xb, lab, sa, sb, zp.zone_a_poly, zp.zone_b_poly)
                Sa = pd.read_parquet(ia["d"] / "track_summary.parquet")
                Sb = pd.read_parquet(ib["d"] / "track_summary.parquet")
                test_handover(Sa, Sb, lab, sa, sb, zp.zone_a_poly, zp.zone_b_poly, sa[:5], sb[:5])


if __name__ == "__main__":
    main()
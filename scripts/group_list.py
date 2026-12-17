#!/usr/bin/env python3
"""
group_list.py — which cows were in the group on a given day, from the farm's
daily status export (raw_data/collar_data/daily_status_*.csv on Drive):

    date,group_id,animal_id
    2026-07-12,8,7338

Used by display_tracks.py to catch typos when a cow id is saved as a hand
label (a cow not in the group that day is almost always a mistyped number),
and by identity_labels.py --check for labels saved before the check existed.
The same lists are the candidate cows for collar matching.

The files are small (~120 KB), so they are copied whole into
<cache>/group_list/ and downloaded again only when their size on Drive
changes. If Drive can't be reached, the local copies are used.

Usage:
    python3 group_list.py 2026-07-12          # that day's cows
    python3 group_list.py 2026-07-12 733      # is 733 in the group? near misses?
"""

from __future__ import annotations

import csv
import fnmatch
from datetime import date, datetime
from pathlib import Path

DEFAULT_PATTERN = "daily_status_*.csv"
DEFAULT_CACHE = Path("~/thesis_workspace/display_cache").expanduser()


class GroupList:
    def __init__(self, days: dict[date, set[int]], groups: set[str], sources: list[str]):
        self.days = days
        self.groups = groups
        self.sources = sources

    @property
    def name(self) -> str:
        """'group 8' (or 'groups 8, 9' if the files hold several)."""
        g = sorted(self.groups, key=lambda s: (len(s), s))
        return ("group " if len(g) == 1 else "groups ") + ", ".join(g) if g else "the group"

    def cows_on(self, day: date) -> set[int] | None:
        """The day's cows; None if the files don't cover that day."""
        return self.days.get(day)

    def first_last(self) -> tuple[date, date] | None:
        return (min(self.days), max(self.days)) if self.days else None

    def check(self, cow: int, days: list[date]) -> dict:
        """Is cow on the list for any of these days?
        {"status": "ok" | "off_list" | "unknown", "message", "suggestions"}
        unknown = none of the days is covered, so nothing could be checked."""
        lists = [(d, self.days[d]) for d in dict.fromkeys(days) if d in self.days]
        if not lists:
            span = self.first_last()
            why = (f"the group list covers {span[0]:%d %b %Y} – {span[1]:%d %b %Y}" if span
                   else "the group list is empty")
            return {"status": "unknown", "suggestions": [],
                    "message": f"cow id not checked: {why}"}
        if any(cow in cows for _, cows in lists):
            return {"status": "ok", "suggestions": [], "message": ""}
        cows = set().union(*(c for _, c in lists))
        sugg = near_misses(cow, cows)
        when = " / ".join(f"{d.day} {d:%b}" for d, _ in lists)
        msg = f"{cow} is not in {self.name} on {when}"
        if sugg:
            msg += " — did you mean " + " or ".join(map(str, sugg)) + "?"
        return {"status": "off_list", "suggestions": sugg, "message": msg}


def near_misses(cow: int, cows: set[int], limit: int = 4) -> list[int]:
    """Cows whose id is one keystroke away from what was typed: a digit
    missing, extra, wrong, or two neighbours swapped (733 → 7338, 7383 → 7338)."""
    s = str(cow)

    def one_off(t: str) -> bool:
        if s == t:
            return False
        if len(s) == len(t):
            diff = [i for i in range(len(s)) if s[i] != t[i]]
            return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1
                                      and s[diff[0]] == t[diff[1]] and s[diff[1]] == t[diff[0]])
        short, long_ = (s, t) if len(s) < len(t) else (t, s)
        if len(long_) - len(short) != 1:
            return False
        return any(long_[:i] + long_[i + 1:] == short for i in range(len(long_)))

    return sorted(c for c in cows if one_off(str(c)))[:limit]


def _parse_file(path: Path, days: dict[date, set[int]], groups: set[str]) -> int:
    n = 0
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                d = datetime.strptime((r.get("date") or "").strip()[:10], "%Y-%m-%d").date()
                cow = int(float(r["animal_id"]))
            except (KeyError, TypeError, ValueError):
                continue
            days.setdefault(d, set()).add(cow)
            g = (r.get("group_id") or "").strip()
            if g:
                groups.add(g[:-2] if g.endswith(".0") else g)
            n += 1
    return n


def load(cache: Path = DEFAULT_CACHE, pattern: str = DEFAULT_PATTERN, log=print) -> GroupList | None:
    """The group lists matching pattern in the collar folder on Drive (local
    copies if Drive is unreachable). None if there are none anywhere."""
    import drive_manager as dm

    local_dir = Path(cache).expanduser() / "group_list"
    local_dir.mkdir(parents=True, exist_ok=True)
    listing = dm._list_drive_collar_files()          # {name: size}, None = Drive unreachable
    if listing is None:
        log("group list: Drive not reachable — using local copies")
    else:
        for name, size in sorted(listing.items()):
            if not fnmatch.fnmatch(name, pattern):
                continue
            local = local_dir / name
            if local.exists() and (size < 0 or local.stat().st_size == size):
                continue
            ok, _ = dm._rclone_download(f"{dm.DRIVE_ROOT}/{dm.DRIVE_COLLAR_PREFIX}/{name}",
                                        local, timeout=120)
            if not ok:
                log(f"group list: could not download {name}"
                    + (" — using the older local copy" if local.exists() else ""))
    files = sorted(p for p in local_dir.iterdir() if fnmatch.fnmatch(p.name, pattern))
    if listing:                                      # files gone from Drive are not used
        files = [p for p in files if p.name in listing] or files
    days: dict[date, set[int]] = {}
    groups: set[str] = set()
    for p in files:
        try:
            _parse_file(p, days, groups)
        except Exception as e:
            log(f"group list: could not read {p.name}: {e}")
    if not days:
        log(f"group list: no '{pattern}' file in {dm.DRIVE_COLLAR_PREFIX}/ — cow ids won't be checked")
        return None
    gl = GroupList(days, groups, [p.name for p in files])
    a, b = gl.first_last()
    log(f"group list: {gl.name}, {len(days)} days ({a} – {b}) from {', '.join(gl.sources)}")
    return gl


def main() -> int:
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config
    ap = argparse.ArgumentParser(description="Show a day's group list, or check one cow id.")
    ap.add_argument("day", help="YYYY-MM-DD")
    ap.add_argument("cow", nargs="?", type=int)
    ap.add_argument("--params", default=None)
    args = ap.parse_args()
    config.init(args.params)
    gl = load(pattern=config.cli().display_tracks.group_list_pattern)
    if gl is None:
        return 1
    d = datetime.strptime(args.day, "%Y-%m-%d").date()
    if args.cow is None:
        cows = gl.cows_on(d)
        print(f"{gl.name} on {d}: " + (f"{len(cows)} cows: {sorted(cows)}" if cows else "not covered"))
        return 0
    res = gl.check(args.cow, [d])
    print(res["message"] or f"{args.cow} is in {gl.name} on {d}")
    return 0 if res["status"] == "ok" else 2


if __name__ == "__main__":
    raise SystemExit(main())

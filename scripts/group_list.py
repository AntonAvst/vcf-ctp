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

The farm's list usually drops a cow the day before she calves (7589 calved on
17 Jul 03:00, last listed 16 Jul), which would leave her last hours out. So a cow
is also counted on the day the calving ledger says she calved, if she was listed
the day before (keep_until_calving). The ledger is the newest one in dataset.yaml
drive_ledger_folder on Drive (copy in <cache>/calving_ledger/); without one the
lists are used as they are, with a warning.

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
from datetime import date, datetime, timedelta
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


def keep_until_calving(days: dict[date, set[int]], calvings) -> dict[date, set[int]]:
    """Add each cow to the list of her calving day if she was listed the day
    before. calvings: (cow, day) pairs. Changes days; returns what was added.
    Not added: a cow not listed the day before (she calved elsewhere), and days
    the files don't cover."""
    added: dict[date, set[int]] = {}
    for cow, d in calvings:
        if d in days and cow not in days[d] and cow in days.get(d - timedelta(days=1), ()):
            added.setdefault(d, set()).add(cow)
    for d, cows in added.items():
        days[d] |= cows
    return added


def _find_ledger(cache: Path, log=print, drive: bool = True) -> Path | None:
    """The newest calving ledger on Drive, copied to <cache>/calving_ledger/
    (again only when its size changes); the newest local copy if Drive can't be
    reached; None if there is neither."""
    import subprocess

    import yaml

    import calving_ledger_ingest as cli
    import drive_manager as dm

    def usable(name: str) -> bool:
        return name.lower().endswith((".xlsx", ".xls")) and any(f in name.lower() for f in cli.ADAPTERS)

    local_dir = Path(cache).expanduser() / "calving_ledger"
    local_dir.mkdir(parents=True, exist_ok=True)
    if drive:
        settings = yaml.safe_load((Path(__file__).resolve().parent / "config" / "dataset.yaml")
                                  .read_text(encoding="utf-8"))
        folder = f"{dm.DRIVE_ROOT}/{settings['drive_ledger_folder'].strip('/')}"
        try:
            r = subprocess.run(["rclone", "lsf", "--files-only", "--format", "tsp",
                                "--separator", "|", folder],
                               capture_output=True, text=True, timeout=60)
            rows = [x.split("|", 2) for x in r.stdout.splitlines()] if r.returncode == 0 else []
        except (OSError, subprocess.TimeoutExpired):
            rows = []
        rows = sorted(x for x in rows if len(x) == 3 and usable(x[2]))
        if rows:
            _, size, name = rows[-1]                     # last modified
            local = local_dir / name
            if local.exists() and str(local.stat().st_size) == size:
                return local
            ok, _ = dm._rclone_download(f"{folder}/{name}", local, timeout=120)
            if ok:
                return local
        log("calving ledger: not reachable on Drive — using the local copy, if there is one")
    have = sorted((p for p in local_dir.iterdir() if usable(p.name)), key=lambda p: p.stat().st_mtime)
    return have[-1] if have else None


def _add_calving_days(days: dict[date, set[int]], ledger: str | Path | None, cache: Path,
                      log=print, drive: bool = True) -> None:
    """keep_until_calving with the ledger file given, else the newest one. A
    ledger given by name must be readable; a missing one is only a warning."""
    import calving_ledger_ingest as cli
    if ledger and not Path(ledger).expanduser().is_file():
        raise SystemExit(f"calving ledger: no file {ledger}")
    path = Path(ledger).expanduser() if ledger else None
    try:
        path = path or _find_ledger(cache, log, drive)
        if path is None:
            log("WARNING: no calving ledger — cows the list drops the day before calving "
                "are missing on their calving day")
            return
        farm = next((f for f in cli.ADAPTERS if f in path.name.lower()), "gazit")
        L = cli.ADAPTERS[farm]().load_and_parse(str(path))
        calvings = [(int(float(c)), t.date()) for c, t in zip(L.real_id, L.calving_dt) if t == t]
    except Exception as e:
        if ledger:
            raise
        log(f"WARNING: calving ledger not read ({e}) — cows the list drops the day before "
            "calving are missing on their calving day")
        return
    added = keep_until_calving(days, calvings)
    log(f"group list: {sum(map(len, added.values()))} cow(s) kept in the group on their calving "
        f"day (the list drops them the day before), from {path.name}")


def load_local(path: str | Path, ledger: str | Path | None = None, cache: Path = DEFAULT_CACHE,
               log=print) -> GroupList | None:
    """The group list in a local file or folder of CSVs. None if nothing was read."""
    p = Path(path).expanduser()
    files = sorted(p.glob("*.csv")) if p.is_dir() else [p]
    days: dict[date, set[int]] = {}
    groups: set[str] = set()
    for f in files:
        _parse_file(f, days, groups)
    if not days:
        log(f"group list: nothing read from {p}")
        return None
    _add_calving_days(days, ledger, cache, log)
    gl = GroupList(days, groups, [f.name for f in files])
    log(f"group list: {gl.name}, {len(days)} days from {', '.join(gl.sources)}")
    return gl


def load(cache: Path = DEFAULT_CACHE, pattern: str = DEFAULT_PATTERN, log=print,
         ledger: str | Path | None = None) -> GroupList | None:
    """The group lists matching pattern in the collar folder on Drive (local
    copies if Drive is unreachable), with each cow kept until her calving day.
    None if there are none anywhere."""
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
    _add_calving_days(days, ledger, cache, log, drive=listing is not None)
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

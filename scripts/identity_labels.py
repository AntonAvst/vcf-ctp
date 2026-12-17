#!/usr/bin/env python3
"""
identity_labels.py — hand labels for the identity module: which cow a raw
track (session_id, temp_id) is.

Written by display_tracks.py (click a box, type the cow id), read by
solve_identities.py as anchors and, for a held-out share, as the test set.

Storage: one CSV per session on Drive, identity/labels/<session_id>.csv, with a
local copy under <cache>/identity_labels/. Each file is an append-only log:

    session_id, temp_id, cow_id, action, frame_index, labelled_at, labeller, note

action 'set' gives the track a cow id; 'clear' removes its label. The latest
row per (session_id, temp_id) wins. Because rows are only ever appended,
merging the local and Drive copies is a union of their rows, so a label saved
offline, or on another machine, is never lost: pull() merges before reading,
push() merges before writing.

Usage:
    python3 identity_labels.py                  # every session's labels on Drive, summarised
    python3 identity_labels.py --session SID    # one session's current labels
    python3 identity_labels.py --check          # labels whose cow is not in the group that day
"""

from __future__ import annotations

import argparse
import csv
import getpass
import io
import subprocess
import threading
from datetime import datetime
from pathlib import Path

LABELS_REL = "identity/labels"
FIELDS = ["session_id", "temp_id", "cow_id", "action", "frame_index", "labelled_at",
          "labeller", "note"]
DEFAULT_CACHE = Path("~/thesis_workspace/display_cache").expanduser()


def _drive_root() -> str:
    import drive_manager as dmod
    return dmod.DRIVE_ROOT


def _parse(text: str) -> list[dict]:
    rows = []
    for r in csv.DictReader(io.StringIO(text)):
        if r.get("session_id") and r.get("temp_id"):
            rows.append({k: (r.get(k) or "") for k in FIELDS})
    return rows


def _dump(rows: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=FIELDS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in FIELDS})
    return buf.getvalue()


def _union(*row_lists: list[dict]) -> list[dict]:
    seen, out = set(), []
    for rows in row_lists:
        for r in rows:
            key = tuple(str(r.get(k, "")) for k in FIELDS)
            if key not in seen:
                seen.add(key)
                out.append(r)
    out.sort(key=lambda r: (r["labelled_at"], int(r["temp_id"])))
    return out


def current(rows: list[dict]) -> dict[int, dict]:
    """temp_id → its latest 'set' row (tracks whose latest row is 'clear' are absent)."""
    latest: dict[int, dict] = {}
    for r in sorted(rows, key=lambda r: r["labelled_at"]):
        latest[int(r["temp_id"])] = r
    return {t: r for t, r in latest.items() if r["action"] == "set"}


class SessionLabels:
    """Labels of one session: a local CSV log, kept in step with Drive."""

    def __init__(self, session_id: str, cache: Path = DEFAULT_CACHE, log=print):
        self.session_id = session_id
        self.path = Path(cache).expanduser() / "identity_labels" / f"{session_id}.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.remote = f"{LABELS_REL}/{session_id}.csv"
        self.log = log
        self._lock = threading.Lock()
        self._push_lock = threading.Lock()
        self.unpushed = False
        self.last_push_error: str | None = None
        self.rows: list[dict] = self._read_local()

    # ── local ────────────────────────────────────────────────────────────────
    def _read_local(self) -> list[dict]:
        return _parse(self.path.read_text(encoding="utf-8")) if self.path.exists() else []

    def _write_local(self, rows: list[dict]) -> None:
        tmp = self.path.with_suffix(".csv.tmp")
        tmp.write_text(_dump(rows), encoding="utf-8")
        tmp.replace(self.path)

    # ── Drive ────────────────────────────────────────────────────────────────
    def _read_remote(self) -> list[dict] | None:
        """Rows on Drive; [] if there is no file yet, None if Drive can't be read."""
        try:
            r = subprocess.run(["rclone", "cat", f"{_drive_root()}/{self.remote}"],
                               capture_output=True, text=True, timeout=120)
        except Exception as e:
            self.last_push_error = str(e)
            return None
        if r.returncode != 0:
            err = (r.stderr or "").lower()
            return [] if ("not found" in err or "doesn't exist" in err) else None
        return _parse(r.stdout)

    def pull(self) -> bool:
        """Merge Drive's rows into the local log. False if Drive could not be read."""
        remote = self._read_remote()
        with self._lock:
            if remote is None:
                self.log(f"labels: Drive not reachable — using the local copy "
                         f"({len(current(self.rows))} labelled tracks)")
                self.unpushed = bool(self.rows)
                return False
            merged = _union(self.rows, remote)
            self.unpushed = len(merged) > len(remote)
            self.rows = merged
            self._write_local(merged)
        self.log(f"labels: {len(current(self.rows))} labelled tracks in {self.session_id}"
                 + (" (some saved here are not on Drive yet)" if self.unpushed else ""))
        return True

    def push(self) -> bool:
        """Merge with Drive, then upload. Returns True when Drive has every row."""
        with self._push_lock:
            remote = self._read_remote()
            if remote is None:
                self.unpushed = True
                return False
            with self._lock:
                merged = _union(self.rows, remote)
                self.rows = merged
                self._write_local(merged)
            if len(merged) == len(remote):
                self.unpushed = False
                return True
            try:
                r = subprocess.run(["rclone", "copyto", "--retries", "3", str(self.path),
                                    f"{_drive_root()}/{self.remote}"],
                                   capture_output=True, text=True, timeout=180)
            except Exception as e:
                r, err = None, str(e)
            ok = r is not None and r.returncode == 0
            self.unpushed = not ok
            self.last_push_error = None if ok else (err if r is None else
                                                    (r.stderr or "").strip()[-200:])
            if not ok:
                self.log(f"labels: upload failed, kept locally — {self.last_push_error}")
            return ok

    def push_async(self, done=None) -> None:
        def _run():
            ok = self.push()
            if done:
                done(ok)
        threading.Thread(target=_run, daemon=True).start()

    # ── edits ────────────────────────────────────────────────────────────────
    def _append(self, row: dict) -> None:
        with self._lock:
            self.rows.append(row)
            self._write_local(self.rows)
            self.unpushed = True

    def set(self, temp_id: int, cow_id: int, frame_index: int | None = None,
            note: str = "") -> dict:
        row = {"session_id": self.session_id, "temp_id": int(temp_id), "cow_id": int(cow_id),
               "action": "set", "frame_index": "" if frame_index is None else int(frame_index),
               "labelled_at": datetime.now().isoformat(timespec="milliseconds"),
               "labeller": getpass.getuser(), "note": note}
        self._append(row)
        return row

    def clear(self, temp_id: int, frame_index: int | None = None) -> dict:
        row = {"session_id": self.session_id, "temp_id": int(temp_id), "cow_id": "",
               "action": "clear", "frame_index": "" if frame_index is None else int(frame_index),
               "labelled_at": datetime.now().isoformat(timespec="milliseconds"),
               "labeller": getpass.getuser(), "note": ""}
        self._append(row)
        return row

    def current(self) -> dict[int, int]:
        """temp_id → cow_id."""
        with self._lock:
            return {t: int(r["cow_id"]) for t, r in current(self.rows).items()}


def load_all_from_drive(log=print) -> list[dict] | None:
    """Every label row on Drive (all sessions) — for solve_identities.py."""
    r = subprocess.run(["rclone", "lsf", "--files-only", f"{_drive_root()}/{LABELS_REL}/"],
                       capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        if "not found" in (r.stderr or "").lower():
            return []
        log(f"labels: could not list {LABELS_REL}: {(r.stderr or '').strip()[-200:]}")
        return None
    rows = []
    for name in r.stdout.split():
        if not name.endswith(".csv"):
            continue
        c = subprocess.run(["rclone", "cat", f"{_drive_root()}/{LABELS_REL}/{name}"],
                           capture_output=True, text=True, timeout=120)
        if c.returncode == 0:
            rows.extend(_parse(c.stdout))
        else:
            log(f"labels: could not read {name}")
    return rows


def session_days(session_id: str) -> list:
    """Calendar days a session covers, from the _S<stamp>_E<stamp> in its id."""
    import re
    out = []
    for tag in ("S", "E"):
        m = re.search(rf"_{tag}(\d{{8}})", session_id)
        if m:
            try:
                out.append(datetime.strptime(m.group(1), "%Y%m%d").date())
            except ValueError:
                pass
    return list(dict.fromkeys(out))


def check_against_group(rows: list[dict], log=print) -> int:
    """Print every current label whose cow is not in the group on the session's
    day(s). Returns how many were found (-1 if there is no group list)."""
    import config
    import group_list
    gl = group_list.load(pattern=config.cli().display_tracks.group_list_pattern, log=log)
    if gl is None:
        return -1
    by_session: dict[str, list[dict]] = {}
    for r in rows:
        by_session.setdefault(r["session_id"], []).append(r)
    n_off = n_unknown = 0
    for sid in sorted(by_session):
        days = session_days(sid)
        for t, r in sorted(current(by_session[sid]).items()):
            res = gl.check(int(r["cow_id"]), days)
            if res["status"] == "off_list":
                n_off += 1
                print(f"  ⚠ {sid}  t{t}: {res['message']}")
            elif res["status"] == "unknown":
                n_unknown += 1
    print(f"  {n_off} label(s) with a cow not in {gl.name} that day"
          + (f"; {n_unknown} not checked (day not in the group list)" if n_unknown else ""))
    return n_off


def main() -> int:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config
    ap = argparse.ArgumentParser(description="Show the hand labels on Drive.")
    ap.add_argument("--session", help="one session's current labels")
    ap.add_argument("--check", action="store_true",
                    help="list labels whose cow is not in the group on that day (likely typos)")
    ap.add_argument("--params", default=None)
    args = ap.parse_args()
    config.init(args.params)
    if args.check:
        if args.session:
            sl = SessionLabels(args.session)
            sl.pull()
            rows = sl.rows
        else:
            rows = load_all_from_drive()
            if rows is None:
                return 1
        n = check_against_group(rows)
        return 1 if n < 0 else (2 if n else 0)
    if args.session:
        sl = SessionLabels(args.session)
        sl.pull()
        for t, cow in sorted(sl.current().items()):
            print(f"  t{t:<8} cow {cow}")
        return 0
    rows = load_all_from_drive()
    if rows is None:
        return 1
    by_session: dict[str, list[dict]] = {}
    for r in rows:
        by_session.setdefault(r["session_id"], []).append(r)
    cows = set()
    for sid in sorted(by_session):
        cur = current(by_session[sid])
        cows |= {int(r["cow_id"]) for r in cur.values()}
        print(f"  {sid:<45} {len(cur):>4} tracks  {len({r['cow_id'] for r in cur.values()}):>3} cows")
    print(f"  total: {sum(len(current(v)) for v in by_session.values())} labelled tracks, "
          f"{len(cows)} cows, {len(by_session)} sessions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
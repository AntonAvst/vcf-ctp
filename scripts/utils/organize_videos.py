#!/usr/bin/env python3
"""
organize_videos.py — unpack the Drive zips into one folder of loose videos per
recording date, so videos are found by date and batch_runner.py can download
them one at a time (--drive-videos) instead of whole zips.

For each zip under raw_data/ on Drive (oldest name first), one at a time:
    download it (the next zip downloads while the current one uploads)
    → for each video inside:
        date = the S<YYYYMMDDhhmmss> start time in its file name
        already on Drive at raw_data/videos/<date>/<name> with the same size → skip
        else: extract it → upload it there → check its size on Drive → delete the local copy
    → delete the local zip
The zips on Drive are never changed or deleted.

raw_data/videos/index.csv on Drive lists every video: date, camera, start, end,
size, the zip it came from and what happened (uploaded / already_there /
duplicate / conflict / no_date). A video found in two zips is uploaded once; if the copies
differ in size it is logged as a conflict and the first one is kept.

Everything is recorded in <workdir>/state.json, so after a crash, reboot or
Ctrl+C the same command picks up where it stopped (finished zips and uploaded
videos are skipped; a half-uploaded video is redone).

Usage (from scripts/; the file works in scripts/ or scripts/utils/):
    python3 organize_videos.py plan                     # list the zips and what is done
    python3 organize_videos.py run                      # every zip under raw_data/
    python3 organize_videos.py run --only 20260712.zip  # just these zips
    python3 organize_videos.py index                    # print raw_data/videos/index.csv by date
    Stop after the current video:  touch ~/thesis_workspace/organize/STOP

If batch_runner.py has a complete copy of a zip in its staging folder, that copy
is read (never changed) instead of downloading the zip again.
Run it inside tmux. It can run while batch_runner.py runs; they share the
connection, so both go slower.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from datetime import datetime
from pathlib import Path

# scripts/ (where config.py and batch_runner.py live), also when this file sits in scripts/utils/
SCRIPTS_DIR = next(p for p in Path(__file__).resolve().parents if (p / "config.py").exists())
sys.path.insert(0, str(SCRIPTS_DIR))
import config                                   # noqa: E402
from batch_runner import zip_member_name   # noqa: E402  (same names as the runner's state)

VIDEO_EXTENSIONS = {".mp4", ".ts", ".avi", ".mov", ".mkv"}
VIDEOS_REL = "videos"              # inside --drive-folder
INDEX_NAME = "index.csv"
INDEX_FIELDS = ["date", "camera", "start", "end", "name", "size", "zip", "status", "rel", "logged"]
_START_RE = re.compile(r"_S(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")
_END_RE = re.compile(r"_E(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")
_CAM_RE = re.compile(r"^(.*?\d+)_\d+_S\d{14}")
GB = 1e9


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Log:
    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def __call__(self, msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        with self._lock:
            print(line, flush=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def fmt_gb(b) -> str:
    return "?" if b is None else f"{b / GB:,.1f} GB"


def parse_name(name: str) -> dict:
    """Recording date, start, end and camera from a file name such as
    'רפת 33_3_S20260630092728_E20260630120000.mp4'."""
    out = {"date": "", "start": "", "end": "", "camera": ""}
    m = _START_RE.search(name)
    if m:
        y, mo, d, h, mi, s = m.groups()
        out["date"] = f"{y}-{mo}-{d}"
        out["start"] = f"{y}-{mo}-{d}T{h}:{mi}:{s}"
    m = _END_RE.search(name)
    if m:
        y, mo, d, h, mi, s = m.groups()
        out["end"] = f"{y}-{mo}-{d}T{h}:{mi}:{s}"
    m = _CAM_RE.match(Path(name).stem)
    if m:
        out["camera"] = m.group(1)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Drive
# ─────────────────────────────────────────────────────────────────────────────

def _root() -> str:
    import drive_manager as dmod
    return dmod.DRIVE_ROOT


def drive_lsf(rel_dir: str, recursive: bool = False, include: str | None = None) -> dict[str, int] | None:
    """{path relative to rel_dir: size}; {} if the folder is missing, None if Drive failed."""
    cmd = ["rclone", "lsf", "--files-only", "--format", "sp", "--separator", "|"]
    if recursive:
        cmd.append("-R")
    if include:
        cmd += ["--include", include]
    cmd.append(f"{_root()}/{rel_dir.strip('/')}/")
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception:
        return None
    if r.returncode != 0:
        return {} if ("not found" in r.stderr.lower() or "doesn't exist" in r.stderr.lower()) else None
    out = {}
    for line in r.stdout.splitlines():
        size, _, rel = line.strip().partition("|")
        if rel:
            out[rel] = int(size) if size.lstrip("-").isdigit() else -1
    return out


def drive_size(rel: str) -> int | None:
    """Size of one Drive file; -1 if missing, None if Drive failed."""
    parent, name = rel.rsplit("/", 1)
    listing = drive_lsf(parent)
    if listing is None:
        return None
    return listing.get(name, -1)


_procs: set = set()
_procs_lock = threading.Lock()


def kill_transfers() -> None:
    """Stop every running rclone transfer (on Ctrl+C / kill)."""
    with _procs_lock:
        procs = list(_procs)
    for p in procs:
        try:
            p.kill()
        except Exception:
            pass


def rclone_copyto(src: str, dst: str, timeout: int) -> tuple[bool, str]:
    try:
        p = subprocess.Popen(["rclone", "copyto", "--retries", "5", "--low-level-retries", "20",
                              src, dst], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except Exception as e:
        return False, str(e)
    with _procs_lock:
        _procs.add(p)
    try:
        _, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        _, err = p.communicate()
        return False, f"timed out after {timeout} s"
    finally:
        with _procs_lock:
            _procs.discard(p)
    return p.returncode == 0, (err or "").strip()[-300:]


def _timeout(size: int) -> int:
    return int(max(1800, size / 300_000))         # ≥ 0.3 MB/s, at least 30 min


# ─────────────────────────────────────────────────────────────────────────────
# State
# ─────────────────────────────────────────────────────────────────────────────

class State:
    def __init__(self, path: Path):
        self.path = path
        self.d = json.loads(path.read_text()) if path.exists() else {
            "created": now_iso(), "zips": {}, "videos": {}}

    @property
    def zips(self) -> dict:
        return self.d["zips"]

    @property
    def videos(self) -> dict:
        return self.d["videos"]

    def save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1, ensure_ascii=False))
        tmp.replace(self.path)


# ─────────────────────────────────────────────────────────────────────────────
# Organizer
# ─────────────────────────────────────────────────────────────────────────────

class Organizer:
    def __init__(self, args):
        self.args = args
        self.work = Path(args.workdir).expanduser().resolve()
        self.work.mkdir(parents=True, exist_ok=True)
        (self.work / "zips").mkdir(exist_ok=True)
        (self.work / "video").mkdir(exist_ok=True)
        self.log = Log(self.work / "organize.log")
        self.state = State(self.work / "state.json")
        self.stop_file = self.work / "STOP"
        self.folder = args.drive_folder.strip("/")
        self.videos_rel = f"{self.folder}/{VIDEOS_REL}"
        self.batch_zips = Path(args.batch_staging).expanduser() / "zips"
        self._index_rows: list[dict] = []
        self.abort = threading.Event()      # Ctrl+C: stop the prefetch download too

    # ── zips ─────────────────────────────────────────────────────────────────
    def refresh(self) -> list[str]:
        listing = drive_lsf(self.folder, recursive=True, include="*.zip")
        if listing is None:
            raise SystemExit(f"could not list {self.folder}/ on Drive")
        for rel, size in listing.items():
            if rel.startswith(f"{VIDEOS_REL}/"):
                continue
            key = f"{self.folder}/{rel}"
            z = self.state.zips.setdefault(key, {"name": Path(rel).name, "size": size,
                                                 "status": "pending", "added": now_iso()})
            if z["size"] != size and z["status"] != "done":
                z["size"] = size
        self.state.save()
        keys = sorted(self.state.zips, key=lambda k: self.state.zips[k]["name"])
        if self.args.only:
            keys = [k for k in keys if self.state.zips[k]["name"] in self.args.only or k in self.args.only]
            missing = set(self.args.only) - {self.state.zips[k]["name"] for k in keys} - set(keys)
            if missing:
                raise SystemExit(f"--only: not found on Drive: {sorted(missing)}")
        return keys

    def local_zip(self, key: str) -> Path:
        """batch_runner's complete copy if there is one (read only), else ours."""
        z = self.state.zips[key]
        theirs = self.batch_zips / key.replace("/", "__")
        if theirs.exists() and theirs.stat().st_size == z["size"]:
            return theirs
        return self.work / "zips" / key.replace("/", "__")

    def download(self, key: str) -> bool:
        z = self.state.zips[key]
        dest = self.local_zip(key)
        if dest.exists() and dest.stat().st_size == z["size"]:
            return True
        free = shutil.disk_usage(self.work).free
        if free < z["size"] + self.args.min_free_gb * GB:
            self.log(f"  {z['name']}: needs {fmt_gb(z['size'])} + {self.args.min_free_gb:g} GB free, "
                     f"have {fmt_gb(free)} — skipped this run")
            return False
        part = dest.with_name(dest.name + ".part")
        for attempt in range(1, 4):
            if self.abort.is_set():
                return False
            t0 = time.time()
            self.log(f"  downloading {z['name']} ({fmt_gb(z['size'])}), attempt {attempt}/3")
            ok, err = rclone_copyto(f"{_root()}/{key}", str(part), _timeout(z["size"]))
            if ok and part.exists() and part.stat().st_size == z["size"]:
                part.replace(dest)
                dt = max(time.time() - t0, 1e-6)
                self.log(f"  downloaded {z['name']} in {dt / 60:.0f} min ({z['size'] / dt / 1e6:.1f} MB/s)")
                return True
            part.unlink(missing_ok=True)
            if self.abort.is_set():
                return False
            self.log(f"  download of {z['name']} failed: {err}")
            if self.abort.wait(30 * attempt):
                return False
        return False

    # ── one zip ──────────────────────────────────────────────────────────────
    def organize_zip(self, key: str, remote: dict[str, int]) -> str:
        z = self.state.zips[key]
        zp = self.local_zip(key)
        try:
            zf = zipfile.ZipFile(zp)
        except zipfile.BadZipFile as e:
            self.log(f"  {z['name']}: not a readable zip ({e})")
            if zp.parent == self.work / "zips":
                zp.unlink(missing_ok=True)
            return "unreadable"
        n_up = n_there = n_conf = 0
        with zf:
            members = [(i, zip_member_name(i)) for i in zf.infolist()
                       if not i.is_dir() and Path(zip_member_name(i)).suffix.lower() in VIDEO_EXTENSIONS
                       and i.file_size > 0]
            z["videos"] = len(members)
            self.log(f"  {z['name']}: {len(members)} video(s), {fmt_gb(sum(i.file_size for i, _ in members))}")
            for info, member in sorted(members, key=lambda t: t[1]):
                if self.stop_file.exists():
                    return "stopped"
                name = Path(member).name
                meta = parse_name(name)
                date = meta["date"] or "undated"
                rel = f"{self.videos_rel}/{date}/{name}"
                v = self.state.videos.get(name)
                row = {**meta, "date": date, "name": name, "size": info.file_size,
                       "zip": z["name"], "rel": rel, "logged": now_iso()}
                if v and v.get("status") == "uploaded":
                    if v["size"] != info.file_size:
                        n_conf += 1
                        self.log(f"  CONFLICT {name}: {v['size']} bytes from {v['zip']}, "
                                 f"{info.file_size} here — kept the first")
                        self._index_rows.append(row | {"status": "conflict"})
                    elif v["zip"] != z["name"]:
                        self._index_rows.append(row | {"status": "duplicate"})
                    continue
                there = remote.get(f"{date}/{name}")
                if there == info.file_size:
                    n_there += 1
                    self.state.videos[name] = {"size": info.file_size, "zip": z["name"], "rel": rel,
                                               "date": date, "status": "uploaded", "at": now_iso()}
                    self._index_rows.append(row | {"status": "already_there"})
                    self.state.save()
                    continue
                if self.upload_member(zf, info, name, rel):
                    n_up += 1
                    remote[f"{date}/{name}"] = info.file_size
                    self.state.videos[name] = {"size": info.file_size, "zip": z["name"], "rel": rel,
                                               "date": date, "status": "uploaded", "at": now_iso()}
                    self._index_rows.append(row | {"status": "uploaded" if meta["date"] else "no_date"})
                    self.state.save()
                else:
                    return "failed"
        self.log(f"  {z['name']}: {n_up} uploaded, {n_there} already on Drive"
                 + (f", {n_conf} conflicting duplicate(s)" if n_conf else ""))
        return "done"

    def upload_member(self, zf: zipfile.ZipFile, info: zipfile.ZipInfo, name: str, rel: str) -> bool:
        local = self.work / "video" / name
        tmp = local.with_name(local.name + ".part")
        free = shutil.disk_usage(self.work).free
        if free < info.file_size + self.args.min_free_gb * GB:
            self.log(f"  {name}: not enough disk to extract ({fmt_gb(free)} free)")
            return False
        try:
            with zf.open(info) as fin, open(tmp, "wb") as fout:
                shutil.copyfileobj(fin, fout, 16 << 20)
        except (zipfile.BadZipFile, OSError) as e:
            tmp.unlink(missing_ok=True)
            self.log(f"  {name}: extraction failed ({e})")
            return False
        tmp.replace(local)
        try:
            for attempt in range(1, 4):
                t0 = time.time()
                ok, err = rclone_copyto(str(local), f"{_root()}/{rel}", _timeout(info.file_size))
                got = drive_size(rel) if ok else None
                if ok and got == info.file_size:
                    dt = max(time.time() - t0, 1e-6)
                    self.log(f"  ↑ {rel}  ({fmt_gb(info.file_size)}, {info.file_size / dt / 1e6:.1f} MB/s)")
                    return True
                self.log(f"  upload of {name} failed (attempt {attempt}/3): "
                         f"{err or f'size on Drive {got}, expected {info.file_size}'}")
                time.sleep(30 * attempt)
            return False
        finally:
            local.unlink(missing_ok=True)

    # ── index ────────────────────────────────────────────────────────────────
    def write_index(self) -> None:
        """Merge this run's rows into raw_data/videos/index.csv on Drive."""
        if not self._index_rows:
            return
        rel = f"{self.videos_rel}/{INDEX_NAME}"
        r = subprocess.run(["rclone", "cat", f"{_root()}/{rel}"], capture_output=True, text=True,
                           timeout=300)
        rows = {}
        if r.returncode == 0:
            for row in csv.DictReader(io.StringIO(r.stdout)):
                rows[(row["name"], row["zip"])] = row
        for row in self._index_rows:
            rows[(row["name"], row["zip"])] = {k: row.get(k, "") for k in INDEX_FIELDS}
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=INDEX_FIELDS, lineterminator="\n")
        w.writeheader()
        for row in sorted(rows.values(), key=lambda r: (r["date"], r["camera"], r["start"], r["zip"])):
            w.writerow({k: row.get(k, "") for k in INDEX_FIELDS})
        local = self.work / INDEX_NAME
        local.write_text(buf.getvalue(), encoding="utf-8")
        ok, err = rclone_copyto(str(local), f"{_root()}/{rel}", 600)
        if ok:
            self.log(f"index: {len(rows)} rows → {rel}")
            self._index_rows = []
        else:
            self.log(f"WARNING: index upload failed ({err}); kept at {local}, retried next run")

    # ── run ──────────────────────────────────────────────────────────────────
    def run(self) -> int:
        if self.stop_file.exists():
            raise SystemExit(f"{self.stop_file} exists — delete it to start.")
        keys = [k for k in self.refresh() if self.state.zips[k]["status"] != "done"]
        self.log(f"Run started: {len(keys)} zip(s) to organize into {self.videos_rel}/<date>/")
        remote = drive_lsf(self.videos_rel, recursive=True)
        if remote is None:
            raise SystemExit("could not list the videos folder on Drive")
        failed = 0
        prefetch: tuple[str, threading.Thread, list] | None = None
        try:
          try:
            for i, key in enumerate(keys):
                if self.stop_file.exists():
                    self.log("STOP file found — stopping")
                    break
                z = self.state.zips[key]
                # this zip: from the prefetch, or now
                if prefetch and prefetch[0] == key:
                    prefetch[1].join()
                    ok = prefetch[2][0]
                    prefetch = None
                else:
                    ok = self.download(key)
                if not ok:
                    z["status"] = "download_failed"
                    self.state.save()
                    failed += 1
                    continue
                # next zip downloads while this one is unpacked and uploaded
                if i + 1 < len(keys) and not self.args.no_prefetch:
                    nk = keys[i + 1]
                    res: list = [False]
                    th = threading.Thread(target=lambda k=nk, r=res: r.__setitem__(0, self.download(k)),
                                          daemon=True)
                    th.start()
                    prefetch = (nk, th, res)
                z["status"] = "organizing"
                self.state.save()
                status = self.organize_zip(key, remote)
                z["status"] = {"done": "done", "stopped": "pending"}.get(status, status)
                if status == "done":
                    z["finished"] = now_iso()
                else:
                    failed += status != "stopped"
                self.state.save()
                self.write_index()
                zp = self.local_zip(key)
                if status == "done" and zp.parent == self.work / "zips":
                    zp.unlink(missing_ok=True)
                    self.log(f"  {z['name']}: done — deleted the local zip (Drive copy kept)")
                if status == "stopped":
                    break
          except KeyboardInterrupt:
            self.abort.set()
            kill_transfers()
            self.log("Ctrl+C — stopped. Finished videos are saved; run the same command to resume "
                     "(a half-uploaded video is redone).")
            failed = -1
        finally:
            self.abort.set()
            if prefetch:
                prefetch[1].join()
            try:
                self.write_index()
            except KeyboardInterrupt:
                pass
        done = sum(z["status"] == "done" for z in self.state.zips.values())
        self.log(f"Run ended: {done}/{len(self.state.zips)} zips organized, "
                 f"{sum(v['status'] == 'uploaded' for v in self.state.videos.values())} videos on Drive"
                 + (f", {failed} zip(s) failed — run again to retry" if failed > 0 else ""))
        if failed < 0:
            return 130
        return 0 if failed == 0 else 1

    def plan(self) -> int:
        keys = self.refresh()
        print(f"{'zip':<28} {'size':>10}  {'status':<16} videos")
        for k in keys:
            z = self.state.zips[k]
            print(f"{z['name']:<28} {fmt_gb(z['size']):>10}  {z['status']:<16} {z.get('videos', '')}")
        by_date: dict[str, int] = {}
        for v in self.state.videos.values():
            by_date[v["date"]] = by_date.get(v["date"], 0) + 1
        if by_date:
            print("\nvideos on Drive by date: " + ", ".join(f"{d} ({n})" for d, n in sorted(by_date.items())))
        return 0

    def show_index(self) -> int:
        r = subprocess.run(["rclone", "cat", f"{_root()}/{self.videos_rel}/{INDEX_NAME}"],
                           capture_output=True, text=True, timeout=300)
        if r.returncode != 0:
            print("no index yet")
            return 1
        rows = list(csv.DictReader(io.StringIO(r.stdout)))
        by_date: dict[str, list] = {}
        for row in rows:
            by_date.setdefault(row["date"], []).append(row)
        for d in sorted(by_date):
            rs = [r for r in by_date[d] if r["status"] not in ("duplicate", "conflict")]
            cams = sorted({r["camera"] for r in rs})
            zips = sorted({r["zip"] for r in rs})
            gb = sum(int(r["size"] or 0) for r in rs) / GB
            print(f"{d}  {len(rs):>3} videos  {gb:7.1f} GB  cameras {', '.join(cams)}  from {', '.join(zips)}")
        conf = [r for r in rows if r["status"] == "conflict"]
        if conf:
            print(f"\n{len(conf)} conflicting duplicate(s): " + ", ".join(r["name"] for r in conf))
        return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workdir", default="~/thesis_workspace/organize",
                    help="local working folder: zips, extracted video, state.json, log "
                         "(default %(default)s)")
    ap.add_argument("--drive-folder", default="raw_data",
                    help="Drive folder holding the zips; videos go to <it>/videos/<date>/ "
                         "(default %(default)s)")
    ap.add_argument("--batch-staging", default="~/thesis_workspace/batch",
                    help="batch_runner's staging folder: its complete zips are reused, read only")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "plan", "index"):
        p = sub.add_parser(name)
        p.add_argument("--only", action="append", metavar="ZIP", help="only these zips; repeatable")
        p.add_argument("--min-free-gb", type=float, default=25.0,
                       help="free disk always kept (default 25)")
        p.add_argument("--no-prefetch", action="store_true",
                       help="don't download the next zip while uploading the current one")
    args = ap.parse_args()
    config.init()
    # drive_manager (imported via batch_runner) catches Ctrl+C to finish a file first;
    # here Ctrl+C should stop at once, so restore the default and treat SIGTERM the same
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    org = Organizer(args)
    return {"run": org.run, "plan": org.plan, "index": org.show_index}[args.cmd]()


if __name__ == "__main__":
    sys.exit(main())
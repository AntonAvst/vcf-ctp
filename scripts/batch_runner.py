#!/usr/bin/env python3
"""
batch_runner.py — run every video in the Drive zips through track_and_dump.py,
unattended, resumable, several videos at a time (batch Phase 1: tracking only).

For each zip (oldest name first):
    download it → for each video inside, as soon as a worker slot is free:
        check disk space → extract ONLY that video → run track_and_dump.py on it
        (its own process: a crash, leak or OOM can't affect another video)
        → check every output file arrived on Drive with the right size
        → delete the extracted video and the local outputs
    → delete the zip once all its videos are done.
While the last videos of a zip are still tracking, the next zip is downloaded
(at most two zips on disk), so no worker sits idle at a zip boundary.

Workers (videos tracked at the same time) can be changed WHILE it runs:
    echo 1 > ~/thesis_workspace/batch/WORKERS    # e.g. daytime, using the laptop
    echo 2 > ~/thesis_workspace/batch/WORKERS    # nights
    echo 0 > ~/thesis_workspace/batch/WORKERS    # pause after the running video(s)
A running video is never interrupted by this; the new number applies as
slots free up. `run --workers N` sets the file at start (default: keep it, or 1).

Everything is recorded in <staging>/state.json, so after a crash, reboot or
Ctrl+C the same command picks up where it stopped: finished videos are
skipped, interrupted ones start over (a partial video is never kept).

Requires cli.yaml track_and_dump.db_mode: session (each video writes its own
tracks.db; the shared DB is never touched and reconcile is not run).

Usage (from scripts/):
    python3 batch_runner.py plan                     # what would run, nothing downloaded
    python3 batch_runner.py run --workers 2          # everything under raw_data/ on Drive
    python3 batch_runner.py run --only 20260723.zip  # just these zips (pilot)
    python3 batch_runner.py run --local-zip ~/zip_probe/20260723.zip --no-drive-zips
    python3 batch_runner.py run --local-videos ~/thesis_workspace/raw_data/videos
    python3 batch_runner.py run --drive-videos                 # loose videos, raw_data/videos/<date>/
    python3 batch_runner.py run --drive-videos --dates 2026-07-11..2026-07-30   # only these dates
    python3 batch_runner.py status                   # progress, failures, ETA, disk
    python3 batch_runner.py retry VIDEO_NAME|all     # make failed videos eligible again

    Stop after the running video(s), then exit:  touch ~/thesis_workspace/batch/STOP
                                                 (delete the file before restarting)
    Stop now: Ctrl+C (running videos are dropped and redone on the next run).
    Progress: the run prints each running video's % / frames / fps / time left
    every --progress-every seconds (default 60); `status` shows the same.
    Full tracker output of one video:  tail -f ~/thesis_workspace/batch/logs/<video>.log

Local sources are never deleted: --local-zip files and --local-videos folders
are read only. Only zips this script downloaded itself are removed.

--drive-videos: instead of zips, the loose videos that organize_videos.py put in
raw_data/videos/<YYYY-MM-DD>/ on Drive, one source per date folder. Each video
is downloaded on its own just before it is tracked and deleted afterwards (no
zip on disk). A video already tracked from a zip is skipped; one still pending
from a zip is taken over by its date folder. A failed download puts the video
back in the queue for a retry after a back-off (15 min, 30 min, ... ≤ 1 h).
The folder is listed again every --rescan-minutes (default 15) while the runner
works, so videos and date folders added to Drive are picked up without a
restart. When nothing is left it stays up and waits for new videos; stop it
with the STOP file or Ctrl+C. --rescan-minutes 0: list once at start and exit
when everything is tracked. A video removed from Drive before it was tracked is
dropped from the queue.
Run it inside tmux (and with `nice -n 10` to keep the laptop responsive).

Several machines (--drive-videos only): runners on different machines share
a queue on Drive (DRIVE_ROOT/batch_queue/), so no video is tracked twice.
    - Each machine works in its own date folder: it takes a folder no live
      machine owns and stays out of the others' folders.
    - Override: --share-folders [DATES] also lets it take videos in folders
      another machine owns (never a video that machine is tracking).
    - Every machine needs its own name: --machine NAME (default: host name;
      give one on Colab/Kaggle). A second runner under a live name is refused.
    - At start a runner compares its params.yaml and model files with the
      reference on Drive (set by the first runner) and refuses on a mismatch.
    - A machine that stops cleanly (STOP, Ctrl+C, finished) gives its folders
      back; one that dies (Colab cut off) loses them after 2 h without a
      heartbeat, or at once with:   python3 batch_runner.py release NAME
    - python3 batch_runner.py board      # who works where
    - --solo: no shared queue (only when no other machine is tracking).
    - Restart the laptop's runner on this version BEFORE starting another
      machine: it publishes "done" markers for the videos it tracked earlier.
Logs: processing_log_<machine>.csv / upload_log_<machine>.csv on Drive (one
per machine; metrics_export.py reads them all plus the older shared files).
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import fcntl
import json
import os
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

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import config                                   # noqa: E402
import drive_manager as dmod                    # noqa: E402  (reads cli.yaml storage:)
from session_ids import make_session_id         # noqa: E402  (no torch: cheap to import)

VIDEO_EXTENSIONS = {".mp4", ".ts", ".avi", ".mov", ".mkv"}
STATE_VERSION = 1
GB = 1e9
MAX_WORKERS = 4            # hard cap whatever the WORKERS file says
MAX_ZIPS_ON_DISK = 2       # the current zip + the next one (prefetch)

# Disk reserved per running video: its outputs grow to ~0.6 × the video's
# size while it tracks (measured); 1.0 leaves room for tracks.db and slack.
OUTPUT_FACTOR = 1.0
POLL_S = 15
# Retries while Drive / the network is unavailable (env overrides are for tests)
UPLOAD_RETRY_EVERY_S = int(os.environ.get("BATCH_RETRY_S", 600))       # upload_pending re-checks
DOWNLOAD_BACKOFF_S = int(os.environ.get("BATCH_DL_BACKOFF_S", 900))      # 15 min, 30 min, ...
DOWNLOAD_BACKOFF_MAX_S = 3600                                            # ... at most 1 h apart
SUMMARY_TIMEOUT_S = 3 * 3600   # summarize_session.py on one video's outputs
TQDM_REDRAW_S = 30         # how often a tracker writes its progress bar to its log

_stop = {"now": False}
_procs: set = set()                 # running child processes (trackers, rclone downloads)
_dl_procs: set = set()              # just the downloads (STOP cancels these, not trackers)
_procs_lock = threading.Lock()


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────

class Log:
    def __init__(self, path: Path):
        self.path = path
        self.lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [batch] {msg}"
        with self.lock:
            print(line, flush=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def fmt_gb(n) -> str:
    return f"{(n or 0) / GB:,.1f} GB"


def fmt_h(seconds) -> str:
    seconds = int(seconds or 0)
    d, rem = divmod(seconds, 86400)
    h, m = rem // 3600, (rem % 3600) // 60
    return f"{d}d {h}h" if d else f"{h}h {m:02d}m"


def free_bytes(path: Path) -> int:
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def zip_member_name(info: zipfile.ZipInfo) -> str:
    """Member name, with Hebrew names stored without the UTF-8 flag decoded
    properly (zipfile falls back to cp437 for those)."""
    name = info.filename
    if info.flag_bits & 0x800:
        return name
    raw = name.encode("cp437", errors="replace")
    for enc in ("utf-8", "cp862", "cp1255"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return name


_TQDM_RE = re.compile(r"(\d+)%\|[^|]*\|\s*(\d+)/(\d+)\s*\[([0-9:]+)<([0-9:?]+),\s*([\d.]+)\s*frame/s")


def tracker_progress(log_path: Path) -> str | None:
    """The newest progress-bar state in a tracker's log, e.g.
    '45% 383,120/850,767 frames · 31.6 fps · 3:45:10 left' — or None before
    the first bar (models still loading)."""
    try:
        size = log_path.stat().st_size
        with open(log_path, "rb") as f:
            f.seek(max(0, size - 16384))
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return None
    for chunk in reversed(re.split(r"[\r\n]", tail)):
        m = _TQDM_RE.search(chunk)
        if m:
            pct, done, total, _elapsed, left, fps = m.groups()
            return (f"{pct:>3}% {int(done):,}/{int(total):,} frames · {float(fps):.1f} fps · "
                    f"{left} left")
    if "===== " in tail and "Processing:" not in tail:
        return "loading models…"
    return f"tracking started — first progress figures within {TQDM_REDRAW_S} s"


def _register(proc, download: bool = False) -> None:
    with _procs_lock:
        _procs.add(proc)
        if download:
            _dl_procs.add(proc)


def _unregister(proc) -> None:
    with _procs_lock:
        _procs.discard(proc)
        _dl_procs.discard(proc)


def _cancel_downloads() -> None:
    with _procs_lock:
        procs = list(_dl_procs)
    for proc in procs:
        if proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass


# ─────────────────────────────────────────────────────────────────────────────
# State — only the main thread changes it; worker threads return results
# ─────────────────────────────────────────────────────────────────────────────

class State:
    """<staging>/state.json — sources (zips / folders) and videos, keyed by
    the video's file name (the same video in two sources is processed once)."""

    def __init__(self, path: Path):
        self.path = path
        if path.exists():
            self.d = json.loads(path.read_text(encoding="utf-8"))
        else:
            self.d = {"version": STATE_VERSION, "created": now_iso(), "sources": {}, "videos": {}}

    def save(self) -> None:
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(self.d, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.path)

    @property
    def sources(self) -> dict:
        return self.d["sources"]

    @property
    def videos(self) -> dict:
        return self.d["videos"]


# ─────────────────────────────────────────────────────────────────────────────
# Drive (via rclone, same remote as drive_manager)
# ─────────────────────────────────────────────────────────────────────────────

_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def expand_dates(spec: list[str] | None) -> set[str] | None:
    """['2026-07-11..2026-07-14', '2026-07-20'] → the set of dates; None = all."""
    if not spec:
        return None
    out = set()
    for item in spec:
        for part in item.split(","):
            part = part.strip()
            if ".." in part:
                a, b = part.split("..", 1)
                d0, d1 = datetime.strptime(a, "%Y-%m-%d"), datetime.strptime(b, "%Y-%m-%d")
                if d1 < d0:
                    raise SystemExit(f"--dates {part}: end before start")
                while d0 <= d1:
                    out.add(d0.strftime("%Y-%m-%d"))
                    d0 = d0.fromordinal(d0.toordinal() + 1)
            elif part:
                datetime.strptime(part, "%Y-%m-%d")
                out.add(part)
    return out


def drive_list_videos(folder: str) -> dict[str, dict[str, int]]:
    """{date folder: {video name: size}} of the loose videos in
    DRIVE_ROOT/folder/<YYYY-MM-DD>/ (other files and folders are ignored).
    Also runs in a worker thread (periodic check), where a stop cancels it."""
    remote = f"{dmod.DRIVE_ROOT}/{folder.strip('/')}/"
    proc = subprocess.Popen(["rclone", "lsf", "-R", "--files-only", "--format", "sp",
                             "--separator", "|", remote],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    _register(proc, download=True)
    try:
        stdout, stderr = proc.communicate(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise RuntimeError(f"could not list {remote}: no answer in 10 min")
    finally:
        _unregister(proc)
    if proc.returncode != 0:
        raise RuntimeError(f"could not list {remote}: {stderr.strip()[-300:]}")
    out: dict[str, dict[str, int]] = {}
    for line in stdout.splitlines():
        size, _, rel = line.strip().partition("|")
        parts = rel.split("/")
        if len(parts) == 2 and _DATE_DIR_RE.match(parts[0]) \
                and Path(parts[1]).suffix.lower() in VIDEO_EXTENSIONS and int(size) > 0:
            out.setdefault(parts[0], {})[parts[1]] = int(size)
    return out

def drive_list_zips(folder: str) -> dict[str, int]:
    """{relative path under DRIVE_ROOT: size} of every .zip below `folder`."""
    remote = f"{dmod.DRIVE_ROOT}/{folder.strip('/')}/"
    r = subprocess.run(["rclone", "lsf", "-R", "--files-only", "--format", "sp",
                        "--separator", "|", "--include", "*.zip", remote],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"could not list {remote}: {r.stderr.strip()}")
    out = {}
    for line in r.stdout.splitlines():
        size, _, rel = line.strip().partition("|")
        if rel.lower().endswith(".zip"):
            out[f"{folder.strip('/')}/{rel}"] = int(size)
    return out


def drive_list_files(rel_dir: str) -> dict[str, int] | None:
    """{name: size} of the files directly in DRIVE_ROOT/rel_dir; {} if the
    folder doesn't exist, None if Drive couldn't be listed."""
    remote = f"{dmod.DRIVE_ROOT}/{rel_dir.strip('/')}/"
    try:
        r = subprocess.run(["rclone", "lsf", "--files-only", "--format", "sp",
                            "--separator", "|", remote],
                           capture_output=True, text=True, timeout=120)
    except Exception:
        return None
    if r.returncode != 0:
        return {} if "not found" in r.stderr.lower() else None
    out = {}
    for line in r.stdout.splitlines():
        size, _, name = line.strip().partition("|")
        if name:
            out[name] = int(size)
    return out


def drive_download(rel: str, dest: Path, size: int, log: Log, cancel: threading.Event,
                   cancellable: bool = True, attempts: int = 3) -> bool:
    """Download DRIVE_ROOT/rel to dest (via dest.part); True if complete.
    cancellable=False: a STOP lets it finish (a video already started)."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, attempts + 1):
        if cancel.is_set():
            return False
        t0 = time.time()
        log(f"  downloading {rel} ({fmt_gb(size)}), attempt {attempt}/{attempts} ...")
        proc = subprocess.Popen(["rclone", "copyto", "--retries", "5", "--low-level-retries", "20",
                                 f"{dmod.DRIVE_ROOT}/{rel}", str(part)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                start_new_session=True)
        _register(proc, download=cancellable)
        try:
            _, err = proc.communicate()
        finally:
            _unregister(proc)
        if cancel.is_set():
            part.unlink(missing_ok=True)
            return False
        if proc.returncode == 0 and part.exists() and part.stat().st_size == size:
            part.replace(dest)
            dt = max(time.time() - t0, 1e-6)
            log(f"  downloaded {Path(rel).name} in {fmt_h(dt)} ({size / dt / 1e6:,.0f} MB/s)")
            return True
        got = part.stat().st_size if part.exists() else 0
        log(f"  download failed (rclone exit {proc.returncode}, {fmt_gb(got)} of {fmt_gb(size)}): "
            f"{(err or '').strip()[-300:]}")
        part.unlink(missing_ok=True)
        if attempt < attempts and cancel.wait(30 * attempt):
            return False
    return False


def drive_upload(local: Path, rel: str, log: Log) -> bool:
    """Plain rclone upload with rclone's own retries. Deliberately NOT
    drive_manager.write_file: that keeps a full copy of every failed upload
    in .buffer/pending/, which during a long outage would fill the disk with
    duplicate parquet parts. The runner keeps the local outputs until they are
    verified on Drive, so nothing is lost by not buffering."""
    try:
        r = subprocess.run(["rclone", "copyto", "--retries", "3", "--low-level-retries", "10",
                            str(local), f"{dmod.DRIVE_ROOT}/{rel}"],
                           capture_output=True, text=True,
                           timeout=dmod._transfer_timeout(local.stat().st_size) * 3)
    except Exception as e:
        log(f"  upload of {local.name} failed: {e}")
        return False
    if r.returncode != 0:
        log(f"  upload of {local.name} failed (rclone exit {r.returncode}): "
            f"{(r.stderr or '').strip()[-200:]}")
    return r.returncode == 0


def drop_pending_uploads(session_id: str, log: Log) -> None:
    """Remove drive_manager's buffered retries for this session once the
    runner has verified the session on Drive (they'd only re-upload the same
    files, and they take disk space)."""
    if not dmod.PENDING_DIR.exists():
        return
    n = 0
    for meta_path in dmod.PENDING_DIR.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            continue
        if f"/outputs/{session_id}/" in meta.get("drive_dest", ""):
            Path(meta.get("buffered_local", "")).unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            n += 1
    if n:
        log(f"  removed {n} buffered upload retr{'y' if n == 1 else 'ies'} for {session_id} "
            f"(verified on Drive)")


def remove_outdir(outdir: str | None) -> None:
    if not outdir:
        return
    p = Path(outdir).resolve()
    if p.parent == dmod.LOCAL_OUTPUTS_DIR.resolve() and p.exists():   # only outputs/<sid>
        shutil.rmtree(p)


def verify_on_drive(name: str, sid: str, outdir: Path, uploads: list, log: Log,
                    patient: bool = True) -> dict:
    """Check every output of a tracked video is on Drive with the right size,
    re-upload what isn't (from the local copy). Returns state updates for the
    video; 'unreachable' when Drive couldn't even be listed. Never touches
    shared state (runs in a worker thread).
    patient: right after tracking, wait once (30 s) if Drive can't be listed;
    re-checks of older videos give up at once and try again next round."""
    remote_dir = f"outputs/{sid}"
    expected = {u["name"]: u["size"] for u in uploads}
    for attempt in range(1, 4):
        on_drive = drive_list_files(remote_dir)
        if on_drive is None:
            if patient and attempt == 1:
                log(f"  {name}: Drive not reachable — retrying in 30 s")
                time.sleep(30)
                continue
            log(f"  {name}: Drive not reachable — outputs kept locally in {outdir}, "
                f"re-checked every {UPLOAD_RETRY_EVERY_S // 60} min")
            return {"status": "upload_pending", "error": "Drive not reachable",
                    "unreachable": True}
        missing = [n for n, sz in expected.items() if on_drive.get(n) != sz]
        if not missing:
            break
        log(f"  {name}: {len(missing)} file(s) missing or wrong size on Drive: {missing} — "
            f"re-uploading")
        for n in missing:
            f = outdir / n
            if not f.exists():
                log(f"  {name}: local copy of {n} is gone — the video will be re-tracked")
                return {"status": "failed", "error": f"output {n} lost before upload",
                        "count_attempt": True}
            drive_upload(f, f"{remote_dir}/{n}", log)
    else:
        log(f"  {name}: outputs not verified on Drive yet — kept locally in {outdir}, "
            f"retried later")
        return {"status": "upload_pending", "error": "outputs not verified on Drive"}

    drop_pending_uploads(sid, log)
    return {"status": "done", "verified": expected}


# ─────────────────────────────────────────────────────────────────────────────
# Shared queue on Drive — several machines tracking the same date folders
# ─────────────────────────────────────────────────────────────────────────────
#
# DRIVE_ROOT/batch_queue/
#     machines/<machine>.json            heartbeat, rewritten every HEARTBEAT_EVERY_S
#     folders/<date>__<machine>.json     "<machine> works in this date folder"
#     videos/<session_id>__<machine>.json  "<machine> is tracking this video"
#     done/<session_id>__<machine>.json  "<machine> finished it, outputs verified on Drive"
#
# Every machine writes only files with its own name in them, so no two
# machines ever write the same Drive file (Drive would keep both copies under
# one name). A claim belongs to the machine with the OLDEST claim file among
# live machines (heartbeat younger than STALE_AFTER_S); a machine writes its
# claim, waits CLAIM_SETTLE_S, lists again and withdraws if someone was first.
#
# Rules: a machine takes a date folder nobody (alive) owns and works only
# there; with --share-folders it may also take videos in a folder another
# machine owns — but never a video another live machine has claimed, and
# never a video with a done marker. A machine that stops cleanly removes its
# claims; one that dies loses them once its heartbeat is STALE_AFTER_S old
# (or at once with `batch_runner.py release <machine>`).

BOARD_DIR = "batch_queue"
HEARTBEAT_EVERY_S = int(os.environ.get("BATCH_HEARTBEAT_S", 600))
STALE_AFTER_S = int(os.environ.get("BATCH_STALE_S", 7200))
CLAIM_SETTLE_S = float(os.environ.get("BATCH_SETTLE_S", 20))
BOARD_CACHE_S = float(os.environ.get("BATCH_BOARD_CACHE_S", 60))


class Board:
    def __init__(self, machine: str, log: Log, info: dict):
        self.me = machine
        self.log = log
        self.info = info                 # written into the heartbeat (dates, share, host, ...)
        self.instance = f"{os.uname().nodename}:{os.getpid()}:{int(time.time())}"
        self._snap = None
        self._snap_t = 0.0
        self._hb_stop = threading.Event()
        self._hb_thread = None
        self.running: list[str] = []      # names shown in the heartbeat (main thread updates)

    # ── rclone primitives ────────────────────────────────────────────────────
    def _remote(self, rel: str = "") -> str:
        return f"{dmod.DRIVE_ROOT}/{BOARD_DIR}/{rel}"

    def put(self, rel: str, data: dict) -> bool:
        try:
            r = subprocess.run(["rclone", "rcat", "--retries", "3", self._remote(rel)],
                               input=json.dumps(data, ensure_ascii=False), capture_output=True,
                               text=True, timeout=120)
        except Exception as e:
            self.log(f"  shared queue: could not write {rel}: {e}")
            return False
        if r.returncode != 0:
            self.log(f"  shared queue: could not write {rel}: {(r.stderr or '').strip()[-200:]}")
        return r.returncode == 0

    def delete(self, rel: str) -> bool:
        try:
            r = subprocess.run(["rclone", "deletefile", self._remote(rel)],
                               capture_output=True, text=True, timeout=120)
        except Exception:
            return False
        return r.returncode == 0 or "not found" in (r.stderr or "").lower()

    def read(self, rel: str) -> dict | None:
        try:
            r = subprocess.run(["rclone", "cat", self._remote(rel)],
                               capture_output=True, text=True, timeout=60)
            return json.loads(r.stdout) if r.returncode == 0 and r.stdout.strip() else None
        except Exception:
            return None

    def snapshot(self, max_age: float | None = BOARD_CACHE_S) -> dict | None:
        """The whole board in one listing; None if Drive can't be listed.
        max_age: reuse a listing at most this old (None = always list)."""
        if max_age is not None and self._snap is not None and time.time() - self._snap_t < max_age:
            return self._snap
        try:
            r = subprocess.run(["rclone", "lsf", "-R", "--files-only", "--format", "tp",
                                "--separator", "|", self._remote()],
                               capture_output=True, text=True, timeout=180)
        except Exception:
            return None
        if r.returncode != 0:
            if "not found" not in (r.stderr or "").lower():
                return None
            r.stdout = ""                                    # no board yet
        now = time.time()
        snap = {"machines": {}, "folders": {}, "videos": {}, "done": {}, "t": now}
        for line in r.stdout.splitlines():
            ts, _, rel = line.strip().partition("|")
            try:
                t = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").timestamp()
            except ValueError:
                continue
            kind, _, fname = rel.partition("/")
            stem = fname[:-5] if fname.endswith(".json") else fname
            if kind == "machines":
                snap["machines"][stem] = t
                continue
            key, sep, machine = stem.rpartition("__")
            if not sep:
                continue
            if kind == "done":
                snap["done"][key] = machine
            elif kind in ("folders", "videos"):
                snap[kind].setdefault(key, []).append((t, machine))
        snap["alive"] = {m for m, t in snap["machines"].items() if now - t < STALE_AFTER_S}
        snap["alive"].add(self.me)
        self._snap, self._snap_t = snap, now
        return snap

    @staticmethod
    def owner(claims: list | None, alive: set) -> str | None:
        live = sorted((t, m) for t, m in (claims or []) if m in alive)
        return live[0][1] if live else None

    def claim(self, kind: str, key: str) -> bool:
        """Claim a folder or video; True if this machine holds it afterwards."""
        snap = self.snapshot(max_age=None)
        if snap is None:
            return False
        cur = self.owner(snap[kind].get(key), snap["alive"])
        if cur == self.me:
            return True
        if cur is not None:
            return False
        if not self.put(f"{kind}/{key}__{self.me}.json",
                        {"machine": self.me, "claimed": now_iso(), "instance": self.instance}):
            return False
        time.sleep(CLAIM_SETTLE_S)                 # let a simultaneous claim show up
        snap = self.snapshot(max_age=None)
        if snap is not None and self.owner(snap[kind].get(key), snap["alive"]) == self.me:
            return True
        self.delete(f"{kind}/{key}__{self.me}.json")
        return False

    def release(self, kind: str, key: str) -> None:
        self.delete(f"{kind}/{key}__{self.me}.json")
        self._snap = None

    def mark_done(self, sid: str, video: str) -> bool:
        ok = self.put(f"done/{sid}__{self.me}.json",
                      {"machine": self.me, "video": video, "finished": now_iso()})
        self._snap = None
        return ok

    def mark_done_many(self, items: list[tuple[str, str]]) -> int:
        """Done markers for videos finished before the shared queue existed
        (one rclone call for all of them)."""
        if not items:
            return 0
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            for sid, video in items:
                Path(td, f"{sid}__{self.me}.json").write_text(json.dumps(
                    {"machine": self.me, "video": video, "finished": "before shared queue"},
                    ensure_ascii=False))
            r = subprocess.run(["rclone", "copy", td, self._remote("done")],
                               capture_output=True, text=True, timeout=600)
        self._snap = None
        return len(items) if r.returncode == 0 else 0

    # ── heartbeat ────────────────────────────────────────────────────────────
    def beat(self) -> bool:
        return self.put(f"machines/{self.me}.json",
                        dict(self.info, machine=self.me, instance=self.instance,
                             last_beat=now_iso(), running=list(self.running)))

    def start_heartbeat(self) -> None:
        def loop():
            while not self._hb_stop.wait(HEARTBEAT_EVERY_S):
                if not self.beat():
                    self.log("  shared queue: heartbeat not written (Drive unreachable?) — "
                             f"claims lapse after {STALE_AFTER_S // 3600} h without one")
        self._hb_thread = threading.Thread(target=loop, daemon=True)
        self._hb_thread.start()

    def other_instance_alive(self) -> dict | None:
        """The heartbeat of ANOTHER runner using this machine name, if it is
        alive — two machines under one name would take each other's claims."""
        snap = self.snapshot(max_age=None)
        if snap is None or self.me not in snap["machines"]:
            return None
        if time.time() - snap["machines"][self.me] >= STALE_AFTER_S:
            return None
        hb = self.read(f"machines/{self.me}.json") or {}
        same_place = (hb.get("host") == self.info.get("host")
                      and hb.get("staging") == self.info.get("staging"))
        return None if same_place else hb

    def leave(self) -> None:
        """Clean exit: drop every claim of this machine and its heartbeat."""
        self._hb_stop.set()
        snap = self.snapshot(max_age=None) or {"folders": {}, "videos": {}}
        for kind in ("videos", "folders"):
            for key, claims in snap[kind].items():
                if any(m == self.me for _, m in claims):
                    self.delete(f"{kind}/{key}__{self.me}.json")
        self.delete(f"machines/{self.me}.json")


def pipeline_fingerprint() -> dict:
    """Hashes of what makes outputs comparable between machines: params.yaml
    and the three model files it names (same short sha256 as run_info.json)."""
    import hashlib
    P = config.params()
    fp = {"params_sha": config.params_snapshot()[1]}
    for label, rel in (("detector", P.models.detector), ("pose", P.models.pose),
                       ("embedder_proj", P.models.embedder_proj)):
        if not rel:
            fp[label] = None
            continue
        path = config.resolve_path(rel)
        if not path.is_file():
            fp[label] = f"MISSING {path}"
            continue
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        fp[label] = h.hexdigest()[:16]
    return fp


def release_machine(machine: str, log: Log) -> int:
    """Remove every claim and the heartbeat of `machine` (one that died)."""
    b = Board(machine, log, {})
    snap = b.snapshot(max_age=None)
    if snap is None:
        raise SystemExit("Drive could not be listed — nothing released")
    n = 0
    for kind in ("videos", "folders"):
        for key, claims in snap[kind].items():
            if any(m == machine for _, m in claims):
                n += b.delete(f"{kind}/{key}__{machine}.json")
    b.delete(f"machines/{machine}.json")
    return n


def print_board(log: Log, me: str | None = None) -> None:
    b = Board(me or dmod.machine_name(), log, {})
    snap = b.snapshot(max_age=None)
    print("─" * 76)
    if snap is None:
        print("  Shared queue: Drive could not be listed")
        print("─" * 76)
        return
    alive = {m for m, t in snap["machines"].items() if time.time() - t < STALE_AFTER_S}
    print(f"  Shared queue on Drive ({BOARD_DIR}/) — this machine: {b.me}")
    if not snap["machines"]:
        print("    no machines")
    for m, t in sorted(snap["machines"].items()):
        age = time.time() - t
        state = "alive" if m in alive else "STALE (claims ignored; `release` to clear)"
        print(f"    {m:<24} last heartbeat {fmt_h(age)} ago  {state}")
    owners = {k: Board.owner(v, alive) for k, v in snap["folders"].items()}
    for k in sorted(owners):
        if owners[k]:
            print(f"    folder {k}: {owners[k]}")
    vids = {k: Board.owner(v, alive) for k, v in snap["videos"].items()}
    for k in sorted(vids):
        if vids[k]:
            print(f"    tracking {k}: {vids[k]}")
    print(f"  Done markers: {len(snap['done'])} video(s)")
    print("─" * 76)


# ─────────────────────────────────────────────────────────────────────────────
# The runner
# ─────────────────────────────────────────────────────────────────────────────

class Runner:
    def __init__(self, args):
        self.args = args
        self.staging = Path(args.staging).expanduser().resolve()
        self.staging.mkdir(parents=True, exist_ok=True)
        self.zips_dir = self.staging / "zips"
        self.video_dir = self.staging / "video"
        self.logs_dir = self.staging / "logs"
        self.results_dir = self.staging / "results"
        for d in (self.zips_dir, self.video_dir, self.logs_dir, self.results_dir):
            d.mkdir(exist_ok=True)
        self.log = Log(self.staging / "batch_runner.log")
        self.state = State(self.staging / "state.json")
        self.stop_file = self.staging / "STOP"
        self.workers_file = self.staging / "WORKERS"
        host = getattr(args, "host_path", None)
        self.host_path = Path(host) if host and Path(host).exists() else None
        self._workers = 1
        self._waiting_msg = None
        self.board: Board | None = None    # shared queue (run --drive-videos without --solo)
        self.my_folders: set[str] = set()  # date folders this machine has claimed
        self._sids: dict[str, str] = {}
        try:
            self.params_sha = config.params_snapshot()[1]
        except Exception:
            self.params_sha = ""

    # ── sources ───────────────────────────────────────────────────────────────

    def refresh_sources(self) -> None:
        a, S = self.args, self.state.sources
        if getattr(a, "drive_videos", None):
            self.refresh_drive_videos()
        if not a.no_drive_zips and not getattr(a, "drive_videos", None):
            try:
                zips = drive_list_zips(a.drive_folder)
            except Exception as e:
                known = sum(1 for x in S.values() if x["kind"] == "drive_zip")
                self.log(f"WARNING: could not list the zips on Drive ({e}) — continuing with the "
                         f"{known} zip(s) already in state.json; new ones are picked up on a later run")
                zips = None
            # Zips removed from Drive since an earlier run: set aside as 'gone'
            # (never downloaded or tracked; a zip that reappears comes back).
            # Only when the listing worked — offline, nothing is marked gone.
            if zips is not None:
                listed = {f"drive:{rel}" for rel in zips}
                for key, src in S.items():
                    if src["kind"] != "drive_zip":
                        continue
                    if key not in listed and src["status"] != "gone":
                        src["status_before_gone"] = src["status"]
                        src["status"] = "gone"
                        zp = self.zip_path(key)
                        for f in (zp, zp.with_name(zp.name + ".part")):
                            f.unlink(missing_ok=True)
                        self.log(f"NOTE: {src['ref']} is no longer on Drive — skipped "
                                 f"(its {len(self.own_videos(key))} known video(s) won't be tracked)")
                    elif key in listed and src["status"] == "gone":
                        src["status"] = src.pop("status_before_gone", "pending")
                        self.log(f"NOTE: {src['ref']} is back on Drive — included again")
            for rel, size in sorted((zips or {}).items()):
                key = f"drive:{rel}"
                if key not in S:
                    S[key] = {"kind": "drive_zip", "ref": rel, "name": Path(rel).name,
                              "size": size, "status": "pending", "added": now_iso()}
                elif S[key]["size"] != size and S[key]["status"] not in ("done",):
                    self.log(f"NOTE: {rel} changed size on Drive "
                             f"({S[key]['size']} → {size}); its local copy will be re-downloaded")
                    S[key]["size"] = size
                    S[key].pop("members", None)
        for z in a.local_zip or []:
            p = Path(z).expanduser().resolve()
            if not p.is_file():
                raise SystemExit(f"--local-zip {p}: not a file")
            S.setdefault(f"localzip:{p}", {"kind": "local_zip", "ref": str(p), "name": p.name,
                                           "size": p.stat().st_size, "status": "pending",
                                           "added": now_iso()})
        for d in a.local_videos or []:
            p = Path(d).expanduser().resolve()
            if not p.is_dir():
                raise SystemExit(f"--local-videos {p}: not a folder")
            files = sorted(f for f in p.iterdir()
                           if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS)
            key = f"localdir:{p}"
            src = S.setdefault(key, {"kind": "local_dir", "ref": str(p), "name": p.name,
                                     "status": "pending", "added": now_iso()})
            src["size"] = sum(f.stat().st_size for f in files)
            members = src.setdefault("members", {})
            for f in files:
                members.setdefault(f.name, {"size": f.stat().st_size, "path": str(f)})
            self._register_videos(key)
        self.state.save()

    def refresh_drive_videos(self) -> None:
        """One source per date folder of loose videos on Drive (at start)."""
        folder = self.args.drive_videos.strip("/")
        try:
            listing = drive_list_videos(folder)
        except Exception as e:
            known = sum(1 for x in self.state.sources.values() if x["kind"] == "drive_dir")
            self.log(f"WARNING: could not list {folder}/ on Drive ({e}) — continuing with the "
                     f"{known} date folder(s) already in state.json")
            return
        self.apply_listing(folder, listing)

    def apply_listing(self, folder: str, listing: dict) -> tuple[list[str], list[str]]:
        """Bring the sources and videos in line with a listing of the date
        folders (main thread). Returns (video names added, names dropped)."""
        S, V = self.state.sources, self.state.videos
        # No longer in its folder and not tracked yet (deleted, renamed or moved to
        # another date): drop it, or its download would be retried for ever.
        # Running, finished and upload_pending videos are never touched.
        gone = []
        for key, src in S.items():
            if src["kind"] != "drive_dir" or src["ref"].rsplit("/", 1)[0] != folder:
                continue
            files = listing.get(src["name"], {})
            for name in [n for n in src.get("members", {}) if n not in files]:
                v = V.get(name)
                if v is not None and v["source"] == key:
                    if v["status"] not in ("pending", "failed"):
                        continue
                    del V[name]
                    gone.append(name)
                del src["members"][name]
        known = set(V)
        for date, files in sorted(listing.items()):
            key = f"drivedir:{folder}/{date}"
            src = S.setdefault(key, {"kind": "drive_dir", "ref": f"{folder}/{date}", "name": date,
                                     "status": "open", "added": now_iso()})
            members = src.setdefault("members", {})
            for name, size in files.items():
                members[name] = {"size": size, "rel": f"{folder}/{date}/{name}"}
            src["size"] = sum(m["size"] for m in members.values())
            self._register_videos(key)
            if src["status"] in ("done", "done_with_failures") and any(
                    self.eligible(v) for _, v in self.own_videos(key)):
                src["status"] = "open"                 # new videos appeared in this folder
        return [n for n in V if n not in known], gone

    def apply_rescan(self, listing: dict) -> None:
        """Take over the result of a periodic check of Drive (main thread)."""
        new, gone = self.apply_listing(self.args.drive_videos.strip("/"), listing)
        if not new and not gone:
            return
        self.state.save()
        if self.board is not None:
            self.board._snap = None        # a new name may come with a new done marker (rename_session)
        dates: dict[str, int] = {}
        for n in new:
            date = self.state.sources[self.state.videos[n]["source"]]["name"]
            dates[date] = dates.get(date, 0) + 1
        if new:
            wanted = expand_dates(self.args.dates)
            self.log(f"Drive check: {len(new)} new video(s): " + ", ".join(
                f"{d} ({n})" + ("" if wanted is None or d in wanted else " — not in --dates")
                for d, n in sorted(dates.items())))
        for n in gone:
            self.log(f"Drive check: {n} is no longer in its folder on Drive — dropped from the queue")

    def selected_sources(self) -> list[str]:
        S = self.state.sources
        keys = sorted(S, key=lambda k: (S[k]["kind"] != "drive_zip", S[k]["name"]))
        only = set(self.args.only or [])
        if only:
            keys = [k for k in keys if S[k]["name"] in only or S[k]["ref"] in only]
            missing = only - {S[k]["name"] for k in keys} - {S[k]["ref"] for k in keys}
            if missing:
                raise SystemExit(f"--only: not found among the sources: {sorted(missing)}")
        if self.args.no_drive_zips or getattr(self.args, "drive_videos", None):
            keys = [k for k in keys if S[k]["kind"] != "drive_zip"]
        keys = [k for k in keys if S[k]["status"] != "gone"]
        if getattr(self.args, "drive_videos", None):
            folder = self.args.drive_videos.strip("/")
            dates = expand_dates(getattr(self.args, "dates", None))
            dirs = [k for k in keys if S[k]["kind"] == "drive_dir"
                    and S[k]["ref"].rsplit("/", 1)[0] == folder
                    and (dates is None or S[k]["name"] in dates)]
            others = [k for k in keys if S[k]["kind"] in ("local_zip", "local_dir")]
            named = {f"localzip:{Path(z).expanduser().resolve()}" for z in self.args.local_zip or []}
            named |= {f"localdir:{Path(d).expanduser().resolve()}" for d in self.args.local_videos or []}
            return dirs + [k for k in others if k in named]
        if self.args.local_zip or self.args.local_videos:
            # local sources named on this command line, plus Drive zips unless excluded
            named = {f"localzip:{Path(z).expanduser().resolve()}" for z in self.args.local_zip or []}
            named |= {f"localdir:{Path(d).expanduser().resolve()}" for d in self.args.local_videos or []}
            keys = [k for k in keys if S[k]["kind"] == "drive_zip" or k in named]
        else:
            keys = [k for k in keys if S[k]["kind"] == "drive_zip"]
        return keys

    def _register_videos(self, key: str) -> None:
        """Add a source's member videos to state.videos (first source wins)."""
        V, src = self.state.videos, self.state.sources[key]
        for member, m in src.get("members", {}).items():
            name = Path(member).name
            v = V.get(name)
            if v is None:
                V[name] = {"source": key, "member": member, "size": m["size"],
                           "status": "pending", "attempts": 0}
            elif v["source"] != key:
                if src["kind"] == "drive_dir" and v["status"] in ("pending", "failed") \
                        and self.state.sources.get(v["source"], {}).get("kind") == "drive_zip":
                    # not tracked yet: its date folder takes it over from the zip
                    v.update(source=key, member=member, size=m["size"])
                    m.pop("duplicate_of", None)
                else:
                    m["duplicate_of"] = v["source"]

    def zip_path(self, key: str) -> Path:
        src = self.state.sources[key]
        if src["kind"] == "local_zip":
            return Path(src["ref"])
        return self.zips_dir / src["ref"].replace("/", "__")

    def zip_ready(self, key: str) -> bool:
        src = self.state.sources[key]
        if src["kind"] in ("local_dir", "drive_dir"):
            return True
        zp = self.zip_path(key)
        if src["kind"] == "local_zip":
            return zp.exists()
        return zp.exists() and zp.stat().st_size == src["size"]

    def open_zip(self, key: str) -> bool:
        """Read a ready zip's member list (fast: only its directory)."""
        src = self.state.sources[key]
        if "members" in src:
            return True
        zp = self.zip_path(key)
        try:
            with zipfile.ZipFile(zp) as zf:
                members = {}
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    name = zip_member_name(info)
                    if Path(name).suffix.lower() in VIDEO_EXTENSIONS and info.file_size > 0:
                        members[name] = {"size": info.file_size, "zip_name": info.filename}
        except zipfile.BadZipFile as e:
            self.log(f"  {src['name']}: not a readable zip ({e}) — deleting the local copy")
            if src["kind"] == "drive_zip":
                zp.unlink(missing_ok=True)
            return False
        src["members"] = members
        src["status"] = "open"
        self.log(f"  {src['name']}: {len(members)} video(s), "
                 f"{fmt_gb(sum(m['size'] for m in members.values()))}")
        self._register_videos(key)
        self.state.save()
        return True

    def own_videos(self, key: str) -> list[tuple[str, dict]]:
        src = self.state.sources[key]
        out = []
        for member in src.get("members", {}):
            name = Path(member).name
            v = self.state.videos.get(name)
            if v is not None and v["source"] == key:
                out.append((name, v))
        return sorted(out)

    def eligible(self, v: dict) -> bool:
        if v.get("retry_after", 0) > time.time():
            return False
        return (v["status"] == "pending"
                or (v["status"] == "failed"
                    and v["attempts"] < getattr(self.args, "max_attempts", 2)))   # plan has none

    def next_video_retry(self, keys: list[str]):
        """(time, name) of the soonest video waiting out a download back-off."""
        waits = [(v["retry_after"], n) for k in keys for n, v in self.own_videos(k)
                 if v.get("retry_after", 0) > time.time() and v["status"] in ("pending", "failed")]
        return min(waits) if waits else None

    # ── limits ────────────────────────────────────────────────────────────────

    def target_workers(self) -> int:
        try:
            n = int(self.workers_file.read_text().strip())
        except FileNotFoundError:
            n = self._workers
        except ValueError:
            return self._workers
        n = max(0, min(MAX_WORKERS, n))
        if n != self._workers:
            self.log(f"WORKERS → {n}" + ("  (paused: no new videos start)" if n == 0 else ""))
            self._workers = n
        return n

    def disk_ok(self, need: int) -> tuple[bool, str]:
        margin = self.args.min_free_gb * GB
        paths = [self.staging, dmod.LOCAL_ROOT] + ([self.host_path] if self.host_path else [])
        short = [(p, free_bytes(p)) for p in paths if free_bytes(p) < need + margin]
        if not short:
            return True, ""
        return False, (f"need {fmt_gb(need)} + {self.args.min_free_gb:g} GB margin; free: "
                       + ", ".join(f"{p} {fmt_gb(f)}" for p, f in short))

    def should_stop(self) -> bool:
        return _stop["now"] or self.stop_file.exists()

    # ── one video (worker thread — returns updates, never touches state) ──────

    def extract(self, key: str, member: str, m: dict) -> Path | None:
        src, name = self.state.sources[key], Path(member).name
        if src["kind"] == "local_dir":
            return Path(m["path"])
        dest = self.video_dir / name
        if dest.exists() and dest.stat().st_size == m["size"]:
            return dest
        if src["kind"] == "drive_dir":
            ok = drive_download(m["rel"], dest, m["size"], self.log, threading.Event(),
                                cancellable=False, attempts=2)
            return dest if ok else None
        tmp = dest.with_name(dest.name + ".part")
        try:
            with zipfile.ZipFile(self.zip_path(key)) as zf, zf.open(m["zip_name"]) as fin, \
                    open(tmp, "wb") as fout:
                shutil.copyfileobj(fin, fout, 16 << 20)     # CRC is checked at the end
        except (zipfile.BadZipFile, OSError, KeyError) as e:
            tmp.unlink(missing_ok=True)
            self.log(f"  {name}: extraction failed ({e})")
            return None
        if tmp.stat().st_size != m["size"]:
            self.log(f"  {name}: extracted {tmp.stat().st_size} bytes, expected {m['size']}")
            tmp.unlink(missing_ok=True)
            return None
        tmp.replace(dest)
        return dest

    def video_job(self, key: str, member: str, m: dict, name: str, attempt: int) -> dict:
        src_kind = self.state.sources[key]["kind"]
        path = self.extract(key, member, m)
        if path is None and src_kind == "drive_dir":
            n = self.state.videos[name].get("download_failures", 0) + 1
            delay = min(DOWNLOAD_BACKOFF_S * 2 ** (n - 1), DOWNLOAD_BACKOFF_MAX_S)
            self.log(f"  {name}: download failed ({n} time(s)) — back in the queue at "
                     f"{datetime.fromtimestamp(time.time() + delay):%H:%M}")
            return {"status": "pending", "error": "download failed — retrying later",
                    "retry_after": time.time() + delay, "download_failures": n}
        if path is None:
            return {"status": "failed", "error": "extraction failed", "count_attempt": True}

        log_path = self.logs_dir / f"{Path(name).stem}.log"
        res_path = self.results_dir / f"{Path(name).stem}.json"
        res_path.unlink(missing_ok=True)
        cmd = [sys.executable, str(SCRIPTS_DIR / "track_and_dump.py"),
               "--source", str(path), "--result_json", str(res_path), "--runner_logs"]
        if self.args.params:
            cmd += ["--params", self.args.params]
        if self.args.tracker_cmd:                      # tests only: a stand-in tracker
            cmd = self.args.tracker_cmd.split() + cmd[2:]
        env = dict(os.environ, PYTHONUNBUFFERED="1", TQDM_MININTERVAL=str(TQDM_REDRAW_S))

        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {now_iso()} attempt {attempt}: {' '.join(cmd)}\n")
            lf.flush()
            proc = subprocess.Popen(cmd, cwd=str(SCRIPTS_DIR), stdout=lf, stderr=subprocess.STDOUT,
                                    env=env, start_new_session=True)
            _register(proc)
            try:
                rc = proc.wait()
            finally:
                _unregister(proc)
        elapsed = time.time() - t0

        res = None
        if res_path.exists():
            try:
                res = next((r for r in json.loads(res_path.read_text())["results"]
                            if r.get("video") == path.name), None)
            except Exception:
                res = None
        out = {"log": str(log_path), "processing_s": round(elapsed), "rc": rc,
               "result": res}

        if rc == 130 or (res and res.get("status") == "interrupted"):
            if src_kind != "local_dir":
                path.unlink(missing_ok=True)
            remove_outdir((res or {}).get("outdir"))
            self.log(f"  {name}: interrupted after {fmt_h(elapsed)} — will be redone from the start")
            out.update(status="pending", error="interrupted — will be redone")
            return out

        if rc in (0, 2) and res and res.get("status") == "ok":
            fps = (res.get("frames") or 0) / max(res.get("duration_s") or elapsed, 1e-6)
            self.log(f"  {name}: tracked {res.get('frames')} frames in {fmt_h(elapsed)} "
                     f"({fps:.1f} fps) → {res['session_id']}")
            if src_kind != "local_dir":
                path.unlink(missing_ok=True)            # tracking done: the video isn't needed
            out.update(session_id=res["session_id"], frames=res.get("frames"),
                       outdir=res.get("outdir"), uploads=res.get("uploads", []),
                       tracked=now_iso())
            if not self.args.no_summary and res.get("outdir"):
                out["summary"] = self.summarize(name, Path(res["outdir"]), log_path)
            out.update(verify_on_drive(name, res["session_id"], Path(res["outdir"]),
                                       res.get("uploads", []), self.log))
            if out["status"] == "done":
                if log_path.is_file():
                    drive_upload(log_path, f"outputs/{res['session_id']}/track_log.txt", self.log)
                remove_outdir(res.get("outdir"))
            return out

        why = ("killed by the system (out of memory?)" if rc in (-9, 137)
               else f"exit code {rc}" + (f": {res.get('error')}" if res and res.get("error") else ""))
        self.log(f"  FAILED {name} after {fmt_h(elapsed)} — {why}  (log: {log_path})")
        if src_kind != "local_dir":
            path.unlink(missing_ok=True)
        remove_outdir((res or {}).get("outdir"))
        out.update(status="failed", error=why, count_attempt=True)
        return out

    def summarize(self, name: str, outdir: Path, log_path: Path) -> str:
        """Run summarize_session.py on the local outputs before they are
        deleted, and upload its summary/ folder. Never fails the video: a
        session whose summary failed is redone later with
        `summarize_session.py --from-drive all`. Returns 'ok' or 'failed: ...'."""
        cmd = [sys.executable, str(SCRIPTS_DIR / "summarize_session.py"), str(outdir), "--upload"]
        if self.args.params:
            cmd += ["--params", self.args.params]
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {now_iso()} summary: {' '.join(cmd)}\n")
            lf.flush()
            proc = subprocess.Popen(cmd, cwd=str(SCRIPTS_DIR), stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(os.environ, PYTHONUNBUFFERED="1"),
                                    start_new_session=True)
            _register(proc)
            try:
                rc = proc.wait(timeout=SUMMARY_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = "timeout"
            finally:
                _unregister(proc)
        if rc == 0:
            self.log(f"  {name}: summary written and uploaded in {fmt_h(time.time() - t0)}")
            return "ok"
        why = ("killed (out of memory?)" if rc in (-9, 137) else
               "timed out" if rc == "timeout" else f"exit code {rc}")
        self.log(f"  {name}: summary FAILED ({why}) — tracking is unaffected; redo it later with "
                 f"summarize_session.py --from-drive all  (log: {log_path})")
        return f"failed: {why}"

    # ── applying results (main thread) ────────────────────────────────────────

    def apply(self, name: str, out: dict) -> None:
        v = self.state.videos[name]
        status = out["status"]
        if out.get("count_attempt"):
            v["attempts"] += 1
        for k in ("log", "processing_s", "session_id", "frames", "outdir", "uploads", "tracked",
                  "summary", "retry_after", "download_failures"):
            if k in out:
                v[k] = out[k]
        if "retry_after" not in out:
            v.pop("retry_after", None)
            v.pop("download_failures", None)
        v["status"] = status
        v["finished"] = now_iso()
        if self.board is not None and self.coordinated(v["source"]) and status != "upload_pending":
            sid = v.get("session_id") or self.sid(name)
            if status == "done":
                snap = self.board.snapshot(max_age=None)
                by = (snap or {}).get("done", {}).get(sid)
                if by and by != self.board.me:
                    self.log(f"  WARNING {name}: {by} also tracked this video (this machine had "
                             f"lost its claim — no heartbeat for {STALE_AFTER_S // 3600} h?); "
                             f"outputs/{sid}/ on Drive now holds this machine's copy")
                if not self.board.mark_done(sid, name):
                    self.log(f"  {name}: done marker not written — another machine may re-track "
                             f"it; it is retried at the next start")
            self.board.release("videos", sid)
        if status == "done":
            v.pop("error", None)
            n = len(out.get("verified", {}))
            self.log(f"  ✓ {name} verified on Drive ({n} files, "
                     f"{fmt_gb(sum(out.get('verified', {}).values()))}); local copies removed")
        else:
            v["error"] = out.get("error", "")
        self.state.save()

        # processing_log.csv: the runner is its only writer while videos run in
        # parallel (track_and_dump.py --runner_logs), so no rows are lost
        res = out.get("result") or {}
        if "rc" in out and status in ("done", "upload_pending", "failed"):
            dmod.stage_processing_row(
                res.get("session_id") or v.get("session_id", ""), name,
                "ok" if status in ("done", "upload_pending") else "error",
                int(res.get("frames") or 0), float(res.get("duration_s") or out.get("processing_s") or 0),
                v.get("error", "") if status == "failed" else "", self.params_sha)
        dmod.flush_processing_log()
        dmod._flush_upload_log()

    def pending_upload_items(self) -> list:
        return [(n, v["session_id"], v["outdir"], list(v.get("uploads", [])), v.get("log"))
                for n, v in self.state.videos.items() if v["status"] == "upload_pending"]

    def upload_retry_job(self, items: list) -> list:
        """Re-check videos waiting for Drive. Worker thread: returns
        [(name, updates)], stops at the first sign Drive is still down."""
        if items:
            self.log(f"Re-checking {len(items)} video(s) waiting for Drive")
        results = []
        for name, sid, outdir, uploads, log_file in items:
            if self.should_stop():
                break
            out = verify_on_drive(name, sid, Path(outdir), uploads, self.log, patient=False)
            if out["status"] == "done":
                if log_file and Path(log_file).is_file():
                    drive_upload(Path(log_file), f"outputs/{sid}/track_log.txt", self.log)
                remove_outdir(outdir)
            results.append((name, out))
            if out.get("unreachable"):
                break
        return results

    def retry_upload_pending(self) -> None:
        for name, out in self.upload_retry_job(self.pending_upload_items()):
            self.apply(name, out)

    def finalize_sources(self, keys: list[str], running: set) -> None:
        S = self.state.sources
        for key in keys:
            src = S[key]
            if "members" not in src or src["status"] in ("done", "done_with_failures"):
                continue
            own = self.own_videos(key)
            if any(n in running or self.eligible(v) or v.get("retry_after", 0) > time.time()
                   for n, v in own):
                continue
            if any(v["status"] == "upload_pending" for _, v in own):
                new = "awaiting_upload"
            else:
                new = ("done_with_failures" if any(v["status"] != "done" for _, v in own)
                       else "done")
            zp = self.zip_path(key) if src["kind"] == "drive_zip" else None
            if new == src["status"] and not (zp and zp.exists()):
                continue
            src["status"] = new
            if new != "awaiting_upload":
                src["finished"] = now_iso()
            if zp and zp.exists():
                zp.unlink()
                self.log(f"  {src['name']}: all videos tracked — deleted the downloaded zip")
            self.state.save()

    # ── scheduling (main thread) ──────────────────────────────────────────────

    def candidates(self, keys: list[str], running: set):
        """Eligible videos, in source order, whose zip is on disk."""
        for key in keys:
            src = self.state.sources[key]
            if "members" not in src or not self.zip_ready(key):
                continue
            for name, v in self.own_videos(key):
                if name not in running and self.eligible(v):
                    member = v["member"]
                    yield key, member, src["members"][member], name

    def next_video(self, keys: list[str], running: set):
        """First eligible video, ignoring the shared queue."""
        return next(self.candidates(keys, running), None)

    # ── shared queue (several machines) ───────────────────────────────────────

    def sid(self, name: str) -> str:
        if name not in self._sids:
            self._sids[name] = make_session_id(name)
        return self._sids[name]

    def coordinated(self, key: str) -> bool:
        return self.board is not None and self.state.sources[key]["kind"] == "drive_dir"

    def shared_ok(self, date: str) -> bool:
        share = getattr(self.args, "share_folders", None)
        if share is None:
            return False
        dates = expand_dates(share) if share else None
        return dates is None or date in dates

    def verdict(self, key: str, name: str, snap: dict) -> str:
        """For a coordinated video: 'mine' (take it, claims may be needed),
        'done' (finished elsewhere — local state updated), or why not."""
        sid, date = self.sid(name), self.state.sources[key]["name"]
        if sid in snap["done"]:
            v = self.state.videos[name]
            if v["status"] != "done":
                by = snap["done"][sid]
                v.update(status="done", session_id=sid, finished=now_iso(),
                         done_by=by if by != self.board.me else v.get("done_by"))
                v.pop("error", None)
                self.state.save()
                if by != self.board.me:
                    self.log(f"  {name}: already tracked by {by} — skipped")
            return "done"
        f_owner = Board.owner(snap["folders"].get(date), snap["alive"])
        if f_owner not in (None, self.board.me) and not self.shared_ok(date):
            return f"folder {date} belongs to {f_owner}"
        v_owner = Board.owner(snap["videos"].get(sid), snap["alive"])
        if v_owner not in (None, self.board.me):
            return f"being tracked by {v_owner}"
        return "mine"

    def next_video_for_me(self, keys: list[str], running: set):
        """The next video this machine may track, with its claims taken.
        Without a shared queue: simply the next eligible video."""
        for key, member, m, name in self.candidates(keys, running):
            if not self.coordinated(key):
                return key, member, m, name
            snap = self.board.snapshot()
            if snap is None:
                self.waiting("WAITING: Drive can't be listed, so the shared queue can't be "
                             "checked — no new video starts until it can")
                return None
            if self.verdict(key, name, snap) != "mine":
                continue
            date, sid = self.state.sources[key]["name"], self.sid(name)
            if Board.owner(snap["folders"].get(date), snap["alive"]) is None:
                if not self.board.claim("folders", date):
                    continue                       # someone took the folder first
                self.my_folders.add(date)
                self.log(f"  shared queue: this machine ({self.board.me}) now works in {date}")
            elif Board.owner(snap["folders"].get(date), snap["alive"]) == self.board.me:
                self.my_folders.add(date)
            if not self.board.claim("videos", sid):
                continue
            return key, member, m, name
        return None

    def work_left_for_me(self, keys: list[str]) -> tuple[bool, list[str]]:
        """(any eligible video this machine may still take, reasons the others
        are left to other machines). Takes no claims."""
        blocked = []
        for key, _member, _m, name in self.candidates(keys, set()):
            if not self.coordinated(key):
                return True, blocked
            snap = self.board.snapshot()
            if snap is None:
                return True, blocked                 # can't tell: keep waiting
            why = self.verdict(key, name, snap)
            if why == "mine":
                return True, blocked
            if why != "done":
                blocked.append(f"{name} ({why})")
        return False, blocked

    def release_finished_folders(self, keys: list[str], running: set) -> None:
        for key in keys:
            if not self.coordinated(key):
                continue
            date = self.state.sources[key]["name"]
            if date not in self.my_folders:
                continue
            busy = any(n in running or v["status"] == "upload_pending"
                       or v.get("retry_after", 0) > time.time()
                       for n, v in self.own_videos(key))
            if busy:
                continue
            snap = self.board.snapshot()
            if snap is None:
                continue
            if any(self.verdict(key, n, snap) == "mine"
                   for _k, _mb, _m, n in self.candidates([key], running)):
                continue
            self.board.release("folders", date)
            self.my_folders.discard(date)
            self.log(f"  shared queue: nothing left for this machine in {date} — folder released")

    def start_board(self) -> None:
        """Join the shared queue: refuse a second machine using the same name,
        start the heartbeat, publish done markers for videos finished here
        before the queue existed."""
        a = self.args
        machine = dmod.machine_name()
        info = {"host": os.uname().nodename, "staging": str(self.staging),
                "started": now_iso(), "dates": a.dates or "all",
                "share_folders": a.share_folders, "git": self.git_commit()}
        self.board = Board(machine, self.log, info)
        if self.board.snapshot(max_age=None) is None:
            raise SystemExit("Drive could not be listed — the shared queue needs Drive at start "
                             "(or run with --solo if this is the only machine tracking)")
        fp = pipeline_fingerprint()
        missing = [f"{k}: {v[8:]}" for k, v in fp.items() if isinstance(v, str) and v.startswith("MISSING")]
        if missing:
            raise SystemExit("model file(s) not found — copy them from the laptop:\n  "
                             + "\n  ".join(missing))
        ref = self.board.read("reference.json")
        if ref is None:
            self.board.put("reference.json", dict(fp, machine=machine, set=now_iso(),
                                                  git=info["git"]))
            self.log(f"  shared queue: model/settings reference set from this machine "
                     f"({', '.join(f'{k}={v}' for k, v in fp.items())})")
        else:
            diff = [f"{k}: here {fp[k]}, reference {ref.get(k)}" for k in fp if fp[k] != ref.get(k)]
            if diff:
                raise SystemExit(
                    "this machine's models or params.yaml differ from the reference that "
                    f"{ref.get('machine')} set on {ref.get('set')} — its outputs would not be "
                    "comparable:\n  " + "\n  ".join(diff) + "\nCopy the frozen files from "
                    f"{ref.get('machine')} (see FROZEN_v1.txt). Only if the pipeline was changed "
                    f"on purpose for ALL machines: delete {BOARD_DIR}/reference.json on Drive.")
        other = self.board.other_instance_alive()
        if other:
            raise SystemExit(
                f"another runner is already using the machine name {machine!r} "
                f"(host {other.get('host')}, staging {other.get('staging')}, last heartbeat "
                f"{other.get('last_beat')}). Give this one its own name with --machine NAME; "
                f"if that runner is really gone: python3 batch_runner.py release {machine}")
        if not self.board.beat():
            raise SystemExit("could not write the heartbeat to Drive")
        self.board.start_heartbeat()
        snap = self.board.snapshot(max_age=None)
        backfill = [(v["session_id"], n) for n, v in self.state.videos.items()
                    if v["status"] == "done" and v.get("session_id")
                    and v["session_id"] not in snap["done"]]
        if backfill:
            n = self.board.mark_done_many(backfill)
            self.log(f"  shared queue: published {n}/{len(backfill)} done marker(s) for videos "
                     f"tracked here earlier")
        alive = sorted(m for m in snap["alive"] if m != machine)
        self.log(f"  shared queue: this machine is {machine!r}; other live machines: "
                 f"{', '.join(alive) or 'none'}"
                 + (f"; sharing folders: {', '.join(a.share_folders) or 'all'}"
                    if a.share_folders is not None else ""))

    @staticmethod
    def git_commit() -> str:
        try:
            return subprocess.run(["git", "-C", str(SCRIPTS_DIR), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return ""

    def next_download(self, keys: list[str]):
        """First Drive zip that has work left (or is unopened) and isn't on disk."""
        on_disk = sum(1 for k in keys if self.state.sources[k]["kind"] == "drive_zip"
                      and self.zip_path(k).exists())
        if on_disk >= MAX_ZIPS_ON_DISK:
            return None
        for key in keys:
            src = self.state.sources[key]
            if src["kind"] != "drive_zip" or self.zip_ready(key):
                continue
            if src.get("retry_after", 0) > time.time():
                continue
            if "members" not in src or any(self.eligible(v) for _, v in self.own_videos(key)):
                return key
        return None

    def next_download_retry(self, keys: list[str]):
        """(time, name) of the soonest download that is waiting out a back-off
        after a failure, or None. While one exists the run doesn't end."""
        waits = []
        for key in keys:
            src = self.state.sources[key]
            if src["kind"] != "drive_zip" or self.zip_ready(key):
                continue
            if src.get("retry_after", 0) > time.time() and (
                    "members" not in src or any(self.eligible(v) for _, v in self.own_videos(key))):
                waits.append((src["retry_after"], src["name"]))
        return min(waits) if waits else None

    def waiting(self, msg: str | None) -> None:
        if msg and msg != self._waiting_msg:
            self.log(msg)
        self._waiting_msg = msg

    def run(self) -> int:
        if config.cli().track_and_dump.db_mode != "session":
            raise SystemExit("cli.yaml track_and_dump.db_mode must be 'session' for the batch "
                             "(each video its own tracks.db, no shared DB, no reconcile).")
        if self.stop_file.exists():
            raise SystemExit(f"{self.stop_file} exists — delete it to start.")
        if self.args.workers is not None:
            self.workers_file.write_text(f"{self.args.workers}\n")
        elif not self.workers_file.exists():
            self.workers_file.write_text("1\n")
        self._workers = -1
        rescan_s = self.args.rescan_minutes * 60 if self.args.drive_videos else 0
        self.refresh_sources()
        for v in self.state.videos.values():         # a crash/reboot mid-video
            if v["status"] == "running":
                v["status"] = "pending"
        for src in self.state.sources.values():      # a new run: fresh download retries
            src.pop("retry_after", None)
            src.pop("download_failures", None)
            if src["status"] in ("download_failed", "downloading"):
                src["status"] = "pending"
        for f in self.video_dir.iterdir():             # leftovers of an interrupted run
            f.unlink(missing_ok=True)
        for f in self.zips_dir.glob("*.part"):
            f.unlink(missing_ok=True)
        self.state.save()

        keys = self.selected_sources()
        if getattr(self.args, "drive_videos", None) and not self.args.solo:
            self.start_board()
        elif self.args.share_folders is not None:
            raise SystemExit("--share-folders needs the shared queue (run --drive-videos, "
                             "without --solo)")
        self.log(f"Run started: {len(keys)} source(s), staging {self.staging}, "
                 f"free {fmt_gb(free_bytes(self.staging))}"
                 + (f", host drive {self.host_path} free {fmt_gb(free_bytes(self.host_path))}"
                    if self.host_path else ""))
        self.retry_upload_pending()

        if rescan_s:
            self.log(f"Drive is checked for new videos every {self.args.rescan_minutes:g} min; "
                     f"to stop the runner: touch {self.stop_file}")

        pool = cf.ThreadPoolExecutor(max_workers=MAX_WORKERS + 2)
        running: dict = {}            # future -> video name
        sizes: dict = {}              # video name -> size (disk reservation)
        download = None               # (future, key)
        cancel_dl = threading.Event()
        last_upload_retry = time.time()
        last_progress = time.time()
        upload_retry = None           # future of a background re-check of upload_pending videos
        rescan = None                 # future of a background listing of the Drive videos
        last_rescan = time.time()
        rescan_failed = False
        try:
            while True:
                # 1. collect finished work
                for fut in [f for f in running if f.done()]:
                    name = running.pop(fut)
                    sizes.pop(name, None)
                    try:
                        out = fut.result()
                    except Exception as e:                 # a bug in the job itself
                        out = {"status": "failed", "error": f"runner error: {e}",
                               "count_attempt": True}
                        self.log(f"  {name}: runner error {e!r}")
                    self.apply(name, out)
                if upload_retry is not None and upload_retry.done():
                    try:
                        for name, out in upload_retry.result():
                            self.apply(name, out)
                    except Exception as e:
                        self.log(f"  upload re-check error: {e!r}")
                    upload_retry = None
                if rescan is not None and rescan.done():
                    fut, rescan = rescan, None
                    last_rescan = time.time()
                    try:
                        listing = fut.result()
                    except Exception as e:
                        if not rescan_failed and not self.should_stop():
                            self.log(f"WARNING: Drive check failed ({e}) — tried again every "
                                     f"{self.args.rescan_minutes:g} min")
                        rescan_failed = True
                    else:
                        if rescan_failed:
                            self.log("Drive check works again")
                        rescan_failed = False
                        self.apply_rescan(listing)
                        keys = self.selected_sources()
                if download and download[0].done():
                    fut, key = download
                    download = None
                    ok = False
                    try:
                        ok = fut.result()
                    except Exception as e:
                        self.log(f"  download error: {e!r}")
                    src = self.state.sources[key]
                    if ok and self.open_zip(key):
                        src.pop("download_failures", None)
                        src.pop("retry_after", None)
                    elif not cancel_dl.is_set():
                        # Never give up: back off (15 min, 30 min, ... ≤ 1 h) and keep
                        # tracking whatever is already on disk in the meantime.
                        n = src.get("download_failures", 0) + 1
                        delay = min(DOWNLOAD_BACKOFF_S * 2 ** (n - 1), DOWNLOAD_BACKOFF_MAX_S)
                        src.update(download_failures=n, retry_after=time.time() + delay,
                                   status="pending")
                        self.log(f"  {src['name']}: download failed ({n} time(s)) — next try at "
                                 f"{datetime.fromtimestamp(src['retry_after']):%H:%M}")
                    else:
                        src["status"] = "pending"
                    self.state.save()

                dl_key = download[1] if download else None
                for key in keys:
                    src = self.state.sources[key]
                    if "members" not in src and key != dl_key and self.zip_ready(key):
                        if not self.open_zip(key) and src["kind"] == "local_zip":
                            src["status"] = "unreadable"
                            src["members"] = {}
                            self.state.save()

                self.finalize_sources(keys, set(running.values()))
                if self.board is not None:
                    self.board.running = sorted(running.values())
                    self.release_finished_folders(keys, set(running.values()))

                # 2. stopping
                if self.should_stop():
                    if not cancel_dl.is_set():
                        cancel_dl.set()
                        _cancel_downloads()
                    if not running and download is None and upload_retry is None:
                        break
                    self.waiting("Stopping: waiting for the running video(s) to finish"
                                 if not _stop["now"] else "Stopping: waiting for the trackers to exit")
                    time.sleep(2)
                    continue

                # 3. start videos while slots are free
                target = self.target_workers()
                reserved = int(sum(sizes.values()) * OUTPUT_FACTOR)
                while len(running) < target:
                    nxt = self.next_video_for_me(keys, set(running.values()))
                    if nxt is None:
                        break
                    key, member, m, name = nxt
                    src_kind = self.state.sources[key]["kind"]
                    need = (int(m["size"] * (1 + OUTPUT_FACTOR)) if src_kind != "local_dir"
                            else int(m["size"] * OUTPUT_FACTOR)) + reserved
                    ok, why = self.disk_ok(need)
                    if not ok:
                        self.waiting(f"WAITING for disk space before tracking {name}: {why}")
                        break
                    v = self.state.videos[name]
                    attempt = v["attempts"] + 1
                    v.update(status="running", started=now_iso())
                    self.state.save()
                    done = sum(x["status"] == "done" for x in self.state.videos.values())
                    self.log(f"▶ {name}  ({fmt_gb(m['size'])}, attempt {attempt}/"
                             f"{self.args.max_attempts}, {done}/{len(self.state.videos)} done, "
                             f"{len(running) + 1}/{target} worker(s) busy)")
                    fut = pool.submit(self.video_job, key, member, m, name, attempt)
                    running[fut] = name
                    sizes[name] = m["size"]
                    reserved = int(sum(sizes.values()) * OUTPUT_FACTOR)
                    self._waiting_msg = None

                # 4. download the next zip (also while the current zip's last videos run)
                if download is None and not cancel_dl.is_set() \
                        and self.next_video(keys, set(running.values())) is None:
                    key = self.next_download(keys)
                    if key is not None:
                        size = self.state.sources[key]["size"]
                        ok, why = self.disk_ok(size + reserved)
                        if ok:
                            self.state.sources[key]["status"] = "downloading"
                            self.state.save()
                            download = (pool.submit(drive_download, self.state.sources[key]["ref"],
                                                    self.zip_path(key), size, self.log, cancel_dl),
                                        key)
                        else:
                            self.waiting(f"WAITING for disk space before downloading "
                                         f"{self.state.sources[key]['name']}: {why}")

                # 5. progress of the running videos (console only, not the run log)
                every = self.args.progress_every
                if every > 0 and running and time.time() - last_progress >= every:
                    last_progress = time.time()
                    stamp = f"{datetime.now():%H:%M:%S}"
                    for name in sorted(running.values()):
                        prog = tracker_progress(self.logs_dir / f"{Path(name).stem}.log")
                        print(f"{stamp} [progress] {name}: {prog or '…'}", flush=True)

                # 6. videos whose outputs couldn't be verified on Drive yet: re-check
                #    every UPLOAD_RETRY_EVERY_S (also frees the disk their outputs hold)
                if upload_retry is None and time.time() - last_upload_retry >= UPLOAD_RETRY_EVERY_S:
                    items = self.pending_upload_items()
                    last_upload_retry = time.time()
                    if items:
                        upload_retry = pool.submit(self.upload_retry_job, items)

                #    and look for new videos on Drive
                if rescan_s and rescan is None and time.time() - last_rescan >= rescan_s:
                    rescan = pool.submit(drive_list_videos, self.args.drive_videos)

                # 7. finished? paused? waiting for Drive?
                if not running and download is None and upload_retry is None:
                    left, blocked = self.work_left_for_me(keys)
                    if not left and self.next_download(keys) is None:
                        retry = self.next_download_retry(keys) or self.next_video_retry(keys)
                        if retry is None and rescan_s:
                            self.waiting("Nothing left to track"
                                         + (f" for this machine ({len(blocked)} video(s) left to "
                                            f"other machines)" if blocked else "")
                                         + " — waiting for new videos on Drive")
                        elif retry is None:
                            if blocked:
                                self.log(f"Nothing left for this machine; {len(blocked)} video(s) "
                                         f"are left to other machines — run with --share-folders "
                                         f"to help with them:")
                                for b in blocked[:20]:
                                    self.log(f"    {b}")
                            break
                        else:
                            self.waiting(f"Waiting for Drive: next download try of {retry[1]} at "
                                         f"{datetime.fromtimestamp(retry[0]):%H:%M}")
                    if target == 0:
                        self.waiting(f"Paused (WORKERS=0) — waiting; "
                                     f"echo 2 > {self.workers_file} to continue")

                waitables = (list(running) + ([download[0]] if download else [])
                             + ([upload_retry] if upload_retry is not None else [])
                             + ([rescan] if rescan is not None else []))
                if waitables:
                    cf.wait(waitables, timeout=min(POLL_S, max(every, 1)) if every > 0 else POLL_S,
                            return_when=cf.FIRST_COMPLETED)
                else:
                    time.sleep(POLL_S if not _stop["now"] else 1)
        finally:
            pool.shutdown(wait=True)
            if self.board is not None and self.should_stop():
                self.board.leave()

        # Everything is tracked; outputs still waiting for Drive are retried for
        # up to --upload-wait-hours before this run gives up (the next run
        # retries them again — their local copies are kept until verified).
        if not self.should_stop():
            t_end = time.time() + self.args.upload_wait_hours * 3600
            while not self.should_stop():
                self.retry_upload_pending()
                pend = [n for n, v in self.state.videos.items() if v["status"] == "upload_pending"]
                if not pend or time.time() > t_end:
                    if pend:
                        self.log(f"{len(pend)} video(s) still not verified on Drive after "
                                 f"{self.args.upload_wait_hours:g} h — run again later to retry")
                    break
                self.waiting(f"All tracked; {len(pend)} video(s) waiting for Drive — retrying "
                             f"every {UPLOAD_RETRY_EVERY_S // 60} min")
                for _ in range(max(1, UPLOAD_RETRY_EVERY_S // 5)):
                    if self.should_stop():
                        break
                    time.sleep(5)
            self.finalize_sources(keys, set())
            if self.board is not None:
                self.board.leave()
        if self.stop_file.exists():
            self.log(f"Stopped by {self.stop_file} — delete it, then run the same command to continue.")
        elif _stop["now"]:
            self.log("Stopped by Ctrl+C — run the same command to continue.")
        else:
            self.log("Run finished.")
        self.print_status()
        return 130 if _stop["now"] else 0

    # ── status ────────────────────────────────────────────────────────────────

    def print_status(self) -> None:
        S, V = self.state.sources, self.state.videos
        by = {}
        for v in V.values():
            by[v["status"]] = by.get(v["status"], 0) + 1
        done = [v for v in V.values() if v["status"] == "done"]
        done_bytes = sum(v["size"] for v in done)
        done_s = sum(v.get("processing_s", 0) for v in done)
        frames = sum(v.get("frames") or 0 for v in done)
        use_dirs = any(s["kind"] == "drive_dir" for s in S.values())
        unknown_zip_bytes = sum(s.get("size", 0) for s in S.values()
                                if "members" not in s and s["status"] != "done"
                                and not (use_dirs and s["kind"] == "drive_zip"))
        left_bytes = sum(v["size"] for v in V.values() if v["status"] != "done") + unknown_zip_bytes
        try:
            workers = self.workers_file.read_text().strip()
        except FileNotFoundError:
            workers = "1 (default)"
        print()
        print("─" * 76)
        print(f"  Sources: {len(S)}   Videos known: {len(V)}  "
              + "  ".join(f"{k}={n}" for k, n in sorted(by.items()))
              + f"   WORKERS={workers}")
        for k in sorted(S, key=lambda k: S[k]["name"]):
            s = S[k]
            vs = [v for v in V.values() if v["source"] == k]
            nd = sum(v["status"] == "done" for v in vs)
            members = f"{nd}/{len(vs)} videos done" if "members" in s else "not opened yet"
            print(f"    {s['name']:<28} {s['status']:<19} {fmt_gb(s.get('size')):>10}  {members}")
        running = [(n, v) for n, v in V.items() if v["status"] == "running"]
        for n, v in running:
            prog = tracker_progress(self.logs_dir / f"{Path(n).stem}.log")
            print(f"  ▶ running: {n}  (since {v.get('started', '?')})\n"
                  f"      {prog or '…'}")
        print(f"  Done: {len(done)} videos, {frames / 25 / 3600:,.1f} h of video "
              f"(at 25 fps), {fmt_h(done_s)} of tracking time")
        if done_bytes and done_s:
            per_byte = done_s / done_bytes             # per worker
            try:
                w = max(1, int(workers.split()[0]))
            except ValueError:
                w = 1
            print(f"  Remaining: {fmt_gb(left_bytes)} of video → ~{fmt_h(left_bytes * per_byte / w)} "
                  f"with {w} worker(s) at the speed so far")
        waits = [(n, v) for n, v in V.items() if v.get("retry_after", 0) > time.time()]
        if waits:
            print(f"  Waiting to re-download: " + ", ".join(
                f"{n} at {datetime.fromtimestamp(v['retry_after']):%H:%M}" for n, v in waits))
        bad = [(n, v) for n, v in V.items() if v["status"] in ("failed", "upload_pending")]
        if bad:
            print("  Needs attention:")
            for n, v in bad:
                print(f"    {n}  [{v['status']}, {v['attempts']} attempt(s)]  {v.get('error', '')}")
                if v.get("log"):
                    print(f"      log: {v['log']}")
        print(f"  Disk free: staging {fmt_gb(free_bytes(self.staging))}"
              + (f", host {self.host_path} {fmt_gb(free_bytes(self.host_path))}"
                 if self.host_path else ""))
        if self.stop_file.exists():
            print(f"  STOP file present: {self.stop_file}")
        print("─" * 76)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _handle_sigint(sig, frame):
    if not _stop["now"]:
        _stop["now"] = True
        print("\n[batch] Ctrl+C — stopping the running video(s) (they will be redone) and "
              "saving state...", flush=True)
    with _procs_lock:
        procs = list(_procs)
    for proc in procs:                     # children run in their own sessions: forward
        if proc.poll() is None:
            try:
                proc.send_signal(signal.SIGINT)
            except Exception:
                pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging", default="~/thesis_workspace/batch",
                    help="working folder: downloaded zips, extracted videos, state.json, logs "
                         "(default ~/thesis_workspace/batch)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "plan"):
        p = sub.add_parser(name)
        p.add_argument("--drive-folder", default="raw_data",
                       help="Drive folder (inside drive_folder) searched recursively for .zip "
                            "(default raw_data)")
        p.add_argument("--no-drive-zips", action="store_true",
                       help="ignore the Drive zips; only --local-zip / --local-videos")
        p.add_argument("--local-zip", action="append", metavar="ZIP",
                       help="a zip already on this machine (never deleted); repeatable")
        p.add_argument("--local-videos", action="append", metavar="DIR",
                       help="a folder of loose videos (never deleted); repeatable")
        p.add_argument("--drive-videos", nargs="?", const="raw_data/videos", default=None,
                       metavar="FOLDER",
                       help="track the loose videos in FOLDER/<YYYY-MM-DD>/ on Drive (written by "
                            "organize_videos.py; default folder raw_data/videos), downloading "
                            "one video at a time; the Drive zips are not used")
        p.add_argument("--dates", nargs="+", metavar="DATE",
                       help="with --drive-videos: only these date folders, e.g. 2026-07-11 "
                            "or a range 2026-07-11..2026-07-30")
        p.add_argument("--machine", default=None, metavar="NAME",
                       help="this machine's name in the shared queue and the logs (default: "
                            "$THESIS_MACHINE, else the host name). Give one on Colab/Kaggle, "
                            "whose host names change every session")
        p.add_argument("--only", action="append", metavar="NAME",
                       help="process only these sources (zip file name, e.g. 20260723.zip, "
                            "or folder path); repeatable")
        if name == "run":
            p.add_argument("--workers", type=int, default=None,
                           help=f"videos tracked at the same time (0-{MAX_WORKERS}); written to "
                                f"<staging>/WORKERS, which can be changed while it runs. "
                                f"Default: keep the file's value, or 1")
            p.add_argument("--params", default=None, help="passed to track_and_dump.py")
            p.add_argument("--max-attempts", type=int, default=2,
                           help="tries per video before it is left as failed (default 2)")
            p.add_argument("--min-free-gb", type=float, default=25.0,
                           help="free space always kept on top of what a step needs (default 25)")
            p.add_argument("--host-path", default="/mnt/d",
                           help="Windows drive holding WSL's virtual disk; its free space is "
                                "checked too (default /mnt/d; ignored if absent)")
            p.add_argument("--upload-wait-hours", type=float, default=12.0,
                           help="once everything is tracked, keep retrying outputs that are "
                                "not on Drive yet for this long (default 12)")
            p.add_argument("--progress-every", type=int, default=60, metavar="SECONDS",
                           help="print each running video's progress this often "
                                "(default 60; 0 = off)")
            p.add_argument("--rescan-minutes", type=float, default=15.0, metavar="MIN",
                           help="with --drive-videos: look for new videos on Drive this often, "
                                "and keep waiting for more when everything is tracked "
                                "(default 15; 0 = list once at start and exit when done)")
            p.add_argument("--no-summary", action="store_true",
                           help="don't run summarize_session.py on each video's outputs "
                                "before they are deleted")
            p.add_argument("--share-folders", nargs="*", default=None, metavar="DATE",
                           help="override: also take videos in date folders that another live "
                                "machine owns (never a video it is tracking). Alone: every "
                                "selected date; with dates (e.g. 2026-07-12 or a range): only those")
            p.add_argument("--solo", action="store_true",
                           help="don't use the shared queue on Drive (only when no other machine "
                                "is tracking)")
            p.add_argument("--tracker-cmd", default=None, help=argparse.SUPPRESS)
    p = sub.add_parser("status")
    p.add_argument("--machine", default=None)
    p = sub.add_parser("board", help="who works where (the shared queue on Drive)")
    p.add_argument("--machine", default=None)
    p = sub.add_parser("release", help="drop every claim of a machine that is gone "
                                       "(e.g. a Colab session that was cut off)")
    p.add_argument("machine_name")
    p = sub.add_parser("retry")
    p.add_argument("video", help="video file name, or 'all' for every failed video")
    args = ap.parse_args()

    if getattr(args, "rescan_minutes", 0) < 0:
        ap.error("--rescan-minutes must be 0 or more")
    if getattr(args, "machine", None):
        os.environ["THESIS_MACHINE"] = args.machine    # read by drive_manager + child processes
    config.init(getattr(args, "params", None))
    runner = Runner(args)

    lock = open(runner.staging / "runner.lock", "w")
    if args.cmd in ("run", "retry"):
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another batch_runner is already running on this staging folder")

    if args.cmd == "status":
        runner.print_status()
        print_board(runner.log)
        return
    if args.cmd == "board":
        print_board(runner.log)
        return
    if args.cmd == "release":
        n = release_machine(args.machine_name, runner.log)
        runner.log(f"released {n} claim(s) of {args.machine_name} and removed its heartbeat")
        return
    if args.cmd == "retry":
        V = runner.state.videos
        names = [n for n, v in V.items() if v["status"] == "failed"] if args.video == "all" \
            else [args.video]
        for n in names:
            if n not in V:
                raise SystemExit(f"unknown video {n!r}")
            V[n].update(status="pending", attempts=0)
            V[n].pop("error", None)
            src = runner.state.sources.get(V[n]["source"])
            if src and src["status"] in ("done", "done_with_failures"):
                src["status"] = "open"
        runner.state.save()
        print(f"[batch] {len(names)} video(s) set back to pending: {names}")
        return
    if args.cmd == "plan":
        runner.refresh_sources()
        keys = runner.selected_sources()
        S = runner.state.sources
        print(f"{len(keys)} source(s), {fmt_gb(sum(S[k].get('size', 0) for k in keys))}:")
        for k in keys:
            print(f"  {S[k]['name']:<28} {S[k]['kind']:<10} {fmt_gb(S[k].get('size')):>10}  "
                  f"{S[k]['status']}")
        runner.print_status()
        return

    signal.signal(signal.SIGINT, _handle_sigint)     # replaces drive_manager's handler
    signal.signal(signal.SIGTERM, _handle_sigint)
    sys.exit(runner.run())


if __name__ == "__main__":
    main()
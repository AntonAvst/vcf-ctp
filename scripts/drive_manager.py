#!/usr/bin/env python3
"""
drive_manager.py — Google Drive I/O abstraction layer for vcf-ctp.

Drive is the single source of truth for all data.
Local (data/) is a write buffer for the current session only.

All scripts call this module instead of touching paths directly.

Usage (library mode — imported by other scripts):
    from drive_manager import DriveManager
    dm = DriveManager()
    dm.pull_db()                                         # pull DB from Drive before writing
    dm.get_db_path()                                     # → local path to calving_project.db
    dm.write_file(local_path, drive_dest, caller=__file__)
    dm.get_video_path("/path/to/local/video.mp4")        # pass-through, validates existence
    dm.get_kinetics_path()                               # → local path to kinetics CSV
    dm.find_collar_files(start_dt, end_dt, 'kinetic')   # → local day caches of the files overlapping the window
    dm.load_collar_data(start_dt, end_dt, 'kinetic')    # → that window's rows from every matching file
    dm.get_gallery_path("day")                           # → local path to gallery_day.npy
    dm.get_parquet_path(session_id, "embeds")            # → local path to embeds.parquet
    dm.get_session_dir(session_id)                       # → local output dir for session
    dm.check_flag("db")                                  # raises DriveNotSyncedError if dirty
    dm.mark_dirty("db", session_id, caller=__file__)
    dm.mark_clean("db")

Usage (CLI mode — run directly from terminal):
    python3 drive_manager.py status
    python3 drive_manager.py retry-buffer
    python3 drive_manager.py pull-db
    python3 drive_manager.py list-sessions
    python3 drive_manager.py upload-kinetics /path/to/collar_data/
    python3 drive_manager.py upload-behavior /path/to/collar_data/
    python3 drive_manager.py upload-ledger   calving_ledger.csv
    python3 drive_manager.py clear-flag db|parquet|gallery

Bypass flag (for scripts that read Drive data):
    All get_*() calls accept bypass=True to skip the dirty-flag check.
    Also exposed as --bypass_upload_check on scripts that call them.

Requirements: rclone configured with remote named "thesis_google_drive"
"""

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import re
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

# ─────────────────────────────────────────────────────────────────────────────
# Graceful stop (Ctrl+C)
# ─────────────────────────────────────────────────────────────────────────────

_STOP = False   # set to True by SIGINT handler; checked at loop boundaries

def _handle_sigint(sig, frame):
    global _STOP
    if not _STOP:
        _STOP = True
        print("\n[drive_manager] Ctrl+C received — finishing current file then cleaning up...",
              flush=True)

signal.signal(signal.SIGINT, _handle_sigint)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration — config/cli.yaml → storage:  (edit there, not here)
#   rclone_remote  from `rclone listremotes`
#   drive_folder   Drive root folder under that remote
#   collar_folder  collar CSV folder, relative to drive_folder
#   local_root     local write buffer
#   buffer_dir     local-only buffer/flags/logs, never uploaded
#   max_attempts   upload attempts per file (across sessions) before 'abandoned'
#   backoff_base   in-session retry waits: base^(2·attempt) s → 2s, 8s, 32s
# Read once at import (cli.yaml has a fixed location, so no CLI flag can
# change it — every importer sees the same storage).
# ─────────────────────────────────────────────────────────────────────────────

import config as _config
_STORAGE = _config.cli().storage

RCLONE_REMOTE = _STORAGE.rclone_remote
DRIVE_ROOT    = f"{RCLONE_REMOTE}:{_STORAGE.drive_folder}"
LOCAL_ROOT    = Path(_STORAGE.local_root).expanduser()
BUFFER_DIR    = Path(_STORAGE.buffer_dir).expanduser()
MAX_ATTEMPTS  = _STORAGE.max_attempts
BACKOFF_BASE  = _STORAGE.backoff_base

# ─────────────────────────────────────────────────────────────────────────────
# Internal paths (derived from constants above — don't edit)
# ─────────────────────────────────────────────────────────────────────────────

PENDING_DIR         = BUFFER_DIR / "pending"
FAILURES_LOG        = BUFFER_DIR / "upload_failures.log"
BYPASS_LOG          = BUFFER_DIR / "bypass_warnings.log"
# Machine-wide logs on Drive: one file per machine (upload_log_<machine>.csv,
# processing_log_<machine>.csv), because a merge (pull → append → push) is only
# locked against other processes on the SAME machine — two machines merging
# into one shared file at the same moment would drop each other's rows.
# The old single files (upload_log.csv, processing_log.csv) are left as they
# are; readers combine them with the per-machine ones.
DRIVE_UPLOAD_LOG_LEGACY = "upload_log.csv"


def machine_name() -> str:
    """This machine's name for the shared logs and the batch queue: the
    THESIS_MACHINE environment variable if set (batch_runner.py --machine sets
    it; needed on Colab/Kaggle, whose host names change every session), else
    the host name. Letters, digits, '-' and '_' only."""
    import socket
    raw = os.environ.get("THESIS_MACHINE") or socket.gethostname() or "unknown"
    name = re.sub(r"[^A-Za-z0-9_-]+", "-", raw)
    return re.sub(r"_{2,}", "_", name).strip("-_") or "unknown"   # '__' separates names on Drive


def drive_upload_log() -> str:
    return f"upload_log_{machine_name()}.csv"


LOCAL_UPLOAD_LOG    = BUFFER_DIR / "upload_log_staging.csv"  # local append-only staging
UPLOAD_LOG_HEADER   = "timestamp,caller,filename,drive_dest,size_bytes,status,attempt_number"

# processing_log.csv — one row per processed video (track_and_dump.py, or
# batch_runner.py when it runs several videos in parallel)
DRIVE_PROCESSING_LOG_LEGACY = "processing_log.csv"


def drive_processing_log() -> str:
    return f"processing_log_{machine_name()}.csv"


LOCAL_PROCESSING_STAGING = BUFFER_DIR / "_batch_log_staging.csv"
PROCESSING_LOG_HEADER   = ("timestamp,session_id,filename,status,"
                           "frames,duration_s,fps_processed,error,params_hash")

# Sync-status flag files
_FLAG_FILES = {
    "db":      BUFFER_DIR / "db_sync_status.json",
    "parquet": BUFFER_DIR / "parquet_sync_status.json",
    "gallery": BUFFER_DIR / "gallery_sync_status.json",
}

# Drive path constants
DRIVE_DB_PATH        = "calving_project.db"
DRIVE_GALLERY_PREFIX = "reid_gallery"
DRIVE_COLLAR_PREFIX  = _STORAGE.collar_folder.strip("/")   # cli.yaml storage.collar_folder

# Collar CSVs are kept on Drive exactly as the farm exports them:
#   <kind>_data_<farm>_<YYYYMMDD>_<HHMM>-<HHMM>.csv   one day, clock range, both ends inclusive
#   <kind>_data_<farm>_<YYYYMMDD>_<YYYYMMDD>.csv      date range, both dates inclusive
# Discovery reads only the name (kind + time window); the columns are checked
# when a file is loaded or uploaded.
COLLAR_KINDS = ("kinetic", "behavior")
_COLLAR_REQUIRED_COLS = {
    "kinetic":  ("KineticsCountX", "KineticsCountY", "KineticsCountZ", "KineticsCountR"),
    "behavior": ("f_1_2", "f_2_3", "v"),
}
_COLLAR_NAME_RE = re.compile(
    r"^(kinetic|behavior)_data_([^_]+)_(\d{8})_(?:(\d{4})-(\d{4})|(\d{8}))\.csv$")
COLLAR_NAME_FORMATS = ("<kind>_data_<farm>_<YYYYMMDD>_<HHMM>-<HHMM>.csv",
                       "<kind>_data_<farm>_<YYYYMMDD>_<YYYYMMDD>.csv")
# Rows this far either side of the requested window are loaded too: the
# matcher's first collar window starts at the sample BEFORE the session, and
# the Sensor Sequencer needs the kinetic reading before its first bin.
COLLAR_LOAD_PAD = timedelta(minutes=30)
DRIVE_OUTPUTS_PREFIX = "outputs"
DRIVE_MODELS_PREFIX  = "models"

# Local path constants
LOCAL_DB_PATH        = LOCAL_ROOT / "calving_project.db"
LOCAL_GALLERY_DIR    = LOCAL_ROOT / "reid_gallery"
LOCAL_COLLAR_DIR     = LOCAL_ROOT / "collar_data"
LOCAL_OUTPUTS_DIR    = LOCAL_ROOT / "outputs"


# ─────────────────────────────────────────────────────────────────────────────
# Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class DriveNotSyncedError(RuntimeError):
    """Raised when a script tries to read from Drive while local data is unsynced."""
    pass


class DriveUnavailableError(RuntimeError):
    """Raised when rclone cannot reach Google Drive."""
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Logging helpers
# ─────────────────────────────────────────────────────────────────────────────

def _log(msg: str) -> None:
    print(f"[drive_manager] {msg}", flush=True)


def _log_failure(caller: str, dest: str, size_bytes: int, error: str) -> None:
    """Append one line to the local failure log."""
    BUFFER_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    size_mb = size_bytes / 1e6 if size_bytes else 0
    line = (f"[{ts}] FAILED  size={size_mb:.2f}MB  caller={caller}  "
            f"dest={dest}  error={error}\n")
    with open(FAILURES_LOG, "a") as f:
        f.write(line)


def _log_bypass(caller: str, flag: str) -> None:
    """Append one line to the local bypass warnings log."""
    BUFFER_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] BYPASS  flag={flag}  caller={caller}\n"
    with open(BYPASS_LOG, "a") as f:
        f.write(line)


# ── Staged CSV logs (upload_log.csv, processing_log.csv) ─────────────────────
# Rows are appended to a local staging file and merged into the Drive copy in
# one round-trip (pull → append → push). Several processes may run at once
# (batch_runner.py --workers), so:
#   - staging appends / reads are serialised with a lock file,
#   - a whole merge holds a second lock, so two merges never interleave
#     (each would otherwise push a copy missing the other's rows),
#   - the Drive copy is only rewritten after it was actually read: a failed
#     pull that isn't "not found" aborts the merge (it used to fall through
#     and replace the whole Drive log with just the new rows),
#   - rows are put back in staging if the merge fails, for the next one.

@contextmanager
def _file_lock(name: str):
    BUFFER_DIR.mkdir(parents=True, exist_ok=True)
    with open(BUFFER_DIR / name, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _append_staged(staging: Path, header: str, row: str) -> None:
    with _file_lock(".staging.lock"):
        header_needed = not staging.exists() or staging.stat().st_size == 0
        with open(staging, "a", encoding="utf-8") as f:
            if header_needed:
                f.write(header + "\n")
            f.write(row.rstrip("\n") + "\n")


def _merge_staged_into_drive(staging: Path, drive_rel: str, header: str, label: str,
                             upgrade=None) -> None:
    with _file_lock(".drive_log_merge.lock"):
        with _file_lock(".staging.lock"):
            if not staging.exists() or staging.stat().st_size == 0:
                return
            lines = [l for l in staging.read_text(encoding="utf-8").splitlines()
                     if l and not l.startswith("timestamp,")]
            staging.write_text("")
        if not lines:
            return
        work = BUFFER_DIR / f"_{Path(drive_rel).stem}_full.csv"
        ok = False
        try:
            work.unlink(missing_ok=True)
            got, not_found = _rclone_download(_drive_path(drive_rel), work, timeout=60)
            if not got and not not_found:
                raise RuntimeError("could not read the Drive copy — not rewriting it")
            if not got:
                work.write_text(header + "\n", encoding="utf-8")
            elif upgrade is not None:
                upgrade(work)
            with open(work, "a", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            r = subprocess.run(["rclone", "copyto", str(work), _drive_path(drive_rel)],
                               capture_output=True, text=True, timeout=120)
            if r.returncode != 0:
                raise RuntimeError(f"push failed: {(r.stderr or '').strip()[-200:]}")
            ok = True
            _log(f"{label} synced to Drive ({len(lines)} new row(s))")
        except Exception as e:
            _log(f"{label} sync failed (non-fatal; {len(lines)} row(s) kept for the next sync): {e}")
        finally:
            if not ok:
                with _file_lock(".staging.lock"):
                    later = (staging.read_text(encoding="utf-8").splitlines()
                             if staging.exists() else [])
                    later = [l for l in later if l and not l.startswith("timestamp,")]
                    staging.write_text(header + "\n" + "\n".join(lines + later) + "\n",
                                       encoding="utf-8")


def _log_upload_success(caller: str, filename: str, drive_dest: str,
                         size_bytes: int, attempt: int) -> None:
    """
    Append one row to the local staging file (upload_log_staging.csv).
    Never touches Drive directly — call _flush_upload_log() once at end of
    a batch (or after a single upload) to push the staged rows to Drive.
    """
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    _append_staged(LOCAL_UPLOAD_LOG, UPLOAD_LOG_HEADER,
                   f"{ts},{caller},{filename},{drive_dest},{size_bytes},success,{attempt}")


def _flush_upload_log() -> None:
    """
    Merge the local staging file into upload_log_<machine>.csv on Drive.
    One Drive round-trip regardless of how many rows were staged.
    Called once at the end of a batch or after a single non-batch upload.
    Safe to call even if the staging file is empty — exits early.
    """
    _merge_staged_into_drive(LOCAL_UPLOAD_LOG, drive_upload_log(), UPLOAD_LOG_HEADER,
                             "Upload log")


def stage_processing_row(session_id: str, filename: str, status: str, frames: int,
                         duration_s: float, error: str = "", params_hash: str = "") -> None:
    """Stage one processing_log.csv row (one processed video) locally."""
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fps_proc = f"{frames / max(duration_s, 1e-6):.1f}" if frames else "0"
    error = (error or "").replace(",", ";").replace("\n", " ")   # keep the CSV row intact
    _append_staged(LOCAL_PROCESSING_STAGING, PROCESSING_LOG_HEADER,
                   f"{ts},{session_id},{filename},{status},{frames},{duration_s:.1f},"
                   f"{fps_proc},{error},{params_hash}")


def _upgrade_processing_log(path: Path) -> None:
    """processing_log.csv written before params_hash existed has 8 columns.
    Rewrite its header to the current one and pad old rows with an empty
    params_hash, so every row keeps the same column count."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or lines[0] == PROCESSING_LOG_HEADER:
        return
    n_cols = PROCESSING_LOG_HEADER.count(",") + 1
    out = [PROCESSING_LOG_HEADER]
    for l in lines[1:]:
        if not l:
            continue
        missing = n_cols - (l.count(",") + 1)
        out.append(l + "," * max(missing, 0))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    _log(f"processing_log.csv: upgraded header to include params_hash "
         f"({len(out) - 1} existing row(s) padded)")


def flush_processing_log() -> None:
    """Merge staged rows into processing_log_<machine>.csv on Drive (one round-trip)."""
    _merge_staged_into_drive(LOCAL_PROCESSING_STAGING, drive_processing_log(),
                             PROCESSING_LOG_HEADER, "Processing log",
                             upgrade=_upgrade_processing_log)


# ─────────────────────────────────────────────────────────────────────────────
# Dirty flag helpers
# ─────────────────────────────────────────────────────────────────────────────

def _read_flag(flag: str) -> dict:
    path = _FLAG_FILES[flag]
    if not path.exists():
        return {"status": "clean"}
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return {"status": "clean"}


def _write_flag(flag: str, data: dict) -> None:
    path = _FLAG_FILES[flag]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def mark_dirty(flag: str, session_id: str = "", caller: str = "") -> None:
    """Mark a data type as having unsynced local writes."""
    _write_flag(flag, {
        "status":                "dirty",
        "session_id":            session_id,
        "last_local_write":      datetime.now().isoformat(),
        "last_successful_upload": _read_flag(flag).get("last_successful_upload", ""),
        "pending_since":         datetime.now().isoformat(),
        "caller":                str(Path(caller).name) if caller else "",
    })


def mark_clean(flag: str) -> None:
    """Mark a data type as fully synced to Drive."""
    existing = _read_flag(flag)
    _write_flag(flag, {
        "status":                "clean",
        "session_id":            existing.get("session_id", ""),
        "last_local_write":      existing.get("last_local_write", ""),
        "last_successful_upload": datetime.now().isoformat(),
        "pending_since":         "",
        "caller":                "",
    })


def check_flag(flag: str, caller: str = "", bypass: bool = False) -> None:
    """
    Raise DriveNotSyncedError if the flag is dirty, unless bypass=True.
    bypass=True logs a warning but does not raise.
    """
    state = _read_flag(flag)
    if state.get("status") == "clean":
        return

    msg = (
        f"Data type '{flag}' has unsynced local writes from session "
        f"'{state.get('session_id', '?')}' "
        f"(pending since {state.get('pending_since', '?')}, "
        f"written by {state.get('caller', '?')}).\n"
        f"  Run:  python3 drive_manager.py retry-buffer\n"
        f"  Or use --bypass_upload_check to proceed anyway (data may be stale)."
    )

    if bypass:
        _log(f"WARNING: bypassing dirty flag '{flag}' for caller '{caller}'")
        _log_bypass(caller, flag)
        return

    raise DriveNotSyncedError(msg)


# ─────────────────────────────────────────────────────────────────────────────
# rclone wrappers
# ─────────────────────────────────────────────────────────────────────────────

def _rclone_check() -> bool:
    """Return True if rclone can reach the remote."""
    try:
        r = subprocess.run(
            ["rclone", "lsd", f"{RCLONE_REMOTE}:"],
            capture_output=True, timeout=15
        )
        return r.returncode == 0
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False


def _transfer_timeout(size_bytes: int) -> int:
    """Seconds allowed for one rclone transfer: 120 s, or longer for big files
    (assumes at least ~0.5 MB/s — a multi-GB collar export takes many minutes)."""
    return max(120, int(size_bytes / 0.5e6))


def _rclone_upload(local_path: Path, drive_dest: str, timeout: int | None = None) -> bool:
    """
    Upload a single file to Drive.  drive_dest is the full remote path
    (e.g. "thesis_google_drive:vcf_ctp_data/outputs/session/embeds.parquet").
    timeout None → scaled to the file size (_transfer_timeout).
    Returns True on success.
    """
    if timeout is None:
        timeout = _transfer_timeout(Path(local_path).stat().st_size)
    r = subprocess.run(
        ["rclone", "copyto", str(local_path), drive_dest],
        capture_output=True, timeout=timeout
    )
    return r.returncode == 0


def _rclone_download(drive_src: str, local_path: Path,
                     timeout: int = 300) -> "tuple[bool, bool]":
    """
    Download a single file from Drive to local.
    Returns (ok, not_found):
      ok        — True if download succeeded
      not_found — True if the file simply doesn't exist on Drive yet
                  (vs a real connectivity/auth failure)
    On failure that isn't a clean "not found", the real rclone stderr is
    logged immediately — never silently discarded — so the actual cause
    (quota, permissions, API/version incompatibility, etc.) is visible
    right away instead of surfacing only as a generic "Drive unavailable".
    """
    local_path.parent.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(
        ["rclone", "copyto", drive_src, str(local_path)],
        capture_output=True, text=True, timeout=timeout
    )
    if r.returncode == 0:
        return True, False
    # rclone exits non-zero for both "file not found" and network errors.
    # "object not found" or "no such file" in stderr → the file doesn't exist yet.
    err = (r.stderr or "").lower()
    not_found = any(phrase in err for phrase in (
        "object not found", "no such file", "not found", "no objects found",
        "couldn't find", "directory not found",
        "source doesn't exist",  # older rclone: same "missing source" case,
                                  # worded differently when dest already exists locally
    ))
    if not not_found:
        _log(f"rclone copyto failed (exit {r.returncode}) for {drive_src}:")
        _log(f"  {(r.stderr or '(no stderr captured)').strip()}")
    return False, not_found


def _drive_path(relative: str) -> str:
    """Build a full Drive path from a relative path under DRIVE_ROOT."""
    return f"{DRIVE_ROOT}/{relative}"


# ─────────────────────────────────────────────────────────────────────────────
# Buffer (pending uploads)
# ─────────────────────────────────────────────────────────────────────────────

def _buffer_file(local_path: Path, drive_dest: str, caller: str,
                 size_bytes: int, error: str) -> None:
    """Copy a file to .buffer/pending/ and write a .meta.json sidecar."""
    PENDING_DIR.mkdir(parents=True, exist_ok=True)

    # Use a unique name: timestamp + original filename
    ts_str = datetime.now().strftime("%Y%m%d%H%M%S%f")
    stem   = local_path.name
    buffered_path = PENDING_DIR / f"{ts_str}_{stem}"
    shutil.copy2(str(local_path), str(buffered_path))

    meta = {
        "original_local": str(local_path),
        "buffered_local":  str(buffered_path),
        "drive_dest":      drive_dest,
        "caller":          caller,
        "size_bytes":      size_bytes,
        "first_failure":   datetime.now().isoformat(),
        "last_failure":    datetime.now().isoformat(),
        "attempts":        1,
        "error":           error,
        "status":          "pending",
    }
    with open(str(buffered_path) + ".meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    _log(f"Buffered: {stem}  →  {buffered_path.name}  (will retry on next run)")


def flush_buffer(verbose: bool = True) -> tuple[int, int]:
    """
    Attempt to upload all pending buffered files.
    Returns (succeeded, remaining) counts.
    """
    if not PENDING_DIR.exists():
        return 0, 0

    meta_files = sorted(PENDING_DIR.glob("*.meta.json"))
    if not meta_files:
        return 0, 0

    if verbose:
        _log(f"Buffer flush: {len(meta_files)} pending file(s)")

    succeeded = 0
    remaining = 0

    for meta_path in meta_files:
        if _STOP:
            if verbose:
                _log("Buffer flush interrupted by Ctrl+C — remaining files left in buffer.")
            break

        try:
            with open(meta_path) as f:
                meta = json.load(f)
        except Exception:
            continue

        if meta.get("status") == "abandoned":
            remaining += 1
            continue

        buffered = Path(meta["buffered_local"])
        if not buffered.exists():
            # File was already cleaned up — remove orphan meta
            meta_path.unlink(missing_ok=True)
            continue

        attempts = meta.get("attempts", 1)
        if attempts >= MAX_ATTEMPTS:
            if meta.get("status") != "abandoned":
                meta["status"] = "abandoned"
                with open(meta_path, "w") as f:
                    json.dump(meta, f, indent=2)
                _log_failure(
                    meta["caller"], meta["drive_dest"], meta["size_bytes"],
                    f"ABANDONED after {attempts} attempts — manual intervention required"
                )
                _log(f"ABANDONED: {buffered.name} after {attempts} attempts — "
                     f"remove manually from {PENDING_DIR}")
            remaining += 1
            continue

        # Attempt upload
        try:
            ok = _rclone_upload(buffered, meta["drive_dest"])
        except Exception as e:
            ok = False
            error = str(e)
        else:
            error = "" if ok else "rclone non-zero exit"

        if ok:
            if verbose:
                _log(f"  Buffer upload OK: {buffered.name}")
            _log_upload_success(
                meta["caller"], buffered.name,
                meta["drive_dest"], meta["size_bytes"],
                attempts + 1
            )
            buffered.unlink(missing_ok=True)
            meta_path.unlink(missing_ok=True)
            succeeded += 1
        else:
            meta["attempts"]     = attempts + 1
            meta["last_failure"] = datetime.now().isoformat()
            meta["error"]        = error
            with open(meta_path, "w") as f:
                json.dump(meta, f, indent=2)
            _log(f"  Buffer retry failed ({meta['attempts']}/{MAX_ATTEMPTS}): "
                 f"{buffered.name}")
            remaining += 1

    # One Drive round-trip to sync all log rows accumulated during this flush
    if succeeded > 0:
        _flush_upload_log()

    return succeeded, remaining


# ─────────────────────────────────────────────────────────────────────────────
# Core upload logic
# ─────────────────────────────────────────────────────────────────────────────

def write_file(local_path: Path, drive_relative_dest: str,
               caller: str = "", flag: str = "") -> bool:
    """
    Upload a local file to Drive.  If upload fails, buffer it for later retry.

    local_path           — path to the local file (must already exist)
    drive_relative_dest  — path relative to DRIVE_ROOT (e.g. "outputs/s1/embeds.parquet")
    caller               — __file__ of the calling script (for logging)
    flag                 — which dirty flag this write belongs to ("db"|"parquet"|"gallery"|"")

    Returns True if upload succeeded immediately, False if buffered.
    """
    local_path = Path(local_path)
    if not local_path.exists():
        raise FileNotFoundError(f"write_file: local file not found: {local_path}")

    caller_name = str(Path(caller).name) if caller else "unknown"
    size_bytes  = local_path.stat().st_size
    drive_dest  = _drive_path(drive_relative_dest)

    # Mark dirty before attempting upload
    if flag:
        mark_dirty(flag, caller=caller)

    # Flush any pending buffer first
    flush_buffer(verbose=False)

    # Attempt upload with exponential backoff
    last_error = ""
    for attempt in range(1, 4):
        try:
            ok = _rclone_upload(local_path, drive_dest)
        except subprocess.TimeoutExpired:
            ok = False
            last_error = "timeout"
        except Exception as e:
            ok = False
            last_error = str(e)
        else:
            last_error = "" if ok else "rclone non-zero exit"

        if ok:
            _log(f"Uploaded: {local_path.name}  →  {drive_dest}"
                 + (f"  (attempt {attempt})" if attempt > 1 else ""))
            _log_upload_success(caller_name, local_path.name,
                                drive_dest, size_bytes, attempt)
            if flag:
                mark_clean(flag)
            # Flush staged log rows to Drive — suppressed during batch uploads
            # (_cmd_upload_collar calls _flush_upload_log once at the end).
            if not getattr(write_file, "_batch_mode", False):
                _flush_upload_log()
            return True

        if attempt < 3:
            wait = BACKOFF_BASE ** (attempt * 2)
            _log(f"Upload failed (attempt {attempt}/3), retrying in {wait}s: "
                 f"{local_path.name}")
            time.sleep(wait)

    _log_failure(caller_name, drive_dest, size_bytes, last_error)
    # write_file._no_buffer (set by track_and_dump.py --runner_logs): the caller
    # keeps the local file and retries itself — don't also copy it into
    # .buffer/pending/, which during a long outage would duplicate every output.
    if getattr(write_file, "_no_buffer", False):
        _log(f"Upload failed after 3 attempts: {local_path.name} (left for the caller to retry)")
        return False
    # All attempts failed — buffer the file
    _log(f"Upload failed after 3 attempts: {local_path.name} → buffered")
    _buffer_file(local_path, drive_dest, caller_name, size_bytes, last_error)
    # flag stays dirty
    return False


def remove_stale_remote_files(drive_relative_dir: str, keep: "list[str]",
                              patterns: "list[str]", caller: str = "") -> "list[str] | None":
    """
    Delete files in a Drive folder that match `patterns` but are not in `keep`.

    Used after re-processing a video: the new run's files have just been
    uploaded under outputs/<session_id>/, and anything left over from an
    earlier run of the same video (parquet parts beyond the new count, crops
    for temp_ids that no longer exist) is removed so the Drive copy matches
    exactly what the pipeline last produced.

    drive_relative_dir — folder relative to DRIVE_ROOT, e.g. "outputs/<session_id>"
    keep               — bare file names to leave alone (this run's uploads)
    patterns           — fnmatch patterns limiting what may be deleted, e.g.
                         ["embeds_part*.parquet"]. Files not matching any
                         pattern are never touched.

    Only looks at files directly in the folder (not subfolders).
    Returns the list of deleted names ([] if nothing was stale or the folder
    doesn't exist yet), or None if Drive couldn't be listed or the delete
    failed — in which case nothing is assumed deleted.
    """
    import fnmatch
    import tempfile

    drive_dir = _drive_path(drive_relative_dir.rstrip("/")) + "/"
    try:
        r = subprocess.run(["rclone", "lsf", "--files-only", drive_dir],
                           capture_output=True, text=True, timeout=60)
    except Exception as e:
        _log(f"remove_stale_remote_files: rclone lsf failed: {e}")
        return None
    if r.returncode != 0:
        if "directory not found" in r.stderr.lower():
            return []   # first upload for this folder — nothing to clean
        _log(f"remove_stale_remote_files: could not list {drive_dir}: {r.stderr.strip()}")
        return None

    keep_set = set(keep)
    remote = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    stale = [f for f in remote
             if f not in keep_set and any(fnmatch.fnmatch(f, p) for p in patterns)]
    if not stale:
        return []

    # One rclone call for the whole list (crops can number in the hundreds).
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                     encoding="utf-8") as fh:
        fh.write("\n".join(stale) + "\n")
        list_path = fh.name
    try:
        d = subprocess.run(["rclone", "delete", drive_dir,
                            "--files-from-raw", list_path],
                           capture_output=True, text=True, timeout=300)
    except Exception as e:
        _log(f"remove_stale_remote_files: rclone delete failed: {e}")
        return None
    finally:
        Path(list_path).unlink(missing_ok=True)
    if d.returncode != 0:
        _log(f"remove_stale_remote_files: rclone delete failed in {drive_dir}: "
             f"{d.stderr.strip()}")
        return None

    caller_name = Path(caller).name if caller else "unknown"
    _log(f"Removed {len(stale)} stale file(s) from {drive_dir} ({caller_name})")
    return stale


# ─────────────────────────────────────────────────────────────────────────────
# Path helpers (library API used by other scripts)
# ─────────────────────────────────────────────────────────────────────────────

def get_db_path(caller: str = "", bypass: bool = False) -> Path:
    """
    Return local path to calving_project.db.
    Checks the db dirty flag — raises DriveNotSyncedError if dirty and bypass=False.
    """
    check_flag("db", caller=caller, bypass=bypass)
    return LOCAL_DB_PATH


def get_gallery_path(modality: str, filename: str = "",
                     caller: str = "", bypass: bool = False) -> Path:
    """
    Return local path to a gallery .npy file.
    modality: "day" | "night"
    filename: specific filename (e.g. "gallery_pose_day.npy"); if empty, returns the directory.
    """
    check_flag("gallery", caller=caller, bypass=bypass)
    if filename:
        return LOCAL_GALLERY_DIR / filename
    return LOCAL_GALLERY_DIR / f"gallery_{modality}.npy"


def get_parquet_path(session_id: str, kind: str = "embeds",
                     caller: str = "", bypass: bool = False) -> Path:
    """
    Return local path to a parquet file for a session.
    kind: "embeds" | "kps"
    """
    check_flag("parquet", caller=caller, bypass=bypass)
    return LOCAL_OUTPUTS_DIR / session_id / f"{kind}.parquet"


def get_session_dir(session_id: str) -> Path:
    """Return (and create) the local output directory for a session."""
    d = LOCAL_OUTPUTS_DIR / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_kinetics_path(filename: str = "", caller: str = "") -> Path:
    """
    Return local path to a kinetics CSV.
    If filename is given, returns collar_data/<filename>.
    Otherwise returns the collar_data directory.
    """
    if filename:
        return LOCAL_COLLAR_DIR / filename
    return LOCAL_COLLAR_DIR


def get_behavior_path(filename: str = "", caller: str = "") -> Path:
    """Return local path to a behavior CSV."""
    if filename:
        return LOCAL_COLLAR_DIR / filename
    return LOCAL_COLLAR_DIR


def get_video_path(path: str) -> Path:
    """
    Pass-through for local video files.
    Validates the file exists locally and returns it unchanged.
    Videos are never uploaded to Drive.
    """
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {p}")
    return p


def get_gallery_dir(caller: str = "", bypass: bool = False) -> Path:
    """Return local gallery directory path (after dirty-flag check)."""
    check_flag("gallery", caller=caller, bypass=bypass)
    LOCAL_GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    return LOCAL_GALLERY_DIR


def get_session_window(db_path: "Path | str", session_id: str):
    """
    Look up (start_dt, end_dt) for a session_id from video_sessions in the
    (already-pulled) local DB. Returns (datetime, datetime) or (None, None)
    if the session or its timestamps aren't found.

    Centralizes session-window lookup so every script that needs it for
    collar auto-discovery (find_collar_files / load_collar_data) goes
    through the same logic instead of re-implementing its own SQL.
    """
    import sqlite3
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT start_dt, end_dt FROM video_sessions WHERE session_id = ?",
            (session_id,)
        ).fetchone()
    finally:
        conn.close()
    if not row or not row[0]:
        return None, None
    start_dt = datetime.fromisoformat(str(row[0]))
    end_dt = datetime.fromisoformat(str(row[1])) if row[1] else start_dt
    return start_dt, end_dt


# ─────────────────────────────────────────────────────────────────────────────
# DB sync helpers
# ─────────────────────────────────────────────────────────────────────────────

def pull_db(allow_stale: bool = False) -> Path:
    """
    Pull the canonical DB from Drive to local.  Blocking.

    Three outcomes:
      1. Pull succeeds            → return local path (normal case)
      2. File not on Drive yet    → first run; return local path (will be created fresh)
      3. Pull failed (network)    → use stale local copy if allow_stale=True, else raise

    Returns local DB path.
    """
    LOCAL_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    drive_src = _drive_path(DRIVE_DB_PATH)

    _log(f"Pulling DB from Drive: {drive_src}")
    ok = False
    not_found = False
    try:
        ok, not_found = _rclone_download(drive_src, LOCAL_DB_PATH)
    except Exception as e:
        _log(f"DB pull exception: {e}")

    if ok:
        _log(f"DB pulled successfully: {LOCAL_DB_PATH}  "
             f"({LOCAL_DB_PATH.stat().st_size / 1e6:.1f} MB)")
        mark_clean("db")
        return LOCAL_DB_PATH

    if not_found:
        # First run — DB doesn't exist on Drive yet. A fresh one will be created
        # locally by init_db() and uploaded to Drive at end of session.
        _log("DB not found on Drive — first run, a new DB will be created locally.")
        mark_clean("db")
        return LOCAL_DB_PATH

    # Pull failed due to network / auth issue
    if LOCAL_DB_PATH.exists():
        msg = (f"WARNING: could not pull DB from Drive (Drive may be unavailable). "
               f"Using stale local copy: {LOCAL_DB_PATH}")
        _log(msg)
        _log_failure("pull_db", drive_src, 0, "pull failed — using stale local copy")
        if allow_stale:
            return LOCAL_DB_PATH
        raise DriveUnavailableError(
            "Cannot pull DB from Drive and allow_stale=False. "
            "Check your internet connection or run with allow_stale=True."
        )
    else:
        raise DriveUnavailableError(
            f"Cannot pull DB from Drive and no local copy exists at {LOCAL_DB_PATH}.\n"
            "Check your internet connection and rclone config."
        )


def sync_db(session_id: str = "", caller: str = "") -> bool:
    """
    Upload the local DB to Drive as a snapshot.
    Called at the end of a session or at checkpoint intervals.
    """
    if not LOCAL_DB_PATH.exists():
        _log("sync_db: no local DB to sync")
        return False
    return write_file(LOCAL_DB_PATH, DRIVE_DB_PATH, caller=caller, flag="db")


def pull_gallery(modality: str = "") -> None:
    """
    Pull gallery .npy files from Drive to local.
    modality: "day" | "night" | "" (pulls all gallery files)
    """
    LOCAL_GALLERY_DIR.mkdir(parents=True, exist_ok=True)

    if modality:
        files = [
            f"gallery_{modality}.npy",
            f"gallery_pose_{modality}.npy",
            f"temp_gallery_pose_{modality}.npy",
        ]
    else:
        files = [
            "gallery_day.npy", "gallery_night.npy",
            "gallery_pose_day.npy", "gallery_pose_night.npy",
            "temp_gallery_pose_day.npy", "temp_gallery_pose_night.npy",
            "synthetic_id_counter.npy",
        ]

    for fname in files:
        drive_src   = _drive_path(f"{DRIVE_GALLERY_PREFIX}/{fname}")
        local_dest  = LOCAL_GALLERY_DIR / fname
        try:
            ok, _ = _rclone_download(drive_src, local_dest, timeout=30)
            if ok:
                _log(f"Pulled gallery: {fname}")
            else:
                _log(f"Gallery not found on Drive (first run?): {fname}")
        except Exception as e:
            _log(f"Gallery pull failed for {fname}: {e}")


def ensure_local(drive_relative: str, local_path: Path,
                 caller: str = "", bypass: bool = False) -> Path:
    """
    Ensure a file exists locally.  If missing, pull from Drive.
    Used for files that are needed by read operations.
    """
    if local_path.exists():
        return local_path

    _log(f"ensure_local: pulling missing file: {local_path.name}")
    drive_src = _drive_path(drive_relative)
    try:
        ok, _ = _rclone_download(drive_src, local_path)
    except Exception as e:
        ok = False
        _log(f"ensure_local: pull failed: {e}")

    if not ok:
        msg = (f"File not found locally and could not be pulled from Drive:\n"
               f"  local:  {local_path}\n"
               f"  drive:  {drive_src}\n"
               f"Check your internet connection.")
        if bypass:
            _log(f"WARNING: {msg}")
            return local_path
        raise DriveUnavailableError(msg)

    return local_path


# ─────────────────────────────────────────────────────────────────────────────
# Collar file discovery (Drive-based, time-window overlap)
# ─────────────────────────────────────────────────────────────────────────────

def parse_collar_filename(name: str) -> "dict | None":
    """
    Kind, farm and time window of a collar CSV from its name (COLLAR_NAME_FORMATS):
        {"kind", "farm", "start", "end"}   — end is EXCLUSIVE
    kinetic_data_farm350_20260617_0600-0800.csv → 2026-06-17 06:00 – 08:01
        (the end minute is included; an end clock before the start crosses midnight)
    kinetic_data_farm350_20260901_20261021.csv  → 2026-09-01 00:00 – 2026-10-22 00:00
    None if the name fits neither format.
    """
    m = _COLLAR_NAME_RE.match(name)
    if not m:
        return None
    kind, farm, d0, h0, h1, d1 = m.groups()
    try:
        day = datetime.strptime(d0, "%Y%m%d")
        if d1:
            start, end = day, datetime.strptime(d1, "%Y%m%d") + timedelta(days=1)
        else:
            start = day + timedelta(hours=int(h0[:2]), minutes=int(h0[2:]))
            end = day + timedelta(hours=int(h1[:2]), minutes=int(h1[2:]) + 1)
            if int(h0[:2]) > 23 or int(h1[:2]) > 23 or int(h0[2:]) > 59 or int(h1[2:]) > 59:
                return None
            if end <= start:
                end += timedelta(days=1)
    except ValueError:
        return None
    if end <= start:
        return None
    return {"kind": kind, "farm": farm, "start": start, "end": end}


def _list_drive_collar_files() -> "dict[str, int] | None":
    """{name: size in bytes} of the files in the collar folder on Drive;
    {} if the folder doesn't exist yet, None if Drive can't be listed."""
    drive_dir = f"{DRIVE_ROOT}/{DRIVE_COLLAR_PREFIX}/"
    try:
        r = subprocess.run(["rclone", "lsf", "--files-only", "--format", "sp",
                            "--separator", "|", drive_dir],
                           capture_output=True, text=True, timeout=60)
    except Exception as e:
        _log(f"could not list {drive_dir}: {e}")
        return None
    if r.returncode != 0:
        if "not found" in r.stderr.lower():
            return {}
        _log(f"could not list {drive_dir}: {r.stderr.strip()}")
        return None
    out = {}
    for line in r.stdout.splitlines():
        size, _, name = line.strip().partition("|")
        if name:
            try:
                out[name] = int(size)
            except ValueError:
                out[name] = -1
    return out


# ── local day cache ──────────────────────────────────────────────────────────
# A collar export can be several GB (farm 350, Sep–Oct: 2.77 GB). Parsing the
# whole CSV for every 2-hour session would take minutes, so the first time a
# file is needed it is downloaded once, split into one Parquet file per day
#     data/collar_data/<csv stem>/<YYYY-MM-DD>.parquet   (+ _source.json)
# and the CSV is deleted. Later loads read only the days a session touches.
# _source.json records the Drive size the cache was built from; a file
# replaced on Drive (different size) is downloaded and split again.

def _collar_cache_dir(name: str) -> Path:
    return LOCAL_COLLAR_DIR / name[:-len(".csv")]


def _cache_is_current(cache_dir: Path, drive_size: int) -> bool:
    meta = cache_dir / "_source.json"
    if not meta.exists():
        return False
    try:
        return json.loads(meta.read_text()).get("drive_size") == drive_size
    except Exception:
        return False


def _parse_datetimes(s):
    import pandas as _pd
    try:
        return _pd.to_datetime(s, format="ISO8601")
    except (TypeError, ValueError):
        return _pd.to_datetime(s, errors="coerce")


def _collar_header(csv_path: Path) -> "list[str]":
    with open(csv_path, encoding="utf-8-sig") as fh:
        return [h.strip() for h in fh.readline().rstrip("\r\n").split(",")]


def _build_day_cache(csv_path: Path, kind: str, cache_dir: Path,
                     drive_size: int, chunk_rows: int = 1_000_000) -> bool:
    """Split one collar CSV into per-day Parquet files under cache_dir.
    Streams the CSV in chunks (any size fits in memory). Returns False, with a
    log line, if the file lacks the columns of its kind."""
    import pandas as _pd
    import pyarrow as _pa
    import pyarrow.parquet as _pq

    need = ("AnimalId", "datetime") + _COLLAR_REQUIRED_COLS[kind]
    header = _collar_header(csv_path)
    missing = [c for c in need if c not in header]
    if missing:
        _log(f"  WARNING: {csv_path.name} is named {kind} data but lacks columns "
             f"{missing} (header: {header}) — not used")
        return False

    tmp = cache_dir.with_name(cache_dir.name + ".building")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    schema = _pa.schema([("AnimalId", _pa.int64()), ("datetime", _pa.timestamp("ns"))]
                        + [(c, _pa.float64()) for c in _COLLAR_REQUIRED_COLS[kind]])
    writers: dict = {}
    n_rows = n_bad = 0
    t0 = time.time()
    try:
        for chunk in _pd.read_csv(csv_path, usecols=list(need), chunksize=chunk_rows,
                                  dtype={c: "float64" for c in _COLLAR_REQUIRED_COLS[kind]}):
            if _STOP:
                raise KeyboardInterrupt
            chunk["datetime"] = _parse_datetimes(chunk["datetime"])
            chunk["AnimalId"] = _pd.to_numeric(chunk["AnimalId"], errors="coerce")
            bad = chunk["datetime"].isna() | chunk["AnimalId"].isna()
            n_bad += int(bad.sum())
            chunk = chunk[~bad]
            chunk["AnimalId"] = chunk["AnimalId"].astype("int64")
            chunk["datetime"] = chunk["datetime"].astype("datetime64[ns]")
            for day, g in chunk.groupby(chunk["datetime"].dt.strftime("%Y-%m-%d")):
                w = writers.get(day)
                if w is None:
                    w = writers[day] = _pq.ParquetWriter(str(tmp / f"{day}.parquet"), schema)
                w.write_table(_pa.Table.from_pandas(g[list(need)], schema=schema,
                                                    preserve_index=False))
            n_rows += len(chunk)
            _log(f"    {n_rows:,} rows split by day ({time.time() - t0:.0f} s)")
    except BaseException:
        for w in writers.values():
            w.close()
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    for w in writers.values():
        w.close()
    (tmp / "_source.json").write_text(json.dumps({
        "source": csv_path.name, "kind": kind, "drive_size": drive_size,
        "rows": n_rows, "unparseable_rows": n_bad, "days": sorted(writers),
        "built": datetime.now().isoformat(timespec="seconds")}, indent=2))
    shutil.rmtree(cache_dir, ignore_errors=True)
    tmp.rename(cache_dir)
    _log(f"  Day cache ready: {cache_dir.name}/ — {n_rows:,} rows in {len(writers)} day(s)"
         + (f"; {n_bad} unparseable row(s) skipped" if n_bad else ""))
    return True


def _ensure_day_cache(name: str, kind: str, drive_size: int) -> "Path | None":
    """Local day cache of one Drive collar file, (re)built if missing or stale."""
    cache_dir = _collar_cache_dir(name)
    if _cache_is_current(cache_dir, drive_size):
        return cache_dir
    LOCAL_COLLAR_DIR.mkdir(parents=True, exist_ok=True)
    local_csv = LOCAL_COLLAR_DIR / name
    why = "replaced on Drive" if (cache_dir / "_source.json").exists() else "first use"
    _log(f"  Pulling collar file ({why}, {drive_size / 1e6:,.0f} MB): {name}")
    ok, _ = _rclone_download(f"{DRIVE_ROOT}/{DRIVE_COLLAR_PREFIX}/{name}", local_csv,
                             timeout=_transfer_timeout(max(drive_size, 0)))
    if not ok:
        _log(f"  WARNING: could not pull {name} — skipping")
        return None
    try:
        built = _build_day_cache(local_csv, kind, cache_dir, drive_size)
    finally:
        local_csv.unlink(missing_ok=True)      # the cache replaces it; Drive keeps the original
    return cache_dir if built else None


# ── discovery + loading ──────────────────────────────────────────────────────

def find_collar_files(session_start_dt: "datetime",
                      session_end_dt:   "datetime",
                      kind: str = "kinetic") -> "list[Path]":
    """
    Collar files on Drive (storage.collar_folder) of this kind whose window,
    read from the file name (parse_collar_filename), overlaps
    [session_start − COLLAR_LOAD_PAD, session_end + COLLAR_LOAD_PAD].

    Each match is made available locally as a day cache (see above): pulled
    and split on first use, reused afterwards. Returns the cache directories
    (may be empty). Names that fit neither format are listed once and skipped.
    """
    if kind not in COLLAR_KINDS:
        raise ValueError(f"find_collar_files: kind must be one of {COLLAR_KINDS}, got {kind!r}")
    drive_dir = f"{DRIVE_ROOT}/{DRIVE_COLLAR_PREFIX}/"
    listing = _list_drive_collar_files()
    if listing is None:
        return []
    if not listing:
        _log(f"find_collar_files: no files in {drive_dir}")
        return []

    lo, hi = session_start_dt - COLLAR_LOAD_PAD, session_end_dt + COLLAR_LOAD_PAD
    unparseable = [n for n in listing if n.endswith(".csv") and parse_collar_filename(n) is None]
    if unparseable:
        _log(f"find_collar_files: {len(unparseable)} CSV name(s) in {drive_dir} fit neither "
             f"{' nor '.join(COLLAR_NAME_FORMATS)} — ignored: {unparseable[:5]}")

    matched: list[Path] = []
    for name, size in sorted(listing.items()):
        info = parse_collar_filename(name)
        if info is None or info["kind"] != kind:
            continue
        if not (info["start"] < hi and info["end"] > lo):
            continue
        cache = _ensure_day_cache(name, kind, size)
        if cache is not None:
            matched.append(cache)

    _log(f"find_collar_files({kind}): {len(matched)} file(s) cover "
         f"[{session_start_dt:%Y-%m-%d %H:%M} – {session_end_dt:%Y-%m-%d %H:%M}]"
         + "".join(f"\n[drive_manager]     {p.name}.csv" for p in matched))
    return matched


def load_collar_data(session_start_dt: "datetime",
                     session_end_dt:   "datetime",
                     kind: str = "kinetic") -> "pd.DataFrame | None":
    """
    Rows of every overlapping collar file within
    [session_start − COLLAR_LOAD_PAD, session_end + COLLAR_LOAD_PAD], merged and
    deduplicated by (AnimalId, datetime). Reads only the days that window touches.

    kind: "kinetic" → AnimalId, datetime, KineticsCountX/Y/Z/R
          "behavior" → AnimalId, datetime, f_1_2, f_2_3, v
    Returns a DataFrame (datetime parsed), or None if nothing was found.
    """
    try:
        import pandas as _pd
    except ImportError:
        _log("load_collar_data: pandas not available")
        return None

    caches = find_collar_files(session_start_dt, session_end_dt, kind)
    if not caches:
        return None
    lo, hi = session_start_dt - COLLAR_LOAD_PAD, session_end_dt + COLLAR_LOAD_PAD
    days = _pd.date_range(_pd.Timestamp(lo).normalize(), _pd.Timestamp(hi).normalize(), freq="D")
    dfs = []
    for cache in caches:
        for day in days:
            f = cache / f"{day:%Y-%m-%d}.parquet"
            if not f.exists():
                continue
            df = _pd.read_parquet(f)
            dfs.append(df[(df["datetime"] >= lo) & (df["datetime"] <= hi)])
    dfs = [d for d in dfs if not d.empty]
    if not dfs:
        _log(f"  load_collar_data({kind}): the matching file(s) have no rows in "
             f"[{lo:%Y-%m-%d %H:%M} – {hi:%Y-%m-%d %H:%M}]")
        return None

    merged = _pd.concat(dfs, ignore_index=True)
    before = len(merged)
    merged = (merged.drop_duplicates(subset=["AnimalId", "datetime"])
              .sort_values(["AnimalId", "datetime"]).reset_index(drop=True))
    if before != len(merged):
        _log(f"  load_collar_data({kind}): deduplicated {before - len(merged)} overlapping rows")
    aids = sorted(merged["AnimalId"].unique().tolist())
    shown = aids if len(aids) <= 20 else aids[:10] + ["..."] + aids[-3:]
    _log(f"  load_collar_data({kind}): {len(merged)} rows, {len(aids)} animals: {shown}")
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# DriveManager class (convenience wrapper for scripts that prefer OOP style)
# ─────────────────────────────────────────────────────────────────────────────

class DriveManager:
    """
    Thin wrapper around module-level functions.
    Import and instantiate in any script:

        from drive_manager import DriveManager
        dm = DriveManager()
    """

    def __init__(self, bypass: bool = False, caller: str = ""):
        self.bypass = bypass
        self.caller = caller

    # ── path resolution ──────────────────────────────────────────────────────

    def get_db_path(self) -> Path:
        return get_db_path(caller=self.caller, bypass=self.bypass)

    def get_gallery_path(self, modality: str, filename: str = "") -> Path:
        return get_gallery_path(modality, filename,
                                caller=self.caller, bypass=self.bypass)

    def get_gallery_dir(self) -> Path:
        return get_gallery_dir(caller=self.caller, bypass=self.bypass)

    def get_parquet_path(self, session_id: str, kind: str = "embeds") -> Path:
        return get_parquet_path(session_id, kind,
                                caller=self.caller, bypass=self.bypass)

    def get_session_dir(self, session_id: str) -> Path:
        return get_session_dir(session_id)

    def get_session_window(self, db_path: "Path | str", session_id: str):
        return get_session_window(db_path, session_id)

    def get_kinetics_path(self, filename: str = "") -> Path:
        return get_kinetics_path(filename, caller=self.caller)

    def get_behavior_path(self, filename: str = "") -> Path:
        return get_behavior_path(filename, caller=self.caller)

    def get_video_path(self, path: str) -> Path:
        return get_video_path(path)

    # ── collar auto-discovery ────────────────────────────────────────────────

    def find_collar_files(self, session_start_dt: "datetime",
                          session_end_dt: "datetime",
                          kind: str = "kinetic") -> "list[Path]":
        return find_collar_files(session_start_dt, session_end_dt, kind)

    def load_collar_data(self, session_start_dt: "datetime",
                         session_end_dt: "datetime",
                         kind: str = "kinetic") -> "pd.DataFrame | None":
        return load_collar_data(session_start_dt, session_end_dt, kind)

    # ── sync operations ──────────────────────────────────────────────────────

    def pull_db(self, allow_stale: bool = False) -> Path:
        return pull_db(allow_stale=allow_stale)

    def sync_db(self, session_id: str = "") -> bool:
        return sync_db(session_id=session_id, caller=self.caller)

    def pull_gallery(self, modality: str = "") -> None:
        return pull_gallery(modality)

    def write_file(self, local_path: Path, drive_relative_dest: str,
                   flag: str = "") -> bool:
        return write_file(local_path, drive_relative_dest,
                          caller=self.caller, flag=flag)

    def remove_stale_remote_files(self, drive_relative_dir: str, keep: "list[str]",
                                  patterns: "list[str]") -> "list[str] | None":
        return remove_stale_remote_files(drive_relative_dir, keep, patterns,
                                         caller=self.caller)

    # ── flag management ──────────────────────────────────────────────────────

    def mark_dirty(self, flag: str, session_id: str = "") -> None:
        mark_dirty(flag, session_id=session_id, caller=self.caller)

    def mark_clean(self, flag: str) -> None:
        mark_clean(flag)

    def check_flag(self, flag: str) -> None:
        check_flag(flag, caller=self.caller, bypass=self.bypass)

    # ── buffer ───────────────────────────────────────────────────────────────

    def flush_buffer(self) -> tuple[int, int]:
        return flush_buffer(verbose=True)

    # ── status ───────────────────────────────────────────────────────────────

    def status(self) -> None:
        _print_status()


# ─────────────────────────────────────────────────────────────────────────────
# CLI helpers
# ─────────────────────────────────────────────────────────────────────────────

def _print_status() -> None:
    print("\n" + "─" * 60)
    print("  drive_manager — status")
    print("─" * 60)

    # rclone reachability
    _log("Checking Drive connection...")
    reachable = _rclone_check()
    print(f"  Drive reachable : {'YES ✓' if reachable else 'NO ✗  (check internet / rclone config)'}")
    print(f"  DRIVE_ROOT      : {DRIVE_ROOT}")
    print(f"  Collar folder   : {DRIVE_ROOT}/{DRIVE_COLLAR_PREFIX}/")
    print(f"  LOCAL_ROOT      : {LOCAL_ROOT}")

    # dirty flags
    print("\n  Sync flags:")
    for name, path in _FLAG_FILES.items():
        state = _read_flag(name)
        status = state.get("status", "clean")
        icon   = "✓" if status == "clean" else "⚠ DIRTY"
        extra  = ""
        if status == "dirty":
            extra = (f"  session={state.get('session_id','?')}  "
                     f"since={state.get('pending_since','?')[:19]}  "
                     f"caller={state.get('caller','?')}")
        print(f"    {name:10s}  {icon}{extra}")

    # buffer
    pending = list(PENDING_DIR.glob("*.meta.json")) if PENDING_DIR.exists() else []
    print(f"\n  Buffer pending  : {len(pending)} file(s)")
    for mp in pending[:10]:
        try:
            with open(mp) as f:
                m = json.load(f)
            print(f"    {Path(m['buffered_local']).name}  "
                  f"attempts={m.get('attempts',1)}/{MAX_ATTEMPTS}  "
                  f"status={m.get('status','?')}")
        except Exception:
            pass

    if reachable and pending:
        print("\n  Flushing buffer...")
        succ, rem = flush_buffer(verbose=True)
        print(f"  Buffer flush: {succ} succeeded, {rem} remaining")

    print()


def _scan_collar_csv(csv_path: Path, kind: str) -> "dict | None":
    """
    Cheap checks before uploading a collar CSV (it may be several GB, so only
    the header, the first rows and the last line are read):
      - the name fits COLLAR_NAME_FORMATS and says this kind,
      - the header has AnimalId, datetime and this kind's columns,
      - the first data rows parse,
      - the first and last rows' datetimes lie inside the name's window
        (± 1 day; outside → warning only — it may just be sorted by animal).
    Returns parse_collar_filename(...) plus "size", or None (SKIP logged).
    """
    import pandas as _pd

    info = parse_collar_filename(csv_path.name)
    if info is None:
        _log(f"  SKIP {csv_path.name} — name fits neither {' nor '.join(COLLAR_NAME_FORMATS)}")
        return None
    if info["kind"] != kind:
        other = {"kinetic": "upload-kinetics", "behavior": "upload-behavior"}[info["kind"]]
        _log(f"  SKIP {csv_path.name} — named {info['kind']} data (upload it with {other})")
        return None
    header = _collar_header(csv_path)
    need = ("AnimalId", "datetime") + _COLLAR_REQUIRED_COLS[kind]
    missing = [c for c in need if c not in header]
    if missing:
        _log(f"  SKIP {csv_path.name} — named {kind} data but lacks columns {missing}")
        return None
    try:
        head = _pd.read_csv(csv_path, usecols=list(need), nrows=1000)
    except Exception as e:
        _log(f"  SKIP {csv_path.name} — cannot read: {e}")
        return None
    if len(head) < 2:
        _log(f"  SKIP {csv_path.name} — fewer than 2 data lines")
        return None
    dts = _parse_datetimes(head["datetime"])
    if dts.isna().all():
        _log(f"  SKIP {csv_path.name} — no parseable datetime values")
        return None

    # last line, without reading the whole file
    last_dt = None
    with open(csv_path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        fh.seek(max(0, fh.tell() - 4096))
        tail = fh.read().decode("utf-8", "replace").strip().splitlines()
    if tail:
        cells = tail[-1].split(",")
        i = header.index("datetime")
        if len(cells) > i:
            last_dt = _parse_datetimes(_pd.Series([cells[i].strip()])).iloc[0]
    slack = timedelta(days=1)
    for label, dt in (("first row", dts.dropna().iloc[0]), ("last row", last_dt)):
        if dt is not None and not _pd.isna(dt) and not (
                info["start"] - slack <= dt.to_pydatetime() < info["end"] + slack):
            _log(f"  WARNING {csv_path.name}: {label} is at {dt}, outside the window its "
                 f"name says ({info['start']} – {info['end']}) — check the name")
    info["size"] = csv_path.stat().st_size
    return info


def _cmd_upload_collar(dir_path: str, kind: str) -> None:
    """
    Upload the collar CSVs of one kind ("kinetic" | "behavior") from a
    directory to Drive's collar folder (cli.yaml storage.collar_folder),
    keeping their names. Files of the other kind, or whose name fits neither
    COLLAR_NAME_FORMATS, are skipped with a reason, so one folder holding both
    exports can be passed to both commands.

    A file already on Drive with the same name and size is skipped; same name
    but a different size replaces the Drive copy (a re-export) — the local day
    cache notices the size change and rebuilds on next use.
    """
    if kind not in COLLAR_KINDS:
        raise ValueError(f"_cmd_upload_collar: kind must be one of {COLLAR_KINDS}, got {kind!r}")

    p = Path(dir_path).expanduser().resolve()
    if not p.exists():
        _log(f"ERROR: path not found: {p}")
        sys.exit(1)
    if not p.is_dir():
        _log(f"ERROR: expected a directory, got a file: {p}")
        sys.exit(1)

    csv_files = sorted(p.glob("*.csv"))
    if not csv_files:
        _log(f"No .csv files found in: {p}")
        return
    _log(f"Scanning {len(csv_files)} CSV file(s) in {p} for {kind} data ...")

    on_drive = _list_drive_collar_files()
    if on_drive is None:
        _log("  WARNING: Drive listing failed — files already there will be uploaded again")
        on_drive = {}

    uploaded = skipped = failed = 0
    write_file._batch_mode = True
    interrupted = False
    try:
        for csv_path in csv_files:
            if _STOP:
                _log("Stopping batch — Ctrl+C received. Files not yet processed are untouched.")
                interrupted = True
                break
            info = _scan_collar_csv(csv_path, kind)
            if info is None:
                skipped += 1
                continue
            name = csv_path.name
            if on_drive.get(name) == info["size"]:
                _log(f"  SKIP {name} — already on Drive (same size)")
                skipped += 1
                continue
            if name in on_drive:
                _log(f"  Replacing {name} on Drive (size {on_drive[name]:,} → {info['size']:,})")
            _log(f"  Uploading {name}  ({info['size'] / 1e6:,.0f} MB, "
                 f"{info['start']:%Y-%m-%d %H:%M} – {info['end']:%Y-%m-%d %H:%M})")
            if write_file(csv_path, f"{DRIVE_COLLAR_PREFIX}/{name}", caller="drive_manager_cli"):
                uploaded += 1
            else:
                _log(f"  Buffered : {name} (upload failed — will retry)")
                failed += 1
    finally:
        write_file._batch_mode = False

    _flush_upload_log()
    print()
    status = "INTERRUPTED" if interrupted else "complete"
    _log(f"Batch {status} — {uploaded} uploaded, {skipped} skipped, {failed} buffered for retry"
         + (f"  ({len(csv_files) - uploaded - skipped - failed} not started)" if interrupted else ""))


def _cmd_upload_ledger(path: str) -> None:
    """Upload calving_ledger.csv to Drive."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        _log(f"ERROR: file not found: {p}")
        sys.exit(1)
    dest = p.name
    ok = write_file(p, dest, caller="drive_manager_cli")
    if ok:
        _log(f"Uploaded ledger: {p.name}  →  {DRIVE_ROOT}/{dest}")
    else:
        _log(f"Upload failed — {p.name} buffered for retry")


def _cmd_list_sessions() -> None:
    """List session folders on Drive."""
    _log(f"Listing sessions on Drive: {DRIVE_ROOT}/{DRIVE_OUTPUTS_PREFIX}/")
    r = subprocess.run(
        ["rclone", "lsd", f"{DRIVE_ROOT}/{DRIVE_OUTPUTS_PREFIX}/"],
        capture_output=True, text=True, timeout=30
    )
    if r.returncode != 0:
        _log(f"ERROR: {r.stderr.strip()}")
        sys.exit(1)
    if not r.stdout.strip():
        print("  (no sessions on Drive yet)")
    else:
        for line in r.stdout.strip().splitlines():
            print(f"  {line.strip()}")


def _cmd_pull_db() -> None:
    """Manually pull DB from Drive to local."""
    try:
        path = pull_db(allow_stale=False)
        _log(f"DB pulled to: {path}")
    except DriveUnavailableError as e:
        _log(f"ERROR: {e}")
        sys.exit(1)


def _cmd_clear_flag(flag_name: str) -> None:
    """Manually clear a dirty flag (emergency use)."""
    if flag_name not in _FLAG_FILES:
        _log(f"ERROR: unknown flag '{flag_name}'. "
             f"Valid flags: {list(_FLAG_FILES.keys())}")
        sys.exit(1)
    mark_clean(flag_name)
    _log(f"Flag '{flag_name}' cleared.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

def _parse_cli() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="drive_manager — Google Drive sync manager for vcf-ctp",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Commands:
  status                  Check Drive connection, dirty flags, and buffer
  retry-buffer            Attempt upload of all buffered files
  pull-db                 Pull DB from Drive to local
  list-sessions           List session folders on Drive
  upload-kinetics DIR     Upload the kinetic CSVs in DIR to the collar folder (names kept)
  upload-behavior DIR     Upload the behavior CSVs in DIR to the collar folder (names kept)
  upload-ledger   FILE    Upload calving_ledger.csv to Drive
  clear-flag      NAME    Manually clear a dirty flag (db|parquet|gallery)
        """
    )
    ap.add_argument("command", choices=[
        "status", "retry-buffer", "pull-db", "list-sessions",
        "upload-kinetics", "upload-behavior", "upload-ledger", "clear-flag"
    ])
    ap.add_argument("argument", nargs="?", default="",
                    help="File path or flag name depending on command")
    return ap.parse_args()


def main() -> None:
    args = _parse_cli()

    # Ensure local dirs exist
    LOCAL_ROOT.mkdir(parents=True, exist_ok=True)
    BUFFER_DIR.mkdir(parents=True, exist_ok=True)
    PENDING_DIR.mkdir(parents=True, exist_ok=True)

    cmd = args.command
    arg = args.argument

    if cmd == "status":
        _print_status()

    elif cmd == "retry-buffer":
        _log("Flushing upload buffer...")
        succ, rem = flush_buffer(verbose=True)
        _log(f"Done: {succ} succeeded, {rem} remaining")

        # Re-check flags after flush
        for flag in _FLAG_FILES:
            state = _read_flag(flag)
            if state.get("status") == "dirty":
                # Check if any pending files for this flag are now gone
                pending = list(PENDING_DIR.glob("*.meta.json"))
                if not pending:
                    mark_clean(flag)
                    _log(f"Flag '{flag}' cleared (no more pending files)")

    elif cmd == "pull-db":
        _cmd_pull_db()

    elif cmd == "list-sessions":
        _cmd_list_sessions()

    elif cmd == "upload-kinetics":
        if not arg:
            _log("ERROR: provide a directory path:  upload-kinetics /path/to/collar_data/")
            sys.exit(1)
        _cmd_upload_collar(arg, "kinetic")

    elif cmd == "upload-behavior":
        if not arg:
            _log("ERROR: provide a directory path:  upload-behavior /path/to/collar_data/")
            sys.exit(1)
        _cmd_upload_collar(arg, "behavior")

    elif cmd == "upload-ledger":
        if not arg:
            _log("ERROR: provide a file path:  upload-ledger calving_ledger.csv")
            sys.exit(1)
        _cmd_upload_ledger(arg)

    elif cmd == "clear-flag":
        if not arg:
            _log("ERROR: provide a flag name: clear-flag db|parquet|gallery")
            sys.exit(1)
        _cmd_clear_flag(arg)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        # Fallback: signal handler sets _STOP but if something blocks long enough
        # for a second Ctrl+C to arrive, catch it cleanly here.
        print("\n[drive_manager] Interrupted.", flush=True)
        # Flush any log rows that were staged before the interrupt
        try:
            _flush_upload_log()
        except Exception:
            pass
        sys.exit(130)   # standard exit code for SIGINT
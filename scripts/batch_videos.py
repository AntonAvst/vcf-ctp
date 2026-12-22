#!/usr/bin/env python3
"""
batch_videos.py — find the videos batch_runner.py has tracked, and get a
playable local copy of one of them plus its per-session outputs.

Used by display_tracks.py when it is started without --video:

    1. read <staging>/state.json (batch_runner's record, read only), plus the
       shared queue's done markers on Drive (batch_queue/done/), so videos
       tracked by another machine are listed too ("other machine")
    2. list the dates that have tracked videos → pick one
    3. list that date's tracked videos → pick one
    4. session outputs: outputs/<sid>/tracks.db + kps_part*.parquet, pulled
       from Drive into <cache>/sessions/<sid>/ (skipped if already there with
       the same sizes; a video still waiting for upload uses its local outdir)
    5. the video itself, first match wins:
         a. already in <cache>/videos/
         b. anywhere under ~/thesis_workspace (same name and size; the batch
            staging folder and output folders are skipped)
         c. its date folder on Drive (batch_runner --drive-videos, also tried by
            name for videos known only from a done marker), or any loose copy
            under the batch's drive folder → downloaded
         d. its zip: batch_runner's own copy if it is complete on disk (read
            only), else the zip is downloaded to <cache>/zips/; only this video
            is extracted, to <cache>/videos/, and a zip downloaded here is
            deleted straight after.

Safe to use while batch_runner.py is running: it only reads state.json
(written atomically by the runner), never takes the runner's lock, never writes
into the staging folder, and keeps --min-free-gb free like the runner does.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import drive_manager as dmod
from batch_runner import zip_member_name, fmt_gb, free_bytes, GB

WORKSPACE = Path("~/thesis_workspace").expanduser()
DEFAULT_STAGING = WORKSPACE / "batch"
DEFAULT_CACHE = WORKSPACE / "display_cache"
DEFAULT_DRIVE_FOLDER = "raw_data"          # batch_runner --drive-folder default
DRIVE_VIDEOS_FOLDER = "raw_data/videos"    # batch_runner --drive-videos default: <folder>/<YYYY-MM-DD>/
BOARD_DONE = "batch_queue/done"            # batch_runner's shared queue: <session_id>__<machine>.json
SHOWABLE = ("done", "upload_pending")      # tracked; outputs on Drive / still local
SESSION_PATTERNS = ("tracks.db", "run_info.json")
_SKIP_DIRS = {".git", "__pycache__", "crops", "qa_masks", "outputs", ".buffer",
              "node_modules", "zips"}
_DATE_RE = re.compile(r"_S(\d{4})(\d{2})(\d{2})(\d{2})(\d{2})(\d{2})")
_END_RE = re.compile(r"_E\d{8}(\d{2})(\d{2})\d{2}")


def log(msg: str) -> None:
    print(f"[viewer] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# batch state (read only)
# ─────────────────────────────────────────────────────────────────────────────

def load_state(staging: Path, required: bool = True) -> dict:
    p = Path(staging).expanduser() / "state.json"
    if not p.exists():
        if not required:
            return {}
        raise SystemExit(f"No batch record at {p} — run batch_runner.py first, "
                         f"or pass --video / --staging")
    for _ in range(3):                      # the runner replaces it atomically; retry a torn read anyway
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            time.sleep(0.5)
    raise SystemExit(f"Could not read {p}")


def _entry(name: str, v: dict) -> dict:
    m = _DATE_RE.search(Path(name).stem)
    date = f"{m[1]}-{m[2]}-{m[3]}" if m else "unknown date"
    start = f"{m[4]}:{m[5]}" if m else "?"
    e = _END_RE.search(Path(name).stem)
    end = f"{e[1]}:{e[2]}" if e else "?"
    return dict(name=name, date=date, time=f"{start}–{end}", v=v,
                sort=(m.group(0) if m else "", name))


def tracked_videos(state: dict, markers: dict[str, dict] | None = None) -> list[dict]:
    """One entry per video batch_runner has finished tracking: this machine's
    state.json first, then videos known only from done markers on Drive
    (markers = {session_id: marker}, as read by drive_done_markers)."""
    out, seen_sid, seen_name = [], set(), set()
    for name, v in state.get("videos", {}).items():
        if v.get("status") not in SHOWABLE or not v.get("session_id"):
            continue
        out.append(_entry(name, v))
        seen_sid.add(v["session_id"])
        seen_name.add(name)
    for sid, mk in sorted((markers or {}).items()):
        name = mk.get("video")
        if sid in seen_sid or not name or name in seen_name:
            continue
        out.append(_entry(name, {"status": "done", "session_id": sid,
                                 "machine": mk.get("machine"), "remote": True}))
        seen_sid.add(sid)
        seen_name.add(name)
    return sorted(out, key=lambda x: x["sort"])


def drive_done_markers(cache: Path) -> dict[str, dict] | None:
    """{session_id: {machine, video, finished}} from the shared queue's done
    markers on Drive (DRIVE_ROOT/batch_queue/done/<session_id>__<machine>.json),
    or None if Drive can't be reached. The markers are copied into
    <cache>/done_markers/ with one rclone call (only new ones are fetched);
    several machines may have a marker for one video: any will do."""
    local = Path(cache).expanduser() / "done_markers"
    local.mkdir(parents=True, exist_ok=True)
    try:
        r = subprocess.run(["rclone", "copy", "--include", "*.json",
                            f"{dmod.DRIVE_ROOT}/{BOARD_DONE}/", str(local)],
                           capture_output=True, text=True, timeout=300)
    except Exception as e:
        log(f"could not read the shared queue on Drive: {e}")
        return None
    if r.returncode != 0 and "not found" not in (r.stderr or "").lower():
        log(f"could not read the shared queue on Drive: {(r.stderr or '').strip()[-300:]}")
        return None
    return read_done_markers(local)


def read_done_markers(folder: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for f in sorted(Path(folder).glob("*.json")):
        sid, sep, machine = f.stem.rpartition("__")
        if not sep or not sid:
            continue
        try:
            mk = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(mk, dict) and mk.get("video"):
            mk.setdefault("machine", machine)
            out.setdefault(sid, mk)
    return out


def _choose(prompt: str, labels: list[str]) -> int:
    for i, lab in enumerate(labels, 1):
        print(f"  {i:>3}) {lab}")
    while True:
        try:
            s = input(f"{prompt} [1-{len(labels)}, q to quit]: ").strip()
        except EOFError:
            raise SystemExit(0)
        if s.lower() in ("q", "quit", "exit"):
            raise SystemExit(0)
        if s.isdigit() and 1 <= int(s) <= len(labels):
            return int(s) - 1
        print("  not a valid choice")


def pick_video(staging: Path, cache: Path) -> tuple[dict, dict]:
    """Interactive date → video picker. Returns (entry, state)."""
    state = load_state(staging, required=False)
    if not state:
        log(f"No batch record on this machine ({Path(staging).expanduser() / 'state.json'}) "
            f"— listing only videos from the shared queue on Drive")
    markers = drive_done_markers(cache)
    if markers is None:
        log("WARNING: Drive not reachable — listing only videos tracked on this machine")
        if not state:
            raise SystemExit("Nothing to list: no batch record here and Drive not reachable "
                             "(pass --video)")
    vids = tracked_videos(state, markers)
    if not vids:
        raise SystemExit("batch_runner hasn't finished tracking any video yet "
                         f"({Path(staging).expanduser() / 'state.json'})")
    by_date = defaultdict(list)
    for e in vids:
        by_date[e["date"]].append(e)
    dates = sorted(by_date)
    total = len(state.get("videos", {}))
    other = sum(1 for e in vids if e["v"].get("remote"))
    print(f"\nTracked videos: {len(vids)} ({len(vids) - other} on this machine, of {total} "
          f"in its batch record; {other} by another machine)\n")
    i = _choose("Date", [f"{d}   ({len(by_date[d])} video(s))" for d in dates])
    day = by_date[dates[i]]
    print(f"\n{dates[i]}:")
    labels = []
    for e in day:
        v = e["v"]
        local = "✓ local" if (cache / "videos" / e["name"]).exists() else ""
        pend = "  (outputs not on Drive yet)" if v["status"] == "upload_pending" else ""
        if v.get("remote"):
            labels.append(f"{e['time']} (other machine: {v.get('machine') or '?'})  "
                          f"{e['name']}  {local}")
        else:
            labels.append(f"{e['time']}  {e['name']}  {fmt_gb(v.get('size'))}  "
                          f"{v.get('frames') or '?'} frames  {local}{pend}")
    j = _choose("Video", labels)
    return day[j], state


# ─────────────────────────────────────────────────────────────────────────────
# Drive helpers
# ─────────────────────────────────────────────────────────────────────────────

def _rclone_lsf(remote: str, recursive: bool) -> dict[str, int] | None:
    cmd = ["rclone", "lsf", "--files-only", "--format", "sp", "--separator", "|"]
    if recursive:
        cmd.append("-R")
    try:
        r = subprocess.run(cmd + [remote], capture_output=True, text=True, timeout=600)
    except Exception as e:
        log(f"rclone lsf failed: {e}")
        return None
    if r.returncode != 0:
        if "not found" in (r.stderr or "").lower():
            return {}
        log(f"rclone lsf {remote} failed: {(r.stderr or '').strip()[-300:]}")
        return None
    out = {}
    for line in r.stdout.splitlines():
        size, _, rel = line.strip().partition("|")
        if rel:
            out[rel] = int(size)
    return out


def _download(rel: str, dest: Path, size: int) -> bool:
    """DRIVE_ROOT/rel → dest (via dest.part), with a progress line every 20 s."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(1, 4):
        log(f"downloading {rel} ({fmt_gb(size)}), attempt {attempt}/3 ...")
        t0 = time.time()
        proc = subprocess.Popen(["rclone", "copyto", "--retries", "5", "--low-level-retries", "20",
                                 f"{dmod.DRIVE_ROOT}/{rel}", str(part)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        done = threading.Event()

        def _progress():
            while not done.wait(20):
                got = part.stat().st_size if part.exists() else 0
                el = time.time() - t0
                rate = got / max(el, 1e-6)
                eta = (size - got) / rate if rate > 0 else 0
                log(f"  {fmt_gb(got)} / {fmt_gb(size)}  ({rate / 1e6:,.0f} MB/s, ~{eta / 60:.0f} min left)")
        threading.Thread(target=_progress, daemon=True).start()
        try:
            _, err = proc.communicate()
        except KeyboardInterrupt:
            proc.terminate()
            part.unlink(missing_ok=True)
            raise
        finally:
            done.set()
        if proc.returncode == 0 and part.exists() and (size < 0 or part.stat().st_size == size):
            part.replace(dest)
            log(f"  downloaded in {(time.time() - t0) / 60:.1f} min")
            return True
        log(f"  download failed (rclone exit {proc.returncode}): {(err or '').strip()[-300:]}")
        part.unlink(missing_ok=True)
        time.sleep(10 * attempt)
    return False


def _disk_ok(paths: list[Path], need: int, min_free_gb: float, what: str) -> bool:
    host = Path("/mnt/d")                   # WSL's virtual disk lives here (as batch_runner checks)
    paths = list(paths) + ([host] if host.exists() else [])
    short = [(p, free_bytes(p)) for p in paths if free_bytes(p) < need + min_free_gb * GB]
    if short:
        log(f"Not enough disk for {what}: need {fmt_gb(need)} + {min_free_gb:g} GB kept free; "
            f"free: " + ", ".join(f"{p} {fmt_gb(f)}" for p, f in short))
        return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# session outputs (tracks.db + kps parquets)
# ─────────────────────────────────────────────────────────────────────────────

def ensure_session_files(session_id: str, cache: Path, v: dict | None = None) -> Path | None:
    """Local folder with this session's tracks.db (+ kps_part*.parquet), or None."""
    if v and v.get("status") == "upload_pending" and v.get("outdir"):
        od = Path(v["outdir"])
        if (od / "tracks.db").exists():
            log(f"Session outputs not on Drive yet — reading the local copy {od}")
            return od
    dest = Path(cache) / "sessions" / session_id
    remote = f"{dmod.DRIVE_OUTPUTS_PREFIX}/{session_id}"
    listing = _rclone_lsf(f"{dmod.DRIVE_ROOT}/{remote}/", recursive=False)
    if listing is None:                     # Drive unreachable → use whatever is cached
        if (dest / "tracks.db").exists():
            log(f"Drive not reachable — using cached session outputs in {dest}")
            return dest
        log(f"Drive not reachable and no cached outputs for {session_id}")
        return None
    if "tracks.db" not in listing:
        return None
    want = {n: s for n, s in listing.items()
            if n in SESSION_PATTERNS or (n.startswith("kps_part") and n.endswith(".parquet"))}
    dest.mkdir(parents=True, exist_ok=True)
    for stale in dest.glob("kps_part*.parquet"):        # parts dropped by a re-track
        if stale.name not in want:
            stale.unlink()
    todo = {n: s for n, s in want.items()
            if not ((dest / n).exists() and (dest / n).stat().st_size == s)}
    if todo:
        log(f"Pulling {len(todo)} session file(s) for {session_id} "
            f"({fmt_gb(sum(todo.values()))}) → {dest}")
    for n, s in sorted(todo.items()):
        if not _download(f"{remote}/{n}", dest / n, s):
            log(f"WARNING: could not pull {n}")
            if n == "tracks.db":
                return None
    return dest


# ─────────────────────────────────────────────────────────────────────────────
# the video
# ─────────────────────────────────────────────────────────────────────────────

def _find_local(name: str, size: int | None, skip: set[Path]) -> Path | None:
    if not WORKSPACE.exists():
        return None
    for root, dirs, files in os.walk(WORKSPACE):
        rp = Path(root)
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS and (rp / d).resolve() not in skip]
        if name in files:
            p = rp / name
            if size is None or p.stat().st_size == size:
                return p
    return None


def _extract(zp: Path, src: dict, member: str, dest: Path, size: int | None) -> bool:
    m = (src.get("members") or {}).get(member) or {}
    tmp = dest.with_name(dest.name + ".part")
    try:
        with zipfile.ZipFile(zp) as zf:     # stays readable even if the runner deletes zp meanwhile
            zip_name = m.get("zip_name")
            if not zip_name:
                zip_name = next((i.filename for i in zf.infolist()
                                 if Path(zip_member_name(i)).name == Path(member).name), None)
            if not zip_name:
                log(f"{Path(member).name} is not in {zp.name}")
                return False
            log(f"extracting {Path(member).name} from {zp.name} ...")
            with zf.open(zip_name) as fin, open(tmp, "wb") as fout:
                shutil.copyfileobj(fin, fout, 16 << 20)
    except (zipfile.BadZipFile, OSError, KeyError) as e:
        tmp.unlink(missing_ok=True)
        log(f"extraction failed: {e}")
        return False
    if size and tmp.stat().st_size != size:
        log(f"extracted {tmp.stat().st_size} bytes, expected {size}")
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dest)
    return True


def ensure_video(entry: dict, state: dict, staging: Path, cache: Path,
                 drive_folder: str = DEFAULT_DRIVE_FOLDER, min_free_gb: float = 25.0) -> Path:
    name, v = entry["name"], entry["v"]
    size = v.get("size")
    staging = Path(staging).expanduser().resolve()
    vdir = Path(cache) / "videos"
    dest = vdir / name

    if v.get("remote"):                     # known only from a done marker on Drive
        return _ensure_remote_video(entry, cache, drive_folder, min_free_gb)
    # a. cache
    if dest.exists() and (not size or dest.stat().st_size == size):
        log(f"Video already local: {dest}")
        return dest
    # b. anywhere in thesis_workspace
    found = _find_local(name, size, skip={staging, Path(cache).resolve()})
    if found:
        log(f"Video found locally: {found}")
        return found
    src = state.get("sources", {}).get(v.get("source"), {})
    if src.get("kind") == "local_dir":
        p = Path((src.get("members") or {}).get(v.get("member"), {}).get("path", ""))
        if p.is_file():
            log(f"Video in the batch's local folder: {p}")
            return p
    if src.get("kind") == "drive_dir":
        rel = (src.get("members") or {}).get(v.get("member"), {}).get("rel")
        if rel:
            if not _disk_ok([vdir.parent], size or 0, min_free_gb, name):
                raise SystemExit(1)
            log(f"Downloading {rel} ...")
            if _download(rel, dest, size or -1):
                return dest
            log(f"Could not download {rel} — looking elsewhere on Drive")
    # c. loose copy on Drive
    log(f"Looking for a loose copy of {name} on Drive ({drive_folder}/) ...")
    listing = _rclone_lsf(f"{dmod.DRIVE_ROOT}/{drive_folder.strip('/')}/", recursive=True) or {}
    loose = next((rel for rel, s in listing.items()
                  if Path(rel).name == name and (not size or s == size)), None)
    if loose:
        if not _disk_ok([vdir.parent], size or 0, min_free_gb, name):
            raise SystemExit(1)
        if _download(f"{drive_folder.strip('/')}/{loose}", dest, size or -1):
            return dest
        raise SystemExit(f"Could not download {loose}")
    # d. its zip
    if src.get("kind") == "local_zip":
        zp = Path(src["ref"])
        if not zp.exists():
            raise SystemExit(f"The batch's local zip is gone: {zp}")
        if not _disk_ok([vdir.parent], size or 0, min_free_gb, name):
            raise SystemExit(1)
        vdir.mkdir(parents=True, exist_ok=True)
        if _extract(zp, src, v["member"], dest, size):
            return dest
        raise SystemExit("Extraction failed")
    if src.get("kind") != "drive_zip":
        raise SystemExit(f"Don't know where {name} came from (source {v.get('source')!r})")
    runner_copy = staging / "zips" / src["ref"].replace("/", "__")
    vdir.mkdir(parents=True, exist_ok=True)
    if runner_copy.exists() and runner_copy.stat().st_size == src.get("size"):
        log(f"Using batch_runner's copy of {src['name']} (read only)")
        if not _disk_ok([vdir.parent], size or 0, min_free_gb, name):
            raise SystemExit(1)
        if _extract(runner_copy, src, v["member"], dest, size):
            return dest
    zsize = src.get("size") or 0
    if not _disk_ok([vdir.parent], zsize + (size or 0), min_free_gb, f"{src['name']} + {name}"):
        raise SystemExit(1)
    zp = Path(cache) / "zips" / src["ref"].replace("/", "__")
    try:
        if not (zp.exists() and zp.stat().st_size == zsize):
            if not _download(src["ref"], zp, zsize):
                raise SystemExit(f"Could not download {src['ref']}")
        if not _extract(zp, src, v["member"], dest, size):
            raise SystemExit("Extraction failed")
    finally:
        zp.unlink(missing_ok=True)          # keep only the video
        zp.with_name(zp.name + ".part").unlink(missing_ok=True)
    log(f"Video saved: {dest}  (zip deleted)")
    return dest


def _ensure_remote_video(entry: dict, cache: Path, drive_folder: str,
                         min_free_gb: float) -> Path:
    """A video tracked by another machine: this machine's state.json has no
    size or source for it. Try the cache, anything under ~/thesis_workspace
    (by name), then its date folder on Drive (raw_data/videos/<date>/, where
    batch_runner --drive-videos reads it), then a loose copy anywhere under
    drive_folder."""
    name, date = entry["name"], entry["date"]
    vdir = Path(cache) / "videos"
    dest = vdir / name
    if dest.exists() and dest.stat().st_size > 0:
        log(f"Video already local: {dest}")
        return dest
    found = _find_local(name, None, skip={Path(cache).resolve(), DEFAULT_STAGING.resolve()})
    if found:
        log(f"Video found locally: {found}")
        return found
    rel = size = None
    if date != "unknown date":
        listing = _rclone_lsf(f"{dmod.DRIVE_ROOT}/{DRIVE_VIDEOS_FOLDER}/{date}/", recursive=False)
        if listing and name in listing:
            rel, size = f"{DRIVE_VIDEOS_FOLDER}/{date}/{name}", listing[name]
    if rel is None:
        log(f"{name} is not in {DRIVE_VIDEOS_FOLDER}/{date}/ on Drive — "
            f"looking under {drive_folder}/ ...")
        listing = _rclone_lsf(f"{dmod.DRIVE_ROOT}/{drive_folder.strip('/')}/", recursive=True) or {}
        hit = next((r for r in sorted(listing) if Path(r).name == name), None)
        if hit:
            rel, size = f"{drive_folder.strip('/')}/{hit}", listing[hit]
    if rel is None:
        raise SystemExit(f"{name} was tracked by {entry['v'].get('machine') or 'another machine'}, "
                         f"but no copy was found here or on Drive. Get the video and run:\n"
                         f"  python3 display_tracks.py --video \"<path to {name}>\"")
    if not _disk_ok([vdir.parent], size, min_free_gb, name):
        raise SystemExit(1)
    if _download(rel, dest, size):
        return dest
    raise SystemExit(f"Could not download {rel}")
#!/usr/bin/env python3
"""
batch_runner.py — run every video in the Drive zips through track_and_dump.py,
unattended and resumable (batch Phase 1: tracking only).

For each zip (oldest name first):
    download it → for each video inside:
        check disk space → extract ONLY that video → run track_and_dump.py on it
        (its own process: a crash or leak can't affect the next video)
        → check every output file arrived on Drive with the right size
        → delete the extracted video and the local outputs
    → delete the zip once all its videos are done.

At any moment the disk holds one zip, one extracted video and one video's
outputs. Everything is recorded in <staging>/state.json, so after a crash,
reboot or Ctrl+C the same command picks up where it stopped: finished videos
are skipped, an interrupted one starts over (a partial video is never kept).

Requires cli.yaml track_and_dump.db_mode: session (each video writes its own
tracks.db; the shared DB is never touched and reconcile is not run).

Usage (from scripts/):
    python3 batch_runner.py plan                     # what would run, nothing downloaded
    python3 batch_runner.py run                      # everything under raw_data/ on Drive
    python3 batch_runner.py run --only 20260723.zip  # just these zips (pilot)
    python3 batch_runner.py run --local-zip ~/zip_probe/20260723.zip --no-drive-zips
    python3 batch_runner.py run --local-videos ~/thesis_workspace/raw_data/videos
    python3 batch_runner.py status                   # progress, failures, ETA, disk
    python3 batch_runner.py retry VIDEO_NAME|all     # make failed videos eligible again

    Pause gracefully (finish the current video, then stop):
        touch ~/thesis_workspace/batch/STOP          # delete the file before restarting
    Stop now: Ctrl+C (the current video is dropped and redone on the next run).

Local sources are never deleted: --local-zip files and --local-videos folders
are read only. Only zips this script downloaded itself are removed.
Run it inside tmux so closing the terminal doesn't stop it.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import config                                   # noqa: E402
import drive_manager as dmod                    # noqa: E402  (reads cli.yaml storage:)

VIDEO_EXTENSIONS = {".mp4", ".ts", ".avi", ".mov", ".mkv"}
STATE_VERSION = 1
GB = 1e9

# Disk estimate for one video while it is processed: the extracted video, plus
# its outputs (measured ~0.6 × the video's size), plus room for tracks.db.
OUTPUT_FACTOR = 1.0
WAIT_FOR_DISK_S = 600

_stop = {"now": False}
_child: dict = {"proc": None}


# ─────────────────────────────────────────────────────────────────────────────
# Small helpers
# ─────────────────────────────────────────────────────────────────────────────

class Log:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} [batch] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def fmt_gb(n) -> str:
    return f"{(n or 0) / GB:,.1f} GB"


def fmt_h(seconds) -> str:
    seconds = int(seconds or 0)
    d, rem = divmod(seconds, 86400)
    h, m = rem // 3600, (rem % 3600) // 60
    return (f"{d}d {h}h" if d else f"{h}h {m:02d}m")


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


# ─────────────────────────────────────────────────────────────────────────────
# State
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


def drive_download(rel: str, dest: Path, size: int, log: Log) -> bool:
    """Download DRIVE_ROOT/rel to dest (via dest.part); True if complete."""
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        if _stop["now"]:
            return False
        t0 = time.time()
        log(f"  downloading {rel} ({fmt_gb(size)}), attempt {attempt}/3 ...")
        r = subprocess.run(["rclone", "copyto", "--retries", "5", "--low-level-retries", "20",
                            f"{dmod.DRIVE_ROOT}/{rel}", str(part)],
                           capture_output=True, text=True)
        if r.returncode == 0 and part.exists() and part.stat().st_size == size:
            part.replace(dest)
            dt = max(time.time() - t0, 1e-6)
            log(f"  downloaded in {fmt_h(dt)} ({size / dt / 1e6:,.0f} MB/s)")
            return True
        got = part.stat().st_size if part.exists() else 0
        log(f"  download failed (rclone exit {r.returncode}, {fmt_gb(got)} of {fmt_gb(size)}): "
            f"{(r.stderr or '').strip()[-300:]}")
        part.unlink(missing_ok=True)
        time.sleep(30 * attempt)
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
        host = getattr(args, "host_path", None)
        self.host_path = Path(host) if host and Path(host).exists() else None

    # ── sources ───────────────────────────────────────────────────────────────

    def refresh_sources(self) -> None:
        a, S = self.args, self.state.sources
        if not a.no_drive_zips:
            zips = drive_list_zips(a.drive_folder)
            for rel, size in sorted(zips.items()):
                key = f"drive:{rel}"
                if key not in S:
                    S[key] = {"kind": "drive_zip", "ref": rel, "name": Path(rel).name,
                              "size": size, "status": "pending", "added": now_iso()}
                elif S[key]["size"] != size and S[key]["status"] != "done":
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

    def selected_sources(self) -> list[str]:
        S = self.state.sources
        keys = sorted(S, key=lambda k: (S[k]["kind"] != "drive_zip", S[k]["name"]))
        only = set(self.args.only or [])
        if only:
            keys = [k for k in keys if S[k]["name"] in only or S[k]["ref"] in only]
            missing = only - {S[k]["name"] for k in keys} - {S[k]["ref"] for k in keys}
            if missing:
                raise SystemExit(f"--only: not found among the sources: {sorted(missing)}")
        if self.args.no_drive_zips:
            keys = [k for k in keys if S[k]["kind"] != "drive_zip"]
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
                m["duplicate_of"] = v["source"]

    # ── disk ──────────────────────────────────────────────────────────────────

    def wait_for_disk(self, need: int, what: str) -> bool:
        """Block until `need` bytes + margin are free (WSL side and, if given,
        the Windows drive behind WSL's virtual disk). False if told to stop."""
        margin = self.args.min_free_gb * GB
        warned = False
        while True:
            paths = [self.staging, dmod.LOCAL_ROOT] + ([self.host_path] if self.host_path else [])
            short = [(p, free_bytes(p)) for p in paths if free_bytes(p) < need + margin]
            if not short:
                return True
            if not warned:
                self.log(f"WAITING for disk space before {what}: need {fmt_gb(need)} + "
                         f"{self.args.min_free_gb:g} GB margin; free: "
                         + ", ".join(f"{p} {fmt_gb(f)}" for p, f in short)
                         + f". Re-checking every {WAIT_FOR_DISK_S // 60} min "
                           f"(free space, or touch {self.stop_file} to stop).")
                warned = True
            for _ in range(WAIT_FOR_DISK_S // 5):
                if self.should_stop():
                    return False
                time.sleep(5)

    def should_stop(self) -> bool:
        return _stop["now"] or self.stop_file.exists()

    # ── one source ────────────────────────────────────────────────────────────

    def zip_path(self, key: str) -> Path:
        src = self.state.sources[key]
        if src["kind"] == "local_zip":
            return Path(src["ref"])
        return self.zips_dir / src["ref"].replace("/", "__")

    def ensure_zip(self, key: str) -> Path | None:
        src = self.state.sources[key]
        zp = self.zip_path(key)
        if src["kind"] == "drive_zip":
            if not (zp.exists() and zp.stat().st_size == src["size"]):
                zp.unlink(missing_ok=True)
                if not self.wait_for_disk(src["size"], f"downloading {src['name']}"):
                    return None
                src["status"] = "downloading"; self.state.save()
                if not drive_download(src["ref"], zp, src["size"], self.log):
                    src["status"] = "pending"; self.state.save()
                    return None
        if "members" not in src:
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
                src["status"] = "pending"; self.state.save()
                return None
            src["members"] = members
            self.log(f"  {src['name']}: {len(members)} video(s), "
                     f"{fmt_gb(sum(m['size'] for m in members.values()))}")
            self._register_videos(key)
        src["status"] = "open"; self.state.save()
        return zp

    def process_source(self, key: str) -> None:
        S, V = self.state.sources, self.state.videos
        src = S[key]
        self.log(f"── {src['name']} ({src['kind']}, {fmt_gb(src.get('size'))}) ──")
        zp = None
        if src["kind"] in ("drive_zip", "local_zip"):
            zp = self.ensure_zip(key)
            if zp is None:
                return
        members = src.get("members", {})
        order = sorted(members, key=lambda m: Path(m).name)
        for member in order:
            if self.should_stop():
                return
            name = Path(member).name
            v = V[name]
            if v["source"] != key:
                if V[name]["status"] == "done":
                    continue
                self.log(f"  {name}: also in {v['source']} — handled there")
                continue
            tries = 0
            while (self._eligible(v) and not self.should_stop()
                   and tries <= self.args.max_attempts):
                self.process_video(key, member, zp)
                tries += 1
                if v["status"] in ("upload_pending", "pending"):
                    break       # Drive trouble or a stop: move on, picked up on a later pass
        if self.should_stop():
            return
        own = [V[Path(m).name] for m in members if V[Path(m).name]["source"] == key]
        pending = [v for v in own if self._eligible(v) or v["status"] == "running"]
        if not pending:
            failed = [v for v in own if v["status"] != "done"]
            src["status"] = "done_with_failures" if failed else "done"
            src["finished"] = now_iso()
            if src["kind"] == "drive_zip" and zp is not None and zp.exists():
                zp.unlink()
                self.log(f"  {src['name']}: all videos handled — deleted the downloaded zip")
            self.state.save()

    def _eligible(self, v: dict) -> bool:
        if v["status"] in ("pending", "running", "upload_pending"):
            return True
        return v["status"] == "failed" and v["attempts"] < self.args.max_attempts

    # ── one video ─────────────────────────────────────────────────────────────

    def extract(self, key: str, member: str, zp: Path | None) -> Path | None:
        src, name = self.state.sources[key], Path(member).name
        m = src["members"][member]
        if src["kind"] == "local_dir":
            return Path(m["path"])
        dest = self.video_dir / name
        if dest.exists() and dest.stat().st_size == m["size"]:
            return dest
        for stale in self.video_dir.iterdir():        # one video on disk at a time
            if stale.name != name:
                stale.unlink(missing_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        try:
            with zipfile.ZipFile(zp) as zf, zf.open(m["zip_name"]) as fin, open(tmp, "wb") as fout:
                shutil.copyfileobj(fin, fout, 16 << 20)     # CRC is checked at the end
        except (zipfile.BadZipFile, OSError) as e:
            tmp.unlink(missing_ok=True)
            self.log(f"  {name}: extraction failed ({e})")
            return None
        if tmp.stat().st_size != m["size"]:
            self.log(f"  {name}: extracted {tmp.stat().st_size} bytes, expected {m['size']}")
            tmp.unlink(missing_ok=True)
            return None
        tmp.replace(dest)
        return dest

    def process_video(self, key: str, member: str, zp: Path | None) -> None:
        S, V = self.state.sources, self.state.videos
        src, name = S[key], Path(member).name
        v = V[name]

        if v["status"] == "upload_pending":
            self.finish_uploads(name)
            return

        size = v["size"]
        if not self.wait_for_disk(int(size * (1 + OUTPUT_FACTOR)) if src["kind"] != "local_dir"
                                  else int(size * OUTPUT_FACTOR), f"tracking {name}"):
            return
        path = self.extract(key, member, zp)
        if path is None:
            v["attempts"] += 1
            v.update(status="failed", error="extraction failed", finished=now_iso())
            self.state.save()
            return

        done_before = [x for x in V.values() if x["status"] == "done"]
        self.log(f"▶ {name}  ({fmt_gb(size)}, attempt {v['attempts'] + 1}/{self.args.max_attempts}, "
                 f"{len(done_before)}/{len(V)} done so far)")
        log_path = self.logs_dir / f"{Path(name).stem}.log"
        res_path = self.results_dir / f"{Path(name).stem}.json"
        res_path.unlink(missing_ok=True)
        cmd = [sys.executable, str(SCRIPTS_DIR / "track_and_dump.py"),
               "--source", str(path), "--result_json", str(res_path)]
        if self.args.params:
            cmd += ["--params", self.args.params]
        if self.args.tracker_cmd:                      # tests only: a stand-in tracker
            cmd = self.args.tracker_cmd.split() + cmd[2:]
        env = dict(os.environ, PYTHONUNBUFFERED="1", TQDM_MININTERVAL="60")
        v.update(status="running", started=now_iso(), log=str(log_path))
        v.pop("error", None)
        self.state.save()

        t0 = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"\n===== {now_iso()} attempt {v['attempts'] + 1}: {' '.join(cmd)}\n")
            lf.flush()
            proc = subprocess.Popen(cmd, cwd=str(SCRIPTS_DIR), stdout=lf, stderr=subprocess.STDOUT,
                                    env=env, start_new_session=True)
            _child["proc"] = proc
            rc = proc.wait()
            _child["proc"] = None
        elapsed = time.time() - t0

        res = None
        if res_path.exists():
            try:
                res = next((r for r in json.loads(res_path.read_text())["results"]
                            if r.get("video") == path.name), None)
            except Exception:
                res = None

        if rc == 130 or (res and res.get("status") == "interrupted"):
            v.update(status="pending", error="interrupted (Ctrl+C) — will be redone")
            self.log(f"  {name}: interrupted after {fmt_h(elapsed)} — will be redone from the start")
            self.state.save()
            return

        if rc in (0, 2) and res and res.get("status") == "ok":
            v.update(session_id=res["session_id"], frames=res.get("frames"),
                     processing_s=round(elapsed), uploads=res.get("uploads", []),
                     outdir=res.get("outdir"), tracked=now_iso())
            fps = (res.get("frames") or 0) / max(res.get("duration_s") or elapsed, 1e-6)
            self.log(f"  tracked {res.get('frames')} frames in {fmt_h(elapsed)} ({fps:.1f} fps) "
                     f"→ {res['session_id']}")
            if src["kind"] != "local_dir":
                path.unlink(missing_ok=True)            # tracking done: the video isn't needed
            v["status"] = "upload_pending"
            self.state.save()
            self.finish_uploads(name)
            return

        v["attempts"] += 1
        why = ("killed by the system (out of memory?)" if rc in (-9, 137)
               else f"exit code {rc}" + (f": {res.get('error')}" if res and res.get("error") else ""))
        v.update(status="failed", error=why, finished=now_iso())
        self.log(f"  FAILED {name} after {fmt_h(elapsed)} — {why}  (log: {log_path})")
        if src["kind"] != "local_dir":
            path.unlink(missing_ok=True)
        outdir = (res or {}).get("outdir")
        if outdir:
            self._remove_outdir(outdir)
        self.state.save()

    def finish_uploads(self, name: str) -> None:
        """Check every output of a tracked video is on Drive with the right
        size; re-upload what isn't (from the local copy); then delete the
        local outputs. Leaves the video 'upload_pending' if Drive can't be
        reached — retried on the next pass / run."""
        v = self.state.videos[name]
        sid, outdir = v["session_id"], Path(v["outdir"])
        remote_dir = f"outputs/{sid}"
        expected = {u["name"]: u["size"] for u in v.get("uploads", [])}
        for attempt in range(1, 4):
            on_drive = drive_list_files(remote_dir)
            if on_drive is None:
                self.log(f"  could not list {remote_dir} on Drive (attempt {attempt}/3)")
                time.sleep(60 * attempt)
                continue
            missing = [n for n, sz in expected.items() if on_drive.get(n) != sz]
            if not missing:
                break
            self.log(f"  {len(missing)} file(s) missing or wrong size on Drive: {missing} — "
                     f"re-uploading")
            for n in missing:
                f = outdir / n
                if not f.exists():
                    self.log(f"  local copy of {n} is gone — the video will be re-tracked")
                    v.update(status="failed", error=f"output {n} lost before upload",
                             finished=now_iso())
                    v["attempts"] += 1
                    self.state.save()
                    return
                drive_upload(f, f"{remote_dir}/{n}", self.log)
        else:
            self.log(f"  {name}: outputs not verified on Drive yet — kept locally in {outdir}, "
                     f"retried on the next pass")
            v.update(status="upload_pending", error="outputs not verified on Drive")
            self.state.save()
            return

        drop_pending_uploads(sid, self.log)
        log_path = Path(v.get("log", ""))
        if log_path.is_file():
            drive_upload(log_path, f"{remote_dir}/track_log.txt", self.log)
        self._remove_outdir(str(outdir))
        v.update(status="done", finished=now_iso())
        v.pop("error", None)
        self.state.save()
        self.log(f"  ✓ {name} verified on Drive ({len(expected)} files, "
                 f"{fmt_gb(sum(expected.values()))}); local copies removed")

    def _remove_outdir(self, outdir: str) -> None:
        p = Path(outdir).resolve()
        base = dmod.LOCAL_OUTPUTS_DIR.resolve()
        if p.parent == base and p.exists():          # never anything outside outputs/<sid>
            shutil.rmtree(p)

    # ── main loop ─────────────────────────────────────────────────────────────

    def run(self) -> int:
        if config.cli().track_and_dump.db_mode != "session":
            raise SystemExit("cli.yaml track_and_dump.db_mode must be 'session' for the batch "
                             "(each video its own tracks.db, no shared DB, no reconcile).")
        if self.stop_file.exists():
            raise SystemExit(f"{self.stop_file} exists — delete it to start.")
        self.refresh_sources()
        for v in self.state.videos.values():         # a crash/reboot mid-video
            if v["status"] == "running":
                v["status"] = "pending"
        self.state.save()

        keys = self.selected_sources()
        self.log(f"Run started: {len(keys)} source(s), staging {self.staging}, "
                 f"free {fmt_gb(free_bytes(self.staging))}"
                 + (f", host drive {self.host_path} free {fmt_gb(free_bytes(self.host_path))}"
                    if self.host_path else ""))
        for key in keys:
            if self.should_stop():
                break
            if self.state.sources[key]["status"] in ("done", "done_with_failures") and \
                    not any(self._eligible(v) for v in self.state.videos.values()
                            if v["source"] == key):
                continue
            self.process_source(key)

        # Videos tracked earlier whose outputs couldn't be verified on Drive yet
        for name, v in list(self.state.videos.items()):
            if v["status"] == "upload_pending" and not self.should_stop():
                self.log(f"Retrying the Drive check for {name}")
                self.finish_uploads(name)

        if self.stop_file.exists():
            self.log(f"Stopped by {self.stop_file} — delete it, then run the same command to continue.")
        elif _stop["now"]:
            self.log("Stopped by Ctrl+C — run the same command to continue.")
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
        unknown_zip_bytes = sum(s.get("size", 0) for s in S.values()
                                if "members" not in s and s["status"] == "pending")
        left_bytes = sum(v["size"] for v in V.values() if v["status"] != "done") + unknown_zip_bytes
        print()
        print("─" * 72)
        print(f"  Sources: {len(S)}   Videos known: {len(V)}  "
              + "  ".join(f"{k}={n}" for k, n in sorted(by.items())))
        for k in sorted(S, key=lambda k: S[k]["name"]):
            s = S[k]
            vs = [v for v in V.values() if v["source"] == k]
            nd = sum(v["status"] == "done" for v in vs)
            members = f"{nd}/{len(vs)} videos done" if "members" in s else "not opened yet"
            print(f"    {s['name']:<28} {s['status']:<19} {fmt_gb(s.get('size')):>10}  {members}")
        print(f"  Done: {len(done)} videos, {frames / 25 / 3600:,.1f} h of video "
              f"(at 25 fps) in {fmt_h(done_s)} of processing")
        if done_bytes and done_s:
            rate = done_s / done_bytes
            print(f"  Remaining: {fmt_gb(left_bytes)} of video → ~{fmt_h(left_bytes * rate)} "
                  f"at the speed so far")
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
        print("─" * 72)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _handle_sigint(sig, frame):
    if not _stop["now"]:
        _stop["now"] = True
        print("\n[batch] Ctrl+C — stopping the current video (it will be redone) and saving state...",
              flush=True)
    proc = _child.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.send_signal(signal.SIGINT)        # its own session: forward explicitly
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging", default="~/thesis_workspace/batch",
                    help="working folder: downloaded zip, extracted video, state.json, logs "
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
        p.add_argument("--only", action="append", metavar="NAME",
                       help="process only these sources (zip file name, e.g. 20260723.zip, "
                            "or folder path); repeatable")
        if name == "run":
            p.add_argument("--params", default=None, help="passed to track_and_dump.py")
            p.add_argument("--max-attempts", type=int, default=2,
                           help="tries per video before it is left as failed (default 2)")
            p.add_argument("--min-free-gb", type=float, default=25.0,
                           help="free space always kept on top of what a step needs (default 25)")
            p.add_argument("--host-path", default="/mnt/d",
                           help="Windows drive holding WSL's virtual disk; its free space is "
                                "checked too (default /mnt/d; ignored if absent)")
            p.add_argument("--tracker-cmd", default=None, help=argparse.SUPPRESS)
    sub.add_parser("status")
    p = sub.add_parser("retry")
    p.add_argument("video", help="video file name, or 'all' for every failed video")
    args = ap.parse_args()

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
                src["status"] = "pending"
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

#!/usr/bin/env python3
"""
rename_session.py — give a tracked video whose file name lost its camera name
its proper name, everywhere, without tracking it again.

    _17_S20260716000001_E20260716093628.mp4   (recorder wrote no camera name)
      → "רפת 38_17_S20260716000001_E20260716093628.mp4"
      → session cam38_17_S20260716000001_E20260716093628

Renaming the video on Drive alone is not enough: the session id and the camera
are also stored inside the tracks, the parquet files and the summary (the solve
reads the camera from there), and batch_runner.py would track the renamed video
again. So this script, in this order:

    1. downloads outputs/<old>/ and writes corrected copies of its files
    2. uploads them as outputs/<new>/ and compares every file with Drive
    3. adds the new session to the shared queue's done markers
    4. renames the video in raw_data/videos/<date>/
    5. moves outputs/<old>/ and its done markers to renamed_backup/<old>/ on Drive
    6. corrects this machine's batch record (state.json) and sets aside its
       local copy of the old summary

Nothing is deleted. A run that stops half way can simply be started again.
Steps 1-5 are needed once and can run while batch_runner.py is working. state.json
needs it stopped (it keeps that file in memory and would write the old name
back); if it is running, that part is left for a later run with --local-only. The
other machines need only step 6, so use --local-only there.

    python3 rename_session.py _17_S20260716000001_E20260716093628.mp4 --camera cam38            # shows the plan
    python3 rename_session.py _17_S20260716000001_E20260716093628.mp4 --camera cam38 --apply    # does it
    python3 rename_session.py _17_S20260716000001_E20260716093628.mp4 --camera cam38 --apply --local-only

The processing logs keep the old name (they record what ran);
pipeline_metrics.py matches the two through its RENAMED table.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import config
import drive_manager as dmod
from session_ids import make_session_id

WORK = Path("~/thesis_workspace").expanduser()
VIDEOS = "raw_data/videos"
DONE = "batch_queue/done"
BACKUP = "renamed_backup"


def log(msg: str) -> None:
    print(f"[rename] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Drive
# ─────────────────────────────────────────────────────────────────────────────

def remote(rel: str) -> str:
    return f"{dmod.DRIVE_ROOT}/{rel}"


def rclone(*args: str, show: bool = False) -> str:
    r = subprocess.run(["rclone", *args, *(["--progress", "--stats-one-line"] if show else [])],
                       stdout=None if show else subprocess.PIPE,
                       stderr=None if show else subprocess.PIPE, text=True)
    if r.returncode != 0:
        raise SystemExit(f"rclone {args[0]} failed: {(r.stderr or '').strip()[-400:]}\n"
                         "Nothing was deleted; run the same command again to continue.")
    return r.stdout or ""


def listing(rel: str) -> dict[str, int]:
    """{path: size} of every file under a Drive folder; {} if there is none."""
    r = subprocess.run(["rclone", "lsf", "-R", "--files-only", "--format", "sp", "--separator", "|",
                        remote(rel) + "/"], capture_output=True, text=True)
    if r.returncode != 0:
        if "not found" in r.stderr.lower():
            return {}
        raise SystemExit(f"could not list {rel} on Drive: {r.stderr.strip()[-300:]}")
    rows = (ln.partition("|") for ln in r.stdout.splitlines())
    return {p: int(s) for s, _, p in rows if p}


# ─────────────────────────────────────────────────────────────────────────────
# Corrected copies
# ─────────────────────────────────────────────────────────────────────────────

class Names:
    def __init__(self, video: str, code: str):
        cams = {c: name for name, c in config.params().camera_codes.items()}
        if code not in cams:
            raise SystemExit(f"--camera {code}: not in config/params.yaml ({', '.join(cams)})")
        self.camera = cams[code]
        self.old_video = Path(video).name
        if not self.old_video.startswith("_"):
            raise SystemExit(f"{self.old_video}: expected a name that starts with '_' "
                             "(the camera name in front of it is missing)")
        self.new_video = self.camera + self.old_video
        self.old, self.new = make_session_id(self.old_video), make_session_id(self.new_video)
        m = re.search(r"_S(\d{4})(\d{2})(\d{2})", self.old_video)
        if not m:
            raise SystemExit(f"{self.old_video}: no _S<date> in the name")
        self.date = "-".join(m.groups())


def fix_json(value, n: Names, key: str = ""):
    if isinstance(value, dict):
        return {k: fix_json(v, n, k) for k, v in value.items()}
    if key == "session_id" and value == n.old:
        return n.new
    if key == "camera_id":
        return n.camera
    if key in ("video", "video_path") and isinstance(value, str):
        return value.replace(n.old_video, n.new_video)
    return value


def fix_parquet(src: Path, dst: Path, n: Names) -> None:
    """Same rows in the same order (tracks.db points at row numbers), new session_id."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    f = pq.ParquetFile(src)
    schema = f.schema_arrow
    if "session_id" not in schema.names:
        shutil.copy2(src, dst)
        return
    i = schema.get_field_index("session_id")
    codec = f.metadata.row_group(0).column(0).compression if f.num_row_groups else "SNAPPY"
    with pq.ParquetWriter(dst, schema, compression=codec) as w:
        for g in range(f.num_row_groups):
            t = f.read_row_group(g)
            ids = set(t.column(i).unique().to_pylist())
            if ids - {n.old}:
                raise SystemExit(f"{src.name}: holds other sessions too ({ids}); stopped")
            w.write_table(t.set_column(i, schema.field(i), pa.array([n.new] * len(t), schema.field(i).type)))
    if pq.ParquetFile(dst).metadata.num_rows != f.metadata.num_rows:
        raise SystemExit(f"{src.name}: the corrected copy has a different number of rows; stopped")


def fix_db(src: Path, dst: Path, n: Names) -> None:
    shutil.copy2(src, dst)
    conn = sqlite3.connect(dst)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        for t in tables:
            if "session_id" in [c[1] for c in conn.execute(f"PRAGMA table_info({t})")]:
                conn.execute(f"UPDATE {t} SET session_id = ? WHERE session_id = ?", (n.new, n.old))
        conn.execute("UPDATE video_sessions SET camera_id = ?, video_path = replace(video_path, ?, ?) "
                     "WHERE session_id = ?", (n.camera, n.old_video, n.new_video, n.new))
        conn.commit()
        conn.execute("VACUUM")
        if conn.execute("SELECT COUNT(*) FROM video_sessions WHERE session_id = ? AND camera_id = ?",
                        (n.new, n.camera)).fetchone()[0] != 1:
            raise SystemExit("tracks.db: the session was not found in it; stopped")
    finally:
        conn.close()


def fix_folder(src: Path, dst: Path, n: Names) -> None:
    shutil.rmtree(dst, ignore_errors=True)              # only ever this script's own copies
    files = sorted(p for p in src.rglob("*") if p.is_file())
    for k, p in enumerate(files, 1):
        q = dst / p.relative_to(src)
        q.parent.mkdir(parents=True, exist_ok=True)
        if k % 20 == 0 or p.suffix == ".db":
            log(f"  correcting {k}/{len(files)}: {p.name}")
        if p.suffix == ".parquet":
            fix_parquet(p, q, n)
        elif p.suffix == ".db":
            fix_db(p, q, n)
        elif p.suffix == ".json":
            d = fix_json(json.loads(p.read_text(encoding="utf-8")), n)
            q.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
        else:
            shutil.copy2(p, q)                          # the tracking log and settings, as they were


# ─────────────────────────────────────────────────────────────────────────────
# Steps
# ─────────────────────────────────────────────────────────────────────────────

def on_drive(n: Names, apply: bool) -> None:
    day = f"{VIDEOS}/{n.date}"
    videos, old_out = listing(day), listing(f"outputs/{n.old}")
    markers = [m for m in listing(DONE) if m.startswith(n.old + "__")]
    has_old, has_new = n.old_video in videos, n.new_video in videos
    if has_old and has_new:
        raise SystemExit(f"both names are in {day}; look at them first")
    if not (has_old or has_new):
        raise SystemExit(f"{n.old_video} is not in {day} on Drive")
    if has_new and not old_out and not markers:
        log("Drive: already renamed")
        return
    if old_out and "tracks.db" not in old_out:
        raise SystemExit(f"outputs/{n.old} has no tracks.db; stopped")

    log("Drive:")
    if old_out:
        log(f"  outputs/{n.old}  →  outputs/{n.new}  ({len(old_out)} files, "
            f"{sum(old_out.values()) / 1e9:.1f} GB down and up again)")
    log(f"  {day}/{n.old_video}  →  {n.new_video}" + ("  (done)" if has_new else ""))
    log(f"  old outputs and {len(markers)} done marker(s)  →  {BACKUP}/{n.old}/")
    if not apply:
        return

    tmp = WORK / BACKUP / n.old
    if old_out:
        need = 2.2 * sum(old_out.values())
        tmp.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(tmp).free < need + 5e9:
            raise SystemExit(f"needs {need / 1e9 + 5:.0f} GB free disk space in {tmp}")
        log("downloading ...")
        rclone("copy", remote(f"outputs/{n.old}"), str(tmp / "original"), show=True)
        got = {str(p.relative_to(tmp / "original")): p.stat().st_size
               for p in (tmp / "original").rglob("*") if p.is_file()}
        if got != old_out:
            raise SystemExit("the download does not match Drive; run again")
        fix_folder(tmp / "original", tmp / "corrected", n)
        log("uploading ...")
        rclone("copy", str(tmp / "corrected"), remote(f"outputs/{n.new}"), show=True)
        rclone("check", str(tmp / "corrected"), remote(f"outputs/{n.new}"))
        log("  every uploaded file matches")
    elif "tracks.db" not in listing(f"outputs/{n.new}"):
        raise SystemExit(f"neither outputs/{n.old} nor outputs/{n.new} is on Drive; stopped")

    # the new done marker goes up before the video gets its new name, so no
    # running batch_runner ever sees an untracked video under the new name
    for m in markers:
        d = fix_json(json.loads(rclone("cat", remote(f"{DONE}/{m}"))), n)
        tmp.mkdir(parents=True, exist_ok=True)
        f = tmp / m.replace(n.old, n.new, 1)
        f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        rclone("copyto", str(f), remote(f"{DONE}/{f.name}"))
    if not any(m.startswith(n.new + "__") for m in listing(DONE)):
        raise SystemExit("no done marker for the new name on Drive; the video was not renamed")
    if has_old:
        rclone("moveto", remote(f"{day}/{n.old_video}"), remote(f"{day}/{n.new_video}"))
        log("video renamed")
    if old_out:
        rclone("moveto", remote(f"outputs/{n.old}"), remote(f"{BACKUP}/{n.old}/outputs"))
    for m in markers:
        rclone("moveto", remote(f"{DONE}/{m}"), remote(f"{BACKUP}/{n.old}/{m}"))
    log("Drive: done")


def on_this_machine(n: Names, staging: Path, summaries: Path, apply: bool, busy: bool) -> None:
    log("This machine:")
    p = staging / "state.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    V = d.get("videos", {})
    in_state = n.old_video in V or any(n.old_video in s.get("members", {}) for s in d.get("sources", {}).values())
    old_sum = summaries / n.old
    log(f"  {p}: " + ("old name  →  new name" if in_state else "nothing to change"))
    log(f"  {old_sum}: " + ("set aside" if old_sum.exists() else "nothing to change"))
    if not apply:
        return
    if in_state and busy:
        log("  state.json not changed: batch_runner is running and would write the old name back. "
            "Once it has stopped, run the same command with --local-only")
    elif in_state:
        shutil.copy2(p, p.with_name(f"state.before_rename_{n.old}.json"))
        v = V.pop(n.old_video, None)
        if v is not None:
            v = fix_json(v, n)
            if v.get("member"):
                v["member"] = v["member"].replace(n.old_video, n.new_video)
            V[n.new_video] = v
        for s in d["sources"].values():
            if s.get("kind") == "drive_dir" and n.old_video in s.get("members", {}):
                m = s["members"].pop(n.old_video)
                m["rel"] = m.get("rel", "").replace(n.old_video, n.new_video)
                s["members"][n.new_video] = m
        t = p.with_name(p.name + ".tmp")
        t.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8")
        t.replace(p)
    if old_sum.exists():
        dst = WORK / BACKUP / n.old / "local_summary"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            raise SystemExit(f"{dst} exists already; move {old_sum} out of the summaries by hand")
        shutil.move(str(old_sum), str(dst))
    log("This machine: done" + (", except state.json" if in_state and busy else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", help="the file name as it is now, starting with '_'")
    ap.add_argument("--camera", required=True, help="camera code from params.yaml: cam26, cam33, cam38")
    ap.add_argument("--apply", action="store_true", help="do it (default: only show the plan)")
    ap.add_argument("--local-only", action="store_true", help="only this machine's own records")
    ap.add_argument("--staging", default=str(WORK / "batch"), help="batch_runner's folder (default %(default)s)")
    ap.add_argument("--summaries", default=str(WORK / "identity" / "summaries"),
                    help="local session summaries (default %(default)s)")
    args = ap.parse_args()
    n = Names(args.video, args.camera)
    staging = Path(args.staging).expanduser()
    lock, busy = None, False
    if args.apply and staging.exists():
        lock = open(staging / "runner.lock", "a")       # held until exit
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            busy = True
    if not args.local_only:
        on_drive(n, args.apply)
    on_this_machine(n, staging, Path(args.summaries).expanduser(), args.apply, busy)
    if not args.apply:
        log("plan only, nothing changed; add --apply to do it")
    return 0


if __name__ == "__main__":
    sys.exit(main())

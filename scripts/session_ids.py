"""
session_ids.py — the one place a video's session_id is built.

Kept apart from track_and_dump.py so that light scripts (batch_runner.py's
shared queue, display_tracks.py) can compute a session_id without loading
torch / ultralytics. track_and_dump.py re-exports make_session_id, so
`from track_and_dump import make_session_id` keeps working.
"""
from __future__ import annotations

import re
from pathlib import Path

import config


def log(msg: str) -> None:
    print(f"[track] {msg}", flush=True)


_UNSAFE_CHARS_RE = re.compile(r"[^A-Za-z0-9_-]+")

def make_session_id(video_path: str) -> str:
    """Build the session_id for a video: its filename stem, with the camera
    name replaced by a short ASCII code and any other unsafe characters
    replaced by '-'.

        "רפת 33_6_S20260616100001_E20260616110000.mp4"
            -> "cam33_6_S20260616100001_E20260616110000"

    Properties:
      - One id per file, and the same id every time that file is processed,
        so re-running a video replaces its own rows (register_session) and
        two different files can never collide.
      - ASCII only, no spaces: safe in shell commands, paths, and Drive
        folder names; nothing displays right-to-left.
      - Traceable: the id shows exactly which file it came from.

    session_id is an opaque key — nothing in the pipeline parses it to
    recover camera or time. Use video_sessions.camera_id / start_dt for that.

    This is the ONLY place session_id is built (track_and_dump.py,
    display_tracks.py and batch_runner.py all import it from here).
    """
    stem = Path(video_path).stem

    camera_codes = config.params().camera_codes
    for name, code in camera_codes.items():
        if stem == name or stem.startswith(name + "_"):
            stem = code + stem[len(name):]
            break
    else:
        # Unrecognized camera: still produce a unique, safe id, but warn —
        # the camera should be added to `cameras` in config/params.yaml.
        if not stem.isascii() or " " in stem:
            log(f"make_session_id: '{stem}' doesn't start with a known camera "
                f"name {list(camera_codes)} — sanitizing the raw filename. "
                f"Add this camera to `cameras` in config/params.yaml for a readable id.")

    safe = _UNSAFE_CHARS_RE.sub("-", stem).strip("-")
    if safe == stem:
        return safe

    # Sanitizing changed something (e.g. an unknown Hebrew camera name was
    # stripped), so two different files could now look the same. Append a
    # short stable hash of the original stem to keep ids unique.
    import hashlib
    digest = hashlib.sha1(Path(video_path).stem.encode("utf-8")).hexdigest()[:6]
    if not any(c.isalnum() for c in safe):
        return f"vid-{digest}"   # nothing readable survived at all
    return f"{safe}-{digest}"

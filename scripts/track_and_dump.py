#!/usr/bin/env python3
"""
track_and_dump.py — detector + tracker (+ pose + appearance embedding)

Outputs per video, in outputs/<session_id>/ (local, then uploaded to Drive):
    tracks.db                raw_tracks + this video's video_sessions row
                             (cli.yaml db_mode: session — the default; with
                             db_mode: shared the rows go into the canonical
                             calving_project.db instead, as before)
    embeds_part*.parquet     embed[EMBED_DIM] per sampled detection
    kps_part*.parquet        kps[N_KP*3] + kps_kconf[N_KP]
    params_track.yaml        the exact params.yaml used
    run_info.json            models + their hashes (incl. the frozen embedder
                             projection), video facts, row counts, versions

No CSV or JSONL output. Arrays never stored in SQLite.
embed_parquet_row / kps_parquet_row columns are integer pointers into the parquets.

Exit code (for batch_runner.py): 0 every video ok and uploaded · 1 a video
failed · 2 tracked, but some upload was buffered for retry · 130 Ctrl+C.

WSL-friendly, no GUI required.
"""

import argparse, hashlib, json, platform, re, signal, sqlite3
from pathlib import Path
from datetime import datetime, timedelta
from time import time
from collections import defaultdict

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
from ultralytics import YOLO

import torch
import torch.nn as nn
import torchvision.models as tv

import config
import embedder_proj

# Drive I/O layer
from drive_manager import DriveManager, DriveUnavailableError

# Structural constants (fixed — see vision_features/schema.py). Required, unlike
# the optional classifier import below: these define the stored data layout.
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from vision_features.schema import EMBED_DIM, N_KP, IMAGENET_MEAN, IMAGENET_STD

# Vision classifiers for crop tagging — optional (graceful fallback if absent)
_VISION_IMPORT_ERROR = None
try:
    from vision_features.features.posture import extract_posture
    from vision_features.features.facing  import extract_facing
    from vision_features.schema import Posture, Facing, POSTURE_NAMES, FACING_NAMES
    _VISION_AVAILABLE = True
except Exception as _e:
    _VISION_AVAILABLE = False
    _VISION_IMPORT_ERROR = _e

DRIVE_BATCH_LOG = "processing_log.csv"   # append-only log on Drive
BATCH_LOG_HEADER = ("timestamp,session_id,filename,status,"
                    "frames,duration_s,fps_processed,error,params_hash")
VIDEO_EXTENSIONS = {".mp4", ".ts", ".avi", ".mov", ".mkv"}

# Cameras (names as they appear in filenames + ASCII session-id codes) come
# from config/params.yaml `cameras` — the single list shared with
# reconcile.py and cross_camera.py.

# Filenames look like:
#   <camera_name>_<segment>_S<YYYYMMDDHHmmss>[_E<YYYYMMDDHHmmss>]
# e.g. "רפת 26_24_S20260616090000_E20260616110000.mp4"
# <segment> is an arbitrary clip/chunk number — it is NOT part of the camera
# identity and must be stripped, or every clip would be treated as a distinct
# "camera" (e.g. "רפת 26_24" vs "רפת 26_17"), silently fragmenting per-camera
# matching and galleries.
_TS_RE = re.compile(r'_S(?P<start>\d{14})(?:_E(?P<end>\d{14}))?')
_TRAILING_SEGMENT_RE = re.compile(r'_\d+$')

def parse_filename(video_path: str):
    """Extract (camera_id, start_dt, end_dt) from filename.
    Format: <camera_name>_<segment>_S<YYYYMMDDHHmmss>[_E<YYYYMMDDHHmmss>]
    Returns (camera_id: str, start_dt: datetime|None, end_dt: datetime|None).

    The camera name is resolved in two steps:
      1. Exact match (or exact match + "_<segment>") against params.yaml cameras
         — the reliable path for every camera we actually operate.
      2. Fallback for an unrecognized camera: strip a trailing "_<digits>"
         token (the segment/chunk number) from whatever precedes "_S...".
         Logged, since it's a best-effort guess rather than a verified name.
    """
    stem = Path(video_path).stem

    ts_match = _TS_RE.search(stem)
    if not ts_match:
        # No recognizable timestamp — can't reliably locate the camera/segment
        # boundary at all, so fall back to returning the whole stem.
        log(f"parse_filename: no _S<timestamp> found in '{stem}' — "
            f"using full stem as camera_id")
        return stem, None, None

    prefix = stem[:ts_match.start()].rstrip("_")

    known_ids = config.params().camera_ids
    camera_id = None
    for known in known_ids:
        if prefix == known or prefix.startswith(known + "_"):
            camera_id = known
            break

    if camera_id is None:
        stripped = _TRAILING_SEGMENT_RE.sub("", prefix)
        camera_id = stripped if stripped else prefix
        log(f"parse_filename: '{prefix}' didn't match any known camera "
            f"{known_ids} — guessed camera_id='{camera_id}' by "
            f"stripping a trailing segment number. Verify this is correct "
            f"(and add it to `cameras` in config/params.yaml if it's a real camera).")

    try:
        start_dt = datetime.strptime(ts_match.group("start"), "%Y%m%d%H%M%S")
    except (ValueError, TypeError):
        start_dt = None
    try:
        end_dt = (datetime.strptime(ts_match.group("end"), "%Y%m%d%H%M%S")
                  if ts_match.group("end") else None)
    except (ValueError, TypeError):
        end_dt = None
    return camera_id, start_dt, end_dt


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

    This is the ONLY place session_id is built. display_tracks.py imports
    it from here.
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

def log(msg: str) -> None:
    print(f"[track] {msg}", flush=True)


# ── Embedding backbone ────────────────────────────────────────────────────────
class Embedder128(nn.Module):
    """ImageNet MobileNetV3-small features (576) → FROZEN linear projection
    (embedder_proj.py, params.yaml models.embedder_proj) → L2-normalised
    EMBED_DIM vector. The projection is loaded from its file on every run —
    never drawn at random here — so embeddings from different runs are
    comparable. proj_sha identifies it (stored per session)."""
    def __init__(self, proj_path, pretrained=True, out_dim=EMBED_DIM):
        super().__init__()
        m = tv.mobilenet_v3_small(
            weights=tv.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.backbone = m.features
        self.pool     = nn.AdaptiveAvgPool2d((1, 1))
        W, b, self.proj_sha = embedder_proj.load(proj_path, out_dim)
        self.proj     = nn.Linear(embedder_proj.BACKBONE_DIM, out_dim)
        with torch.no_grad():
            self.proj.weight.copy_(torch.from_numpy(W))
            self.proj.bias.copy_(torch.from_numpy(b))
        for prm in self.proj.parameters():
            prm.requires_grad_(False)

    def forward(self, x):
        f = self.backbone(x)
        f = self.pool(f).flatten(1)
        z = self.proj(f)
        return z / (z.norm(dim=1, keepdim=True) + 1e-8)


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    ap = argparse.ArgumentParser(
        description="Detect + track + pose + embed, then reconcile. Models and all "
                    "thresholds come from config/params.yaml; crop/mask QA output "
                    "from config/cli.yaml.")
    ap.add_argument("--source", required=True,
                    help="Path to a single video file OR a directory of video files. "
                         "Supported extensions: .mp4 .ts .avi .mov .mkv. "
                         "Videos are local only — never uploaded to Drive.")
    # session_id and camera_id are derived from the filename automatically
    ap.add_argument("--bypass_upload_check", action="store_true",
                    help="Skip dirty-flag check when reading from Drive "
                         "(proceeds with potentially stale data — use with caution)")
    ap.add_argument("--result_json", default=None, metavar="PATH",
                    help="Write each video's result (status, session_id, frames, uploaded "
                         "files with sizes, ...) to this JSON file — used by batch_runner.py")
    config.add_params_arg(ap)
    return ap.parse_args()


def file_sha256(path, chunk: int = 1 << 20) -> str:
    """Short sha256 of a file's bytes (model weights — ~20 MB, well under a second)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()[:16]


# ── Helpers ───────────────────────────────────────────────────────────────────
def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p

def to_tensor_bchw(img_bgr, size: int):
    x    = cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    x    = cv2.cvtColor(x, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std  = np.array(IMAGENET_STD,  dtype=np.float32)
    return ((x - mean) / std).transpose(2, 0, 1)

def crops_from_bboxes(frame, bboxes, margin: float):
    H, W = frame.shape[:2]
    crops, used = [], []
    for (x1, y1, x2, y2) in bboxes:
        mx  = int(round((x2-x1)*margin));  my  = int(round((y2-y1)*margin))
        xx1 = max(0,     int(x1)-mx);      yy1 = max(0,     int(y1)-my)
        xx2 = min(W-1,   int(x2)+mx);      yy2 = min(H-1,   int(y2)+my)
        crops.append(frame[yy1:yy2, xx1:xx2].copy())
        used.append((xx1, yy1, xx2, yy2))
    return crops, used

def masked_crops_from_polys(frame, used_boxes, mask_polys, fallback_crops):
    """Background-zeroed crops for the EMBEDDER only, built from segmentation
    polygons (r.masks.xy). Falls back to raw bbox crops per-instance if a
    polygon is missing/degenerate (e.g. plain detection model, no masks at all,
    or a poly with <3 points) — never raises, never drops a detection.
    Does NOT affect pose-model input or saved crop JPEGs; those stay on raw
    bbox crops so pose model input distribution is unchanged.
    """
    H, W = frame.shape[:2]
    out = []
    for i, (xx1, yy1, xx2, yy2) in enumerate(used_boxes):
        poly = mask_polys[i] if mask_polys is not None and i < len(mask_polys) else None
        if poly is None or len(poly) < 3:
            out.append(fallback_crops[i])
            continue
        mask_full = np.zeros((H, W), dtype=np.uint8)
        cv2.fillPoly(mask_full, [poly.astype(np.int32)], 1)
        m_crop = mask_full[yy1:yy2, xx1:xx2]
        crop_img = frame[yy1:yy2, xx1:xx2].copy()
        crop_img[m_crop == 0] = 0
        out.append(crop_img)
    return out

# ── Camera mode (day colour vs night IR grayscale) ────────────────────────────
# The cameras switch themselves from colour to grayscale when light drops, and
# back at dawn — possibly in the middle of a video. In grayscale mode every
# pixel has R == G == B (up to compression noise); in colour mode a fraction of
# pixels always carries chroma, even in a washed-out, low-saturation scene.
#
# The metric is the FRACTION of pixels whose max channel difference exceeds a
# small absolute tolerance — not mean HSV saturation, which is (max-min)/max
# and explodes on the dark pixels that dominate a night frame.

def frame_color_fraction(frame, stride: int, chroma_tol: int) -> float:
    """Fraction of (strided) pixels with max(|R-G|,|G-B|,|R-B|) > chroma_tol.
    ~0 for a grayscale/IR frame, clearly > 0 for a colour frame."""
    s = frame[::stride, ::stride].astype(np.int16)
    b, g, r = s[..., 0], s[..., 1], s[..., 2]
    chroma = np.maximum(np.maximum(np.abs(r - g), np.abs(g - b)), np.abs(r - b))
    return float((chroma > chroma_tol).mean())


class CameraModeTracker:
    """Per-frame day/night label with debounce.

    The raw per-frame decision can flicker for a few frames while the IR-cut
    filter swaps and auto-exposure settles. A new mode is only recorded once
    it has held for `hold_frames` consecutive frames; until then the previous
    mode is kept (a lag of at most debounce_seconds at a real switch).
    The very first frame sets the starting mode with no debounce.
    """

    def __init__(self, hold_frames: int):
        self.hold_frames = max(1, int(hold_frames))
        self.is_night: bool | None = None
        self._pending = 0
        self.transitions: list[tuple[int, bool]] = []   # (frame_idx, new is_night)

    def update(self, raw_is_night: bool, frame_idx: int) -> bool:
        if self.is_night is None:
            self.is_night = raw_is_night
            return self.is_night
        if raw_is_night == self.is_night:
            self._pending = 0
        else:
            self._pending += 1
            if self._pending >= self.hold_frames:
                self.is_night = raw_is_night
                self._pending = 0
                # the switch actually started hold_frames-1 frames earlier
                self.transitions.append((frame_idx - self.hold_frames + 1, raw_is_night))
        return self.is_night


def flat_kps_xyv(kps_xyv):
    out = []
    for (x, y, v) in kps_xyv:
        out.extend([float(round(x,3)), float(round(y,3)), int(v)])
    return out


# ── SQLite schema ─────────────────────────────────────────────────────────────
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS video_sessions (
    session_id      TEXT PRIMARY KEY,
    video_path      TEXT,
    camera_id       TEXT,
    start_dt        TEXT,
    end_dt          TEXT,
    collar_csv_path TEXT,
    is_night        INTEGER DEFAULT 0,  -- majority camera mode (summary only)
    night_frame_fraction REAL,          -- fraction of frames in grayscale/IR mode
    frame_w         INTEGER,            -- video frame size in px (reconcile's
    frame_h         INTEGER,            -- appearance-quality edge check)
    embedder_proj_sha TEXT,             -- content hash of the frozen embedder projection:
                                        -- embeddings are comparable only between sessions
                                        -- with the same value (NULL = tracked before it
                                        -- was frozen → not comparable with anything)
    params_sha      TEXT                -- sha256 (short) of the params.yaml used
);

CREATE TABLE IF NOT EXISTS raw_tracks (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id         TEXT    NOT NULL,
    frame_index        INTEGER NOT NULL,
    frame_time_sec     REAL,
    frame_datetime     TEXT,
    temp_id            INTEGER,
    det_conf           REAL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    cx REAL, cy REAL,
    w  REAL, h  REAL,
    kps_conf           REAL,
    embed_parquet_row  INTEGER,
    kps_parquet_row    INTEGER,
    is_night           INTEGER   -- camera mode at this frame: 1=grayscale/IR,
                                 -- 0=colour, NULL=tracked before detection existed
);

CREATE INDEX IF NOT EXISTS idx_raw_tracks_session_frame
    ON raw_tracks (session_id, frame_index);
"""

def init_db(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_SQL)
    # DBs created before per-frame camera-mode detection existed
    for sql in ("ALTER TABLE raw_tracks ADD COLUMN is_night INTEGER",
                "ALTER TABLE video_sessions ADD COLUMN night_frame_fraction REAL",
                "ALTER TABLE video_sessions ADD COLUMN frame_w INTEGER",
                "ALTER TABLE video_sessions ADD COLUMN frame_h INTEGER",
                "ALTER TABLE video_sessions ADD COLUMN embedder_proj_sha TEXT",
                "ALTER TABLE video_sessions ADD COLUMN params_sha TEXT"):
        try:
            conn.execute(sql)
        except sqlite3.OperationalError:
            pass   # column already present
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.commit()
    return conn

def register_session(conn, session_id, video_path, camera_id, start_dt, end_dt=""):
    # Delete any existing data for this session so a re-run is a clean overwrite.
    conn.execute("DELETE FROM raw_tracks WHERE session_id = ?", (session_id,))
    conn.execute(
        "INSERT OR REPLACE INTO video_sessions "
        "(session_id,video_path,camera_id,start_dt,end_dt) VALUES (?,?,?,?,?)",
        (session_id, video_path, camera_id, start_dt, end_dt)
    )
    conn.commit()


def _pose_kpt_count(model) -> "int | None":
    """Keypoints per instance of an Ultralytics pose model (its kpt_shape), or
    None if it can't be read (then the per-frame check is the only guard)."""
    for get in (lambda m: m.model.yaml["kpt_shape"],
                lambda m: m.model.kpt_shape,
                lambda m: m.model.model[-1].kpt_shape):
        try:
            ks = get(model)
            if ks:
                return int(ks[0])
        except Exception:
            continue
    return None


# ── Incremental Parquet writers ───────────────────────────────────────────────
# Open the file before the loop; flush one row-group per commit_every interval.
# Memory stays bounded to one batch at a time rather than the full run.

EMBED_SCHEMA = pa.schema([
    pa.field("session_id",  pa.string()),
    pa.field("frame_index", pa.int32()),
    pa.field("temp_id",     pa.int32()),
    pa.field("embed",       pa.list_(pa.float32(), EMBED_DIM)),
])

KPS_SCHEMA = pa.schema([
    pa.field("session_id",  pa.string()),
    pa.field("frame_index", pa.int32()),
    pa.field("temp_id",     pa.int32()),
    pa.field("kps",         pa.list_(pa.float32(), N_KP * 3)),
    pa.field("kps_kconf",   pa.list_(pa.float32(), N_KP)),
])

# QA-only — deliberately NOT part of the canonical outputs (raw_tracks / embeds /
# kps). Polygons vary in point count per instance, so stored as a JSON string
# rather than a fixed-size array. See MaskWriter below: written to its own
# subdirectory and never uploaded to Drive.
MASK_SCHEMA = pa.schema([
    pa.field("session_id",     pa.string()),
    pa.field("frame_index",    pa.int32()),
    pa.field("temp_id",        pa.int32()),
    pa.field("mask_poly_json", pa.string()),
])


class EmbedWriter:
    """Rolling multi-part Parquet writer.

    Produces embeds_part000.parquet, embeds_part001.parquet, …
    A new part file is opened whenever the current part would exceed
    `rows_per_part` rows.  Each rollover releases the Arrow memory pool
    so WSL doesn't accumulate a high-water mark across the whole session.
    """
    def __init__(self, outdir: Path, rows_per_part: int):
        self.outdir        = outdir
        self.rows_per_part = rows_per_part
        self._part         = 0
        self._part_rows    = 0   # rows written to the current part
        self.total         = 0   # rows written across all parts
        self._writer       = None
        self._current_path: Path | None = None
        self._parts: list[Path] = []
        self._open_part()

    def _open_part(self) -> None:
        self._current_path = self.outdir / f"embeds_part{self._part:03d}.parquet"
        self._parts.append(self._current_path)
        self._writer    = pq.ParquetWriter(str(self._current_path),
                                           EMBED_SCHEMA, compression="snappy")
        self._part_rows = 0

    def _roll(self) -> None:
        self._writer.close()
        # pa.default_cpu_memory_pool().release_unused()
        self._part += 1
        self._open_part()

    def flush(self, rows: list) -> None:
        if not rows:
            return
        # Split into sub-batches that respect the part boundary.
        start = 0
        while start < len(rows):
            if self._part_rows >= self.rows_per_part:   # part full → open a new one first
                self._roll()
            remaining_in_part = self.rows_per_part - self._part_rows
            chunk = rows[start : start + remaining_in_part]
            emb_arr = np.stack([r["embed"] for r in chunk])
            tbl = pa.table({
                "session_id":  pa.array([r["session_id"]  for r in chunk], pa.string()),
                "frame_index": pa.array([r["frame_index"] for r in chunk], pa.int32()),
                "temp_id":     pa.array([r["temp_id"]     for r in chunk], pa.int32()),
                "embed": pa.FixedSizeListArray.from_arrays(
                    pa.array(emb_arr.ravel(), pa.float32()), EMBED_DIM),
            }, schema=EMBED_SCHEMA)
            self._writer.write_table(tbl)
            self._part_rows += len(chunk)
            self.total      += len(chunk)
            start           += len(chunk)

    def close(self) -> None:
        self._writer.close()
        # pa.default_cpu_memory_pool().release_unused()
        total_mb = sum(p.stat().st_size for p in self._parts if p.exists()) / 1e6
        log(f"embeds  → {len(self._parts)} part(s), {self.total} rows, "
            f"{total_mb:.1f} MB total  [{self.outdir.name}]")


class KpsWriter:
    """Rolling multi-part Parquet writer — mirrors EmbedWriter logic."""
    def __init__(self, outdir: Path, rows_per_part: int):
        self.outdir        = outdir
        self.rows_per_part = rows_per_part
        self._part         = 0
        self._part_rows    = 0
        self.total         = 0
        self._writer       = None
        self._current_path: Path | None = None
        self._parts: list[Path] = []
        self._open_part()

    def _open_part(self) -> None:
        self._current_path = self.outdir / f"kps_part{self._part:03d}.parquet"
        self._parts.append(self._current_path)
        self._writer    = pq.ParquetWriter(str(self._current_path),
                                           KPS_SCHEMA, compression="snappy")
        self._part_rows = 0

    def _roll(self) -> None:
        self._writer.close()   # writes the part's footer — must happen before the next part
        self._part += 1
        self._open_part()

    def flush(self, rows: list) -> None:
        if not rows:
            return
        start = 0
        while start < len(rows):
            if self._part_rows >= self.rows_per_part:   # part full → open a new one first
                self._roll()
            remaining_in_part = self.rows_per_part - self._part_rows
            chunk     = rows[start : start + remaining_in_part]
            kps_arr   = np.stack([r["kps"]       for r in chunk])
            kconf_arr = np.stack([r["kps_kconf"] for r in chunk])
            tbl = pa.table({
                "session_id":  pa.array([r["session_id"]  for r in chunk], pa.string()),
                "frame_index": pa.array([r["frame_index"] for r in chunk], pa.int32()),
                "temp_id":     pa.array([r["temp_id"]     for r in chunk], pa.int32()),
                "kps": pa.FixedSizeListArray.from_arrays(
                    pa.array(kps_arr.ravel(), pa.float32()), N_KP * 3),
                "kps_kconf": pa.FixedSizeListArray.from_arrays(
                    pa.array(kconf_arr.ravel(), pa.float32()), N_KP),
            }, schema=KPS_SCHEMA)
            self._writer.write_table(tbl)
            self._part_rows += len(chunk)
            self.total      += len(chunk)
            start           += len(chunk)

    def close(self) -> None:
        self._writer.close()
        # pa.default_cpu_memory_pool().release_unused()
        total_mb = sum(p.stat().st_size for p in self._parts if p.exists()) / 1e6
        log(f"kps     → {len(self._parts)} part(s), {self.total} rows, "
            f"{total_mb:.1f} MB total  [{self.outdir.name}]")


class MaskWriter:
    """QA-only rolling Parquet writer for segmentation mask polygons.

    Mirrors EmbedWriter/KpsWriter's rollover logic exactly, but writes to a
    separate 'qa_masks/' subdirectory of the session outdir, with its own
    filename prefix (masks_part*.parquet). This keeps it structurally
    isolated from the canonical embeds_part*/kps_part*.parquet files: the
    end-of-video Drive upload loop globs `outdir` directly (not subdirs) for
    those two prefixes only, so files here are never matched and never
    uploaded — visualization/QA data only, local disk, never touches Drive,
    raw_tracks, or any other pipeline stage.
    """
    def __init__(self, outdir: Path, rows_per_part: int):
        self.outdir        = outdir / "qa_masks"
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.rows_per_part = rows_per_part
        self._part         = 0
        self._part_rows    = 0
        self.total         = 0
        self._writer       = None
        self._current_path: Path | None = None
        self._parts: list[Path] = []
        self._open_part()

    def _open_part(self) -> None:
        self._current_path = self.outdir / f"masks_part{self._part:03d}.parquet"
        self._parts.append(self._current_path)
        self._writer    = pq.ParquetWriter(str(self._current_path),
                                           MASK_SCHEMA, compression="snappy")
        self._part_rows = 0

    def _roll(self) -> None:
        self._writer.close()
        self._part += 1
        self._open_part()

    def flush(self, rows: list) -> None:
        if not rows:
            return
        start = 0
        while start < len(rows):
            if self._part_rows >= self.rows_per_part:   # part full → open a new one first
                self._roll()
            remaining_in_part = self.rows_per_part - self._part_rows
            chunk = rows[start : start + remaining_in_part]
            tbl = pa.table({
                "session_id":     pa.array([r["session_id"]     for r in chunk], pa.string()),
                "frame_index":    pa.array([r["frame_index"]    for r in chunk], pa.int32()),
                "temp_id":        pa.array([r["temp_id"]        for r in chunk], pa.int32()),
                "mask_poly_json": pa.array([r["mask_poly_json"] for r in chunk], pa.string()),
            }, schema=MASK_SCHEMA)
            self._writer.write_table(tbl)
            self._part_rows += len(chunk)
            self.total      += len(chunk)
            start           += len(chunk)

    def close(self) -> None:
        self._writer.close()
        total_mb = sum(p.stat().st_size for p in self._parts if p.exists()) / 1e6
        log(f"qa_masks→ {len(self._parts)} part(s), {self.total} rows, "
            f"{total_mb:.1f} MB total  [QA only, local, NOT uploaded — {self.outdir}]")


def _log_to_batch_log(dm, video_path: "Path", session_id: str,
                       status: str, frames: int, duration_s: float,
                       error: str = "", params_hash: str = "") -> None:
    """Append one row to processing_log.csv on Drive (batch-mode, single flush)."""
    from drive_manager import LOCAL_UPLOAD_LOG, _flush_upload_log, BUFFER_DIR
    import drive_manager as _dm_mod

    BUFFER_DIR.mkdir(parents=True, exist_ok=True)
    local_log = BUFFER_DIR / "_batch_log_staging.csv"
    header_needed = not local_log.exists() or local_log.stat().st_size == 0
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    fps_proc = f"{frames/max(duration_s,1e-6):.1f}" if frames else "0"
    error = error.replace(",", ";").replace("\n", " ")   # keep the CSV row intact
    row = (f"{ts},{session_id},{video_path.name},{status},"
           f"{frames},{duration_s:.1f},{fps_proc},{error},{params_hash}\n")
    with open(local_log, "a") as f:
        if header_needed:
            f.write(BATCH_LOG_HEADER + "\n")
        f.write(row)


def _upgrade_batch_log(path: "Path") -> None:
    """processing_log.csv written before params_hash existed has 8 columns.
    Rewrite its header to the current one and pad old rows with an empty
    params_hash, so every row keeps the same column count."""
    lines = path.read_text().splitlines()
    if not lines or lines[0] == BATCH_LOG_HEADER:
        return
    n_cols = BATCH_LOG_HEADER.count(",") + 1
    out = [BATCH_LOG_HEADER]
    for l in lines[1:]:
        if not l:
            continue
        missing = n_cols - (l.count(",") + 1)
        out.append(l + "," * max(missing, 0))
    path.write_text("\n".join(out) + "\n")
    log(f"processing_log.csv: upgraded header to include params_hash "
        f"({len(out) - 1} existing row(s) padded)")


def _flush_batch_log(dm) -> None:
    """Push the local batch log staging file to Drive (one round-trip)."""
    import subprocess, drive_manager as _dm_mod
    from drive_manager import BUFFER_DIR, DRIVE_ROOT

    local_staging = BUFFER_DIR / "_batch_log_staging.csv"
    if not local_staging.exists() or local_staging.stat().st_size == 0:
        return

    drive_dest    = f"{DRIVE_ROOT}/{DRIVE_BATCH_LOG}"
    local_full    = BUFFER_DIR / "_batch_log_full.csv"
    try:
        subprocess.run(["rclone", "copyto", drive_dest, str(local_full)],
                       capture_output=True, timeout=30)
        if not local_full.exists() or local_full.stat().st_size == 0:
            with open(local_full, "w") as f:
                f.write(BATCH_LOG_HEADER + "\n")
        else:
            _upgrade_batch_log(local_full)
        staged_lines = [l for l in local_staging.read_text().splitlines()
                        if l and not l.startswith("timestamp,")]
        if staged_lines:
            with open(local_full, "a") as f:
                f.write("\n".join(staged_lines) + "\n")
        subprocess.run(["rclone", "copyto", str(local_full), drive_dest],
                       capture_output=True, timeout=60)
        local_staging.write_text("")
        log(f"Batch log synced to Drive ({len(staged_lines)} new row(s))")
    except Exception as e:
        log(f"Batch log sync failed (non-fatal): {e}")


def process_video(video_path: "Path", args, dm, db_path: "Path | None",
                  det_model, embedder, pose_model, device: str,
                  stop_flag: "list", run_meta: dict) -> dict:
    """
    Process a single video file end-to-end:
      detect → track → embed → pose → flush → upload [→ reconcile, db_mode shared]

    db_path: the canonical DB (db_mode shared), or None (db_mode session —
    the video's own outputs/<sid>/tracks.db is created here).
    run_meta: model paths/hashes, params hash, versions — written to run_info.json.

    stop_flag is a mutable 1-element list [False] shared with the SIGINT handler;
    set stop_flag[0] = True to request a graceful stop mid-video.

    Returns a result dict: {status, session_id, frames, duration_s, error,
    upload_ok, uploads [{name, size}], ...}. status: ok | interrupted | error.
    """
    result = {"status": "error", "session_id": "", "frames": 0,
              "duration_s": 0.0, "error": "", "video": video_path.name,
              "upload_ok": False, "uploads": [], "db_mode": None}
    P = config.params()                      # algorithm settings
    C = config.cli().track_and_dump          # QA output settings
    db_mode = C.db_mode
    result["db_mode"] = db_mode

    # ── derive session metadata from filename ─────────────────────────────────
    camera_id, start_dt, end_dt = parse_filename(str(video_path))
    if start_dt is None:
        log(f"Warning: could not parse S<timestamp> from {video_path.name} "
            "— frame_datetime will be empty.")
    session_id = make_session_id(str(video_path))
    result["session_id"] = session_id

    outdir = dm.get_session_dir(session_id)

    # ── output dir safety check + clean ──────────────────────────────────────
    py_files = list(outdir.rglob("*.py"))
    if py_files:
        msg = (f"ERROR: .py files found in output dir for {session_id} "
               f"— refusing to clear it.")
        log(msg)
        result["error"] = msg
        return result

    if outdir.exists():
        import shutil
        for item in outdir.iterdir():
            (shutil.rmtree if item.is_dir() else item.unlink)(item if item.is_dir() else item)
        log(f"Cleared output directory: {outdir}")

    if db_mode == "session":
        db_path = outdir / "tracks.db"       # this video's own DB (just cleared above)
    result["outdir"] = str(outdir)

    crops_dir = ensure_dir(outdir / "crops") if C.save_crops else None
    # Parquet writers use the session outdir; part files are named automatically.
    # embed_pq_path / kps_pq_path are gone — use embed_writer._parts / kps_writer._parts.

    # ── Reset tracker state before starting this video ────────────────────────
    # det_model is loaded once and reused across every video in the batch. With
    # persist=True (below), Ultralytics keeps the tracker's internal state —
    # active tracks, Kalman filters, next-id counter — alive on that model
    # object across .track() calls. Without an explicit reset here, this video
    # would start with tracker state left over from the end of the *previous*
    # video, producing spurious ID switches right at frame 0 that have nothing
    # to do with this video's actual motion or occlusion. Dropping the
    # predictor makes Ultralytics lazily rebuild a fresh one (and fresh
    # trackers) on the next .track() call, so every video starts clean —
    # identical to running it as a standalone single-video invocation.
    if getattr(det_model, "predictor", None) is not None:
        det_model.predictor.trackers = []
        det_model.predictor = None
    log("  tracker      : reset (fresh state for this video)")

    dm.mark_dirty("parquet", session_id=session_id)
    if db_mode == "shared":
        dm.mark_dirty("db", session_id=session_id)

    log("=" * 60)
    log(f"Processing: {video_path.name}")
    log(f"  session_id   : {session_id}")
    log(f"  camera_id    : {camera_id}")
    log(f"  start_dt     : {start_dt.isoformat() if start_dt else 'unknown'}")
    log(f"  end_dt       : {end_dt.isoformat()   if end_dt   else 'unknown'}")
    log(f"  outdir       : {outdir}")
    log(f"  db_mode      : {db_mode}" + ("  (own tracks.db, no reconcile)" if db_mode == "session"
                                         else "  (canonical DB + reconcile)"))
    _save_every  = P.sampling.save_every
    _flush_every = P.sampling.flush_every
    log(f"  save_every   : {_save_every}  flush_every={_flush_every}  "
        f"(flush each {_save_every*_flush_every} frames)")
    if C.crop_tags:
        if _VISION_AVAILABLE:
            log("  crop_tags    : ON (posture+facing classifiers loaded)")
        else:
            log(f"  crop_tags    : ON but vision_features unavailable "
                f"({_VISION_IMPORT_ERROR}) — tags will be '_unk_unk'")

    conn = init_db(db_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        msg = f"Cannot open video: {video_path}"
        log(f"ERROR: {msg}")
        conn.close()
        result["error"] = msg
        return result

    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    log(f"  video        : {W}x{H} @ {fps:.2f} fps  "
        f"frames~{total_frames or 'unknown'}")

    _epoch = start_dt
    register_session(conn, session_id, str(video_path),
                     camera_id,
                     start_dt.isoformat() if start_dt else "",
                     end_dt.isoformat()   if end_dt   else "")
    conn.execute("UPDATE video_sessions SET embedder_proj_sha=?, params_sha=? WHERE session_id=?",
                 (run_meta["embedder_proj_sha"], run_meta["params_sha"], session_id))
    conn.commit()

    db_batch:   list = []
    embed_rows: list = []
    kps_rows:   list = []
    mask_rows:  list = []

    rows_per_part = P.sampling.parquet_rows_per_part
    embed_writer = EmbedWriter(outdir, rows_per_part)
    kps_writer   = KpsWriter(outdir, rows_per_part)
    mask_writer  = MaskWriter(outdir, rows_per_part) if C.save_masks else None
    tracker_cfg  = config.tracker_path()

    crop_occurrence    = defaultdict(int)
    embed_row_counter  = 0
    kps_row_counter    = 0
    windows_since_flush = 0
    frame_idx          = 0
    t_start            = time()

    _window_latest: dict = {}

    _cm          = P.camera_mode
    _hold_frames = max(1, int(round(_cm.debounce_seconds * fps)))
    mode_tracker = CameraModeTracker(_hold_frames)
    color_fracs: list[float] = []      # per-frame metric, for the end-of-video log
    night_frames = 0
    log(f"  camera_mode  : chroma_tol={_cm.chroma_tol}  "
        f"color_pixel_frac={_cm.color_pixel_frac}  "
        f"debounce={_cm.debounce_seconds}s ({_hold_frames} frames)")

    pbar = tqdm(total=total_frames or None,
                desc=f"Tracking {video_path.name}",
                unit="frame", dynamic_ncols=True)

    INSERT_SQL = """
        INSERT INTO raw_tracks
            (session_id, frame_index, frame_time_sec, frame_datetime,
             temp_id, det_conf, x1, y1, x2, y2, cx, cy, w, h,
             kps_conf, embed_parquet_row, kps_parquet_row, is_night)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """

    def _commit_window():
        nonlocal windows_since_flush, embed_row_counter, kps_row_counter
        for tid, det in _window_latest.items():
            ep_row = None
            if det["embed"] is not None:
                ep_row = embed_row_counter
                embed_rows.append({
                    "session_id":  session_id,
                    "frame_index": det["frame_index"],
                    "temp_id":     tid,
                    "embed":       det["embed"],
                })
                embed_row_counter += 1
            kp_row = None
            if det["kps_arr"] is not None:
                kp_row = kps_row_counter
                kps_rows.append({
                    "session_id":  session_id,
                    "frame_index": det["frame_index"],
                    "temp_id":     tid,
                    "kps":         det["kps_arr"],
                    "kps_kconf":   det["kconf_arr"],
                })
                kps_row_counter += 1
            if mask_writer is not None and det.get("mask_poly_json") is not None:
                mask_rows.append({
                    "session_id":     session_id,
                    "frame_index":    det["frame_index"],
                    "temp_id":        tid,
                    "mask_poly_json": det["mask_poly_json"],
                })
            db_batch.append((
                session_id, det["frame_index"], det["t_sec"], det["frame_datetime"],
                tid, det["conf"],
                det["x1"], det["y1"], det["x2"], det["y2"],
                det["cx"], det["cy"], det["w"], det["h"],
                det["kps_mean"], ep_row, kp_row, det["is_night"],
            ))
        _window_latest.clear()
        windows_since_flush += 1
        if windows_since_flush >= _flush_every:
            if db_batch:
                conn.executemany(INSERT_SQL, db_batch)
                db_batch.clear()
            conn.commit()
            embed_writer.flush(embed_rows); embed_rows.clear()
            kps_writer.flush(kps_rows);     kps_rows.clear()
            if mask_writer is not None:
                mask_writer.flush(mask_rows); mask_rows.clear()
            pbar.set_postfix(frames=frame_idx,
                             fps=f"{frame_idx/max(time()-t_start,1e-6):.1f}")
            windows_since_flush = 0

    # ── main frame loop ───────────────────────────────────────────────────────
    while True:
        if stop_flag[0]:
            log(f"Stopping at frame {frame_idx} (graceful stop requested).")
            break
        ok, frame = cap.read()
        if not ok:
            break

        # Camera mode for this frame — cheap (strided numpy on an
        # already-decoded frame) next to the detector pass below.
        _cf = frame_color_fraction(frame, _cm.sample_stride, _cm.chroma_tol)
        color_fracs.append(_cf)
        frame_is_night = mode_tracker.update(_cf <= _cm.color_pixel_frac, frame_idx)
        night_frames  += int(frame_is_night)

        t_sec              = frame_idx / max(1e-6, fps)
        frame_datetime_str = ""
        if _epoch:
            frame_wall         = _epoch + timedelta(seconds=t_sec)
            frame_datetime_str = frame_wall.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        results = det_model.track(
            source=frame, imgsz=P.detection.imgsz, conf=P.detection.conf,
            iou=P.detection.iou, tracker=tracker_cfg, persist=True, verbose=False,
        )

        if (not results or results[0].boxes is None
                or results[0].boxes.xyxy is None
                or results[0].boxes.id is None):
            frame_idx += 1; pbar.update(1)
            if frame_idx % _save_every == 0:
                _commit_window()
            continue

        r     = results[0]
        xyxy  = r.boxes.xyxy.cpu().numpy()
        confs = (r.boxes.conf.cpu().numpy() if r.boxes.conf is not None
                 else np.zeros(len(xyxy), dtype=np.float32))
        tids  = r.boxes.id.cpu().numpy().astype(int)

        # Segmentation polygons, if the loaded model is a -seg model.
        # r.masks.xy is a list of (Ni,2) arrays in ORIGINAL frame pixel coords,
        # aligned index-for-index with r.boxes (same underlying detections).
        # None for a plain detection model — everything downstream falls
        # back to raw bbox crops in that case.
        mask_polys = None
        if getattr(r, "masks", None) is not None and r.masks.xy is not None:
            mask_polys = r.masks.xy

        is_sample = (frame_idx % _save_every == 0)

        # ── cheap per-frame update (every frame, not just the sampled one) ──
        # The tracker runs — and tracks correctly — on every frame; this used
        # to only be recorded on the 1-in-save_every frame where
        # `frame_idx % save_every == 0`, silently discarding the other
        # (save_every-1) frames' worth of valid tracking. A cow that was
        # clearly, continuously tracked but happened to be mid-occlusion at
        # that one exact sampled instant contributed nothing to the window —
        # even though it was fully visible a few frames earlier or later.
        # In a crowded cluster the odds that several cows are simultaneously
        # unobstructed at that one precise instant get worse the more cows
        # are in frame, which is exactly the "tracks collapsing as cows
        # cluster" pattern this bug produced.
        #
        # Rich per-detection fields (embed / kps / mask polygon) are still
        # only computed on the sampled frame below, to keep save_every's
        # actual cost-saving purpose intact — they get merged into these
        # same entries rather than recomputed every frame. Until a tid's
        # first sampled frame arrives, those fields stay None; after that,
        # cheap frame-to-frame position updates carry the most recent
        # sampled rich data forward rather than clobbering it.
        for box, tid, conf_j in zip(xyxy, tids, confs):
            x1, y1, x2, y2 = box.tolist()
            tid_i = int(tid)
            prev  = _window_latest.get(tid_i)
            _window_latest[tid_i] = {
                "frame_index":    frame_idx,
                "t_sec":          round(t_sec, 3),
                "frame_datetime": frame_datetime_str,
                "is_night":       int(frame_is_night),
                "conf":           float(conf_j),
                "x1": float(x1), "y1": float(y1),
                "x2": float(x2), "y2": float(y2),
                "cx": float((x1 + x2) / 2.0), "cy": float((y1 + y2) / 2.0),
                "w":  float(x2 - x1),         "h":  float(y2 - y1),
                "kps_mean":       prev["kps_mean"]       if prev else None,
                "embed":          prev["embed"]          if prev else None,
                "kps_arr":        prev["kps_arr"]        if prev else None,
                "kconf_arr":      prev["kconf_arr"]      if prev else None,
                "mask_poly_json": prev["mask_poly_json"] if prev else None,
            }

        if is_sample:
            crops, used_boxes = crops_from_bboxes(frame, xyxy, margin=P.embedder.crop_margin)

            # Embedder gets background-removed crops when masks are available
            # (segmentation model) — pose model and saved crop JPEGs below
            # deliberately keep using raw `crops` / frame slices unchanged.
            embed_crops = (
                masked_crops_from_polys(frame, used_boxes, mask_polys, crops)
                if mask_polys is not None else crops
            )

            embed_vecs = [None] * len(embed_crops)
            if embed_crops:
                X = torch.from_numpy(
                    np.stack([to_tensor_bchw(c, P.embedder.input_size) for c in embed_crops])
                ).to(device)
                with torch.no_grad():
                    Z = embedder(X).cpu().numpy()
                embed_vecs = list(Z)

            kps_flat_list  = [None] * len(crops)
            kps_mean_list  = [None] * len(crops)
            kps_kconf_list = [None] * len(crops)

            if pose_model and crops:
                for i, pres in enumerate(pose_model.predict(
                        source=crops, imgsz=P.pose.imgsz,
                        conf=P.pose.conf, verbose=False, stream=False)):
                    if (pres.keypoints is None or pres.keypoints.data is None
                            or not len(pres.keypoints.data)):
                        continue
                    k  = pres.keypoints
                    xy = k.xy[0].cpu().numpy()
                    sc = k.conf[0].cpu().numpy() if k.conf is not None else None
                    Kn = xy.shape[0]
                    if Kn != N_KP:
                        # never pad/truncate: the indices would all mean something else
                        raise RuntimeError(
                            f"pose model returned {Kn} keypoints, schema N_KP = {N_KP} — stopping "
                            f"before writing mismatched keypoints (see models.pose in params.yaml)")
                    vis = (np.where(sc >= P.pose.kp_conf_thresh, 2, 1).astype(int)
                           if sc is not None else np.ones(Kn, dtype=int) * 2)
                    cx1, cy1, cx2, cy2 = used_boxes[i]
                    sx = max(1, cx2-cx1) / max(1, pres.orig_img.shape[1])
                    sy = max(1, cy2-cy1) / max(1, pres.orig_img.shape[0])
                    xy_full      = np.zeros((Kn,2), np.float32)
                    xy_full[:,0] = cx1 + xy[:,0] * sx
                    xy_full[:,1] = cy1 + xy[:,1] * sy
                    kps_flat_list[i]  = flat_kps_xyv(
                        np.concatenate([xy_full, vis.reshape(-1,1)], axis=1))
                    kps_mean_list[i]  = float(np.nanmean(sc)) if sc is not None else 0.0
                    kps_kconf_list[i] = sc.tolist() if sc is not None else [0.0]*Kn

            for j, (box, tid, conf_j) in enumerate(zip(xyxy, tids, confs)):
                x1,y1,x2,y2 = box.tolist()
                kps_mean = None; kps_arr = None; kconf_arr = None
                if kps_flat_list[j] is not None:
                    kps_mean  = kps_mean_list[j]
                    # exact shapes — np.resize would silently repeat values to fill
                    kps_arr   = np.asarray(kps_flat_list[j],  np.float32).reshape(N_KP * 3)
                    kconf_arr = np.asarray(kps_kconf_list[j], np.float32).reshape(N_KP)
                mask_poly_json = None
                if mask_writer is not None and mask_polys is not None and j < len(mask_polys):
                    poly = mask_polys[j]
                    if poly is not None and len(poly) >= 3:
                        mask_poly_json = json.dumps(np.asarray(poly).round(1).tolist())
                # Position/conf/time for this exact frame were already set by
                # the cheap per-frame update above (every tid present this
                # frame has an entry) — just attach this sample's rich
                # (embed/kps/mask) fields onto it rather than rebuilding it.
                entry = _window_latest[int(tid)]
                entry["kps_mean"]  = kps_mean
                entry["embed"]     = embed_vecs[j].astype(np.float32) if embed_vecs[j] is not None else None
                entry["kps_arr"]   = kps_arr
                entry["kconf_arr"] = kconf_arr
                entry["mask_poly_json"] = mask_poly_json

                if crops_dir is not None:
                    tid_i = int(tid)
                    crop_occurrence[tid_i] += 1
                    if crop_occurrence[tid_i] % C.crop_every == 0:
                        cx1,cy1,cx2,cy2 = used_boxes[j]
                        cw,ch = int(cx2-cx1), int(cy2-cy1)
                        mw,mh = C.min_crop_wh
                        if cw >= int(mw) and ch >= int(mh):
                            tag = ""
                            if C.crop_tags and _VISION_AVAILABLE and kps_arr is not None:
                                try:
                                    _kps  = kps_arr.reshape(1, N_KP, 3)
                                    _kc   = kconf_arr.reshape(1, N_KP)
                                    _bbox = np.array([[x1, y1, x2, y2]], dtype=np.float32)
                                    _det  = np.array([float(conf_j)], dtype=np.float32)
                                    p_out = extract_posture(_kps, _kc, _bbox, _det)
                                    f_out = extract_facing(_kps, _kc, _bbox,
                                                           posture=p_out["posture"])
                                    posture_val = int(p_out["posture"][0])
                                    facing_val  = int(f_out["facing"][0])
                                    p_name = POSTURE_NAMES.get(Posture(posture_val), "unk")
                                    f_name = FACING_NAMES.get(Facing(facing_val),   "unk")
                                    p_tag = p_name if p_name != "uncertain" else "unk"
                                    f_tag = f_name if f_name != "uncertain" else "unk"
                                    tag = f"_{p_tag}_{f_tag}"
                                except Exception:
                                    tag = "_unk_unk"
                            elif C.crop_tags:
                                tag = "_unk_unk"
                            cv2.imwrite(
                                str(crops_dir/f"{camera_id}_id{tid_i:04d}_f{frame_idx:06d}{tag}.jpg"),
                                frame[cy1:cy2, cx1:cx2])

            _commit_window()

        frame_idx += 1; pbar.update(1)

    # ── flush & close ─────────────────────────────────────────────────────────
    pbar.close()
    if _window_latest:
        _commit_window()
    if db_batch:
        conn.executemany(INSERT_SQL, db_batch)
    # Session-level camera-mode summary. Per-row raw_tracks.is_night is what
    # reconcile uses; video_sessions.is_night is a majority-vote convenience.
    night_frac = night_frames / frame_idx if frame_idx else 0.0
    conn.execute("UPDATE video_sessions SET frame_w=?, frame_h=? WHERE session_id=?",
                 (W, H, session_id))
    conn.execute("UPDATE video_sessions SET is_night=?, night_frame_fraction=? "
                 "WHERE session_id=?",
                 (int(night_frac > 0.5), round(night_frac, 4), session_id))
    if _epoch:
        conn.execute("UPDATE video_sessions SET end_dt=? WHERE session_id=?",
                     ((_epoch + timedelta(seconds=frame_idx/max(1e-6,fps))).isoformat(),
                      session_id))
    conn.commit()
    n_track_rows = conn.execute("SELECT COUNT(*) FROM raw_tracks WHERE session_id=?",
                                (session_id,)).fetchone()[0]
    n_temp_ids = conn.execute("SELECT COUNT(DISTINCT temp_id) FROM raw_tracks WHERE session_id=?",
                              (session_id,)).fetchone()[0]
    if db_mode == "session":
        # one self-contained file to upload: fold the WAL in and leave WAL mode
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        conn.execute("PRAGMA journal_mode=DELETE")
    conn.close()
    cap.release()

    embed_writer.flush(embed_rows); embed_rows.clear()
    kps_writer.flush(kps_rows);     kps_rows.clear()
    embed_writer.close()
    kps_writer.close()
    if mask_writer is not None:
        mask_writer.flush(mask_rows); mask_rows.clear()
        mask_writer.close()

    if color_fracs:
        _cfa = np.asarray(color_fracs, dtype=np.float32)
        log(f"Camera mode: {night_frac*100:.1f}% of frames grayscale/IR  "
            f"(start={'night' if color_fracs and _cfa[0] <= _cm.color_pixel_frac else 'day'}, "
            f"{len(mode_tracker.transitions)} switch(es))")
        log(f"  colour-pixel fraction — p1={np.percentile(_cfa,1):.4f}  "
            f"p5={np.percentile(_cfa,5):.4f}  median={np.median(_cfa):.4f}  "
            f"p95={np.percentile(_cfa,95):.4f}  p99={np.percentile(_cfa,99):.4f}  "
            f"[threshold {_cm.color_pixel_frac}]")
        for f_i, to_night in mode_tracker.transitions:
            _ts = ((_epoch + timedelta(seconds=f_i / max(1e-6, fps))).strftime("%H:%M:%S")
                   if _epoch else f"{f_i / max(1e-6, fps):.1f}s")
            log(f"  switch → {'NIGHT (grayscale)' if to_night else 'DAY (colour)'} "
                f"at frame {f_i}  ({_ts})")

    t_total = time() - t_start
    log(f"Done. {frame_idx} frames in {t_total:.1f}s "
        f"({frame_idx/max(t_total,1e-6):.1f} fps processed)")
    log(f"  raw_tracks rows: {n_track_rows}   temp_ids: {n_temp_ids}   "
        f"embeds: {embed_writer.total}   kps: {kps_writer.total}")
    if crops_dir:
        log(f"crops → {crops_dir}")
    interrupted = bool(stop_flag[0])
    result.update(frames=frame_idx, duration_s=t_total)

    # ── run_info.json: what produced this session ─────────────────────────────
    run_info = dict(run_meta)
    run_info.update({
        "session_id": session_id, "video": video_path.name,
        "video_size": video_path.stat().st_size if video_path.exists() else None,
        "camera_id": camera_id,
        "start_dt": start_dt.isoformat() if start_dt else None,
        "end_dt_from_name": end_dt.isoformat() if end_dt else None,
        "fps": fps, "frame_w": W, "frame_h": H, "frames": frame_idx,
        "processing_s": round(t_total, 1),
        "fps_processed": round(frame_idx / max(t_total, 1e-6), 2),
        "night_frame_fraction": round(night_frac, 4),
        "camera_mode_switches": len(mode_tracker.transitions),
        "raw_tracks_rows": n_track_rows, "temp_ids": n_temp_ids,
        "embed_rows": embed_writer.total, "kps_rows": kps_writer.total,
        "db_mode": db_mode, "interrupted": interrupted,
        "finished": datetime.now().isoformat(timespec="seconds"),
    })
    (outdir / "run_info.json").write_text(json.dumps(run_info, indent=2, ensure_ascii=False))

    if interrupted:
        # A partial video is never kept: nothing is uploaded, and the next run
        # of this video clears outdir and starts over.
        log("Interrupted — skipping upload; this video will be redone from the start.")
        result.update(status="interrupted")
        return result

    # ── Upload outputs to Drive ───────────────────────────────────────────────
    log("Uploading session outputs to Drive...")
    remote_dir = f"outputs/{session_id}"
    all_uploaded = True
    if db_mode == "shared":
        all_uploaded &= bool(dm.sync_db(session_id=session_id))
    # Reproducibility: the exact params.yaml used for this tracking run
    config.save_params_snapshot(dm, session_id, "track")
    pq_files = [p for p in sorted(outdir.glob("embeds_part*.parquet")) +
                           sorted(outdir.glob("kps_part*.parquet")) if p.exists()]
    session_files = ([outdir / "tracks.db"] if db_mode == "session" else []) + pq_files \
        + [outdir / "run_info.json"]
    pq_all_uploaded = True
    for f in session_files:
        ok = dm.write_file(f, f"{remote_dir}/{f.name}", flag="parquet")
        pq_all_uploaded &= ok
        result["uploads"].append({"name": f.name, "size": f.stat().st_size, "uploaded": ok})
    snap = outdir / "params_track.yaml"
    if snap.exists():
        result["uploads"].append({"name": snap.name, "size": snap.stat().st_size, "uploaded": True})
    all_uploaded &= pq_all_uploaded

    uploaded_crops: list[str] = []
    crops_all_uploaded = True
    if crops_dir and crops_dir.exists() and not C.crops_local:
        crop_files = sorted(crops_dir.glob("*.jpg"))
        if crop_files:
            log(f"Uploading {len(crop_files)} crop(s) to Drive...")
            from drive_manager import write_file as _wf, _flush_upload_log
            _wf._batch_mode = True
            try:
                for cf in crop_files:
                    crops_all_uploaded &= _wf(cf, f"{remote_dir}/crops/{cf.name}",
                                              caller=__file__)
                    uploaded_crops.append(cf.name)
            finally:
                _wf._batch_mode = False
            _flush_upload_log()
    elif crops_dir and C.crops_local:
        log(f"crops_local=True — crops kept locally only: {crops_dir}")

    # ── Remove leftovers from an earlier run of this same video ───────────────
    # session_id is the same every time a video is processed, and this run's
    # files were just uploaded over outputs/<session_id>/. Anything else there
    # is from an earlier run: parquet parts beyond this run's count, and crops
    # (named by temp_id + frame, so a re-run never overwrites them) for
    # temp_ids that no longer exist in raw_tracks. Remove them so Drive holds
    # exactly this run's output. Skipped if any upload was buffered for retry:
    # Drive is then still mid-update, and the next run will clean up instead.
    if pq_all_uploaded:
        dm.remove_stale_remote_files(
            remote_dir, keep=[p.name for p in pq_files],
            patterns=["embeds_part*.parquet", "kps_part*.parquet"])
    else:
        log("Some uploads were buffered — skipping stale-part cleanup on Drive.")
    if crops_all_uploaded:
        # Crops not uploaded this run (save_crops off, or crops_local on — cli.yaml) are
        # still stale if left on Drive from an earlier run: keep=[] removes them.
        dm.remove_stale_remote_files(
            f"{remote_dir}/crops", keep=uploaded_crops, patterns=["*.jpg"])
    else:
        log("Some crop uploads were buffered — skipping stale-crop cleanup on Drive.")
    result["upload_ok"] = bool(all_uploaded and crops_all_uploaded)

    # ── run reconcile.py (db_mode shared only) ────────────────────────────────
    if db_mode == "session":
        log("db_mode=session — reconcile not run (identity is a separate step).")
    else:
        log("=" * 60)
        log("Starting reconcile.py ...")
        log("=" * 60)
        try:
            import importlib.util
            reconcile_path = Path(__file__).parent / "reconcile.py"
            if not reconcile_path.exists():
                raise FileNotFoundError(f"reconcile.py not found at {reconcile_path}")
            spec  = importlib.util.spec_from_file_location("reconcile", reconcile_path)
            r_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(r_mod)
            # Same process → same loaded params (including any --params override);
            # nothing to pass through but the session and the safety switch.
            r_mod.run(session_id, dry_run=False,
                      bypass_upload_check=getattr(args, "bypass_upload_check", False))
        except Exception as exc:
            log(f"reconcile.py failed: {exc}")
            log("Tracking output is intact — run reconcile.py manually to retry.")

    result.update(status="ok")
    return result


def main():
    args = parse_args()
    P = config.init(args.params)
    C = config.cli().track_and_dump
    _, params_hash = config.params_snapshot()
    log(f"params       : {config.params_path()}  (sha256 {params_hash})")

    det_path  = config.resolve_path(P.models.detector)
    pose_path = config.resolve_path(P.models.pose) if P.models.pose else None
    proj_path = config.resolve_path(P.models.embedder_proj)
    for label, pth in (("models.detector", det_path), ("models.pose", pose_path),
                       ("models.embedder_proj", proj_path)):
        if pth is not None and not pth.exists():
            print(f"[track] ERROR: {label} not found: {pth} "
                  f"(set it in {config.params_path()})")
            if label == "models.embedder_proj":
                print(f"[track]   Create it ONCE with:  python3 embedder_proj.py create {pth}")
            raise SystemExit(1)
    log(f"db_mode      : {C.db_mode}  (cli.yaml track_and_dump.db_mode)")

    # ── Drive setup ───────────────────────────────────────────────────────────
    dm = DriveManager(bypass=args.bypass_upload_check, caller=__file__)

    # ── Resolve source → list of video files ─────────────────────────────────
    source = Path(args.source).expanduser().resolve()
    if source.is_dir():
        video_files = sorted(
            f for f in source.iterdir()
            if f.is_file() and f.suffix.lower() in VIDEO_EXTENSIONS
        )
        if not video_files:
            print(f"[track] ERROR: no video files found in {source}")
            raise SystemExit(1)
        log(f"Batch mode: {len(video_files)} video(s) found in {source}")
        for vf in video_files:
            log(f"  {vf.name}")
    else:
        try:
            video_files = [dm.get_video_path(str(source))]
        except FileNotFoundError as e:
            print(f"[track] ERROR: {e}")
            raise SystemExit(1)

    # ── Pull canonical DB from Drive (once for the whole batch) ──────────────
    # db_mode session: never — each video writes its own tracks.db.
    db_path = None
    if C.db_mode == "shared":
        try:
            db_path = dm.pull_db(allow_stale=False)
        except DriveUnavailableError as e:
            print(f"[track] ERROR pulling DB from Drive: {e}")
            raise SystemExit(1)

    # ── Load models once ──────────────────────────────────────────────────────
    log(f"Loading models...")
    log(f"  detector     : {det_path}")
    device    = "cuda" if torch.cuda.is_available() else "cpu"
    det_model = YOLO(str(det_path)); det_model.fuse()
    is_seg_model = getattr(det_model, "task", None) == "segment"
    log(f"  det. task    : {getattr(det_model, 'task', 'unknown')}"
        + ("  (masks -> masked embedder crops)" if is_seg_model
           else "  (no masks — embedder uses raw bbox crops)"))
    if C.save_masks and not is_seg_model:
        log("  save_masks   : requested but model has no segmentation head — no-op")
    elif C.save_masks:
        log("  save_masks   : ON (QA-only, local disk, never uploaded to Drive)")
    try:
        embedder = Embedder128(proj_path, pretrained=True, out_dim=EMBED_DIM).to(device).eval()
    except (FileNotFoundError, ValueError) as e:
        raise SystemExit(f"[track] ERROR: {e}")
    log(f"  embedder     : MobileNetV3-small + frozen projection {proj_path.name} "
        f"(sha {embedder.proj_sha})")
    pose_model = None
    if pose_path is not None:
        log(f"  pose         : {pose_path}")
        pose_model = YOLO(str(pose_path)); pose_model.fuse()
        # The pose model must produce exactly schema.N_KP keypoints: the Parquet
        # columns are N_KP wide and every consumer reads keypoints by KP index,
        # so a model from another keypoint scheme would write data whose indices
        # all mean something else. Refuse to start instead.
        n_model = _pose_kpt_count(pose_model)
        if n_model is not None and n_model != N_KP:
            raise SystemExit(
                f"pose model {pose_path} has {n_model} keypoints, but "
                f"vision_features/schema.py N_KP = {N_KP}. Point models.pose at a {N_KP}-keypoint "
                f"model, or set models.pose: null to track without pose until it is ready.")
        log(f"  pose kpts    : {n_model if n_model is not None else 'unknown (checked per frame)'}"
            f"  (schema N_KP={N_KP})")
    else:
        log("  pose         : none (models.pose is null)")
    log(f"  device       : {device}")

    # ── Provenance shared by every video of this run (→ run_info.json) ───────
    try:
        import subprocess as _sp
        git_commit = _sp.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse",
                              "--short", "HEAD"], capture_output=True, text=True,
                             timeout=10).stdout.strip() or None
    except Exception:
        git_commit = None
    import ultralytics as _ul
    run_meta = {
        "params_path": str(config.params_path()), "params_sha": params_hash,
        "detector": str(det_path), "detector_sha": file_sha256(det_path),
        "pose_model": str(pose_path) if pose_path else None,
        "pose_sha": file_sha256(pose_path) if pose_path else None,
        "n_kp": N_KP, "embed_dim": EMBED_DIM,
        "embedder_proj": str(proj_path), "embedder_proj_sha": embedder.proj_sha,
        "save_every": P.sampling.save_every, "tracker": config.tracker_path(),
        "device": device, "git_commit": git_commit,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "ultralytics": _ul.__version__, "opencv": cv2.__version__},
    }

    # ── Graceful stop shared across all videos ────────────────────────────────
    stop_flag = [False]
    def _handle_sigint(sig, frame):
        if not stop_flag[0]:
            stop_flag[0] = True
            print("\n[track] Ctrl+C received — stopping this video now (nothing is uploaded; "
                  "it will be redone from the start), then exiting...", flush=True)
    signal.signal(signal.SIGINT, _handle_sigint)

    # ── Process each video ────────────────────────────────────────────────────
    results_summary = []
    for i, video_path in enumerate(video_files):
        if stop_flag[0]:
            log(f"Batch stopped before {video_path.name} (Ctrl+C).")
            results_summary.append({
                "status": "skipped", "session_id": "", "frames": 0,
                "duration_s": 0.0, "error": "batch interrupted", "video": video_path.name,
                "upload_ok": False, "uploads": [], "db_mode": C.db_mode,
            })
            _log_to_batch_log(dm, video_path, "", "skipped", 0, 0.0,
                              "batch interrupted by Ctrl+C", params_hash)
            continue

        log(f"\n{'='*60}")
        log(f"Video {i+1}/{len(video_files)}: {video_path.name}")
        log(f"{'='*60}")

        try:
            result = process_video(video_path, args, dm, db_path,
                                   det_model, embedder, pose_model,
                                   device, stop_flag, run_meta)
        except Exception as exc:
            import traceback
            result = {"status": "error", "session_id": "", "frames": 0,
                      "duration_s": 0.0, "error": str(exc), "video": video_path.name,
                      "upload_ok": False, "uploads": [], "db_mode": C.db_mode}
            log(f"ERROR processing {video_path.name}: {exc}")
            traceback.print_exc()

        results_summary.append(result)
        _log_to_batch_log(dm, video_path,
                          result["session_id"], result["status"],
                          result["frames"],     result["duration_s"],
                          result.get("error", ""), params_hash)

    # ── Flush batch log to Drive ──────────────────────────────────────────────
    _flush_batch_log(dm)

    # ── Print batch summary ───────────────────────────────────────────────────
    log(f"\n{'='*60}")
    log(f"Batch complete — {len(video_files)} video(s)")
    ok       = sum(1 for r in results_summary if r["status"] == "ok")
    stopped  = sum(1 for r in results_summary if r["status"] == "interrupted")
    skipped  = sum(1 for r in results_summary if r["status"] == "skipped")
    errors   = sum(1 for r in results_summary if r["status"] == "error")
    log(f"  ok={ok}  interrupted={stopped}  skipped={skipped}  errors={errors}")
    for vf, r in zip(video_files, results_summary):
        flag = {"ok":"✓","interrupted":"⚠","skipped":"–","error":"✗"}.get(r["status"],"?")
        log(f"  {flag} {vf.name}  [{r['status']}]"
            + (f"  {r['frames']} frames  {r['duration_s']:.0f}s" if r["frames"] else "")
            + (f"  ERROR: {r['error']}" if r.get("error") else ""))
    log(f"{'='*60}")

    if args.result_json:
        out = Path(args.result_json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".tmp")
        tmp.write_text(json.dumps({"params_sha": params_hash, "run_meta": run_meta,
                                   "results": results_summary}, indent=2, ensure_ascii=False))
        tmp.replace(out)

    # Exit code for batch_runner.py: 130 Ctrl+C · 1 a video failed ·
    # 2 tracked but an upload was buffered for retry · 0 everything ok + uploaded
    statuses = {r["status"] for r in results_summary}
    if stop_flag[0] or statuses & {"interrupted", "skipped"}:
        raise SystemExit(130)
    if "error" in statuses:
        raise SystemExit(1)
    if not all(r.get("upload_ok") for r in results_summary):
        raise SystemExit(2)


if __name__ == "__main__":
    main()



# ─────────────────────────────────────────────────────────────────────────────
# Example usage
# ─────────────────────────────────────────────────────────────────────────────
#
# Models, detection/pose/sampling settings → config/params.yaml
# Crops / masks (QA output)                 → config/cli.yaml (track_and_dump:)
#
# VID=~/thesis_workspace/raw_data/calving/refet_33_S20241221070000_E20241221080000.ts
#
# ── Single video ─────────────────────────────────────────────────────────────
# python3 track_and_dump.py --source "$VID"
#
# ── Batch — all videos in a directory ────────────────────────────────────────
# python3 track_and_dump.py --source ~/thesis_workspace/raw_data/calving/
#
# ── Threshold sweep without editing the main file ────────────────────────────
# cp config/params.yaml config/params_strict.yaml   # edit the copy
# python3 track_and_dump.py --source "$VID" --params config/params_strict.yaml


# ── Re-run reconcile manually on an existing session ─────────────────────────
# SESSION=cam33_6_S20260616100001_E20260616110000   # = make_session_id(<video file>)
# python3 reconcile.py \
#   --session       "$SESSION"
#   # add --dry_run to test without writing
#   # db, kinetics, behavior, gallery, and parquet are all resolved via
#   # drive_manager.py — there is no manual-override flag for any of them
#
# Notes:
#   Models are loaded once and reused across all videos in a batch.
#   session_id is the filename stem with the camera name swapped for its
#   ASCII code (see make_session_id) — e.g. cam33_6_S20260616100001_E20260616110000.
#   Kinetics/behavior CSVs are auto-discovered from Drive per video time window.
#   A processing_log.csv is maintained on Drive with one row per processed video.
#   Ctrl+C finishes the current video, logs it as 'interrupted', then stops.
#   Upload collar CSVs to Drive once before processing any sessions:
#     python3 drive_manager.py upload-kinetics ~/thesis_workspace/raw_data/CollarData/
#     python3 drive_manager.py upload-behavior ~/thesis_workspace/raw_data/CollarData/
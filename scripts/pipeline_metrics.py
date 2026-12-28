#!/usr/bin/env python3
"""
pipeline_metrics.py — the thesis figures and tables on the vision pipeline.

One run makes every figure whose input is there and says plainly what is
missing for the others, so it can be re-run as videos finish. It only reads
small files (track summaries, processing logs, one identity solve run), never
tracks.db, and changes no pipeline output.

  fig01_coverage            hours filmed, tracked and missing, camera × day, with collar days
  fig02_pose_keypoints      share of keypoints placed within 10% of box size, day vs night   [--pose-data]
  fig03_posture_confusion   lying / standing against hand checks            [--posture-sample, then labels]
  fig04_track_length        how long raw tracks last, per camera
  fig05_tracks_by_hour      new tracks per cow-hour in view, by hour of day, per camera
  fig06_funnel              raw tracks → pen filter → stitching → noise filter → named
  fig07_stitching_gain      share of track-time in long tracks, before and after stitching
  fig08_identity            precision on held-out labels, and named track-time, by name source
  fig09_name_reach          held-out result against time from the nearest hand label
  fig10_link_errors         wrong-link rate by link type, crowded or not
  fig11_similarity          embedding cosine of same-cow and different-cow pairs of labelled tracks
  fig12_reid_match          how often the most alike cow is the right one, by time apart and camera
  fig13_reid_margin         the same, against the margin asked over the runner-up cow
  table1_models             detection and pose validation scores
  table2_processing         hours of video, speed, failures, repeatability

Figures 6–13 describe one solve run (--run); held-out numbers come from
identity_metrics.py's own functions, so the two always agree. Figures 11–13 take
the hand labels from that run and the embeddings from the session summaries, and
score them as the solve does (appearance: in identity.yaml).

Output (--out, default ~/thesis_workspace/metrics/):
  figures/*.pdf (for the thesis) and *.png (preview)
  data/*.csv    the numbers behind each figure
  tables/*.csv
  captions.md   a draft caption per figure, with this run's numbers, and both tables
  metrics.json  every number, the inputs used, and what was skipped and why

CLOCK. Tracking computes a frame's time as start + frame / fps. Many camera 38
files hold fewer frames than the time span in their name, so stored times run
early, by up to 99 minutes at the end of a file. With --clock stretched (the
default) figure 5 spreads each file's frames evenly over the span in its name;
--clock stored uses the times as they are. Track lengths (figures 4, 6, 7) are
always in stored seconds, so they are slightly short for those files.

Usage (from scripts/):
    python3 pipeline_metrics.py --sync                       # fetch inputs from Drive, make everything
    python3 pipeline_metrics.py                              # again, from the local copies
    python3 pipeline_metrics.py --run 20261223_231557_23f049 --only 6,7,8,9,10,11,12,13
    python3 pipeline_metrics.py --compare RUN_B              # adds how alike two solve runs are to table 2

    # figure 2 (and the pose scores in table 1): run the pose model on its labelled images
    python3 pipeline_metrics.py --pose-data ~/datasets/cow-pose-estimation-2/data.yaml

    # figure 3: 1) sample 100 cow images from videos on this machine, 2) open the page
    # it prints, press S / L / X for each, 3) save the CSV into the out folder, run again
    python3 pipeline_metrics.py --posture-sample --videos ~/thesis_workspace
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import subprocess
import sys
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import identity_metrics as im                                   # noqa: E402

WORK = Path("~/thesis_workspace").expanduser()
DEFAULT_OUT = WORK / "metrics"
DEFAULT_SUMMARIES = WORK / "identity" / "summaries"             # the folder solve_identities.py --sync fills

CAMERAS = ["cam26", "cam33", "cam38"]
CAMERA_FPS = {"cam26": 25.0, "cam33": 25.0, "cam38": 20.0}      # used when a video has no summary here
# A video whose file name had lost its camera name, and the name it has since been given.
# The processing log keeps the old one, so both must count as the same video.
RENAMED = {"_17_S20260716000001_E20260716093628": "cam38_17_S20260716000001_E20260716093628"}
# Title drawn above each figure
TITLES = {
    "fig01_coverage": "Video and collar coverage by day",
    "fig02_pose_keypoints": "Pose accuracy by body point, day and night",
    "fig03_posture_confusion": "Lying and standing, checked by eye",
    "fig04_track_length": "How long the tracker follows a cow",
    "fig05_tracks_by_hour": "How often tracks break, by hour of day",
    "fig06_funnel": "From raw tracks to named cows",
    "fig07_stitching_gain": "Track length before and after stitching",
    "fig08_identity": "Identity accuracy and share of time named",
    "fig09_name_reach": "Names by time to the nearest hand label",
    "fig10_link_errors": "Links that join two different cows",
    "fig11_similarity": "How alike the same cow and different cows look",
    "fig12_reid_match": "Finding the right cow by appearance alone",
    "fig13_reid_margin": "When an appearance match can be trusted",
}
SID_RE = re.compile(r"_S(\d{14})_E(\d{14})")
VIDEO_EXT = (".mp4", ".ts", ".avi", ".mov", ".mkv")
MIN_VIDEO_S = 60.0              # shorter clips are recorder leftovers: counted, not plotted
SHORTFALL_S = 60.0              # a file is "short" when it misses more than this of its named span
SETUP_ERROR_S = 1.0             # a failed row that ran less than this never started tracking

PCK_AT = 0.10                   # keypoint counts as right within this share of sqrt(box w·h)
PCK_ALSO = (0.05, 0.20)
POSTURE_PER_CLASS = 50
POSTURE_MIN_PX = 40             # smaller cows can't be judged by eye
POSTURE_LABELS = "posture_labels.csv"

# colours: default validated palette (light), fixed order; the same as identity_metrics.py
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
CAM_COLOR = {"cam26": C1, "cam33": C2, "cam38": C3}
CAM_NAME = {"cam26": "Camera 26", "cam33": "Camera 33", "cam38": "Camera 38"}
C_NONE, C_TEXT, C_TEXT2, C_GRID = im.C_NONE, im.C_TEXT, im.C_TEXT2, im.C_GRID
WIDTH = 6.3                     # inches: the text width of an A4 page with 2.5 cm margins


def log(msg: str) -> None:
    print(f"[pipeline_metrics] {msg}", flush=True)


class Missing(Exception):
    """An input a figure needs is not there; the message says how to get it."""


def pct(x, d: int = 0) -> str:
    return "–" if x is None or pd.isna(x) else f"{x:.{d}%}"


# ─────────────────────────────────────────────────────────────────────────────
# Inputs
# ─────────────────────────────────────────────────────────────────────────────

def camera_of(sid: str) -> str | None:
    m = re.match(r"(cam\d+)_", sid)
    return m.group(1) if m else None


def named_span(sid: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    m = SID_RE.search(sid)
    if not m:
        return None
    return tuple(pd.to_datetime(x, format="%Y%m%d%H%M%S") for x in m.groups())


def sync(inputs: Path, summaries: Path) -> None:
    """Fetch from Drive: track summaries (not the large embeddings / per-second
    files), the processing logs, and the names of the videos and collar files."""
    import drive_manager as dmod
    from metrics_export import pull_processing_logs
    summaries.mkdir(parents=True, exist_ok=True)
    log("copying track summaries from Drive ...")
    r = subprocess.run(["rclone", "copy", f"{dmod.DRIVE_ROOT}/outputs", str(summaries),
                        "--include", "*/summary/track_summary.parquet",
                        "--include", "*/summary/session_summary.json", "--retries", "3"],
                       capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        log(f"WARNING: summaries not fully copied: {(r.stderr or '').strip()[-300:]}")
    pull_processing_logs(inputs)
    for name, folder in (("videos.txt", "raw_data/videos"), ("collar_files.txt", dmod.DRIVE_COLLAR_PREFIX)):
        r = subprocess.run(["rclone", "lsf", "-R", "--files-only", f"{dmod.DRIVE_ROOT}/{folder}"],
                           capture_output=True, text=True, timeout=600)
        if r.returncode == 0:
            (inputs / name).write_text(r.stdout, encoding="utf-8")
        else:
            log(f"WARNING: could not list {folder}: {(r.stderr or '').strip()[-200:]}")


def read_list(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [Path(x.strip()).name for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def load_logs(inputs: Path) -> pd.DataFrame:
    from metrics_export import read_processing_logs
    d = read_processing_logs(inputs / "processing_log.csv")
    if d is None or d.empty:
        return pd.DataFrame(columns=["timestamp", "session_id", "filename", "status", "frames",
                                     "duration_s", "fps_processed", "error", "params_hash", "machine"])
    d["session_id"] = d.session_id.replace(RENAMED)
    return d


def load_sessions(summaries: Path) -> dict[str, dict]:
    """session_id → its session_summary.json, with its folder."""
    out = {}
    for p in sorted(summaries.glob("*/summary/session_summary.json")):
        info = json.loads(p.read_text(encoding="utf-8"))
        info["_dir"] = p.parent
        sid = info["session_id"]
        if sid in RENAMED and RENAMED[sid] in out:
            continue
        out[RENAMED.get(sid, sid)] = info
    return out


def video_table(inputs: Path, logs: pd.DataFrame, sessions: dict) -> pd.DataFrame:
    """One row per video known from Drive's video folders, the logs or a summary:
    camera, span in its name, frames, fps, seconds in the file, tracked or not."""
    from session_ids import make_session_id
    sids = {make_session_id(n) for n in read_list(inputs / "videos.txt") if n.lower().endswith(VIDEO_EXT)}
    sids = {RENAMED.get(s, s) for s in sids}
    ok = logs[logs.status == "ok"].drop_duplicates("session_id", keep="last").set_index("session_id")
    sids |= set(ok.index.dropna()) | set(sessions)
    rows = []
    for sid in sorted(sids):
        cam, span = camera_of(sid), named_span(sid)
        if cam is None or span is None:
            log(f"WARNING: {sid}: no known camera or time span in the name — left out")
            continue
        run = sessions.get(sid, {}).get("tracking") or {}
        frames = run.get("frames") or (int(ok.frames.at[sid]) if sid in ok.index else None)
        fps = run.get("fps") or CAMERA_FPS.get(cam)
        rows.append({"session_id": sid, "camera": cam, "start": span[0], "end": span[1],
                     "named_s": (span[1] - span[0]).total_seconds(), "frames": frames, "fps": fps,
                     "file_s": frames / fps if frames else None, "tracked": frames is not None})
    V = pd.DataFrame(rows)
    if V.empty:
        return V
    V["file_s"] = V.file_s.astype(float)
    V["short_s"] = np.where(V.tracked, (V.named_s - V.file_s).clip(lower=0), np.nan)
    V["is_clip"] = V.named_s < MIN_VIDEO_S
    return V


def load_tracks(sessions: dict, V: pd.DataFrame, clock: str) -> pd.DataFrame:
    """Every raw track of every summarised video: camera, start and end time."""
    v = V.set_index("session_id")
    frames = []
    for sid, info in sessions.items():
        p = info["_dir"] / "track_summary.parquet"
        if sid not in v.index or bool(v.at[sid, "is_clip"]) or not p.exists():
            continue
        t = pd.read_parquet(p, columns=["temp_id", "t_start", "t_end", "duration_s"])
        t["session_id"], t["camera"] = sid, v.at[sid, "camera"]
        r = v.loc[sid]
        if clock == "stretched" and r.short_s > SHORTFALL_S and r.file_s > 0:
            t0 = pd.Timestamp(r.start).timestamp()
            k = r.named_s / r.file_s
            t["t_start"], t["t_end"] = t0 + (t.t_start - t0) * k, t0 + (t.t_end - t0) * k
        frames.append(t)
    if not frames:
        raise Missing("no track summaries here: run with --sync")
    return pd.concat(frames, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────────────────────────────────────

def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8,
        "ytick.labelsize": 8, "legend.fontsize": 8, "text.color": C_TEXT, "axes.labelcolor": C_TEXT2,
        "axes.titlecolor": C_TEXT, "axes.titlelocation": "left", "legend.frameon": False,
        "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white",
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })
    return plt


def style(ax, grid: str | None = "y") -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(C_GRID)
    ax.tick_params(colors=C_TEXT2, length=0)
    ax.grid(False)
    if grid:
        ax.grid(True, axis=grid, color=C_GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def percent_axis(axis, top: float | None = 1.0) -> None:
    from matplotlib.ticker import PercentFormatter
    axis.set_major_formatter(PercentFormatter(1.0, decimals=0))


class Report:
    """Collects figures, tables, captions and numbers, and writes them."""

    def __init__(self, out: Path):
        self.out = out
        for d in ("figures", "data", "tables"):
            (out / d).mkdir(parents=True, exist_ok=True)
        self.captions: dict[str, str] = {}
        self.numbers: dict[str, object] = {}
        self.skipped: dict[str, str] = {}

    def figure(self, name: str, fig, data: pd.DataFrame, caption: str, numbers: dict | None = None) -> None:
        import matplotlib.pyplot as plt
        box = fig.get_tightbbox()                       # inches; the title goes just above everything drawn
        w, h = fig.get_size_inches()
        fig.text(box.x0 / w, (box.y1 + 0.12) / h, TITLES[name], fontsize=10.5, fontweight="bold", ha="left", va="bottom")
        for ext in ("pdf", "png"):
            fig.savefig(self.out / "figures" / f"{name}.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        data.to_csv(self.out / "data" / f"{name}.csv", index=False)
        self.captions[name] = caption
        self.numbers[name] = numbers or {}
        log(f"made {name}")

    def table(self, name: str, title: str, d: pd.DataFrame) -> None:
        d.to_csv(self.out / "tables" / f"{name}.csv", index=False)
        head = "| " + " | ".join(d.columns) + " |\n|" + " --- |" * len(d.columns) + "\n"
        body = "\n".join("| " + " | ".join("" if pd.isna(x) else str(x) for x in r) + " |"
                         for r in d.itertuples(index=False))
        self.captions[name] = f"{title}\n\n{head}{body}"
        self.numbers[name] = d.to_dict("records")
        log(f"made {name}")

    def write(self, inputs: dict) -> None:
        """A partial run (--only) keeps the captions and numbers of earlier runs."""
        p = self.out / "metrics.json"
        old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        caps = {k: v for k, v in old.get("captions", {}).items() if k not in self.skipped} | self.captions
        nums = {k: v for k, v in old.get("numbers", {}).items() if k not in self.skipped} | self.numbers
        made = {k: v for k, v in old.get("made", {}).items() if k not in self.skipped} | \
            {k: inputs["created"] for k in self.captions}
        skipped = {k: v for k, v in old.get("skipped", {}).items() if k not in self.captions} | self.skipped
        p.write_text(json.dumps({"inputs": inputs, "made": made, "skipped": skipped, "numbers": nums,
                                 "captions": caps}, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        lines = ["# Pipeline metrics: draft captions and tables", ""]
        for k in sorted(caps):
            lines += [f"## {k}", "", caps[k], ""]
        if skipped:
            lines += ["## Not made yet", ""] + [f"- **{k}:** {v}" for k, v in sorted(skipped.items())] + [""]
        (self.out / "captions.md").write_text("\n".join(lines), encoding="utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — coverage
# ─────────────────────────────────────────────────────────────────────────────

def split_days(start: pd.Timestamp, end: pd.Timestamp):
    """(day, first hour, last hour) for each day a span touches."""
    while start < end:
        nxt = min(start.normalize() + pd.Timedelta(days=1), end)
        d = start.normalize()
        yield d, (start - d).total_seconds() / 3600, (nxt - d).total_seconds() / 3600
        start = nxt


def collar_days(inputs: Path) -> set | None:
    """Days with both collar files, read from the file names. None when the list is not here."""
    names = read_list(inputs / "collar_files.txt")
    if not names:
        return None
    from drive_manager import parse_collar_filename
    days = {"kinetic": set(), "behavior": set()}
    for n in names:
        c = parse_collar_filename(n)
        if c:
            days[c["kind"]] |= set(pd.date_range(pd.Timestamp(c["start"]).normalize(),
                                                 pd.Timestamp(c["end"]) - pd.Timedelta(seconds=1), freq="D"))
    return days["kinetic"] & days["behavior"]


# Which hours of each day every camera recorded, and which of them are tracked. Orange is
# time the file name promises but the file does not hold; green marks days with collar data.
def fig01(R: Report, V: pd.DataFrame, inputs: Path) -> None:
    if V.empty:
        raise Missing("no videos known here: run with --sync")
    from matplotlib.patches import Patch
    plt = plt_setup()
    v = V[~V.is_clip]
    parts = []
    for r in v.itertuples():
        if not r.tracked:
            spans = [("not tracked", r.start, r.end)]
        else:
            cut = r.start + pd.Timedelta(seconds=min(r.file_s, r.named_s))
            spans = [("tracked", r.start, cut)]
            if r.short_s > SHORTFALL_S:
                spans.append(("missing from the file", cut, r.end))
        for kind, a, b in spans:
            parts += [{"camera": r.camera, "day": d, "from_h": x, "to_h": y, "kind": kind,
                       "session_id": r.session_id} for d, x, y in split_days(a, b)]
    P = pd.DataFrame(parts)
    days = sorted(P.day.unique())
    row = {d: i for i, d in enumerate(days)}
    collar = collar_days(inputs)
    color = {"tracked": C1, "not tracked": C_NONE, "missing from the file": C2}

    fig, axes = plt.subplots(1, 4, figsize=(WIDTH, 0.17 * len(days) + 1.15), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1, 1, 0.12], "wspace": 0.09})
    for ax, cam in zip(axes, CAMERAS):
        d = P[P.camera == cam]
        for kind, g in d.groupby("kind"):
            ax.barh(g.day.map(row), g.to_h - g.from_h, left=g.from_h, height=0.62, color=color[kind], linewidth=0)
        ax.set_title(CAM_NAME[cam])
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18] + ([24] if cam == CAMERAS[-1] else []))
        style(ax, "x")
    axes[1].set_xlabel("hour of day")
    ax = axes[3]
    ax.set_title("Collar", ha="center", x=0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    style(ax, None)
    ax.spines["bottom"].set_visible(False)
    if collar is not None:
        ys = [row[d] for d in days if pd.Timestamp(d) in collar]
        ax.barh(ys, 1, height=0.62, color=C3, linewidth=0)
    axes[0].set_yticks(range(len(days)), [f"{pd.Timestamp(d).day} {pd.Timestamp(d):%b}" for d in days])
    axes[0].set_ylim(len(days) - 0.4, -0.6)
    have = [k for k in color if (P.kind == k).any()]
    handles = [Patch(color=color[k], label=k) for k in have]
    if collar is not None:
        handles.append(Patch(color=C3, label="collar data"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.02),
               handlelength=1, columnspacing=1.6)

    t = v[v.tracked]
    short = t[t.short_s > SHORTFALL_S]
    by_cam = {c: {"tracked_h": round(float(d.file_s.sum()) / 3600, 1),
                  "missing_h": round(float(d.short_s.sum()) / 3600, 1),
                  "worst_missing_min": round(float(d.short_s.max()) / 60, 1)} for c, d in t.groupby("camera")}
    hours = float(t.file_s.sum()) / 3600
    cap = (f"Video coverage by camera and day: {len(t)} tracked videos holding {hours:,.0f} hours, and "
           f"{len(v) - len(t)} not tracked. Orange marks time missing from a file: the file holds fewer frames than the "
           f"time span in its name ({len(short)} files). It is drawn at the end of the file, but where in the file "
           "the time was lost is not known. ")
    cap += ("Green marks days covered by both collar exports." if collar is not None else
            "Collar days are not shown (no file list).")
    P["day"] = pd.to_datetime(P.day).dt.strftime("%Y-%m-%d")
    R.figure("fig01_coverage", fig, P, cap, {"videos_tracked": len(t), "videos_not_tracked": len(v) - len(t),
                                             "hours": round(hours, 1), "files_short": len(short), "by_camera": by_cam})


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — pose accuracy per keypoint
# ─────────────────────────────────────────────────────────────────────────────

def split_images(data_yaml: Path, split: str | None) -> tuple[str, list[Path]]:
    """The images of a split. Default: test (never used in training), else val."""
    import yaml
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    for s in [split] if split else ["test", "val", "valid"]:
        rel = cfg.get(s)
        if not rel:
            continue
        base = Path(cfg.get("path") or data_yaml.parent)
        base = base if base.is_absolute() else data_yaml.parent / base
        # Roboflow writes ../test/images although the folder sits next to data.yaml
        for d in (base / rel, base / re.sub(r"^(\.\./)+", "", str(rel))):
            if d.is_dir():
                imgs = sorted(p for p in d.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"))
                if imgs:
                    return s, imgs
    raise Missing(f"{data_yaml}: no images found for split {split or 'test / val'}")


def read_pose_labels(img: Path, n_kp: int, w: int, h: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """[(box xyxy px, keypoints n×3 in px with visibility)] from the YOLO label next to an image."""
    parts = list(img.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    p = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
    out = []
    for line in p.read_text().splitlines() if p.exists() else []:
        x = np.array(line.split(), float)
        if len(x) != 5 + 3 * n_kp:
            raise Missing(f"{p.name}: {len(x)} values per cow, expected {5 + 3 * n_kp} ({n_kp} keypoints)")
        cx, cy, bw, bh = x[1:5] * [w, h, w, h]
        k = x[5:].reshape(n_kp, 3) * [w, h, 1]
        out.append((np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]), k))
    return out


def iou(a: np.ndarray, B: np.ndarray) -> np.ndarray:
    iw = np.clip(np.minimum(a[2], B[:, 2]) - np.maximum(a[0], B[:, 0]), 0, None)
    ih = np.clip(np.minimum(a[3], B[:, 3]) - np.maximum(a[1], B[:, 1]), 0, None)
    inter = iw * ih
    area = (a[2] - a[0]) * (a[3] - a[1]) + (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1]) - inter
    return inter / np.maximum(area, 1e-9)


def is_grey(img: np.ndarray, tol: float, frac: float) -> bool:
    """track_and_dump.py's night test: almost no pixel has colour."""
    x = img[::4, ::4].astype(np.int16)
    return float((x.max(2) - x.min(2) > tol).mean()) <= frac


def score_pose(model_path: Path, data_yaml: Path, split: str | None, device: str | None) -> pd.DataFrame:
    """One row per labelled keypoint: its error as a share of sqrt(box w·h).
    A cow the model misses (no predicted box with IoU ≥ 0.5) has infinite error."""
    import cv2
    from ultralytics import YOLO
    import config
    from vision_features.schema import KP, N_KP
    split, imgs = split_images(data_yaml, split)
    cm, pose_cfg = config.params().camera_mode, config.params().pose
    model = YOLO(str(model_path))
    names = [KP(i).name.lower() for i in range(N_KP)]
    rows = []
    log(f"pose: scoring {len(imgs)} {split} images ...")
    for img_p in imgs:
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = read_pose_labels(img_p, N_KP, w, h)
        if not gt:
            continue
        night = is_grey(img, cm.chroma_tol, cm.color_pixel_frac)
        r = model.predict(img, imgsz=pose_cfg.imgsz, conf=pose_cfg.conf, device=device, verbose=False)[0]
        B = r.boxes.xyxy.cpu().numpy() if r.boxes is not None else np.zeros((0, 4))
        K = r.keypoints.xy.cpu().numpy() if r.keypoints is not None and len(B) else np.zeros((0, N_KP, 2))
        for n, (box, k) in enumerate(gt):
            size = float(np.sqrt(max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)))
            err = np.full(N_KP, np.inf)
            if len(B):
                o = iou(box, B)
                if o.max() >= 0.5:
                    err = np.linalg.norm(K[int(o.argmax())] - k[:, :2], axis=1) / size
            rows += [{"image": img_p.name, "cow": n, "split": split, "night": night, "keypoint": names[i],
                      "error": err[i]} for i in range(N_KP) if k[i, 2] > 0]
    if not rows:
        raise Missing(f"no labelled keypoints found for {data_yaml}")
    return pd.DataFrame(rows)


# How often the pose model places each body point close to where a person marked it (within
# 10% of the cow's box size). Lines are 95% intervals; a missed cow counts as wrong.
def fig02(R: Report, args) -> None:
    raw_p = args.out / "data" / "pose_errors.parquet"
    if args.pose_data:
        score_pose(args.pose_model, Path(args.pose_data).expanduser(), args.pose_split, args.device).to_parquet(raw_p)
    if not raw_p.exists():
        raise Missing("needs the labelled pose images: run once with --pose-data <data.yaml>")
    plt = plt_setup()
    E = pd.read_parquet(raw_p)
    rows = []
    for (kp, night), d in E.groupby(["keypoint", "night"]):
        n, k = len(d), int((d.error <= PCK_AT).sum())
        lo, hi = im.wilson(k, n)
        rows.append({"keypoint": kp, "light": "night" if night else "day", "n": n, "share_right": k / n,
                     "lo": lo, "hi": hi} | {f"share_within_{int(a * 100)}pct": float((d.error <= a).mean())
                                            for a in PCK_ALSO})
    D = pd.DataFrame(rows)
    order = E.groupby("keypoint").error.apply(lambda s: (s <= PCK_AT).mean()).sort_values().index.tolist()
    y = {k: i for i, k in enumerate(order)}
    fig, ax = plt.subplots(figsize=(WIDTH, 0.21 * len(order) + 0.9))
    lights = [x for x in ("day", "night") if (D.light == x).any()]
    for light, col, off in (("day", C2, 0.17), ("night", C1, -0.17)):
        d = D[D.light == light]
        if d.empty:
            continue
        yy = d.keypoint.map(y) + (off if len(lights) == 2 else 0)
        ax.hlines(yy, d.lo, d.hi, color=col, linewidth=1.5)
        ax.plot(d.share_right, yy, "o", color=col, markersize=6, markeredgecolor="white", markeredgewidth=1,
                label=light)
    ax.set_yticks(range(len(order)), [k.replace("_", " ") for k in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(0, 1.01)
    percent_axis(ax.xaxis)
    ax.set_xlabel(f"keypoints placed within {PCK_AT:.0%} of box size")
    style(ax, "x")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    n_img = {("night" if k else "day"): int(v) for k, v in E.groupby("night").image.nunique().items()}
    overall = {light: float((E[E.night == (light == "night")].error <= PCK_AT).mean()) for light in lights}
    cap = (f"Pose accuracy per keypoint on the {E.split.iat[0]} images: share of labelled keypoints placed within "
           f"{PCK_AT:.0%} of the cow's box size (√(width × height)), with 95% Wilson intervals. "
           + "; ".join(f"{k}: {pct(overall[k])} over {n_img[k]} images" for k in lights)
           + ". A cow the model did not find counts as wrong for all her keypoints.")
    R.figure("fig02_pose_keypoints", fig, D, cap, {"overall": overall, "images": n_img})


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — lying / standing against hand checks
# ─────────────────────────────────────────────────────────────────────────────

CHECK_PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Lying or standing?</title>
<style>body{font:16px system-ui,sans-serif;margin:24px auto;max-width:760px;color:#191919;background:#fff}
img{display:block;height:440px;max-width:100%;object-fit:contain;background:#eee;margin:12px 0}
button{font:inherit;padding:10px 18px;margin-right:8px}#p{color:#666}</style>
<h1 style="font-size:20px">Is the cow in the yellow box lying or standing?</h1><div id="p"></div><img id="i" alt="">
<div><button data-k="standing">S: standing</button><button data-k="lying">L: lying</button>
<button data-k="skip">X: can't tell</button><button id="b">←: back</button></div>
<p><button id="d">Save labels</button> <span id="m"></span></p>
<script>const S=__ITEMS__,K="posture-__STAMP__";let A=JSON.parse(localStorage.getItem(K)||"{}");
let n=Math.max(0,S.findIndex(s=>!A[s.id]));const $=q=>document.getElementById(q);
function show(){$("i").src="data:image/jpeg;base64,"+S[n].img;
$("p").textContent=`${n+1} of ${S.length} · ${Object.keys(A).length} done`+(A[S[n].id]?` · marked ${A[S[n].id]}`:"");
$("m").textContent=Object.keys(A).length==S.length?"All done. Save the file into the metrics folder.":""}
function set(v){A[S[n].id]=v;localStorage.setItem(K,JSON.stringify(A));if(n<S.length-1)n++;show()}
document.querySelectorAll("[data-k]").forEach(b=>b.onclick=()=>set(b.dataset.k));
$("b").onclick=()=>{if(n)n--;show()};
onkeydown=e=>{const v={s:"standing",l:"lying",x:"skip"}[e.key.toLowerCase()];if(v)set(v);
if(e.key=="ArrowLeft"&&n){n--;show()}};
$("d").onclick=()=>{const t="id,true_posture\\n"+S.filter(s=>A[s.id]).map(s=>s.id+","+A[s.id]).join("\\n")+"\\n";
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([t],{type:"text/csv"}));
a.download="__LABELS__";a.click()};show()</script></html>"""


def posture_seconds(p: Path) -> pd.DataFrame:
    X = pd.read_parquet(p, columns=["temp_id", "t", "cx", "cy", "w", "h", "n_standing", "n_lying"])
    X = X[(X.n_standing != X.n_lying) & (np.sqrt(X.w * X.h) >= POSTURE_MIN_PX)]
    return X.assign(predicted=np.where(X.n_lying > X.n_standing, "lying", "standing"))


def posture_sample(args, sessions: dict) -> None:
    """Pick cow images from videos on this machine, half called lying and half
    standing by the pipeline, one per track, and write the page to judge them on.
    The page does not show what the pipeline said."""
    import cv2
    from session_ids import make_session_id
    if (args.out / POSTURE_LABELS).exists() and not args.force:
        raise SystemExit(f"{args.out / POSTURE_LABELS} already holds hand checks; a new sample would not match "
                         "them. Add --force to start over (the old files are kept with a .old ending).")
    root = Path(args.videos).expanduser()
    vids = {RENAMED.get(make_session_id(p.name), make_session_id(p.name)): p for p in root.rglob("*") if p.suffix.lower() in VIDEO_EXT and SID_RE.search(p.name)}
    vids = {s: p for s, p in vids.items() if s in sessions and camera_of(s)}
    if not vids:
        raise SystemExit(f"no tracked video found under {root}: give --videos a folder that holds some")
    rng = np.random.default_rng(0)
    pool, shares = [], []
    for sid in vids:
        p = sessions[sid]["_dir"] / "track_seconds.parquet"
        if not p.exists():
            log(f"fetching the per-second file of {sid} ...")
            import drive_manager as dmod
            subprocess.run(["rclone", "copy", f"{dmod.DRIVE_ROOT}/outputs/{sid}/summary/track_seconds.parquet",
                            str(p.parent)], capture_output=True, text=True, timeout=1800)
        if not p.exists():
            log(f"WARNING: no per-second file for {sid} — left out")
            continue
        X = posture_seconds(p)
        shares.append(X.predicted.value_counts())
        X = X.sample(frac=1, random_state=int(rng.integers(1 << 31))).drop_duplicates("temp_id")
        pool.append(X.assign(session_id=sid))
    if not pool:
        raise SystemExit("no per-second summaries for these videos")
    total = pd.concat(shares, axis=1).sum(axis=1)
    pool = pd.concat(pool, ignore_index=True)
    spare = 2 * POSTURE_PER_CLASS                  # some frames may fail to read
    want = pd.concat([d.sample(min(spare, len(d)), random_state=0) for _, d in pool.groupby("predicted")])
    items, keys, got = [], [], {"lying": 0, "standing": 0}
    caps: dict[str, object] = {}
    for r in want.sample(frac=1, random_state=1).itertuples():
        if got[r.predicted] >= POSTURE_PER_CLASS:
            continue
        info = sessions[r.session_id]
        cap = caps.setdefault(r.session_id, cv2.VideoCapture(str(vids[r.session_id])))
        t0 = pd.Timestamp(info["session"]["start_dt"]).timestamp()
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((r.t + 0.5 - t0) * info["tracking"]["fps"]))
        ok, img = cap.read()
        if not ok:
            continue
        H, W = img.shape[:2]
        x1, y1, x2, y2 = r.cx - r.w / 2, r.cy - r.h / 2, r.cx + r.w / 2, r.cy + r.h / 2
        pad = 0.6 * max(r.w, r.h)
        a, b = max(0, int(x1 - pad)), max(0, int(y1 - pad))
        c, d = min(W, int(x2 + pad)), min(H, int(y2 + pad))
        k = 440 / max(d - b, 1)
        crop = cv2.resize(img[b:d, a:c], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(crop, (int((x1 - a) * k), int((y1 - b) * k)), (int((x2 - a) * k), int((y2 - b) * k)),
                      (0, 220, 255), 2)
        i = f"p{len(items) + 1:03d}"
        items.append({"id": i, "img": base64.b64encode(cv2.imencode(".jpg", crop)[1]).decode()})
        keys.append({"id": i, "session_id": r.session_id, "temp_id": r.temp_id, "t": r.t, "predicted": r.predicted,
                     "class_seconds": int(total[r.predicted])})
        got[r.predicted] += 1
    for cap in caps.values():
        cap.release()
    if not items:
        raise SystemExit("no frame could be read from these videos")
    for f in (args.out / POSTURE_LABELS, args.out / "data" / "posture_key.csv"):
        if f.exists():
            f.replace(f.with_name(f.name + ".old"))
    pd.DataFrame(keys).to_csv(args.out / "data" / "posture_key.csv", index=False)
    page = args.out / "posture_check.html"
    page.write_text(CHECK_PAGE.replace("__ITEMS__", json.dumps(items)).replace("__LABELS__", POSTURE_LABELS)
                    .replace("__STAMP__", datetime.now().strftime("%Y%m%d%H%M%S")), encoding="utf-8")
    log(f"{len(items)} images from {len({k['session_id'] for k in keys})} videos "
        f"({got['lying']} called lying, {got['standing']} standing)")
    log(f"open {page} in a browser, label them, and save {POSTURE_LABELS} into {args.out}")


# How often the pipeline's lying / standing answer agrees with a person looking at the same
# image. Each row is one pipeline answer and adds up to 100%.
def fig03(R: Report, out: Path) -> None:
    lab, key = out / POSTURE_LABELS, out / "data" / "posture_key.csv"
    if not (lab.exists() and key.exists()):
        raise Missing(f"needs about 100 hand checks: run --posture-sample, label the page, save {POSTURE_LABELS} in {out}")
    plt = plt_setup()
    from matplotlib.colors import LinearSegmentedColormap
    D = pd.read_csv(key).merge(pd.read_csv(lab), on="id")
    skipped = int((~D.true_posture.isin(["lying", "standing"])).sum())
    D = D[D.true_posture.isin(["lying", "standing"])]
    if D.empty:
        raise Missing(f"{POSTURE_LABELS} holds no lying / standing answer")
    names = ["standing", "lying"]
    N = pd.crosstab(D.predicted, D.true_posture).reindex(index=names, columns=names, fill_value=0)
    share = N.div(N.sum(axis=1).replace(0, np.nan), axis=0)
    # the sample is half and half; the overall figure weights each class by how often the pipeline says it
    w = D.groupby("predicted").class_seconds.first().reindex(names)
    right = pd.Series({k: share.at[k, k] for k in names})
    overall = float((right * w).sum() / w[right.notna()].sum())
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    cmap = LinearSegmentedColormap.from_list("b", ["#f3f7fd", C1])
    ax.imshow(share.fillna(0), cmap=cmap, vmin=0, vmax=1)
    for i, p in enumerate(names):
        for j, t in enumerate(names):
            s = share.iat[i, j]
            ax.text(j, i, f"{pct(s)}\n{N.iat[i, j]} of {N.iloc[i].sum()}", ha="center", va="center",
                    color="white" if s > 0.6 else C_TEXT)
    ax.set_xticks([0, 1], names)
    ax.set_yticks([0, 1], names)
    ax.set_xlabel("judged by eye")
    ax.set_ylabel("pipeline says")
    ax.tick_params(length=0, colors=C_TEXT2)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ci = {k: im.wilson(int(N.at[k, k]), int(N.loc[k].sum())) for k in names}
    cap = (f"Lying and standing against {len(D)} images judged by eye without seeing the pipeline's answer, one per "
           f"track, from {D.session_id.nunique()} videos. Rows add up to 100%. "
           + ", ".join(f"“{k}” is right {pct(right[k])} of the time (95% interval {pct(ci[k][0])}–{pct(ci[k][1])})"
                       for k in names if N.loc[k].sum())
           + f". Weighted by how often the pipeline gives each answer, {pct(overall)} are right. Only seconds where it "
           f"gave an answer and cows at least {POSTURE_MIN_PX} px in size; {skipped} images could not be judged.")
    R.figure("fig03_posture_confusion", fig, N.reset_index(), cap,
             {"n": len(D), "right": {k: None if pd.isna(v) else round(v, 3) for k, v in right.items()}, "ci": ci,
              "overall": round(overall, 3), "not_judged": skipped})


# ─────────────────────────────────────────────────────────────────────────────
# Figures 4 and 5 — raw tracks
# ─────────────────────────────────────────────────────────────────────────────

# How long raw tracks last, before stitching. Left: share of tracks at least that long. Right:
# share of all tracked time they hold. Most tracks are short, but long ones hold much of the time.
def fig04(R: Report, T: pd.DataFrame, V: pd.DataFrame) -> None:
    plt = plt_setup()
    from matplotlib.ticker import FixedLocator, NullLocator
    ticks = {1: "1 s", 10: "10 s", 60: "1 min", 600: "10 min", 3600: "1 h", 18000: "5 h"}
    grid = np.unique(np.r_[np.geomspace(1, 36000, 160), list(ticks)])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, gridspec_kw={"wspace": 0.16})
    rows, num = [], {}
    for cam in CAMERAS:
        d = np.sort(T.duration_s[T.camera == cam].to_numpy())
        if not len(d):
            continue
        i = np.searchsorted(d, grid, side="left")
        cum = np.r_[0, np.cumsum(d)]
        by_n, by_t = 1 - i / len(d), 1 - cum[i] / cum[-1]
        for ax, y in zip(axes, (by_n, by_t)):
            ax.plot(grid, y, color=CAM_COLOR[cam], linewidth=1.8, label=CAM_NAME[cam])
        rows += [{"camera": cam, "at_least_s": round(g, 2), "share_of_tracks": a, "share_of_track_time": b}
                 for g, a, b in zip(grid, by_n, by_t)]
        num[cam] = {"tracks": len(d), "median_s": round(float(np.median(d)), 1),
                    "track_time_in_10min_plus": round(float(d[d >= 600].sum() / d.sum()), 3)}
    for ax, title in zip(axes, ("Share of tracks", "Share of track-time")):
        ax.set_xscale("log")
        ax.set_xlim(1, 18000)
        ax.xaxis.set_major_locator(FixedLocator(list(ticks)))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(list(ticks.values()))
        ax.set_ylim(0, 1.02)
        percent_axis(ax.yaxis)
        ax.set_title(title)
        ax.set_xlabel("tracks lasting at least")
        style(ax)
    axes[1].legend(loc="lower left")
    n = T.session_id.nunique()
    cap = (f"How long raw tracks last, before any filter or stitching, from {len(T):,} tracks in {n} videos. "
           "Left: share of tracks at least that long. Right: share of all track-time inside them. "
           + "; ".join(f"{CAM_NAME[c]}: median {v['median_s']:.0f} s, {pct(v['track_time_in_10min_plus'])} of "
                       "track-time in tracks of 10 min or more" for c, v in num.items())
           + ". Cows in the neighbouring pens are included.")
    R.figure("fig04_track_length", fig, pd.DataFrame(rows), cap, {"videos": n, "by_camera": num})


def hour_split(T: pd.DataFrame) -> pd.DataFrame:
    """Track-seconds per camera and clock hour, each track cut at the full hours."""
    a, b, cam = T.t_start.to_numpy(), T.t_end.to_numpy(), T.camera.to_numpy()
    h0 = np.floor(a / 3600).astype(np.int64)
    out, k = [], 0
    while True:
        lo, hi = np.maximum(a, (h0 + k) * 3600), np.minimum(b, (h0 + k + 1) * 3600)
        m = hi > lo
        if not (((h0 + k) * 3600) < b).any():
            break
        out.append(pd.DataFrame({"camera": cam[m], "hour": (h0[m] + k) % 24, "s": (hi - lo)[m]}))
        k += 1
    return pd.concat(out).groupby(["camera", "hour"]).s.sum().reset_index()


# New tracks started per hour that a cow is in view. A cow followed without a break would
# add almost none, so a higher line means the tracker loses cows more often.
def fig05(R: Report, T: pd.DataFrame, V: pd.DataFrame, clock: str) -> None:
    plt = plt_setup()
    H = hour_split(T)
    starts = T.assign(hour=(np.floor(T.t_start / 3600) % 24).astype(int)).groupby(["camera", "hour"]).size()
    H["tracks"] = starts.reindex(pd.MultiIndex.from_frame(H[["camera", "hour"]]), fill_value=0).to_numpy()
    H["cow_hours"] = H.s / 3600
    H["per_cow_hour"] = np.where(H.cow_hours >= 1, H.tracks / H.cow_hours, np.nan)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    num = {}
    for cam in CAMERAS:
        d = H[H.camera == cam].set_index("hour").reindex(range(24))
        if d.tracks.isna().all():
            continue
        ax.plot(d.index + 0.5, d.per_cow_hour, color=CAM_COLOR[cam], linewidth=1.8, marker="o", markersize=4.5,
                markeredgecolor="white", markeredgewidth=0.8, label=CAM_NAME[cam])
        num[cam] = {"overall": round(float(d.tracks.sum() / d.cow_hours.sum()), 1)}
        if d.per_cow_hour.notna().any():
            num[cam] |= {"worst_hour": int(d.per_cow_hour.idxmax()), "worst": round(float(d.per_cow_hour.max()), 1),
                         "best_hour": int(d.per_cow_hour.idxmin()), "best": round(float(d.per_cow_hour.min()), 1)}
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_ylim(0, None)
    ax.set_ylabel("new tracks per cow-hour in view")
    ax.set_xlabel("time of day")
    style(ax)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    used = V[V.session_id.isin(T.session_id.unique())]
    short = used[used.short_s > SHORTFALL_S].groupby("camera").size().to_dict()
    cap = (f"Track breaks by time of day, over {T.session_id.nunique()} videos: new raw tracks per hour that a cow is "
           "in view. One unbroken track per visible cow would give a value near zero. "
           + "; ".join(f"{CAM_NAME[c]}: {v['overall']:.0f} overall" + (
               f", highest {v['worst']:.0f} at {v['worst_hour']:02d}:00" if "worst" in v else "") for c, v in num.items())
           + ". Hours with under one cow-hour are left out. ")
    if short:
        cap += (("For files holding less video than their name says (" if clock == "stretched" else
                 "PROVISIONAL: stored times run early in files holding less video than their name says (")
                + ", ".join(f"{CAM_NAME[c]}: {n}" for c, n in short.items()) + ")"
                + (", frames are spread evenly over the named span, so their times are approximate."
                   if clock == "stretched" else "."))
    R.figure("fig05_tracks_by_hour", fig, H.drop(columns="s"), cap, {"clock": clock, "by_camera": num})


# ─────────────────────────────────────────────────────────────────────────────
# Figures 6–10 — one solve run
# ─────────────────────────────────────────────────────────────────────────────

def run_days(S: dict) -> str:
    d = sorted({pd.Timestamp(s["start"]).normalize() for s in S["info"].get("sessions", [])})
    if not d:
        return "unknown days"
    f = lambda x: f"{x.day} {x:%b}"  # noqa: E731
    return f(d[0]) if len(d) == 1 else f"{len(d)} days, {f(d[0])} – {f(d[-1])}"


def bar_values(ax, y, v, texts, top) -> None:
    for a, b, t in zip(y, v, texts):
        ax.text(b + top * 0.015, a, t, va="center", fontsize=8, color=C_TEXT2)


# What is left after each step of the identity solve. Left: number of separate track pieces.
# Right: hours of cow time they hold (one cow in view for one hour is one hour).
def fig06(R: Report, S: dict) -> None:
    plt = plt_setup()
    T, A = S["tracks"], S["identity_assignments"]
    kept, live = T[T.pen == ""], T[~T.noise]
    named = A[A.cow_id.notna()]
    steps = pd.DataFrame([
        ("raw tracks", len(T), T.duration_s.sum()),
        ("after the pen filter", len(kept), kept.duration_s.sum()),
        ("after stitching", kept.chain.nunique(), kept.duration_s.sum()),
        ("after the noise filter", live.chain.nunique(), live.duration_s.sum()),
        ("given a cow's name", named.chain.nunique(), named.duration_s.sum()),
    ], columns=["step", "pieces", "track_s"])
    steps["track_hours"] = (steps.track_s / 3600).round(1)
    steps["share_of_track_time"] = (steps.track_s / steps.track_s.iat[0]).round(4)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), sharey=True, gridspec_kw={"wspace": 0.12})
    y = np.arange(len(steps))
    for ax, col, title, f in ((axes[0], "pieces", "Separate pieces", lambda r: f"{r.pieces:,}"),
                              (axes[1], "track_hours", "Track-hours",
                               lambda r: f"{r.track_hours:,.0f}")):
        ax.barh(y, steps[col], height=0.55, color=C1, linewidth=0)
        top = steps[col].max()
        bar_values(ax, y, steps[col], [f(r) for r in steps.itertuples()], top)
        ax.set_xlim(0, top * 1.17)
        ax.set_title(title)
        style(ax, None)
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
    axes[0].set_yticks(y, steps.step)
    axes[0].invert_yaxis()
    s = steps.set_index("step")
    cap = (f"What survives each step of the identity solve ({run_days(S)}). Left: separate pieces, which are raw tracks "
           "until stitching joins them into chains. Right: the track-time they hold; one hour is one cow in view for "
           f"an hour on one camera. {pct(1 - s.share_of_track_time.iat[1])} of track-time belongs to cows in other pens or "
           f"too small to use. Of the time left after filtering, {pct(named.duration_s.sum() / live.duration_s.sum())} "
           "gets a cow's name.")
    R.figure("fig06_funnel", fig, steps.drop(columns="track_s"), cap,
             {"named_share_of_kept_time": round(float(named.duration_s.sum() / live.duration_s.sum()), 3)})


# Share of tracked time that sits in tracks of at least each length, before and after stitching
# joins broken tracks. The gap between the bars is what stitching gains.
def fig07(R: Report, S: dict) -> None:
    plt = plt_setup()
    T = S["tracks"]
    live = T[~T.noise]
    g = live.groupby("chain")
    chain_len = g.t_end.max() - g.t_start.min()
    after_len = live.chain.map(chain_len)
    w = live.duration_s
    names = {60: "1 min or more", 600: "10 min or more", 1800: "30 min or more", 3600: "1 h or more"}
    D = pd.DataFrame([{"length": n, "before": float(w[w >= k].sum() / w.sum()),
                       "after": float(w[after_len >= k].sum() / w.sum())} for k, n in names.items()])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.5))
    x = np.arange(len(D))
    for off, col, c, lab in ((-0.185, "before", C_NONE, "raw tracks"), (0.185, "after", C1, "after stitching")):
        ax.bar(x + off, D[col], 0.35, color=c, label=lab, linewidth=0)
        for a, b in zip(x + off, D[col]):
            ax.text(a, b + 0.015, pct(b), ha="center", va="bottom", fontsize=8, color=C_TEXT2)
    ax.set_xticks(x, D.length)
    ax.set_xlabel("track length")
    ax.set_ylabel("share of track-time")
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    percent_axis(ax.yaxis)
    style(ax)
    ax.legend(loc="upper right")
    cap = (f"What stitching gains ({run_days(S)}): share of track-time inside tracks of at least each length, before "
           f"and after, for the same {len(live):,} tracks kept by the filters. Track-time in tracks of 10 min or more goes "
           f"from {pct(D.before[1])} to {pct(D.after[1])}.")
    R.figure("fig07_stitching_gain", fig, D, cap, {"tracks": len(live)})


SOURCE_NAMES = {"label": "spread from a hand label", "appearance": "appearance match", "collar": "collar match"}


# Left: how many names are right, tested on hand labels the solve did not see, by where the
# name came from (lines are 95% intervals). Right: share of tracked time each source names.
def fig08(R: Report, S: dict, hold: dict) -> None:
    if not hold.get("n"):
        raise Missing("this run has no held-out labels")
    plt = plt_setup()
    rows = [("all names", hold)] + [(SOURCE_NAMES[k], hold["by_source"][k]) for k in SOURCE_NAMES if k in hold["by_source"]]
    D = pd.DataFrame([{"names_from": n, "right": s["right"], "named": s["right"] + s["wrong"],
                       "precision": s["precision"], "lo": s["precision_ci"][0], "hi": s["precision_ci"][1]}
                      for n, s in rows])
    A = S["identity_assignments"]
    tot = A.duration_s.sum()
    share = (A[A.cow_id.notna()].groupby("source").duration_s.sum() / tot)
    B = pd.DataFrame([(n, float(share.get(k, 0))) for k, n in
                      (("label", "hand label itself"), ("spread", "spread along links"),
                       ("appearance", "appearance match"), ("collar", "collar match"))], columns=["source", "share"])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.0), gridspec_kw={"wspace": 1.05})
    ax = axes[0]
    y = np.arange(len(D))
    ax.hlines(y, D.lo, D.hi, color=C1, linewidth=1.8)
    ax.plot(D.precision, y, "o", color=C1, markersize=7, markeredgecolor="white", markeredgewidth=1.2,
            clip_on=False, zorder=3)
    for a, r in zip(y, D.itertuples()):
        ax.text(1.07, a, f"{r.right} of {r.named}", va="center", fontsize=8, color=C_TEXT2)
    ax.set_yticks(y, D.names_from)
    ax.set_ylim(len(D) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.5, 1])
    percent_axis(ax.xaxis)
    ax.set_title("Names that are right")
    style(ax, "x")
    ax = axes[1]
    y = np.arange(len(B))
    ax.barh(y, B.share, height=0.5, color=C1, linewidth=0)
    top = max(B.share.max(), 1e-9)
    bar_values(ax, y, B.share, [pct(v, 1) for v in B.share], top)
    ax.set_yticks(y, B.source)
    ax.set_ylim(len(B) - 0.5, -0.5)
    ax.set_xlim(0, top * 1.2)
    ax.set_xticks([])
    ax.set_title("Track-time named, by source")
    style(ax, None)
    ax.spines["bottom"].set_visible(False)
    p, c = hold["precision_ci"], hold["coverage_ci"]
    cap = (f"Identity results ({run_days(S)}). Left: names given to {hold['n']} hand-labelled tracks held out from the "
           f"solve, with 95% Wilson intervals, by where the name came from. {pct(hold['precision'])} of the names are right "
           f"({pct(p[0])}–{pct(p[1])}), and {pct(hold['coverage'])} of the tracks get a name ({pct(c[0])}–{pct(c[1])}). "
           f"Right: share of kept track-time that carries a name, by source; {pct(float(share.sum()))} in total. Labelled "
           "tracks are longer and closer to the camera than most, so the left side describes such tracks.")
    data = pd.concat([D.assign(panel="precision").rename(columns={"names_from": "source"}), B.assign(panel="track_time")])
    R.figure("fig08_identity", fig, data, cap, {"precision": hold["precision"], "precision_ci": p,
                                                "coverage": hold["coverage"], "coverage_ci": c,
                                                "named_track_time": round(float(share.sum()), 4)})


# What the solve gave the hidden test tracks, grouped by how far in time they are from the
# nearest hand label of the same cow. It shows how far a label's name carries.
def fig09(R: Report, S: dict, hold: dict) -> None:
    if not hold.get("n"):
        raise Missing("this run has no held-out labels")
    plt = plt_setup()
    none_key = "no label of the cow on this camera"
    rows = [{"time_to_label": k if k != none_key else "no label of\nthe cow", **{c: v[c] for c in ("n", "right", "wrong", "none")}}
            for k, v in hold["by_time_to_same_cow_label"].items() if v["n"]]
    D = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    x, bottom = np.arange(len(D)), np.zeros(len(D))
    for key, col, lab in (("right", C1, "named right"), ("wrong", C2, "named wrong"), ("none", C_NONE, "not named")):
        v = (D[key] / D.n).to_numpy()
        ax.bar(x, v, 0.5, bottom=bottom, color=col, label=lab, edgecolor="white", linewidth=1.2)
        for a, b, h, k in zip(x, bottom, v, D[key]):
            if h >= 0.07:
                ax.text(a, b + h / 2, str(k), ha="center", va="center", fontsize=8,
                        color="white" if key == "right" else C_TEXT)
        bottom += v
    ax.set_xticks(x, [f"{t}\n(n = {n})" for t, n in zip(D.time_to_label, D.n)])
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    percent_axis(ax.yaxis)
    ax.set_ylabel("held-out tracks")
    ax.set_xlabel("time to the nearest hand label of the same cow, same camera")
    style(ax)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    cap = (f"How far a name carries ({run_days(S)}): what the solve gave {hold['n']} held-out tracks, by the time to the "
           "nearest hand label of the same cow on the same camera. Numbers in the bars are tracks.")
    D["time_to_label"] = D.time_to_label.str.replace("\n", " ")
    R.figure("fig09_name_reach", fig, D, cap)


# How often each type of stitching link is wrong, when cows are crowded together and when they
# are not. Checked on links with a hand label at both ends; lines are 95% intervals.
def fig10(R: Report, S: dict, links: dict) -> None:
    kinds = [k for k in im.LINK_KINDS if links["by_kind"].get(k, {}).get("n")]
    if not kinds:
        raise Missing("no link in this run has a hand label at both ends")
    names = {"stitch_short": "short gap", "stitch_still": "same spot", "reconnect": "reconnect", "cross_camera": "across cameras"}
    D = pd.DataFrame([{"link": names[k], "where": lab, **{c: s[c] for c in ("n", "wrong", "error_rate")},
                       "lo": s["error_ci"][0], "hi": s["error_ci"][1]}
                      for k in kinds for lab, s in (("not crowded", links["by_kind"][k]["not_crowded"]),
                                                    ("crowded", links["by_kind"][k]["crowded"])) if s["n"]])
    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(WIDTH, 0.55 * len(kinds) + 0.8))
    order = list(dict.fromkeys(D.link))
    for lab, col, off in (("not crowded", C1, -0.17), ("crowded", C2, 0.17)):
        d = D[D["where"] == lab]
        y = d.link.map(order.index) + off
        ax.hlines(y, d.lo, d.hi, color=col, linewidth=1.8)
        ax.plot(d.error_rate, y, "o", color=col, markersize=7, markeredgecolor="white", markeredgewidth=1.2, label=lab)
        for a, r in zip(y, d.itertuples()):
            ax.text(r.hi + 0.012, a, f"{r.wrong} of {r.n}", va="center", fontsize=8, color=C_TEXT2)
    ax.set_yticks(range(len(order)), order)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_xlim(0, min(1.0, float(D.hi.max()) + 0.13))
    percent_axis(ax.xaxis)
    ax.set_xlabel("links that join two different cows")
    style(ax, "x")
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    cap = (f"Wrong links by type ({run_days(S)}), from the {links['labelled_links']} links with a hand label at both ends, "
           "with 95% Wilson intervals. Short-gap links join a track dropped for up to 8.5 s, same-spot links rejoin a cow that stayed "
           "in place, and reconnects join chain ends up to 10 min apart. A link is crowded when boxes are packed "
           "together around it. Labels were not placed at random (both sides of noticed swaps were labelled), so the true "
           "rates are probably lower.")
    R.figure("fig10_link_errors", fig, D, cap, {"labelled_links": links["labelled_links"], "chain_purity": links["chain_purity"]})


# ─────────────────────────────────────────────────────────────────────────────
# Appearance (ReID)
# ─────────────────────────────────────────────────────────────────────────────

def label_similarity(S: dict, sessions: dict) -> dict:
    """How alike every two hand-labelled tracks look, scored as the solve does: the
    highest cosine over the pose slots (camera mode × posture × facing) both have
    with at least appearance.min_eff effective frames. Tracks labelled as two cows,
    or that look like two cows (the solve's switch check), are left out.

    → cos (tracks × tracks, −inf where no slot is shared), gap (seconds between
    them, 0 if they overlap), and the cow and camera of each track."""
    cfg, L = S["settings"], S["labels"]
    L = L[L.groupby("key").cow_id.transform("nunique") == 1].drop_duplicates("key").set_index("key")
    T = S["tracks"].drop_duplicates("key").set_index("key")
    L = L[L.index.isin(T.index)]
    E, missing = [], 0
    for sid, g in L.groupby("session_id"):
        info = sessions.get(RENAMED.get(sid, sid))
        p = info["_dir"] / "track_embeds.parquet" if info else None
        if p is None or not p.exists():
            missing += 1
            continue
        e = pd.read_parquet(p, filters=[("kind", "in", ["track", "slot"])])
        e["key"] = sid + ":" + e.temp_id.astype(str)
        E.append(e[e.key.isin(g.index)])
    if not E:
        raise Missing("no summaries here for the sessions with hand labels: run with --sync")
    if missing:
        log(f"WARNING: appearance: {missing} labelled session(s) have no summary here and are left out")
    E = pd.concat(E, ignore_index=True)

    sw, lab = E[E.kind == "track"].sort_values("n_eff").drop_duplicates("key", keep="last").set_index("key"), cfg["labels"]
    span = T.loc[sw.index]
    two = ((sw.n_eff >= lab["switch_min_eff"]) & (sw.split_gap >= lab["switch_min_gap"])
           & (sw.split_frac >= lab["switch_min_frac"]) & (sw.split_interleave <= lab["switch_max_interleave"])
           & (sw.split_t > span.t_start) & (sw.split_t < span.t_end))
    E = E[(E.kind == "slot") & (E.n_eff >= cfg["appearance"]["min_eff"]) & ~E.key.isin(two.index[two])]
    if E.empty:
        raise Missing("the hand-labelled tracks have no usable embeddings")

    vec = np.stack(E.embed.to_numpy()).astype(np.float32)
    vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-8)
    keys = pd.Index(np.sort(E.key.unique()))
    at, slot = keys.get_indexer(E.key), (E.modality + E.slot.astype(str)).to_numpy()
    cos = np.full((len(keys), len(keys)), -np.inf, np.float32)
    for k in np.unique(slot):                           # a track has each slot at most once
        r = np.flatnonzero(slot == k)
        ix = np.ix_(at[r], at[r])
        cos[ix] = np.maximum(cos[ix], vec[r] @ vec[r].T)
    np.fill_diagonal(cos, -np.inf)
    t0, t1 = T.t_start.loc[keys].to_numpy(), T.t_end.loc[keys].to_numpy()
    gap = np.maximum(0, np.maximum(t0[:, None], t0[None]) - np.minimum(t1[:, None], t1[None]))
    cam = T.camera.loc[keys].to_numpy()
    return {"cos": cos, "gap": gap, "same_camera": cam[:, None] == cam[None], "cow": L.cow_id.loc[keys].to_numpy()}


def best_matches(M: dict, where: np.ndarray) -> pd.DataFrame:
    """Each labelled track against the others allowed by `where`: the rank of its own
    cow when every cow is scored by her most alike track, and the best cow's lead
    over the runner-up. Only tracks whose own cow is there with at least one other."""
    rows, cow = [], M["cow"]
    for i in range(len(cow)):
        ok = where[i] & np.isfinite(M["cos"][i])
        s = pd.Series(M["cos"][i][ok]).groupby(cow[ok]).max().sort_values(ascending=False)
        if len(s) > 1 and cow[i] in s.index:
            rows.append((cow[i], s.index.get_loc(cow[i]) + 1, len(s), s.iloc[0] - s.iloc[1]))
    return pd.DataFrame(rows, columns=["cow", "rank", "n_cows", "margin"])


def share_by_cow(hit: pd.Series, cow: pd.Series, draws: int = 2000) -> tuple[float, float, float]:
    """A share with its 95% interval, resampling whole cows: one cow's tracks are not independent."""
    g = hit.astype(float).groupby(cow.to_numpy()).agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(0, len(g), (draws, len(g)))
    x = g[pick].sum(axis=1)
    lo, hi = np.percentile(x[:, 0] / x[:, 1], [2.5, 97.5])
    return float(hit.mean()), float(lo), float(hi)


def auc(same: np.ndarray, diff: np.ndarray) -> float:
    """Chance that a same-cow pair looks more alike than a different-cow pair."""
    r = pd.Series(np.concatenate([same, diff])).rank().to_numpy()[:len(same)]
    return float((r.sum() - len(same) * (len(same) + 1) / 2) / (len(same) * len(diff)))


# How alike two hand-labelled tracks look (cosine similarity of their embeddings) when they are
# the same cow and when they are different cows. The more the two shapes overlap, the harder it is.
def fig11(R: Report, S: dict, M: dict) -> None:
    from matplotlib.ticker import MultipleLocator
    window = S["settings"]["appearance"]["window_s"]
    up = np.triu(np.isfinite(M["cos"]), 1)
    same_cow = M["cow"][:, None] == M["cow"][None]
    near = up & (M["gap"] <= window)
    panels = [("Same camera", near & M["same_camera"]), ("Two cameras", near & ~M["same_camera"])]
    edges = np.arange(0.5, 1.0001, 0.02)
    plt = plt_setup()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5), sharey=True, gridspec_kw={"wspace": 0.12})
    rows, num, text = [], {}, []
    for ax, (name, w) in zip(axes, panels):
        a, b = M["cos"][w & same_cow], M["cos"][w & ~same_cow]
        style(ax)
        ax.set_title(name)
        ax.set_xlabel("cosine similarity")
        if not (len(a) and len(b)):
            continue
        for v, col, lab in ((b, C_NONE, "different cows"), (a, C1, "same cow")):
            h = np.histogram(np.clip(v, edges[0], None), edges)[0] / len(v)
            ax.stairs(h, edges, color=col, fill=True, alpha=0.35 if lab == "same cow" else 0.6, linewidth=0)
            ax.stairs(h, edges, color=C1 if lab == "same cow" else C_TEXT2, linewidth=1.5, label=lab)
            rows += [{"cameras": name, "pair": lab, "from": x, "to": y, "share": z} for x, y, z in zip(edges, edges[1:], h)]
        num[name] = {"auc": auc(a, b), "same_pairs": len(a), "different_pairs": len(b),
                     "same_median": float(np.median(a)), "different_median": float(np.median(b))}
        n = num[name]
        text.append(f"{name}: median {n['same_median']:.2f} for the same cow ({len(a):,} pairs) and {n['different_median']:.2f} "
                    f"for different cows ({len(b):,} pairs), AUC {n['auc']:.2f}")
    if not rows:
        raise Missing("too few labelled tracks close in time to compare")
    axes[0].set_xlim(edges[0], 1)
    axes[1].set_xlim(edges[0], 1)
    axes[0].set_ylim(0)
    percent_axis(axes[0].yaxis)
    axes[0].yaxis.set_major_locator(MultipleLocator(0.05))
    axes[0].set_ylabel("share of pairs")
    axes[0].legend(loc="upper left")
    cap = (f"Cosine similarity between the appearance embeddings of two hand-labelled tracks ({run_days(S)}, {len(M['cow'])} tracks, "
           f"{len(set(M['cow']))} cows) at most {window / 3600:g} h apart, compared in the same pose and light. " + "; ".join(text).replace("; Two", "; two")
           + ". AUC is the chance that a same-cow pair looks more alike than a different-cow pair; 0.5 is guessing.")
    R.figure("fig11_similarity", fig, pd.DataFrame(rows), cap, num)


# How often the most alike-looking cow is the right one, by how far apart in time the two tracks
# are and whether they are on the same camera. Grey marks show what guessing would give.
def fig12(R: Report, S: dict, M: dict) -> None:
    g, sc = M["gap"], M["same_camera"]
    groups = [("up to 10 min", sc & (g <= 600)), ("10 min to 1 h", sc & (g > 600) & (g <= 3600)),
              ("1 to 6 h", sc & (g > 3600) & (g <= 21600)), ("over 6 h", sc & (g > 21600)),
              ("up to 1 h,\nother camera", ~sc & (g <= 3600))]
    rows = []
    for name, w in groups:
        d = best_matches(M, w)
        if len(d) < 10:
            continue
        r = {"group": name.replace("\n", " "), "label": name, "tracks": len(d), "cows_to_choose_from": d.n_cows.mean(),
             "guessing": (1 / d.n_cows).mean()}
        for k, c in ((1, "first"), (3, "top3")):
            r[c], r[c + "_lo"], r[c + "_hi"] = share_by_cow(d["rank"] <= k, d.cow)
        rows.append(r)
    if not rows:
        raise Missing("too few labelled tracks to compare")
    D = pd.DataFrame(rows)
    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    x = np.arange(len(D))
    for c, col, off, lab in (("first", C1, -0.19, "right cow is the most alike"), ("top3", C3, 0.19, "right cow is in the top 3")):
        ax.bar(x + off, D[c], 0.35, color=col, label=lab)
        ax.vlines(x + off, D[c + "_lo"], D[c + "_hi"], color=C_TEXT2, linewidth=1.1)
        for a, v, hi in zip(x + off, D[c], D[c + "_hi"]):
            ax.text(a, hi + 0.015, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=C_TEXT2)
    ax.hlines(D.guessing, x - 0.42, x + 0.03, color=C_TEXT, linewidth=1.4, linestyle=(0, (2, 1.5)), label="guessing")
    ax.set_xticks(x, [f"{r.label}\n(n = {r.tracks})" for r in D.itertuples()])
    ax.set_ylim(0, 1)
    percent_axis(ax.yaxis)
    ax.set_ylabel("labelled tracks")
    ax.set_xlabel("time between the two tracks, on the same camera unless noted")
    style(ax)
    ax.legend(loc="lower center", ncol=3, bbox_to_anchor=(0.5, 1.0))
    cap = (f"Finding a cow by appearance alone ({run_days(S)}). Each hand-labelled track is compared with the other labelled tracks in "
           "the time range, every cow is scored by her most alike track, and the cows are ranked. On the same camera unless noted: "
           + "; ".join(f"{r.group}: first {r.first:.0%}, top 3 {r.top3:.0%}, among {r.cows_to_choose_from:.0f} cows on average (guessing {r.guessing:.0%})"
                       for r in D.itertuples())
           + ". Lines are 95% intervals, resampling cows. Only tracks whose own cow is among the choices are counted, so a cow "
             "without a label nearby would do worse.")
    R.figure("fig12_reid_match", fig, D.drop(columns="label"), cap, {"groups": D.drop(columns="label").to_dict("records")})


# What happens when a match only counts if the best cow beats the second best by a clear margin:
# fewer tracks get a match, but more of the matches are right. The dashed line is the solve's setting.
def fig13(R: Report, S: dict, M: dict) -> None:
    cfg = S["settings"]["appearance"]
    d = best_matches(M, M["same_camera"] & (M["gap"] <= cfg["window_s"]))
    if len(d) < 10:
        raise Missing("too few labelled tracks to compare")
    rows = []
    for m in np.round(np.arange(0, 0.1001, 0.005), 3):
        k = d[d.margin >= m]
        if len(k) >= 10:
            v, lo, hi = share_by_cow(k["rank"] == 1, k.cow)
            rows.append({"margin": m, "matched": len(k) / len(d), "n": len(k), "right": v, "lo": lo, "hi": hi})
    D = pd.DataFrame(rows)
    plt = plt_setup()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.fill_between(D.margin, D.lo, D.hi, color=C1, alpha=0.18, linewidth=0)
    ax.plot(D.margin, D.right, color=C1, linewidth=2, label="matches that are right")
    ax.plot(D.margin, D.matched, color=C2, linewidth=2, label="tracks that get a match")
    ax.axvline(cfg["min_margin"], color=C_TEXT2, linewidth=1, linestyle=(0, (3, 2)))
    k = d[d.margin >= cfg["min_margin"]]
    right = int((k["rank"] == 1).sum())
    ax.text(cfg["min_margin"] + 0.001, 0.5, "used in the solve", fontsize=8, color=C_TEXT2, va="center")
    ax.set_xlim(0, D.margin.max())
    ax.set_ylim(0, 1)
    percent_axis(ax.yaxis)
    ax.set_xlabel("lead asked of the best cow over the second best (cosine similarity)")
    style(ax)
    ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    cap = (f"Appearance matches on one camera within {cfg['window_s'] / 3600:g} h ({run_days(S)}, {len(d)} hand-labelled tracks), "
           f"against the lead the best cow must have over the second best. With no lead asked, {(d['rank'] == 1).mean():.0%} of matches are right. "
           + (f"At the solve's setting ({cfg['min_margin']:g}), {right} of {len(k)} are right ({right / len(k):.0%}) and {len(k) / len(d):.0%} "
              "of tracks get a match. " if len(k) else "")
           + "The band is a 95% interval, resampling cows.")
    R.figure("fig13_reid_margin", fig, D, cap, {"tracks": len(d), "matched_at_setting": len(k), "right_at_setting": right})


# ─────────────────────────────────────────────────────────────────────────────
# Tables
# ─────────────────────────────────────────────────────────────────────────────

def checkpoint_scores(path: Path) -> dict:
    """The validation scores Ultralytics stored in best.pt when it was trained."""
    import torch
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    m = ck.get("train_metrics") or {}
    return {k: float(v) for k, v in m.items() if k.startswith("metrics/")}


def validate(path: Path, data: str, split: str | None, imgsz: int, device: str | None) -> tuple[dict, str]:
    from ultralytics import YOLO
    data_yaml = Path(data).expanduser()
    split, _ = split_images(data_yaml, split)
    split = "val" if split == "valid" else split
    r = YOLO(str(path)).val(data=str(data_yaml), split=split, imgsz=imgsz, device=device, plots=False, verbose=False)
    return {k: float(v) for k, v in r.results_dict.items() if k.startswith("metrics/")}, split


def table1(R: Report, args) -> None:
    import config
    P = config.params()
    rows, why = [], []
    for name, path, data, imgsz in (("Detection and masks", args.detector, args.det_data, P.detection.imgsz),
                                    ("Pose", args.pose_model, args.pose_data, P.pose.imgsz)):
        if not path or not Path(path).exists():
            why.append(f"{name}: no model file at {path}")
            continue
        try:
            if data:
                m, src = validate(Path(path), data, args.pose_split if name == "Pose" else None, imgsz, args.device)
                src = f"{src} images, run now"
            else:
                m, src = checkpoint_scores(Path(path)), "validation set, saved at training"
        except (Missing, ImportError) as e:
            why.append(f"{name}: {e}")
            continue
        for tag, part in (("B", "boxes"), ("M", "masks"), ("P", "keypoints")):
            if f"metrics/mAP50({tag})" not in m:
                continue
            f = lambda k: f"{m[k]:.3f}" if k in m else "–"  # noqa: E731
            rows.append({"Model": name, "Output": part, "mAP50": f(f"metrics/mAP50({tag})"),
                         "mAP50-95": f(f"metrics/mAP50-95({tag})"), "Precision": f(f"metrics/precision({tag})"),
                         "Recall": f(f"metrics/recall({tag})"), "Measured on": src})
    for w in why:
        log(f"table1: {w}")
    if not rows:
        raise Missing("; ".join(why) or "no scores in the model files")
    R.table("table1_models", "Detection and pose scores." + (f" Missing: {'; '.join(why)}." if why else ""), pd.DataFrame(rows))


def same_names(a: dict, b: dict) -> dict:
    """How alike two solve runs' names are, on the units both have."""
    k = ["key", "part"]
    m = a["identity_assignments"].merge(b["identity_assignments"], on=k, suffixes=("_a", "_b"))
    x, y = m.cow_id_a.fillna(-1).astype(int), m.cow_id_b.fillna(-1).astype(int)
    both = (x >= 0) & (y >= 0)
    return {"units_in_both": len(m), "same": int((x == y).sum()), "named_in_both": int(both.sum()),
            "named_same": int((both & (x == y)).sum())}


def table2(R: Report, V: pd.DataFrame, logs: pd.DataFrame, S: dict | None, other: dict | None) -> None:
    if logs.empty:
        raise Missing("no processing logs here: run with --sync")
    ok = logs[logs.status == "ok"].merge(V[["session_id", "camera", "fps", "file_s", "is_clip"]], on="session_id")
    ok = ok[~ok.is_clip]
    speed = ok.frames / ok.fps / ok.duration_s
    bad = logs[logs.status == "error"]
    setup = bad[bad.duration_s.fillna(0) < SETUP_ERROR_S]
    ran = bad.drop(setup.index)
    t = V[V.tracked & ~V.is_clip]
    short = t[t.short_s > SHORTFALL_S]
    rows = [("Videos tracked", f"{len(t)} of {int((~V.is_clip).sum())}"),
            ("Very short clips tracked (under 1 min, left out)", f"{int((V.is_clip & V.tracked).sum())}"),
            ("Video tracked", f"{t.file_s.sum() / 3600:,.0f} h"),
            ("Speed per tracker, median", f"{speed.median():.2f} × real time")]
    rows += [(f"Speed on {m or 'first machine'}, median ({len(g)} videos)", f"{speed[g.index].median():.2f} × real time")
             for m, g in ok.groupby("machine")]
    ids = ran.session_id.fillna(ran.filename)
    rows += [("Tracking attempts that failed while running", f"{len(ran)} of {len(ran) + int((logs.status == 'ok').sum())}"
              + (f" ({ids.nunique()} video{'s' if ids.nunique() != 1 else ''})" if len(ran) else "")),
             ("Attempts that never started (setup errors)", f"{len(setup)}"),
             ("Files missing more than 1 min of their named span", f"{len(short)} of {len(t)}"),
             ("Video time missing, total", f"{t.short_s.sum() / 3600:.1f} h"),
             ("Largest gap in one file", f"{t.short_s.max() / 60:.0f} min")]
    if S:
        tm = S["info"].get("timings", {}).get("total_s")
        if tm:
            rows.append((f"Identity solve ({run_days(S)})", f"{tm / 60:.0f} min"))
    if S and other:
        c = same_names(S, other)
        rows.append((f"Same result in two solve runs ({S['info']['run_id']}, {other['info']['run_id']})",
                     f"{pct(c['same'] / max(c['units_in_both'], 1), 1)} of {c['units_in_both']:,} units; "
                     f"{c['named_same']:,} of {c['named_in_both']:,} named in both agree"))
    R.table("table2_processing", "Processing facts.", pd.DataFrame(rows, columns=["Measure", "Value"]))


# ─────────────────────────────────────────────────────────────────────────────

ITEMS = {"1": "fig01_coverage", "2": "fig02_pose_keypoints", "3": "fig03_posture_confusion", "4": "fig04_track_length",
         "5": "fig05_tracks_by_hour", "6": "fig06_funnel", "7": "fig07_stitching_gain", "8": "fig08_identity",
         "9": "fig09_name_reach", "10": "fig10_link_errors",
         "11": "fig11_similarity", "12": "fig12_reid_match", "13": "fig13_reid_margin", "t1": "table1_models", "t2": "table2_processing"}


def parse_only(text: str | None) -> list[str]:
    if not text:
        return list(ITEMS)
    ks = [k.strip().lower() for k in text.split(",") if k.strip()]
    bad = [k for k in ks if k not in ITEMS]
    if bad:
        raise SystemExit(f"--only: unknown {', '.join(bad)} (use {', '.join(ITEMS)})")
    return ks


def main() -> int:
    import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sync", action="store_true", help="fetch summaries, logs and file lists from Drive first")
    ap.add_argument("--only", metavar="LIST", help="e.g. 4,5,t2 (default: everything)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="default %(default)s")
    ap.add_argument("--summaries", default=str(DEFAULT_SUMMARIES), help="default %(default)s")
    ap.add_argument("--inputs", help="folder with the logs and file lists (default <out>/inputs)")
    ap.add_argument("--run", help="solve run for figures 6–13: id or folder (default: the newest)")
    ap.add_argument("--runs", default=str(im.DEFAULT_RUNS), help="default %(default)s")
    ap.add_argument("--compare", metavar="RUN", help="a second solve run: adds how alike the two are to table 2")
    ap.add_argument("--clock", choices=("stretched", "stored"), default="stretched", help="figure 5 times, see above")
    ap.add_argument("--pose-data", metavar="YAML", help="pose dataset: makes figure 2 and re-measures the pose scores")
    ap.add_argument("--pose-split", help="dataset split to score (default test, else val)")
    ap.add_argument("--det-data", metavar="YAML", help="detector dataset: re-measures the detection scores")
    ap.add_argument("--detector", help="default: params.yaml models.detector")
    ap.add_argument("--pose-model", help="default: params.yaml models.pose")
    ap.add_argument("--device", help="for --pose-data / --det-data: 0, cpu, ...")
    ap.add_argument("--posture-sample", action="store_true", help="make the lying / standing check page, then stop")
    ap.add_argument("--videos", default=str(WORK), help="where --posture-sample looks for videos (default %(default)s)")
    ap.add_argument("--force", action="store_true", help="with --posture-sample: replace an existing sample")
    ap.add_argument("--upload", action="store_true", help="copy the results to Drive, metrics/pipeline/")
    args = ap.parse_args()
    args.out = Path(args.out).expanduser()
    models = config.params().models
    args.detector = args.detector or (models.detector and config.resolve_path(models.detector))
    args.pose_model = args.pose_model or (models.pose and config.resolve_path(models.pose))
    todo = parse_only(args.only)
    R = Report(args.out)
    inputs = Path(args.inputs).expanduser() if args.inputs else args.out / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    summaries = Path(args.summaries).expanduser()
    if args.sync:
        sync(inputs, summaries)
    sessions = load_sessions(summaries)
    if args.posture_sample:
        posture_sample(args, sessions)
        return 0
    logs = load_logs(inputs)
    V = video_table(inputs, logs, sessions)
    log(f"{len(V)} videos known, {int(V.tracked.sum()) if len(V) else 0} tracked, {len(sessions)} with a summary here")

    S = other = hold = links = None
    run_error = ""
    from_run = {"6", "7", "8", "9", "10", "11", "12", "13"}
    if set(todo) & (from_run | {"t2"}):
        try:
            S = im.load_run(im.resolve_run(args.run, Path(args.runs).expanduser()))
            LN = im.label_nodes(S["labels"], S["identity_assignments"])
            hold, links = im.holdout_metrics(S, LN)[0], im.link_metrics(S, LN)[0]
            log(f"solve run {S['info']['run_id']} ({run_days(S)})")
        except SystemExit as e:
            if args.run:
                raise
            run_error = f"needs a solve run: {e}"
        if args.compare:
            other = im.load_run(im.resolve_run(args.compare, Path(args.runs).expanduser()))
    tracks: pd.DataFrame | None = None

    def raw_tracks() -> pd.DataFrame:
        nonlocal tracks
        if tracks is None:
            if V.empty:
                raise Missing("no track summaries here: run with --sync")
            tracks = load_tracks(sessions, V, args.clock)
        return tracks

    reid: dict = {}

    def alike() -> dict:
        if not reid:
            reid.update(label_similarity(S, sessions))
        return reid

    make = {"1": lambda: fig01(R, V, inputs), "2": lambda: fig02(R, args), "3": lambda: fig03(R, args.out),
            "4": lambda: fig04(R, raw_tracks(), V), "5": lambda: fig05(R, raw_tracks(), V, args.clock),
            "6": lambda: fig06(R, S), "7": lambda: fig07(R, S), "8": lambda: fig08(R, S, hold),
            "9": lambda: fig09(R, S, hold), "10": lambda: fig10(R, S, links),
            "11": lambda: fig11(R, S, alike()), "12": lambda: fig12(R, S, alike()),
            "13": lambda: fig13(R, S, alike()), "t1": lambda: table1(R, args),
            "t2": lambda: table2(R, V, logs, S, other)}
    failed = []
    for k in todo:
        try:
            if S is None and k in from_run:
                raise Missing(run_error)
            make[k]()
        except Missing as e:
            R.skipped[ITEMS[k]] = str(e)
        except Exception as e:                      # one broken input must not cost the other figures
            traceback.print_exc()
            failed.append(ITEMS[k])
            R.skipped[ITEMS[k]] = f"FAILED: {type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"
    R.write({"created": datetime.now().isoformat(timespec="seconds"), "run": S["info"]["run_id"] if S else None,
             "summaries": len(sessions), "videos": len(V), "clock": args.clock})
    for k, why in R.skipped.items():
        log(f"not made: {k} — {why}")
    log(f"results in {args.out}")
    if args.upload:
        import drive_manager as dmod
        r = subprocess.run(["rclone", "copy", str(args.out), f"{dmod.DRIVE_ROOT}/metrics/pipeline",
                            "--exclude", "inputs/**", "--exclude", "posture_check.html"],
                           capture_output=True, text=True, timeout=900)
        log("uploaded to metrics/pipeline/ on Drive" if r.returncode == 0
            else f"WARNING: upload failed: {(r.stderr or '').strip()[-300:]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

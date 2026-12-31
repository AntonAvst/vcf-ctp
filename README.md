# vcf-ctp
**V**ision–**C**ollar **F**usion for **C**alving-**T**ype **P**rediction in Dairy Cows

## Project
**Thesis:** Predictive Modelling of Calving Outcomes in Dairy Cows Using Multi-Modal Sensor and Vision Data  
**Author:** Anton Avstreikh, University of Haifa  
**Advisors:** Prof. Ilan Shimshoni  
**Output:** 4-class calving type prediction — Unassisted · Assisted · Twin · Veterinarian-assisted

---

## Existing Code

### Configuration — `config.py` + `config/`
Two YAML files hold every setting; scripts keep no defaults of their own.

| File | Holds | Examples |
|---|---|---|
| `config/params.yaml` | Everything that changes what the pipeline **computes** | model paths, detection/pose thresholds, kinetic match, gallery contribution ledger, robust mean / ID-switch check, cosine threshold, co-occurrence, trust order, posture/facing thresholds, cross-camera tiers, cameras + zone polygons |
| `config/cli.yaml` | How scripts **run** and what QA output they produce | `save_crops`, `save_masks`, `crop_tags`, display overlays, metrics output, Drive/local storage |
| `vision_features/schema.py` | **Fixed** structural constants — not config | `EMBED_DIM`=128, `N_KP`=26, KP map, 8 gallery slots, ImageNet mean/std, `BACK_KPS` |

- `config.py` loads both into frozen, typed objects. **Strict:** a missing key, an unknown key (typo) or a wrong type is an error naming the key; cross-field rules are checked too (`standing_max_ar < lying_min_ar`, `manual` first in `source_priority`, topology cameras must be listed under `cameras`, ASCII camera codes, values in [0,1] where required).
- Validate after editing: `python3 config.py` (or `python3 config.py my_params.yaml`)
- Threshold sweep without touching the main file: any script `--params config/params_strict.yaml`. Only params can be swapped; `cli.yaml` is fixed at `config/cli.yaml` because `drive_manager` reads `storage:` at import.
- Values are read when a function runs, never at import, so `--params` always takes effect.
- Relative paths resolve against `scripts/`; `detection.tracker` as a bare name resolves to `config/` (where `bytetrack.yaml` / `botsort.yaml` live).
- **Command-line flags that remain:** inputs (`--source`, `--video`, `--session_id`, `--session`), operations (`assign_identity --assign/--remove/--list/--note/--run_reconcile`, `drive_manager <command>`, ledger `--file/--farm/--overwrite`, `gallery_ledger <command>`, `match_identity --tracks/--behavior/--kinetics/--candidates/--output/--scores_json`), one-shot safety switches (`--dry_run`, `--bypass_upload_check` — deliberately never settable in a file), and `--params`.
- **Reproducibility:** every session stores the exact params file it ran with on Drive — `outputs/<session_id>/params_track.yaml` (written by `track_and_dump.py`) and `params_reconcile.yaml` (rewritten on every reconcile run, since reconcile can be re-run with different params later). `processing_log.csv` has a `params_hash` column (short sha256 of the file); older logs are upgraded in place on the next flush.

---

### `drive_manager.py`
- Central Google Drive I/O abstraction layer — all scripts read/write through this module
- Drive (`thesis_google_drive:vcf_ctp_data`) is the single source of truth for all data
- Local (`~/thesis_workspace/vcf-ctp/data/`) is a write buffer for the current session only
- Dirty flags (`db`, `parquet`, `gallery`) block downstream read scripts when local writes are unsynced
- Upload failures are buffered locally (`.buffer/pending/`) and retried automatically
- All uploads logged locally to `upload_log_staging.csv`; flushed to `upload_log.csv` on Drive in a single round-trip at end of batch — never once per file. `processing_log.csv` rows are staged and merged the same way (`stage_processing_row` / `flush_processing_log`). Merges are safe with several processes at once (file locks), never rewrite a Drive log that couldn't be read first (a failed pull used to replace the whole log with just the new rows), and put the rows back in staging if the merge fails
- Graceful Ctrl+C: finishes the current file, flushes staged log rows, then exits cleanly
- Storage settings live in `config/cli.yaml` → `storage:` (module constants are derived from it at import):

| Key | Value | Becomes |
|---|---|---|
| `rclone_remote` | `thesis_google_drive` | `RCLONE_REMOTE` |
| `drive_folder` | `vcf_ctp_data` | `DRIVE_ROOT` = `thesis_google_drive:vcf_ctp_data` |
| `collar_folder` | `raw_data/collar_data` | `DRIVE_COLLAR_PREFIX` — collar CSVs, inside `drive_folder` |
| `local_root` | `~/thesis_workspace/vcf-ctp/data` | `LOCAL_ROOT` |
| `buffer_dir` | `~/thesis_workspace/vcf-ctp/.buffer` | `BUFFER_DIR` |
| `max_attempts` | 5 | `MAX_ATTEMPTS` |
| `backoff_base` | 2 | `BACKOFF_BASE` |

**Library API (imported by other scripts):**

```python
from drive_manager import DriveManager
dm = DriveManager(caller=__file__, bypass=False)

dm.pull_db()                                       # pull canonical DB from Drive (blocking)
dm.sync_db(session_id)                             # push local DB snapshot to Drive
dm.pull_gallery(modality)                          # pull gallery .npy files from Drive
dm.get_db_path()                                   # → local path (checks dirty flag)
dm.get_gallery_dir()                               # → local reid_gallery/ path
dm.get_parquet_path(session_id, "embeds")          # → local path (checks dirty flag)
dm.get_session_dir(session_id)                     # → local outputs/<session_id>/
dm.get_kinetics_path(filename)                     # → local collar_data/<filename>
dm.get_video_path(path)                            # pass-through — validates local file exists
dm.write_file(local_path, drive_rel_dest)          # upload with retry + buffer on failure
dm.remove_stale_remote_files(drive_rel_dir, keep, patterns)  # delete matching Drive files not in keep
dm.find_collar_files(start_dt, end_dt, "kinetic")  # → local day caches of the files overlapping the window
dm.load_collar_data(start_dt, end_dt, "kinetic")   # → that window's rows (± 30 min) from every matching file
dm.mark_dirty(flag, session_id)                    # set flag before writing
dm.mark_clean(flag)                                # set flag after successful upload
dm.check_flag(flag)                                # raises DriveNotSyncedError if dirty
dm.flush_buffer()                                  # retry all pending buffered uploads
```

**CLI commands:**

```bash
python3 drive_manager.py status                          # Drive connection, dirty flags, buffer
python3 drive_manager.py retry-buffer                    # upload all buffered files
python3 drive_manager.py pull-db                         # pull DB from Drive to local
python3 drive_manager.py list-sessions                   # list session folders on Drive
python3 drive_manager.py upload-kinetics /path/to/dir/   # upload kinetic CSVs (names kept)
python3 drive_manager.py upload-behavior /path/to/dir/   # upload behavior CSVs (names kept)
python3 drive_manager.py clear-flag      db|parquet|gallery   # emergency manual flag clear
```

**Collar files on Drive** — `vcf_ctp_data/raw_data/collar_data/` (`storage.collar_folder`), kept under the farm's own export names. Files can be dropped there by hand in the Drive web page; nothing renames them. The name is what discovery reads, so it must fit one of:
- `<kind>_data_<farm>_<YYYYMMDD>_<HHMM>-<HHMM>.csv` — one day, clock range, both ends inclusive (`kinetic_data_farm350_20260617_0600-0800.csv`; an end before the start crosses midnight)
- `<kind>_data_<farm>_<YYYYMMDD>_<YYYYMMDD>.csv` — date range, both dates inclusive (`behavior_data_farm350_20260901_20261021.csv`)

`<kind>` is `kinetic` or `behavior`. A CSV whose name fits neither is listed in the log and ignored.

**Collar auto-discovery** (`find_collar_files` / `load_collar_data`):
- Called automatically by `reconcile.py` and `pipeline_check.py kinetic` (there is no manual collar-path flag)
- Lists the collar folder on Drive and keeps the files of the asked kind whose name window overlaps the session window ± 30 min (`COLLAR_LOAD_PAD`: the matcher's first collar window starts at the sample before the session, and the Sensor Sequencer needs the kinetic reading before its first bin)
- **Day cache:** an export can be several GB (farm 350 Sep–Oct behavior: 2.77 GB), so the first time a file is needed it is downloaded once, split into one Parquet file per day under local `collar_data/<csv stem>/<YYYY-MM-DD>.parquet`, and the CSV is deleted. Later sessions read only the days they touch (0.1 s instead of minutes). Measured on a 342 MB / 5.3 M-row file: 8 s to split, ~430 MB peak memory (the CSV is streamed in 1 M-row chunks), cache ≈ 1/5 of the CSV size. `_source.json` in the cache records the Drive file size it was built from; a file replaced on Drive (different size) is downloaded and split again
- Columns are checked when the cache is built: a file named as one kind that lacks that kind's columns is skipped with a warning
- Merges the window's rows from every matching file, deduplicating by `(AnimalId, datetime)`

**Collar upload** (`upload-kinetics DIR` / `upload-behavior DIR`) — optional, for uploading from the PC instead of the Drive web page:
- Takes every `.csv` in DIR whose name fits the formats above and says this kind; others are skipped with the reason (so one folder holding both kinds can be passed to both commands)
- Checks only the header, the first 1000 rows and the last line, so multi-GB files are fine: required columns present, datetimes parse, first/last row inside the name's window ± 1 day (outside → warning)
- Same name and size already on Drive → skipped; same name, different size → replaces the Drive copy (a re-export)
- Transfer timeouts scale with file size (at least ~0.5 MB/s assumed)

**Dirty flags — what they block:**

| Flag | Set dirty by | Blocks |
|---|---|---|
| `db` | `track_and_dump.py` on first DB write | `reconcile.py`, `display_tracks.py`, `assign_identity.py` |
| `parquet` | `track_and_dump.py` on first parquet write | `reconcile.py` |
| `gallery` | `reconcile.py` on gallery update | `reconcile.py` (next session) |

All blocked scripts accept `--bypass_upload_check` to skip the flag check and proceed with whatever is currently on Drive (logs a warning, flag stays dirty).

**Pull failure classification (`_rclone_download`):**
- Distinguishes "file doesn't exist on Drive yet" (first run — proceeds, creates local) from a genuine connectivity/auth failure (`allow_stale` governs whether to proceed with a stale local copy or raise `DriveUnavailableError`), by pattern-matching rclone's `stderr`
- Known "not found" phrasings include both directory-style (`"directory not found"`) and file-style (`"source doesn't exist"`) wording — different rclone versions phrase the same missing-source condition differently depending on whether the local destination already exists
- Any failure that doesn't match a known "not found" phrase is logged with the **full raw rclone stderr** via `_log()` — never silently discarded — so a genuine new failure mode (quota, permissions, version incompatibility, etc.) is diagnosable from the log immediately rather than surfacing only as a generic "Drive unavailable"

**Failure buffer:**
- Failed uploads are copied to `.buffer/pending/` with a `.meta.json` sidecar (dest, caller, size, attempt count)
- Max 5 attempts across sessions; after that the file is marked `abandoned` and requires manual intervention
- Retry backoff: 2 s → 8 s → 32 s within a session; cross-session retries triggered by any new upload or `retry-buffer`
- `upload_failures.log` and `bypass_warnings.log` live in `.buffer/` — local only, never uploaded

---

### `track_and_dump.py`
- Runs YOLO detection + ByteTrack/BoT-SORT tracking + YOLOv8-Pose (26 kp) + Embedder128 (MobileNetV3 → 128D L2-norm)
- **Frozen embedder projection** — the 576→128 layer after the ImageNet backbone is untrained; it used to be drawn at random by `nn.Linear` on every run, so embeddings from different runs were in different coordinate systems and not comparable. Now it is created once (`embedder_proj.py create`, fixed seed, same distribution as `nn.Linear`'s own init) and loaded from `params.yaml → models.embedder_proj` (`models/embedder/embedder_proj_v1.npz`, sha `df3345346241f84a`) on every run; `track_and_dump.py` refuses to start without it. Each session records the projection's hash (`video_sessions.embedder_proj_sha`, `run_info.json`): embeddings are only comparable between sessions with the same hash. Sessions tracked before this (NULL hash) must be re-tracked. See Key Design Decision 31.
- **`db_mode` (cli.yaml `track_and_dump.db_mode`)**:
  - `session` (default, batch Phase 1) — each video writes its own `outputs/<sid>/tracks.db` (its `raw_tracks` + its `video_sessions` row), uploaded next to its parquets. The canonical `calving_project.db` is never pulled or pushed, and reconcile is **not** run — identity is a separate, later step over all sessions (see Key Design Decision 32). `display_tracks.py` reads them from `outputs/<sid>/tracks.db` (pick with no `--video`); `assign_identity.py`, `pipeline_check.py` and `reconcile.py` still read the canonical DB, so they don't see these sessions yet (Phase 2).
  - `shared` — the old behaviour: pull the canonical DB, write into it, push it, run reconcile.
- **Per-session outputs** (`outputs/<sid>/`, local then Drive): `tracks.db` (session mode), `embeds_part*.parquet`, `kps_part*.parquet`, `params_track.yaml`, `run_info.json` (model paths + sha256 of detector / pose / projection, params hash, git commit, versions, fps, frame size, row counts, night fraction), and `track_log.txt` (added by `batch_runner.py`)
- **Exit code** (for `batch_runner.py`): `0` every video ok and uploaded · `1` a video failed · `2` tracked but an upload was buffered for retry · `130` Ctrl+C. `--result_json PATH` writes each video's result (status, session_id, frames, every uploaded file with its size). `--runner_logs` leaves `processing_log.csv` / `upload_log.csv` to the calling `batch_runner.py`.
- Refuses to start if the pose model's keypoint count (`kpt_shape`) differs from `schema.N_KP`, and stops on any frame where it does — mismatched keypoints are never padded or truncated (an earlier `np.resize` silently filled a 19-kp model's output to 26 by repeating keypoints 0–6). Until the 26-kp model is ready, use `models.pose: null`.
- **Detector accepts either a plain detection model or a YOLO-seg (instance segmentation) model** — same `models.detector` setting in params.yaml, auto-detected via `det_model.task` at load time (logged at startup: `det. task : detect|segment`)
  - **Segmentation model loaded** → `r.masks.xy` polygons are extracted per detection (same index order as `r.boxes`) and used to build **background-removed crops for the embedder only** (`masked_crops_from_polys()`), fixing background contamination in ReID embeddings. Pose-model input and saved crop JPEGs (`save_crops`) deliberately keep using raw bbox crops — unaffected, so the existing pose model's input distribution doesn't shift.
  - **Plain detection model loaded** → behavior unchanged from before segmentation support; embedder uses raw bbox crops.
  - Tracker association (ByteTrack/BoT-SORT) stays **box-IoU only** regardless of model type — mask-IoU association is a separate, not-yet-implemented upgrade (see ToDo).
- **Batch mode:** `--source` accepts either a single video file or a directory — processes all video files in the directory sequentially
- Supported video extensions: `.mp4`, `.ts`, `.avi`, `.mov`, `.mkv`
- Models loaded **once** at startup and reused across all videos in a batch
- `db_mode: shared` only: DB pulled from Drive **once** at startup and reused across all videos
- Outputs to Drive via `drive_manager` per session (see "Per-session outputs" above), optional `crops/`
- Arrays (embed[128], kps[26×3], kps_kconf[26]) stored in Parquet — **never in SQLite**
- **Camera mode (day colour / night IR) detected per frame from the pixels** — the cameras switch themselves to grayscale when light drops, possibly mid-video, so day/night is read from the video, not the clock. Each frame's metric is the fraction of (strided) pixels with `max(|R−G|,|G−B|,|R−B|) > chroma_tol`: ~0 in IR mode, clearly above 0 in colour mode even when the scene is washed out (mean HSV saturation was rejected — it's unstable on the dark pixels that dominate night frames). A frame is night if the fraction is ≤ `color_pixel_frac`. A new mode is only recorded after it holds for `debounce_seconds` (filter-swap / auto-exposure flicker is ignored; the first frame sets the starting mode). Stored per row in `raw_tracks.is_night`; `video_sessions.is_night` (majority) and `night_frame_fraction` are summaries. Cost ≈ 0.3 ms per 1080p frame. End-of-video log: % night, each switch with frame + wall time, and the metric's p1/p5/median/p95/p99 for threshold tuning.
- **QA-only mask persistence (`save_masks` in cli.yaml):** when enabled with a segmentation model, mask polygons are additionally written to `outputs/<session_id>/qa_masks/masks_part*.parquet` (own schema, own filename prefix) — purely for visualization in `display_tracks.py` (`draw_masks`). Structurally isolated from the canonical outputs: separate subdirectory, separate file prefix, **never uploaded to Drive** (the end-of-video upload loop globs `embeds_part*`/`kps_part*` directly in `outdir`, non-recursive — `qa_masks/` is invisible to it by directory and by filename pattern), never touches `raw_tracks` or any other pipeline stage. No-op with a log line if the loaded model has no segmentation head.
- Parses wall-clock start time from filename token `_S<YYYYMMDDHHmmss>`
- Collar CSVs auto-discovered from Drive by matching session time window
- `db_mode: shared` only: **calls `reconcile.py` automatically** after each video finishes
- Appends one row per processed video to `processing_log.csv` on Drive (flushed once at end of batch)
- Ctrl+C stops the current video at once, uploads nothing for it (a partial video is never kept — it is redone from the start next time), logs it as `interrupted`, and exits

**`processing_log.csv` columns:** `timestamp, session_id, filename, status, frames, duration_s, fps_processed, error, params_hash`  
**Status values:** `ok` · `interrupted` (Ctrl+C mid-video) · `skipped` (Ctrl+C before start) · `error`

- CLI: `--source` (file or directory), `--bypass_upload_check`, `--params`, `--result_json`. Everything else is config:

| Setting | File → key | Default |
|---|---|---|
| Detector / pose model | params `models.detector` / `models.pose` (`null` = no pose) | `../models/cow_seg/run14/weights/best.pt` / `../models/cow_pose/best.pt` |
| Frozen embedder projection | params `models.embedder_proj` | `../models/embedder/embedder_proj_v1.npz` |
| Own DB per video vs canonical DB + reconcile | cli `track_and_dump.db_mode` | `session` |
| Detector size / conf / NMS IoU | params `detection.imgsz` / `conf` / `iou` | 960 / 0.25 / 0.45 |
| Tracker config | params `detection.tracker` | `bytetrack.yaml` (in `config/`) |
| Pose size / conf / per-kp vis split | params `pose.imgsz` / `conf` / `kp_conf_thresh` | 384 / 0.25 / 0.30 |
| Embedder crop size / bbox margin | params `embedder.input_size` / `crop_margin` | 224 / 0.10 |
| Sampling window / flush cadence / parquet part size | params `sampling.save_every` / `flush_every` / `parquet_rows_per_part` | 10 / 5 / 50000 |
| Crops: save / local-only / tags / every N / min size | cli `track_and_dump.save_crops` / `crops_local` / `crop_tags` / `crop_every` / `min_crop_wh` | off / off / off / 1 / [0,0] |
| QA mask polygons | cli `track_and_dump.save_masks` | off |

Reconcile thresholds are no longer passed by `track_and_dump.py` — reconcile reads the same loaded params (previously six reconcile values were hardcoded at this call site and ignored reconcile's own flags).

---

### `batch_runner.py` — unattended Phase 1 over the Drive zips
- Runs every video in the `.zip` files under Drive `raw_data/` (recursive) through `track_and_dump.py`, several videos at a time, resumably. Needs `db_mode: session`.
- Per zip (oldest name first): download → for each video, as soon as a worker slot is free: check disk → extract **only that video** → run `track_and_dump.py` in its own process (a crash, leak or OOM can't affect another video) → check every output file is on Drive with the right size, re-uploading from the local copy if not → upload the video's log as `track_log.txt` → delete the extracted video and the local outputs. The zip is deleted once all its videos are handled; the next zip is downloaded while the current zip's last videos still track (at most two zips on disk).
- **Workers:** `run --workers N` (0–4) writes `<staging>/WORKERS`; the file is re-read continuously, so the count can be changed while it runs (`echo 1 > ~/thesis_workspace/batch/WORKERS` by day, `2` at night, `0` = pause after the running videos — e.g. to train a model on the GPU). A running video is never interrupted by a change. Measured on the laptop (GTX 1650 Ti, 12 threads): one tracker uses ~1.2 CPU cores and ~44% of the GPU, so 2 workers is the sweet spot (≈1.7× throughput); a 3rd mostly queues for the GPU.
- **Drive logs with parallel workers:** the trackers run with `--runner_logs`, so the runner is the only process writing the processing log, and it merges the upload log. drive_manager's staged-log merge is locked and never rewrites a Drive log it couldn't read first (see drive_manager). The lock only covers one machine, so each machine writes its own `processing_log_<machine>.csv` / `upload_log_<machine>.csv` (the older shared `processing_log.csv` / `upload_log.csv` are left as they are; `metrics_export.py` reads all of them, with a `machine` column).
- **Resumable:** `<staging>/state.json` (default `~/thesis_workspace/batch/`) records every source and video. After a crash, reboot or Ctrl+C the same command continues: done videos are skipped; an interrupted one starts over. Videos are keyed by file name, so the same video in two sources is processed once.
- **Failures:** a video that fails is retried once (`--max-attempts 2`), then left as `failed` and the batch moves on; `status` lists failures with their logs; `retry NAME|all` makes them eligible again.
- **Continuity:**

| Event | What happens |
|---|---|
| `WORKERS=0` | running videos finish and upload; no new ones start; the runner waits (`echo 2` resumes) |
| `STOP` file | running videos finish and upload, then the runner exits |
| Ctrl+C | running videos are dropped at once → `pending` (no attempt counted), redone next run |
| Restart / power cut | the next run finds them `running` → `pending`, redone; half-extracted videos and `.part` downloads are deleted, a complete downloaded zip is reused; finished videos are safe (`done` = verified on Drive) |
| Internet / Drive down | tracking continues; a finished video whose outputs can't be verified becomes `upload_pending` (local outputs kept — no second copy in `.buffer/pending/`, trackers run with `write_file._no_buffer`) and is re-checked in the background every 10 min; zip downloads back off 15 min → 30 min → … ≤ 1 h and are never given up; Drive logs keep unsent rows; a run that ends by itself (zips, or `--rescan-minutes 0`) keeps re-checking for `--upload-wait-hours` (12) before exiting |
| Started while offline | continues with the zips already in `state.json` |

  `state.json` is written atomically (temp file + rename), so a crash never leaves it half-written. Re-uploads use rclone directly, not drive_manager's buffer.
- **Disk guard:** before downloading a zip or extracting a video, waits (re-checking every 10 min) until the step's size + `--min-free-gb` (25) is free — inside WSL and on `--host-path` (`/mnt/d`: WSL's virtual disk can only grow into what the Windows drive has free; `df` inside WSL shows the virtual size, not that).
- **Stopping:** `touch ~/thesis_workspace/batch/STOP` → finishes the running videos, starts no new ones, then exits (delete the file before restarting). Ctrl+C → stops now; the running videos are redone next time. Local sources (`--local-zip`, `--local-videos`) are only processed in runs that name them again.
- **Local sources** (read only, never deleted): `--local-zip ZIP`, `--local-videos DIR` (e.g. to re-track the June 17 videos). `--no-drive-zips` ignores Drive; `--only 20260723.zip` limits a run to named sources.
- Commands: `plan` (sources + sizes, nothing downloaded) · `run` · `status` (per-zip progress, hours done, ETA from the speed so far, failures, disk, and the shared queue) · `retry` · `board` (which machine works where) · `release NAME` (drop a dead machine's claims).
- Run it in `tmux`, ideally as `nice -n 10 python3 batch_runner.py run --workers 2` so interactive use keeps CPU priority; logs: `<staging>/batch_runner.log` + `<staging>/logs/<video>.log` (full tracker output: `tail -f`). **Progress:** every `--progress-every` seconds (default 60; 0 = off) the run prints one line per running video — `45% 383,120/850,767 frames · 31.6 fps · 3:45:10 left` — read from the tracker's progress bar, which redraws every 30 s; `status` shows the same for the running videos.
- **Loose videos by date (`--drive-videos [FOLDER]`, default `raw_data/videos`):** instead of zips, one source per date folder written by `organize_videos.py`; each video is downloaded on its own right before tracking and deleted after, so no zip is ever on disk. `--dates 2026-07-11..2026-07-30` (or a list) picks the folders. Videos already tracked from a zip are skipped (state is keyed by file name); ones still pending from a zip are taken over by their date folder. A failed download doesn't use up an attempt: the video goes back in the queue after a back-off (15 min, 30 min, … ≤ 1 h) and `status` shows when. The viewer (`batch_videos.py`) fetches these videos straight from their date folder.
- **New videos without a restart (`--drive-videos`):** the runner lists the folder again every `--rescan-minutes` (default 15) in the background, so new videos and new date folders are queued while it works (`Drive check: 3 new video(s): 2026-07-28 (3)` in the log). `--dates` and the one-machine-per-folder rule apply to them too. When nothing is left it stays up and waits, also for folders another machine gives back; stop it with `STOP` or Ctrl+C. A video that disappears from its folder before it was tracked (deleted, renamed, moved to another date) is dropped from the queue. If Drive can't be listed, tracking goes on and the check is repeated. `--rescan-minutes 0` lists once at start and exits when everything is tracked (the Colab notebook uses this, so an idle session ends). Zip runs still list only at start.
- **Several machines (`--drive-videos`):** runners on different machines share a queue on Drive, `batch_queue/`, so no video is tracked twice:
  - `machines/<name>.json` heartbeat (every 10 min) · `folders/<date>__<name>.json` "works in this date folder" · `videos/<sid>__<name>.json` "is tracking this video" · `done/<sid>__<name>.json` "finished, outputs verified on Drive" · `reference.json` (hashes of params.yaml + detector, pose and projection, set by the first runner). Each machine writes only files carrying its own name, so two machines never write the same Drive file; a claim goes to the oldest claim file among live machines (write, wait 20 s, list again, withdraw if someone was first).
  - **One machine per date folder:** a machine takes a date folder that no live machine owns and stays out of the others'. **Override:** `--share-folders` (every selected date) or `--share-folders 2026-07-12 …` also lets it take videos in folders another machine owns — never a video another live machine is tracking, never one with a done marker. When nothing is left for it, the runner says how many videos it left to others and waits (with `--rescan-minutes 0` it lists them and exits).
  - **Names:** `--machine NAME` (default `$THESIS_MACHINE`, else the host name; set one on Colab/Kaggle). A second runner under a name whose heartbeat is alive elsewhere is refused. The name is also written to `run_info.json` (`machine`, plus `gpu`).
  - **Same pipeline everywhere:** at start a runner hashes its params.yaml and model files and compares them with `reference.json`; a missing file or any difference stops it (outputs wouldn't be comparable). The frozen detector (`models/cow_seg/run14/weights/best.pt`) and projection (`models/embedder/embedder_proj_v1.npz`) are **not in git** — copy them from the laptop (`FROZEN_v1.txt` has their sha256). `models/cow_detector/best.pt` in git is a different, older detector.
  - **Leaving:** a clean stop (`STOP`, Ctrl+C, finished) removes the machine's claims and heartbeat. A machine that dies keeps them until its heartbeat is 2 h old, or until `python3 batch_runner.py release NAME`. A machine cut off from Drive for over 2 h can lose its claim while still tracking; if another machine then tracks the same video, the second one to finish logs a WARNING (its copy is what stays on Drive).
  - **The laptop first:** restart the laptop's runner on this version (`STOP`, wait, start) **before** any other machine starts — at start it publishes done markers for every video it tracked earlier, so no other machine re-tracks them. An old-version runner doesn't see the queue at all.
  - `--solo` turns the queue off (only when no other machine is tracking). Zips and local sources are never coordinated.
- **Session summary:** after a video is tracked and before its local outputs are deleted, the runner runs `summarize_session.py <outdir> --upload` (same worker slot, own process, log appended to the video's log). A failed summary never fails the video; redo it later with `summarize_session.py --from-drive all`. `--no-summary` turns it off.

### `heal_switches.py` — find and undo tracker ID switches (proof of concept)

Finds the moments where a raw track jumps to another cow, cuts it there and re-pairs the pieces by appearance. The whole-track check in `summarize_session.py` (`split_gap`, `split_t`) sees at most one switch and needs each cow to hold ≥ 25% of the track; this one compares the 5 s before and after **every** moment. It reads the raw per-frame outputs (`tracks.db`, `embeds_part*`, `kps_part*`), not the summaries. Not used by `solve_identities.py` yet.

- **Detect:** a candidate has an embedding jump (1 − cosine) ≥ 0.10 that also holds over 15 s (≥ 0.08). A left/right facing flip lowers the jump needed by up to 0.03; it never triggers alone.
- **Heal:** pieces within 2.5 box sizes and 2 s are re-paired only if that beats the tracker's own pairing by ≥ 0.05 cosine: `exchange` (two tracks swap tails) or `relink` (joined to a track that starts or ends there). No partner: `split` if the jump is ≥ 0.15 and sudden (`sharp` ≥ 0.6), else `none`.
- **Run:** `python3 heal_switches.py <session_dir>` or `--from-drive <session_id>` (about 3 GB for a 9.5-h session, deleted afterwards unless `--keep`). `--set name=value` changes a setting.
- **Output:** `switch_events.csv`, `track_pieces.csv` (`temp_id, t0, t1 → healed_id`), `heal.json`. The tracks are never changed.
- **Test (29 Dec):** artificial swaps between real tracks, 6 clips of 13–17 Jul kept out of tuning: 254 of 259 swaps fully undone, 245 of 259 with the two cows blended for 3 s around the swap. The whole-track check found 37% of them. Real switches are not measured yet.

### `identity_labels.py` — hand labels for the identity module

Which cow a raw track `(session_id, temp_id)` is. One CSV per session, `identity/labels/<sid>.csv` on Drive: `session_id, temp_id, cow_id, action (set|clear), frame_index, labelled_at, labeller, note`. Append-only: the latest row per track wins, and merging copies is a union of rows, so labels saved offline or on another machine are never lost. Written by `display_tracks.py`, read by `solve_identities.py` (anchors + held-out test set). `python3 identity_labels.py` summarises every session's labels on Drive; `--session SID` lists one session's; `--check` (with or without `--session`) lists labels whose cow is not in the group on that session's day — likely typos.

### `group_list.py` — which cows were in the group each day

Reads the farm's daily status export (`daily_status_*.csv` in `storage.collar_folder` on Drive: `date, group_id, animal_id`; pattern in `cli.yaml display_tracks.group_list_pattern`). Copied whole to `<cache>/group_list/`, downloaded again only when its size on Drive changes; local copies are used when Drive is unreachable. Used for the typo check on hand labels, and the candidate cows for collar matching. **Calving day:** the farm's list usually drops a cow the day before she calves, so a cow is also counted on the day the calving ledger says she calved, if she was listed the day before. The ledger is the newest one in `dataset.yaml drive_ledger_folder` on Drive (copy in `<cache>/calving_ledger/`; `--ledger FILE` in `solve_identities.py` and `build_cow_timeline.py` for a local one); without a ledger the lists are used as they are, with a warning. `python3 group_list.py 2026-07-12` prints that day's cows; `python3 group_list.py 2026-07-12 733` checks one id and suggests near misses.

### `solve_identities.py` — identity solve over all session summaries

Runs on the session summaries only (`outputs/<sid>/summary/`, synced to `~/thesis_workspace/identity/summaries/` with `--sync`), so a run over every session takes seconds to minutes; settings are in `config/identity.yaml` (separate from the frozen `params.yaml`, copied into every run). **Part 1: the track graph** (steps 0–4). **Part 2: identities** (steps 5–10): anchors from hand labels, appearance and collars, spread along the graph under the constraints. `--stitch-only` runs part 1 alone.

0. **Pen filter** (`pen_filter:`), before anything else: a raw track is set aside when its box centre is inside one of its camera's exclusion zones (polygons over the other pens seen through the fence, 720×576 px, drawn per camera) in ≥ 95% of its seconds (`exclude_share`; 80% set aside two labelled cam-26 tracks at 91%), or when its median box size √(w·h) is below `min_box_px` (25 px; one number, or per camera). Set-aside tracks are never stitched, linked or named; they stay in `tracks.parquet` with their reason (`pen`: `excluded_zone` / `too_small`) and `zone_share`. A label on a set-aside track gets the status `excluded` (the zone or the limit is then wrong). `--no-pen-filter` turns it off to compare.
1. **Stitching** within a camera, also across consecutive video files: `short` links bridge tracker dropouts ≤ 8.5 s by position (as `tracklet_stitch.py`); `still` links rejoin a cow re-detected at the same spot up to 2 min later, needing appearance (cos ≥ 0.85) or a near-exact spot (≤ 0.1 box). A link is skipped when a real rival (another track overlapping in time) costs nearly as much; a later fragment at the same spot is not a rival.
2. **Noise filter** on the stitched chains (< 2 s or < 8 rows).
3. **Duplicates**: two chains on one camera whose boxes overlap (IoU ≥ 0.5) in most of their shared seconds — two boxes on one cow.
4. **Constraints** (counted in part 1, enforced in part 2): chains overlapping > 1 s on one camera; on two cameras at once beyond a 60 s clock tolerance unless both are in their shared zone; a within-camera jump faster than walking speed; optional transit times between cameras.
5. **Units**: one per kept track. A track whose split statistics say it holds two cows (same thresholds as `params.yaml appearance_quality.id_switch`; `labels.switch_*`) is cut in two at its switch point.
6. **Hand labels** (`identity_labels.py`; `--labels DIR` for a local copy) name the unit holding the labelled frame. A share (`labels.holdout_share`, 20%) is held out as the test set: by track or by whole cow (`labels.holdout_by`, or `--holdout-by track|cow` for one run), drawn by a hash so old labels stay in or out as labels are added. Only cows in the group that day count (`group_list.py`; `--group-list FILE`).
7. **Appearance anchors** (`appearance:`): a unit is named after the labelled track it looks most like on the same camera within 1 h, by the highest cosine over the pose slots (camera mode × posture × facing) both have; only when the best cow beats the runner-up by ≥ 0.05, never with only one cow nearby, never across cameras (they fail there). Held-out labels are never references.
8. **Collar anchors** (`collar:`): each chain ≥ 30 min against every group cow's collar activity (`kinetic_match.py` scoring; the wrong-time test slides it over ±4 h of collar data); accepted at r ≥ 0.35, margin ≥ 0.10, p ≤ 0.01. A hand label overrules a collar match that disagrees. `--collar-dir DIR` for local CSVs, `--no-collar` to skip.
9. **Spread**: best-first from all anchors along part 1's links, reconnect links (a chain ending and one starting ≤ 10 min later on the same camera, reachable at walking speed, alike, each other's best, and no more than 2 box sizes apart — `reconnect_max_dist`; how many were dropped is logged and in `run.json` links.reconnect_too_far) and cross-camera zone links. Confidence = anchor × link weights; a crowded link (huddle: boxes packed together around it) × 0.5 ends it. Stops below 0.5, after 3 links between chains, or 30 min from the anchor; refused where the cow is already elsewhere at that time. A unit two cows reach about equally is left unnamed.
10. **Collar rounds** (`collar.stretch_rounds`, 2): after the spread, each cow's named units on one camera (gaps ≤ 10 min) are joined into a stretch and checked against the collars — *confirmed* → anchor; another cow accepted → *contradicted*: the stretch's spread and appearance names are dropped, hand-labelled units keep theirs; neither → *unconfirmed*, kept (collars alone are weak). Unnamed chains joined along stitch and reconnect links are scored too and *named* when accepted. Then the spread runs again.

Run folder `~/thesis_workspace/identity/runs/<run_id>/` (`--upload` → `identity/runs/` on Drive): `tracks.parquet`, `chains.parquet` (with per-mode chain embeddings), `stitch_candidates.parquet` (every candidate and its decision), `same_camera_pairs.parquet`, `audit_stitches.csv` (30 random links to check in `display_tracks.py` with "Go to track"; `identity_metrics.py` now measures link errors from the labels), `identity.yaml`, `run.json` (funnel, pen filter per camera, stitching decisions, chain lengths, chain consistency, constraint counts, timings). Part 2 adds: `identity_assignments.parquet` (one row per named unit: cow, source, confidence, anchor, links followed), `labels.parquet`, `holdout_check.parquet`, `anchors.parquet`, `appearance_matches.parquet` (best and runner-up cow per compared unit), `collar_matches.parquet` (every chain, round 0, and stretch, rounds ≥ 1: best cow, r, margin, p, status, unit keys; for labelled ones the labelled cow's rank), `propagation_links.parquet`, `conflicts.parquet`, `huddles.parquet`; `run.json` gets coverage, held-out precision (and false-name rate by cow), and collar and appearance summaries.

First run, 11 sessions (30 Jun – 1 Jul, 41 camera-hours): 20,806 raw tracks → 9,852 links → 7,727 chains after the noise filter (0.4% of track-seconds dropped); track-seconds in chains ≥ 10 min 46% → 61%; 1.4% of multi-track chains contain a pair of tracks that look unalike (cos < 0.7), i.e. an estimated ~5% of chains with a wrong link, to be checked by eye. 10 s per run.

12 Jul (9 of 11 sessions, labels only, 5 held-out draws): appearance anchors raise named track-time from 7.5% to 9.4% and held-out labels named from 39 to 69 of 225, at the same 87% precision; a cow with no label gets a wrong name on 8.5% of her tracks (3.8% without). Collars (21 Dec, 11 sessions): 8 of 158 chains accepted; on 14 chains with one labelled cow, the labelled cow ranked first 4 times. A run with collars takes ~5 min.

Pen filter, 12 Jul (8 of 11 sessions, labels only; 23 Dec): the zones set aside 31% / 25% / 17% of tracks on cams 26 / 33 / 38 (20% / 8% / 13% of track-seconds), the 25 px limit another 228 / 69 / 21 tracks (2.2% / 0.5% / 0.1% of track-seconds, mostly 1–3 s fragments). No labelled track is set aside (the highest zone share of a labelled track is 0.53). Without the filter, 18 tracks in the other pens got a cow's name (by appearance or spread) and 142 stitch links joined a cow in the pen to a fragment in another pen; with it, 25 other links in the pen are made instead. Held-out labels are unchanged (29 right, 4 wrong, 54 unnamed).

Cross-camera appearance, 12 Jul (802 labelled tracks with one cow each, 30 cows; 23 Dec): the cow that looks most alike on another camera within 1 h is the labelled one 29% of the time (62% on the same camera). With the 0.05 margin it names 3 tracks, none right, and gives 17 confident wrong names to cows with no reference nearby; on the same camera the same rule is right 156 of 157 times. Same-cow vs different-cow separation (AUC) is 0.62 across cameras, against 0.80 on one camera. Matching on pose slots only, or within 10 min, does no better. So step 7 stays within one camera; across cameras only zone links remain (`zone_check.py` tests them).

### `zone_check.py` — do the shared zones link tracks across cameras?

Read-only check against the hand labels, run on the synced summaries (`python3 zone_check.py --days 2026-07-12`; `--labels DIR` for a local copy, `--summaries DIR`). For each camera pair with a shared zone (`params.yaml camera_topology`) and each pair of their sessions that overlap in time, it reports: **overlap**: seconds in which the same labelled cow is visible on both cameras at once, anywhere in the picture, by clock offset (−15 … +15 min), where those spots are, how much of it the shared zones cover, and the longest such pairs to check by eye; **seen together**: labelled tracks inside the zone on both cameras at the same second, how often they are the same cow, the solve's current rule (≥ 30 s with exactly one track in the zone on each camera), at offset 0 and at the overlap's offset; **position map**: a homography between the two pictures (bottom-middle of the box) fitted on the seconds in which one labelled cow is on both cameras; the clock offset (−10 … +10 min) is where a map fitted on the other cows places each cow's moving seconds best; then, leaving one cow out at a time, her tracks inside the zone are mapped to the other camera and the nearest track there (within one box size, voted over the seconds) is checked against the label, both ways, with 'clear' = ≥ 2× the runner-up; **handover**: a labelled track ending in the zone on one camera and the nearest track starting in the zone on the other within −30 … +120 s.

12 Jul results (23 Dec). **Cam 26 ↔ 38**: the area the cameras share is real and mostly inside the zones: in the afternoon, 80% / 99% of the seconds in which one labelled cow is on both cameras fall inside them, and the same cow sits at the same spots again an hour later. Being seen together in the zones means little: with a median of 3 and 8 tracks in the zones at once, labelled pairs there are the same cow 6–11% of the time, about chance, and the solve's rule (one track on each camera) holds in 0.4–2% of seconds, so it fired once all day, wrongly. Handovers: the nearest labelled start is the same cow 4 of 29 times. Position map (clock offset from moving cows: +0 s in the afternoon, +120 s in the morning, both weak minima; leave one cow out): clear matches right 22 of 37 (59%) cam 38 → 26 and 21 of 62 (34%) cam 26 → 38 in the afternoon, 0 of 16 and 2 of 21 in the morning; the map misplaces moving cows by 0.6–0.9 box sizes, and in cam 38's far, flattened top a box size covers several cows on cam 26. **Cam 33 ↔ 38**: the zones are nearly empty (on cam 33, 2,336 s of 9.1 h in the afternoon); the few seconds with one labelled cow on both cameras fall outside them and no map fits them, so they are more likely label mistakes. **Decision**: below the 85% bar set beforehand, so no cross-camera link is built on zones or positions; the solve keeps identities within each camera, and cross-camera identity is reported as a limitation (with appearance, above).

### `reid/` — LoRA fine-tuning of the appearance embedding

Trains the embedding on the hand-labelled tracks and tests whether it tells cows apart better than today's (MobileNetV3-small + frozen projection). Settings: `config/reid.yaml` (copied into every run). Run it in Colab with `reid/lora_on_colab.ipynb`; results go to `vcf_ctp_data/reid/` on Drive.

- **`build_crops.py`** — up to 40 frames per labelled track, within 10 min of the labelled frame, cut from the video exactly as the tracker cuts them (margin, black background from the frozen detector's outline). Leaves out the far side of a switched track, small or cut-off boxes, and boxes another cow covers by more than 30%. One parquet per session in `reid/crops/`; `--plan-only` counts without reading video.
- **`train_lora.py`** — LoRA (rank 8) on today's network and on DINOv2 ViT-S/14, supervised contrastive loss. Pairs come from different tracks of a cow, and different cameras where she has them. No left-right flip: a Holstein's two sides differ. Two tests on the same track pairs for every method: **new cows** (3 folds of whole cows, never seen in training; for choosing settings) and **held-out** (`--final`; the identity solve's own held-out tracks against its anchors; look once). Reports AUC, how often the right cow comes first, and the share of tracks named at 95% precision, each against today's embedding with 95% intervals over cows.
- **`current+linear`** is a control: today's vectors re-weighted by a small matrix fitted on the training cows, with no network training. LoRA has to beat it too.
- **`embed_tracks.py`** — new vectors for every track of a day, with no re-tracking: one crop per track every 5 s (at least 4 for every track and pose slot the solve compares), cut from the video like the training crops and averaged by `summarize_session.py`'s own code. Writes copies of the summary folders to `reid/summaries/<run>/`; only `track_embeds.parquet` differs, and `n_eff` stays that of the full tracks. Finished sessions are skipped.
- **`cosine_thresholds.py`** — `identity.yaml` for the new vectors → `reid/runs/<run>/identity_lora-dinov2.yaml`. The cosine limits move to the value that lets through the same share of true pairs as today, `appearance.min_margin` to 95% right names, `switch_min_gap` to as many cut tracks as today. Set on cows never seen in training; held-out tracks are not used. The solve needs both: the new summaries with the old thresholds would refuse about 11% of true pairs, against 1% today.

To solve 12 Jul with the new embedding, from `scripts/`, after steps 5 and 6 of the notebook:

```
R=$(python3 -c "import drive_manager as d; print(d.DRIVE_ROOT)")/reid; W=~/thesis_workspace/identity
rclone copy "$R/summaries/first" $W/summaries_lora_first
rclone copy "$R/runs/first/identity_lora-dinov2.yaml" $W/
python3 solve_identities.py --days 2026-07-12                          # today's embedding, same code
python3 solve_identities.py --days 2026-07-12 --summaries $W/summaries_lora_first --settings $W/identity_lora-dinov2.yaml
```

Result of run `first` (31 Dec, 12 Jul only; today → LoRA on DINOv2). Cows never seen in training: AUC 0.77 → 0.90 on one camera, 0.62 → 0.86 across; tracks named at 95% precision 34% → 70% and 1% → 14%. Held-out tracks of labelled cows: AUC 0.74 → 0.98 and 0.62 → 0.97; named 22% → 79% and 1% → 43%.

First numbers, from the stored 12 Jul track vectors (29 Dec; no video needed; anchor tracks of 30 cows, pairs ≤ 1 h apart, 3 folds of cows not used for the fit): `current+linear` against `current` raises AUC from 0.78 to 0.85 on one camera (change 95% interval 0.05–0.09) and from 0.62 to 0.73 across cameras (0.07–0.17); the right cow comes first 78% instead of 70% of the time, and 62% instead of 46%. Across cameras a name is still too unsure to use. These percentages are among about 10 cows a fold, so they are higher than the 62% / 29% measured among all 30.

### `build_cow_timeline.py` — cow × window table for the calving model

One row per group cow (`group_list.py`) per window (`identity.yaml timeline.window_min`, 5 min), on every day with collar files or video. Reads a solve run's `identity_assignments.parquet` and the sessions' `track_seconds.parquet`; collars from Drive's day cache or `--collar-dir`. Times are the cameras' local clock; `collar_offset_s` shifts the collars.

- **Sensor columns** — `f12_mean`, `f23_mean`, `v_mean`, `beh_n`: behaviour samples averaged as they are (they are per-sample values; reconcile's old timeline differenced them, which was wrong). `kin_x/y/z/r`, `kin_cover`: the cumulative kinetic counters' increase, spread evenly between readings and shared out over the windows; reading pairs more than `kinetic_max_gap_s` (45 min) apart or with a counter drop count as no data (reconcile's old timeline carried values forward without limit).
- **Vision columns** — `vis_s` (seconds seen, once per second across cameras), `vis_cameras`, `vis_tracks`, `night_share`; `lying_share`, `posture_s`, `lie_downs`, `stand_ups` (changes between lying and standing runs ≥ 60 s within one track); `move`, `move_rate` (box-centre path in box sizes, per minute); `id_conf`, `id_conf_min`, `id_s_label / appearance / spread / collar`, `id_contested_s` (how sure the name is, so the dataset step can filter).
- **`modality_mask`** — 1 sensor_ok (≥ 1 behaviour sample or kinetic cover ≥ 50%), 2 vision_ok (seen ≥ 20% of the window), 4 reid_ok (vision_ok and `id_conf` ≥ 0.85).
- **Adding a feature**: a function in the `FEATURES` registry (`@feature("vision", "name")`; sources `behavior`, `kinetic`, `vision`) that takes the source's rows with `cow_id` and `win` and returns columns indexed by (cow_id, win), plus its name in `timeline.sensor_features` / `vision_features`. The vision rows carry every `track_seconds` column (box, confidence, quality, night, posture and facing counts) and the unit's camera, key, confidence and source.

Output `<run>/timeline/` (`--out`): `cow_timeline.parquet`, `timeline.json` (days, coverage per modality, settings), `identity.yaml`. `--sensor-only` needs no run (e.g. Sep–Oct for the sensor-only baseline); `--window-min 15` to compare window lengths.

```
python3 build_cow_timeline.py                                  # latest run; its days + every collar day
python3 build_cow_timeline.py --run 20261223_225839_5be40e --from 2026-07-11 --to 2026-07-30
python3 build_cow_timeline.py --sensor-only --from 2026-09-01 --to 2026-10-21
```

**The timeline on Drive** — one file for all days, `identity/runs/timeline_all_days/timeline/cow_timeline.parquet`. Every build amends it unless `--no-upload` is given: new days are added, days built again are replaced, all other days stay. A day is not replaced if Drive's version was made from more video (over 10% more hours), so solving only 13–14 Jul keeps 12 Jul's names; `--overwrite-days` replaces it anyway. The `run.json` next to it lists each day's solve run and the video times. The folder looks like a solve run and sorts after all run ids, so `build_training_windows.py` and the Colab notebook pick it by themselves. Builds with `--no-sensor` or another window length don't touch it.

Window length, 22 Dec run of 12 Jul: named stretches last a median 4.5 min (gaps ≤ 1 min merged); of the cow-windows with video, 71% are at least half filled at 5 min, 52% at 15 min, so 5 min is the default. Lie-down runs: a 10 s minimum gives 2.8 lie-downs per hour seen (posture flicker), 60 s gives 0.56, close to a cow's 10–14 lying bouts a day. Test on 4 of its sessions with collar CSVs moved onto 11–13 Jul: daily kinetic sums and behaviour means match a direct calculation, and totals are equal at 5 and 15 min; under 2 s for 3 days.

### `model/collar_features.py` + `model/build_training_windows.py` — the training-window dataset

One record per calving for the calving-type model, aligned to the calving time. Settings: `config/dataset.yaml` (periods, history, thresholds); window length, collar offset and the kinetic gap limit come from `identity.yaml timeline`.

- **`collar_features.py`** runs `build_cow_timeline.py`'s sensor functions over every collar in the exports (`collar_grid.parquet`), with all-collar statistics next to it (`collar_grid.npz`; no labels used). The dataset reads collars from here and not from the cow timeline, because the timeline has rows only on days a cow is on the group 8 list: 97 of the 120 calvings are off the list on calving day. Differences from the timeline's columns: kinetic counts are scaled to a full window when readings cover at least half of it and left empty below that, and windows touched by a counter reset are empty.
- **`build_training_windows.py`** writes `calving_windows.npz`: per calving, 8 days of windows ending at the calving time (rounded down to 5 min), the herd record, the vision columns of the cow timeline, and the labels (assisted = קשה, twin = 2 or more calves). 8 days hold any cutoff up to 24 h: 72 h of input and the 4 days before it for the cow's own normal. `calvings.csv` lists every calving in the periods with what it has at each cutoff, or why it is left out.
- **Cutoffs**: `load_windows().get_batch(idx, h_min)` returns what was known `h_min` minutes before each calving. Kinetic counts whose closing reading comes after the cutoff are emptied. Pregnant and dry days are whole days on the cutoff's date, since gestation − h/24 would give the model h in its fraction.
- **Collar inputs** (18 per window, `collar_channels`, shared with the pretraining through `load_grid().get_batch`): 7 levels (all-collar median and IQR; kinetic as log(1 + x)); 7 changes against the cow's mean for that time of day (± 30 min, over days 4–7 before the cutoff) ÷ her spread, or against all collars when she has under 24 h of history; share of the measures present; time of day (sine, cosine); a no-history flag. Missing values stay NaN.
- **Vision**: `vision_state` per window: 0 no video, 1 video but the cow not named, 2 named. Columns in `dataset.yaml vision_planned` are used as soon as the timeline has them. "Video" comes from the session times in the solve run's `run.json`.

```
python3 model/collar_features.py                                     # once per set of collar exports
python3 model/build_training_windows.py                              # after every new solve run + timeline
python3 model/build_training_windows.py --no-vision
```

**Drive** (`dataset.yaml drive_*_folder`): the ledger is the newest of the farm in `raw_data/calving_ledger/`, or `--ledger` with a local path or a name in that folder. Every output, the collar grid included, is copied to `model/`; unchanged files are skipped, and `--no-upload` turns it off. A machine without the grid, or without the newest run's timeline, pulls them from Drive (the timeline there is the one for all days, `timeline_all_days`, which every `build_cow_timeline.py` amends).

Tested 27 Dec on made-up collar data for the real ledger's 120 calvings: inputs equal a separate calculation from only the raw readings up to the cutoff, and both `get_batch` functions agree. The file format was checked on the 17 Jun export (928 collars).

### `model/` — the calving-type model

Predicts, from data that ends h hours before a calving (24 to 1), the risk that it is assisted and the risk of twins. Settings: `config/model.yaml`, fixed before any real outcome was used. Reads `calving_windows.npz` and `collar_grid.parquet` (above) through `load_windows()` / `load_grid()`.

| File | Does |
|---|---|
| `calving_model.py` | the two networks: `SummaryModel` (main) and `TokenModel` |
| `pretrain_collar.py` | collar encoder of the token network, trained without labels on every collar → `collar_encoder.pt` |
| `train_calving_model.py` | 10-fold cross-validation × 3 repeats × 5 seeds, variants A1–A10 → out-of-fold predictions |
| `baselines_calving.py` | B0–B3: outcome rate, logistic regression, gradient boosting, refitted per cutoff |
| `evaluate_calving_model.py` | tables, bootstrap intervals, figures, `summary.md`; `--compare` an earlier run |
| `record_only_model.py` | assisted and twin risk from the herd record alone, on every calving in the ledger → `runs/record_only/` |
| `restlessness_test.py` | counts switches between active and quiet before calving, against the cow's own earlier days, and tests them next to B1 and B2 → `<run>/restlessness/` |
| `model_common.py` | settings, folds, scaling, run folders |

```
# from scripts/model/, after collar_features.py and build_training_windows.py
python3 baselines_calving.py --run first          # minutes
python3 train_calving_model.py --run first --variants A4 A3 A1 A2 A10 A8 A9
python3 pretrain_collar.py                        # needed only for A6
python3 train_calving_model.py --run first        # adds A6 and A7, the slow ones; finished pieces are skipped
python3 evaluate_calving_model.py --run first
# after a new solve run + timeline: rebuild the windows, then the same commands with a new --run name, and
python3 evaluate_calving_model.py --run second --compare first
# separate from the runs above: needs only the ledger, under a minute
python3 record_only_model.py
# needs only the windows file, under a minute
python3 restlessness_test.py --run first
```

**In Google Colab:** `scripts/model/train_on_colab.ipynb` runs all of the above, from the collar exports to the figures, without rclone: it mounts Drive, clones this repo and keeps every result in `vcf_ctp_data/model/` ([open it](https://colab.research.google.com/github/AntonAvst/vcf-ctp/blob/main/scripts/model/train_on_colab.ipynb)). After a disconnect, Run all continues where it stopped. Each run there keeps its own copy of its windows file, so a new timeline only needs a new `RUN` name. For vision, the solve run's folder on Drive (`identity/runs/<run>/`) must hold `timeline/cow_timeline.parquet` and `run.json`; without a timeline there, the notebook uses `vcf_ctp_data/model/calving_windows.npz` if it is newer than the collar grid.

A cutoff is used only with at least 24 h of collar data in its 72 h window (`min_collar_hours`) and collar data from the last 3 h before it (`max_collar_gap_h`), for the baselines and the model alike.

Evaluate a run before rebuilding the windows: a run is tied to the windows file it was made from (hash in `run_info.json`, with the timeline and ledger it came from). Runs are in `~/thesis_workspace/model/runs/`.

- **`SummaryModel`** — averages of each collar channel (and vision feature) over the last 1, 3, 6, 12, 24 and 72 h; one small network per input; their outputs are added, so an input a calving doesn't have adds nothing. Trained with a random shift per channel, so it has to use changes over time and not a cow's own level.
- **`TokenModel`** — the fusion transformer of the first design (hourly tokens, pretrained collar encoder). `main:` in `model.yaml` picks which network is behind A1–A5 and A8–A10; A6 is the other one.
- **Why not the transformer** — on made-up calvings (120 for training, 9 positives, a planted rise in one collar measure over the last 8 h; 300 new calvings for testing) its AUROC 2 h before calving was 0.47 with a perfect score on its training calvings. The summary network got 0.66–0.80 over four such tests.
- **Risks** — positives are weighted up to 10× in the loss and labels are smoothed; both are undone exactly (`undo_weighting`), so the output is a risk that can be scored with Brier.
- **One model for all cutoffs** — it is never told h. The baselines are refitted at each cutoff, which is easier.
- **Reading the AUROCs** — with 9 positives among 120, a model with no signal at all lands anywhere from 0.29 to 0.71 (5th–95th percentile, 60 simulated runs of this cross-validation, ranked across folds). `auroc` compares calvings of the same fold only, because ranking across folds favours calvings held out with fewer positives and pushes AUROC down when positives are few: with random inputs it averages 0.485 across folds and 0.51 within them (5th–95th percentile 0.25–0.71, 200 simulated runs of the logistic regression). `metrics.csv` keeps the figure across folds as `auroc_pooled`.
- **Time** — A1–A5 and A8–A10: a few minutes on 2 CPU cores. A6 and A7: roughly 3 h each on 4 cores.
- **Memory** — about 2–3 GB per training process.

### `identity_metrics.py` — thesis numbers and figures for a solve run

Reads one run folder only (no summaries, no collars), so it takes seconds; `RUN` is a run id under `~/thesis_workspace/identity/runs/` or a folder (default: the newest); `--from-drive` copies the run from Drive first (without `chains.parquet`), `--upload` puts `metrics/` back next to it.

- **Held-out test**: precision and coverage with 95% intervals (Wilson, and a bootstrap over whole cows); by anchor source and camera; against the time from the nearest hand label of the same cow on the same camera; against the spread's reach; precision and coverage if names below a confidence were dropped; held-out track-time named right / wrong / not. Each wrong name is traced back along its links to its anchor (`wrong_names.csv`), with the links on the stretch no label checks.
- **Link error rate** (replaces checking `audit_stitches.csv` by eye): every link the spread may follow whose two units are both labelled is right (same cow) or wrong, by kind, crowded or not, gap, distance and appearance; the weight each kind would have if it equalled its share of right links, measured on the links the spread can actually follow (a crowded link's weight × `huddle.factor` is below `min_conf`, so crowded links stop the spread); turned-down stitch candidates with both tracks labelled; chain purity (chains with ≥ 2 labelled units that mix cows). Labels are not a random sample of links (long tracks first, both sides of noticed swaps), so these rates are likely upper estimates.
- **What if** (`--what-if "K=V,..."`, repeatable; `stitch_weight_short`, `stitch_weight_still`, `reconnect_weight`, `cross_weight`, `factor`, `min_conf`, `reconnect_max_dist`): the run's names re-scored with stricter settings, without re-running the solve. Each spread name's confidence is recomputed along the path it came by, and a name below `min_conf` is dropped with everything spread on from it. It only makes things stricter: it doesn't model names a rival cow might win once a name is dropped. The first line is the run as it was, a check (it reproduces the stored confidences exactly).

Output `<run>/metrics/`: `metrics.json`, `holdout_detail.parquet`, `wrong_names.csv`, `link_check.parquet`, `rejected_check.parquet`, `chain_purity.parquet`, `holdout_by_label_distance.png`, `link_error_by_kind.png`, `precision_vs_confidence.png`. `--compare RUN_B` prints two runs' key numbers side by side.

```
python3 identity_metrics.py 20261223_231557_23f049 --from-drive
python3 identity_metrics.py 20261223_231557_23f049 --what-if "reconnect_max_dist=2" --what-if "min_conf=0.8"
python3 identity_metrics.py RUN_NEW --compare 20261223_231557_23f049
```

12 Jul results (run 20261223_231557_23f049: all 11 sessions, pen filter at 0.95, collars; 653 anchor labels, 160 held out by track, 30 cows). **Held out**: 38 right, 6 wrong, 116 not named: precision 86% (95% interval 73–94%; 76–96% by cow), coverage 28% (21–35%). Names carry only a short way: the 45 held-out tracks 1–5 min from a label of the same cow are named 27% of the time and always right, at 5–30 min 35% (84% right), at 30 min–2 h 22% (67% right), beyond 2 h never. Dropping names below confidence 0.8 gives 90% precision at 24% coverage. **Links** (122 with both ends labelled): wrong on stitch_short 3 of 29 when not crowded, 10 of 31 crowded; stitch_still 1 of 15 and 2 of 9; reconnect 4 of 13 and 4 of 25. Crowded links are where the tracker swaps cows, and the spread already stops at them. On the links it follows, the measured weights are short 0.87 (interval 0.74–0.96, a little below the set 0.97), still 0.88 (set 0.93) and reconnect 0.67 (set 0.75). Lowering the stitch weights to 0.85 changes no held-out name, because spread paths are short. 19 of 98 chains with ≥ 2 labelled units mix cows. Of the 8 wrong reconnect links, 4 jump more than 2 box sizes; none of the 30 right ones do. `--what-if reconnect_max_dist=2` removes 1 of the 6 wrong held-out names and no right one, and costs under 0.1 percentage point of named track-time. **Decision (27 Dec)**: the solve now drops reconnect links longer than 2 box sizes (`propagation.reconnect_max_dist: 2.0`); the link weights stay as they are. The rule was chosen on the same 38 labelled links it was tested on, so the next solve run's metrics are its first independent check.

### `pipeline_metrics.py` — every thesis figure and table on the vision pipeline

One run makes 13 figures and 2 tables, each from whatever input is there, and says what is missing for the rest, so it can be re-run as videos finish. It reads only small files: each session's `track_summary.parquet` + `session_summary.json`, the `processing_log*.csv` files, the names of the videos and collar files on Drive, and one identity solve run. It replaces `pipeline_check.py all` + `metrics_export.py` for the thesis metrics: those read the old shared database, which has none of the batch's sessions.

| Item | Shows | Needs |
|---|---|---|
| `fig01_coverage` | hours tracked, not tracked and missing from the file, camera × day; collar days | `--sync` |
| `fig02_pose_keypoints` | share of keypoints within 10% of box size (√(w·h)), day vs night; a missed cow counts as wrong | `--pose-data data.yaml` once (test split, else val) |
| `fig03_posture_confusion` | lying / standing against ~100 images judged by eye | `--posture-sample`, then the labels file |
| `fig04_track_length` | share of raw tracks, and of track-time, in tracks at least that long, per camera | `--sync` |
| `fig05_tracks_by_hour` | new raw tracks per cow-hour in view, by hour of day | `--sync` |
| `fig06_funnel` | pieces and track-hours after each solve step | a solve run |
| `fig07_stitching_gain` | track-time in long tracks before / after stitching, same tracks | a solve run |
| `fig08_identity` | precision by name source on held-out labels; track-time named by source | a solve run with labels |
| `fig09_name_reach` | held-out result by time to the nearest label of the same cow | a solve run with labels |
| `fig10_link_errors` | wrong-link rate by type, crowded or not | a solve run with labels |
| `fig11_similarity` | embedding cosine of same-cow and different-cow pairs of hand-labelled tracks ≤ 1 h apart, on one camera and across two (AUC in the caption) | a solve run with labels, `--sync` |
| `fig12_reid_match` | how often the most alike cow, or one of the top 3, is the right one, by time apart and camera | as above |
| `fig13_reid_margin` | matches that are right and tracks that get one, against the lead asked over the second-best cow | as above |
| `table1_models` | mAP of boxes, masks and keypoints: the scores stored in `best.pt` at training, or re-measured with `--det-data` / `--pose-data` | model files |
| `table2_processing` | videos, hours, speed per machine, failures, missing video time; `--compare RUN_B` adds how many units two solve runs agree on | `--sync` |

- Output `~/thesis_workspace/metrics/` (`--out`): `figures/` (PDF for the thesis, PNG preview), `data/` (the numbers behind each figure), `tables/`, `captions.md` (a draft caption per figure with this run's numbers), `metrics.json`. `--only 4,5,t2` remakes some and keeps the rest. `--upload` copies it to Drive `metrics/pipeline/`.
- Figures 8–10 use `identity_metrics.py`'s own functions, so both scripts always give the same numbers.
- Figures 11–13 score appearance as the solve does (highest cosine over the pose slots both tracks have, settings from the run's `identity.yaml`), on all labelled tracks of the run; each track is compared with the others, never with itself. Intervals resample cows, since one cow's tracks are not independent. 12 Jul (756 tracks, 30 cows): AUC 0.80 on one camera, 0.62 across cameras; the right cow comes first 59% of the time within 1 h on one camera, and 136 of 143 times when she leads by ≥ 0.05. Cows without a label nearby are not in these figures and would be matched wrongly.
- **Posture check:** `--posture-sample --videos DIR` picks 100 cows from tracked videos on this machine (half called lying, half standing, one per track, ≥ 40 px) and writes `posture_check.html`. It does not show the pipeline's answer. Press S / L / X, save `posture_labels.csv` into the metrics folder, run again.
- **Clock problem (found 27 Dec):** a frame's time is start + frame / fps, but 32 of 103 tracked videos hold over 1 min less than the span in their name, camera 38 worst (up to 99 min, 12 Jul 00:00–10:46). Its stored day/night switches come too early by about the missing time, so the frames were lost during the file, not only at its end. Figure 5 spreads such files evenly over their named span (`--clock stored` turns that off). The solve, the collar matching and the timeline still use the stored times.
- Clips under 1 min are counted in table 2 and left out of the figures. `_17_S20260716…` had lost its camera name (it is camera 38): the logs keep the old name, and the `RENAMED` table matches it with the new one, before and after `rename_session.py` is run.

```
python3 pipeline_metrics.py --sync
python3 pipeline_metrics.py --run 20261223_231557_23f049 --only 6,7,8,9,10,11,12,13
python3 pipeline_metrics.py --pose-data ~/datasets/cow-pose-estimation-2/data.yaml
python3 pipeline_metrics.py --posture-sample --videos ~/thesis_workspace
```

### `rename_session.py` — a tracked video whose name lost its camera

The recorder wrote one video without a camera name (`_17_S20260716000001_E20260716093628.mp4`, camera 38), so its session has camera `_17` and the solve gives it no pen filter and no camera 38 zones. Renaming the file alone does not help: the session id and camera are stored inside `tracks.db`, the parquet files and the summary, and `batch_runner.py` would track the video again under its new name. The script writes corrected copies of the session's files, uploads and checks them, adds the done marker, renames the video, and moves the old outputs to `renamed_backup/` on Drive. Nothing is deleted, and an interrupted run can be started again. Without `--apply` it only shows the plan. It can run while `batch_runner.py` is working; only the last step, the machine's own `state.json`, then waits for a later run with `--local-only`.

```
python3 rename_session.py _17_S20260716000001_E20260716093628.mp4 --camera cam38            # plan
python3 rename_session.py _17_S20260716000001_E20260716093628.mp4 --camera cam38 --apply
python3 rename_session.py _17_S20260716000001_E20260716093628.mp4 --camera cam38 --apply --local-only   # on each other machine
```

### `organize_videos.py` — unpack the zips into dated folders of loose videos

Some zips hold videos from other dates than their name (20260711.zip held 30 Jun – 1 Jul), so the videos are re-filed by the date in their own name. For each zip under `raw_data/` (one at a time; the next downloads while the current uploads): download → for each video, take the date from its `S<YYYYMMDDhhmmss>` start → upload to `raw_data/videos/<YYYY-MM-DD>/<name>` → check its size on Drive → delete the local copy → delete the local zip. The zips on Drive are never changed. Skips videos already there with the same size; a video in two zips is uploaded once (a size mismatch is logged as a conflict, first copy kept). `raw_data/videos/index.csv` lists every video: date, camera, start, end, size, source zip, status (uploaded / already_there / duplicate / conflict / no_date). Resumable from `~/thesis_workspace/organize/state.json`; reuses batch_runner's complete zips (read only).

```
python3 organize_videos.py plan                      # zips and what's done
python3 organize_videos.py run                       # all zips (inside tmux)
python3 organize_videos.py run --only 20260712.zip
python3 organize_videos.py index                     # videos per date, cameras, source zips
touch ~/thesis_workspace/organize/STOP               # stop after the current video
```

Uploading ~400 GB back to Drive takes days on a home connection; running it next to `batch_runner.py` slows both.

### `summarize_session.py` — per-session summary for the identity module

Reads one session's raw outputs once (`tracks.db`, `embeds_part*`, `kps_part*`, `run_info.json`) and writes `outputs/<sid>/summary/`, a few MB that the identity solve and cow timeline work on instead of the GBs of per-frame data:

| File | Rows | Contents |
|---|---|---|
| `track_summary.parquet` | one per raw `temp_id` | time span (s, farm clock), frame range, row / embed / kps counts, effective frames, start and end box (median over the first / last second), size, detection confidence, quality, edge and night shares, confident posture and facing frame counts |
| `track_embeds.parquet` | by `kind` | `track`: quality-weighted, outlier-trimmed mean per camera mode, with consistency (`cos_mean`, `cos_std`, `cos_p10`) and the raw ID-switch statistics (`split_gap`, `split_frac`, `split_interleave`, `split_t`) · `slot`: mean per pose slot (posture × facing) per camera mode · `window`: mean per 5-minute clock window, for tracks spanning more than one |
| `track_seconds.parquet` | one per `temp_id` per second | median box, detection confidence, quality, camera mode, confident posture / facing frame counts |
| `session_summary.json` | — | session row, `run_info`, input alignment, output sizes, data-quality statistics for the thesis metrics, timings, peak memory, versions |

- No identity decisions: no stitching, noise filter or switch thresholds — those run on the summary and can be re-tuned without re-reading raw data. Fixed here (change = re-run from Drive, never re-track): appearance-quality weights, robust-mean trimming, posture / facing extractors.
- Rows are matched to the parquets through `raw_tracks.embed_parquet_row` / `kps_parquet_row`, checked against `(frame_index, temp_id)`; a key join is used if the pointers disagree (`session_summary.json` → `inputs`).
- `python3 summarize_session.py <session_dir> [--upload] [--out DIR]` · `--from-drive SESSION_ID|all [--force] [--keep]` downloads one session at a time into `<local_root>/summary_work/`, summarises, uploads, deletes. `all` skips sessions whose summary is current (same summary version, and not re-tracked since).
- Measured on a synthetic 1.6M-row session: 74 s (posture / facing extraction is ~70% of it), peak memory 1.6 GB, 13.7 MB written from 1.8 GB.

---

### `reconcile.py`
- Post-processing pipeline: kinetic match → gallery update → cosine resolve → vision features → timeline write
- Called automatically by `track_and_dump.py`, or run manually per session
- Pulls canonical DB and gallery files from Drive via `drive_manager` before processing
- Checks `db`, `parquet`, and `gallery` dirty flags at entry — aborts if any are dirty (unless `--bypass_upload_check`)
- Collar CSVs (kinetics + behavior) auto-discovered from Drive by matching session time window — no `--kinetics` needed; both are passed to the Kinetic Matcher, which uses the one `kinetic_match.signal` names
- Syncs DB and updated gallery `.npy` files back to Drive after completion
- Steps in order: A (kinetic match) → A.5 (merge manual overrides) → B (gallery builder) → C (cosine resolver) → A.6 (resolve duplicate assignments) → D (sensor sequencer) → B-vision (vision feature extractor) → E (write to DB)
- Imports `vision_features` package for the Vision Feature Extractor step — the `vision_features/` folder must be in the same directory
- CLI: `--session`, `--dry_run`, `--bypass_upload_check`, `--params`. `run(session, dry_run, bypass_upload_check)` is the entry point for `track_and_dump.py` and `assign_identity.py`.
- Thresholds (all `params.yaml`):

| Step | Keys | Defaults |
|---|---|---|
| Tracklet Stitching | `stitching.enabled` / `max_gap_s` / `max_dist` / `dist_per_s` / `end_window_s` / `max_size_ratio` / `ambiguity_margin` | true / 8.5 / 0.5 / 0.05 / 1.0 / 1.5 / 0.15 |
| Noise Filter | `noise_filter.min_duration_s` / `min_detections` | 2.0 / 25 |
| Kinetic Matcher | `kinetic_match.signal` / `min_temp_id_frames` / `min_samples` / `corr_threshold` / `min_margin` / `max_p` / `max_offset_s` (+ `step_seconds`, `max_step_gap_s`, `min_window_coverage`, `detrend`, `offset_step_s`, `n_null`, `min_null_shift_minutes`, `behavior_weights`) | behavior / 0.10 / 20 / 0.35 / 0.10 / 0.01 / 90 |
| Shared time grid | `timeline.bin_minutes` (matcher, Sensor Sequencer, vision windows) / `embed_mean_min_frames` (timeline `embed_mean`) | 15 / 5 |
| Camera mode (read per row from `raw_tracks.is_night`, set by track_and_dump.py) | `camera_mode.chroma_tol` / `color_pixel_frac` / `debounce_seconds` / `sample_stride` | 6 / 0.05 / 2.0 / 8 |
| Legacy is_night fallback — only rows with NULL `is_night` (tracked before per-frame detection) | `session.night_start_hour` / `night_end_hour` / `night_fraction` | 20 / 6 / 0.5 |
| Gallery commit (flat + pose, real ids) | `gallery.source_weights` (manual / kinetic / boundary_rendezvous / cosine) / `min_embeds` (effective frames) | 1.0 / 1.0 / 0.5 / 0.5 / 10 |
| Gallery contribution ledger | `gallery.contribution.half_life_days` / `drift_gate_cosine` / `frames_weight_power` / `min_weight` / `legacy_seed_frames` | 180 / 0.5 / 0.5 / 0.02 / 200 (gate provisional) |
| Synthetic ids + TempPoseGallery (still EMA) | `gallery.ema_alpha` / `synthetic_merge_alpha` | 0.15 / 0.5 |
| Appearance quality (every step that pools embeddings) | `appearance_quality.min_px` / `full_px` / `edge_margin_px` / `edge_weight` | 24 / 96 / 4 / 0.3 (size provisional) |
| Robust session mean (every pooled embedding) | `appearance_quality.robust_mean.enabled` / `min_frames_for_trim` / `trim_mad_k` / `max_trim_frac` | true / 20 / 3.0 / 0.3 |
| ID-switch check (every track) | `appearance_quality.id_switch.enabled` / `min_frames` / `min_cluster_frac` / `min_gap` / `max_interleave_frac` | true / 20 / 0.25 / 0.15 / 0.10 (provisional) |
| Cosine Resolver | `cosine_resolver.threshold` (also Boundary Rendezvous tier 2) / `min_embeds` | 0.75 / 5 |
| Cosine ids → gallery (margin gate) | `gallery.cosine_gate.enabled` / `threshold_margin` / `second_best_margin` | true / 0.05 / 0.10 (provisional) |
| Cosine + Duplicate Resolver | `cooccurrence.iou_same_animal` / `frame_tolerance_min` / `gap_multiplier` | 0.3 / 20 / 2.0 |
| Duplicate Resolver, Boundary Rendezvous | `identity.source_priority` / `protected_sources` | manual > kinetic > boundary_rendezvous > cosine / manual, kinetic |
| Synthetic id resolution | `identity.resolve_synthetic_sources` (+ `gallery.synthetic_merge_alpha`, `contribution.legacy_seed_frames` for the pose history) | manual, kinetic, boundary_rendezvous (0.5 / 200) |

---

### `vision_features/`
- Python package implementing Stage 2-B: vision feature extraction from raw keypoints
- Must be placed in the same directory as `reconcile.py` (i.e. `scripts/vision_features/`)
- Called by `reconcile.py` after Sensor Sequencer; never called directly
- Structure:

```
vision_features/
├── __init__.py          # public API: run_vision_features, migrate_timeline_schema
├── schema.py            # KP enum, Posture/Facing enums, 8 gallery slots, column names
├── extractor.py         # orchestrator — the only file reconcile.py touches
├── features/
│   ├── __init__.py
│   ├── posture.py       # standing / lying classifier (bbox aspect ratio + kps_coverage; limb-extension fallback for AR-ambiguous frames)
│   └── facing.py        # left / right / toward / away classifier (spine axis: withers→tail_base)
└── gallery/
    ├── __init__.py
    └── pose_conditioned.py  # 8-slot pose-conditioned ReID gallery (load/update/query/save)
```

**Per-frame classifiers:**

| Classifier | Signal | Output |
|---|---|---|
| Posture | Bbox aspect ratio (AR ≤ `standing_max_ar` 0.85 → standing, ≥ `lying_min_ar` 1.10 → lying, band = uncertain) + kps_coverage gate, **plus** a limb-extension fallback that resolves AR-ambiguous frames only (shoulder/hip→hoof pixel distance ÷ spine length, falling back to ÷ bbox diagonal when spine keypoints aren't confident; extended → standing, folded → lying, below confidence floor → stays uncertain) — `params.yaml vision.posture`, see Key Design Decision 30 | `posture` ∈ {standing, lying, uncertain}, `posture_conf` |
| Facing | Spine axis from `schema.BACK_KPS` (withers→tail base); angle zones `toward_center`/`away_center` ± `depth_half_width` — `params.yaml vision.facing` | `facing` ∈ {left, right, toward, away, uncertain}, `facing_conf` |

**Window aggregates written to `resolved_cow_timeline`:**

| Column | Type | Description |
|---|---|---|
| `lying_fraction` | float [0,1] | Fraction of confident frames classified as lying |
| `posture_transitions` | int | Number of standing↔lying switches in window |
| `facing_dominant` | str | Modal facing direction across confident frames |
| `facing_entropy` | float [0,1] | Spread of facing distribution (0 = always same direction) |

**Pose-conditioned gallery:**
- Extends `reid_gallery/` with two new files: `gallery_pose_day.npy` and `gallery_pose_night.npy`
- Each stores shape `(N_cows, 8, 128)` — 8 slots = {standing, lying} × {left, right, toward, away}
- Only confident frames (both posture_conf and facing_conf ≥ `vision.min_slot_conf`, 0.30) contribute to a slot; window aggregates count frames ≥ `vision.aggregate_min_conf` (0.30)
- A slot vector is the appearance-quality-weighted mean of its frames and needs ≥ `vision.min_slot_frames` (3) effective frames — one confident frame no longer makes a slot
- Slot query uses a 3-level fallback chain: exact slot → same posture any facing → all populated slots
- Updated by the extractor once per run through the gallery contribution ledger (`gallery_ledger.py`), with the same `source_weights` and drift gate as the flat gallery — see `reid_registry` below. Synthetic ids and the TempPoseGallery still use a plain EMA (`gallery.ema_alpha`)

**Also used by `track_and_dump.py`** for `crop_tags` (cli.yaml): classifiers are imported at startup (optional; graceful fallback to `_unk_unk` if unavailable) and run per-detection at crop-save time to append `_<posture>_<facing>` to crop filenames.

**Adding a new feature:**
1. Create `vision_features/features/my_feature.py` with `extract_my_feature()` and `aggregate_my_feature()`
2. Add output columns to `schema.py` (`TIMELINE_VISION_COLS` and `TIMELINE_ALTER_SQLS`)
3. Call both functions in `extractor.py` (two marked locations)
4. Put its thresholds under `vision:` in `params.yaml` and add the matching dataclass fields in `config.py` (read them with `config.params()` inside the function, never at import)

---

### `cross_camera.py`
- Boundary Rendezvous — triggered cross-camera reconcile
- Not a standalone CLI; called by `reconcile.py` once per session, after Cosine Resolver and before Duplicate Resolver
- Must be in the same directory as `reconcile.py` — `from cross_camera import run_boundary_rendezvous, CrossCameraConfig`; reconcile builds the config with `CrossCameraConfig.from_params(P)`
- `camera_topology` in `params.yaml` — a static, hand-annotated config of which camera pairs share a physical boundary and the rough pixel polygon marking that zone in each camera's own frame. Currently: `רפת 26`↔`רפת 38` and `רפת 33`↔`רפת 38` (38 is the hub; 26 and 33 don't overlap directly). No calibration/homography — polygons are rough regions, not precise boundaries.
- **Staging:** for each temp_id, computes cumulative dwell time inside any zone shared with another camera (point-in-polygon on bbox centroid). Past `boundary_dwell_seconds` (and a `boundary_dwell_min_frames` noise floor), writes a row to `boundary_observations` — camera, zone, time range, flat embedding, current resolution state.
- **Triggering:** that write immediately checks `boundary_observations` for a pending row from the zone's *other* camera with an overlapping time range. Found → resolve now. Not found → the row waits, matchable by any future session on any camera, in any order.
- **Matching, when multiple candidates are in the zone on both sides:** scores every candidate pair, takes the globally best non-conflicting set of pairings (not a naive one-at-a-time waterfall), using a 4-tier hierarchy — mirrors reconcile's own trust order, with two new tiers appended at the bottom:
  1. Both sides already independently kinetically confirmed to the same AnimalId
  2. Flat-embedding cosine similarity ≥ `cosine_threshold` (same mechanism Cosine Resolver uses)
  3. Motion-magnitude correlation ≥ `motion_corr_threshold` — both tracks are read from `raw_tracks` (every camera's tracks share the DB), over the dwell overlap padded by `motion_window_pad_seconds`. Each becomes a speed curve in body-heights per second (1-second bins), and the two are compared with Pearson r, allowing a small time shift for clock offset. Speed only, never direction, since 33 faces opposite to 26/38. No score (tier skipped, not a mismatch) when there are too few shared bins or either cow barely moved, because two near-still curves are just detection jitter. Only computed for pairs tiers 1–2 didn't match. Default scorer is `make_motion_corr_fn`; `run_boundary_rendezvous(motion_corr_fn=...)` can override it.
  4. Only one cow in the zone on each side, gated by a `single_cow_sanity_floor` cosine score (rejects a stray false-positive detection)
- **Resolving a pairing:** zone-consistent (expected — both tracks plausibly near the shared boundary) → corroboration, no conflict. Zone-inconsistent (same AnimalId claimed somewhere that isn't physically plausible) → real conflict: auto-resolved by confidence if the gap ≥ `conflict_confidence_gap`, otherwise logged to `cross_camera_conflicts` for manual review instead of guessing.
- **Priority:** follows `identity.source_priority` in `params.yaml` — manual > kinetic > boundary_rendezvous > cosine. Boundary Rendezvous can set an unassigned temp_id or replace a Cosine Resolver id (verified shared-zone + overlapping-time evidence beats appearance alone), but never overwrites a manual or kinetic id: `reconcile.py` passes those temp_ids as `protected_tids`, and a disagreeing boundary match is logged as `KEPT` instead.
- **Gallery enrichment:** no special handling. When two cameras see the same cow at the boundary, each session updates the pose-conditioned gallery normally through `_update_pose_gallery`. Different posture/facing slots land in different rows of the cow's `(8,128)` array, so both views are kept. Same-slot overlap is two ordinary ledger contributions, one per session — see Key Design Decision 22 for why a "keep only the better view" rule was considered and dropped.
- **Known gap, deferred:** a pairing's result isn't checked against an independent identity claim already on record elsewhere (e.g. a non-adjacent camera's own kinetic claim on the same AnimalId at an overlapping time) — a real conflict that can't currently arise, by construction, from the pairing logic itself. Explicitly punted; needs its own pass before relying on this for anything adjacent-camera-sensitive.
- Key config — `params.yaml` `cross_camera:` (tier-3 keys under `cross_camera.motion:`; table shows the `CrossCameraConfig` field names):

| Flag | Default | Purpose |
|---|---|---|
| `boundary_dwell_seconds` | 3.0 | Min cumulative dwell in a shared zone to stage a candidate |
| `boundary_dwell_min_frames` | 5 | Min detections contributing to that dwell — rejects single-frame noise |
| `conflict_confidence_gap` | 0.10 | Min confidence difference to auto-resolve a conflict silently; closer calls go to review |
| `motion_corr_threshold` | 0.85 | Tier-3 minimum r between the two speed curves |
| `motion_bin_seconds` | 1.0 | Tier-3 speed bin width |
| `motion_window_pad_seconds` | 30.0 | Tier-3 window: dwell overlap ± this |
| `motion_min_samples` | 8 | Tier-3 minimum shared speed bins to score at all |
| `motion_min_std` | 0.05 | Tier-3 minimum speed variation (body-heights/s); below it the cow barely moved and r is noise |
| `motion_max_lag_bins` | 2 | Tier-3 tolerated clock offset between cameras, in bins |
| `single_cow_sanity_floor` | 0.40 | Tier-4 minimum cosine score even with only one candidate on each side |
| `cosine_threshold` | 0.75 | Not a separate key: `cosine_resolver.threshold`, the same value the Cosine Resolver uses (before the config migration this was a separate 0.75 that ignored reconcile's flag) |

---

### `display_tracks.py`
- Browser-based visualizer — replaces X11/SDL2/ffplay/Tkinter; no display server required (WSL-compatible)
- Streams annotated video as MJPEG via Flask; sensor charts rendered server-side as PNG via matplotlib
- Opens `http://localhost:5000` automatically in the Windows browser (via `cmd.exe /c start`)
- Pulls canonical DB from Drive via `drive_manager` at startup; checks `db` dirty flag
- **Batch videos (no `--video`):** asks for a date, then one of that date's videos that `batch_runner.py` has tracked (from `~/thesis_workspace/batch/state.json`, read only), plus the videos another machine tracked, from the shared queue's done markers on Drive (`batch_queue/done/`, copied to `display_cache/done_markers/`), listed as "other machine". If Drive can't be reached, only this machine's list is shown. Tracks come from the session's own `outputs/<sid>/tracks.db` + `kps_part*.parquet`, pulled into `~/thesis_workspace/display_cache/sessions/<sid>/` (only files whose size differs from Drive's). The video is taken from, in order: `display_cache/videos/`, anywhere under `~/thesis_workspace`, its date folder on Drive (`raw_data/videos/<date>/`, also for videos tracked by another machine), a loose copy under `raw_data/` on Drive, batch_runner's own zip if it is complete on disk (read only), or its zip downloaded to `display_cache/zips/` — only that video is extracted to `display_cache/videos/` and the downloaded zip is deleted. Downloads keep `--min-free-gb` (25) free, like the runner. The shared DB then only supplies identities; if it can't be pulled the viewer warns and goes on. Safe to run alongside `batch_runner.py` (`helper: batch_videos.py`).
- `--video` for a session not in the shared DB falls back to its `outputs/<sid>/tracks.db` on Drive the same way.
- **Hand labeling (identity module anchors):** click a cow in the video → playback pauses and its track is selected (yellow frame); type the cow id, Enter saves, "Remove label" clears it. **Typo check:** a cow id that is not in the group that day (`group_list.py`) is not saved at first; the panel shows a warning with ids one keystroke away ("use 7338" saves that one), and pressing Save / Enter again keeps the typed id (its label row gets the note `not on group list, kept by labeller`). Labels already saved with an off-list cow are marked "⚠ not in group" in the list and logged when the session opens. With no group list for the day, ids are not checked and the panel says so; the id suggestions while typing are that day's group. The panel lists the 25 longest unlabelled tracks with a Go button that jumps to the track's first frame, and the session's labelled tracks. Hand-labelled boxes get a white inner frame and their label wins over manual / reconcile ids on screen. Labels are saved in `identity_labels.py`'s format: an append-only CSV per session, `identity/labels/<sid>.csv` on Drive, local copy in `<cache>/identity_labels/`; uploaded after every save, kept locally and merged on the next save / open / Ctrl+C when Drive is unreachable (the panel shows "⚠ not on Drive yet"). Masks are never on Drive, so `draw_masks` shows nothing for batch sessions.
- Labels each raw temp_id with its manual assignment, else its id from the last reconcile run (`session_assignments`)
- Runs live posture + facing classification per frame if `vision_features/` is present (optional import)
- **`draw_masks` (cli.yaml; QA/visualization only):** overlays segmentation mask polygons as a translucent fill + outline, drawn beneath the bbox/label pills so text stays legible. Reads `outputs/<session_id>/qa_masks/masks_part*.parquet` — the file `track_and_dump.py` produces with `save_masks: true`. No-op with a log warning if that file doesn't exist for the session (re-run `track_and_dump.py` with `save_masks: true` first). Toggleable live in-browser ("🎭 Mask" button), same generic toggle mechanism as Bbox/Pose/Direction — flips `STATE.show_mask` via `POST /api/control {action: "toggle_mask"}`.
- Browser controls: pause / fast-forward (1×/2×/4×/8×) / quit; sensor chart auto-refreshes every 3 s; feature toggles: Bbox, ID, Keypoints, Pose, Direction, Mask
- Shows the session_id as stored in the DB at the top of the right panel, with a Copy button (for `assign_identity.py --session`, `pipeline_check.py --session`, `reconcile.py --session`)
- CLI: `--video` (omit to pick a batch video), `--staging`, `--cache`, `--drive-folder`, `--min-free-gb`, `--session_id` (override), `--start N` (first frame, overrides `cli.yaml` for this run — the review queue's commands use it), `--bypass_upload_check`, `--params`. All overlay options (`draw_pose`, `draw_masks`, `kp_index`, `kp_conf_thresh`, `hide_occluded`, `port`, `start`, `limit`, …) are in `cli.yaml` → `display_tracks:`. Its `kp_conf_thresh` is a display filter only, independent of `params pose.kp_conf_thresh`.
- Requires: `pip install flask`

---

### `kinetic_match.py` — the one collar matcher implementation
- Matches temp_ids to collar AnimalIds by correlating each track's **speed** with each collar's **activity** over time. `kinetic_match.signal` picks the collar data:
  - `behavior` (default): ~90 s samples; activity = Σ `behavior_weights` × per-animal z-score of f_1_2 / f_2_3 / v (default v − f_2_3: within-animal r 0.68 with ΔKineticsCountR on farm 350). The features are per-window values, not cumulative counters
  - `kinetic`: ~15 min samples; activity = ΔKineticsCountR between readings
- Stable temp_ids only (≥ `min_temp_id_frames` of the session's frames). Track positions are median-pooled into `step_seconds` steps; path length / covered time is the speed
- **Per-animal windows, no shared bin grid:** collar sample i covers (t[i−1], t[i]] of its own animal, and the track's speed is measured over exactly that window (counts only if the track covers ≥ `min_window_coverage` of it). Removes the old 15-min grid's phase error and its dropped first bin
- Pearson r per (temp_id, AnimalId) over the paired windows after `detrend: diff` (sample-to-sample changes — removes the slow herd-wide trend and the strong autocorrelation of levels), best over camera↔collar clock offsets up to ±`max_offset_s` in `offset_step_s` steps (the labeled June 17 tracks peaked 60–75 s off zero). Needs ≥ `min_samples` pairs
- A track's best AnimalId is accepted only if r ≥ `corr_threshold`, it beats the runner-up by ≥ `min_margin`, and its **permutation p** ≤ `max_p`: the same track compared at `n_null` wrong times (circular shifts ≥ `min_null_shift_minutes`), max over every candidate and offset each time — so the test accounts for how many collars were tried. Then greedy one-to-one, highest r first
- `match(tracks, kinetics=None, behavior=None, candidates=None)` → `KineticMatchResult` (assignment, r per assigned temp_id, every scored pair, per-track `track_stats` with best / runner-up / margin / p / offset / reason, stable temp_ids, warnings). `candidates` = AnimalIds that can be in view (a pen roster); None scores every collar in the data. `bins` is always None now. No logging — callers decide what to print
- Synthetic test (real farm 350 collar signals, 928 candidates): 1.2% of accepted matches wrong at `max_p` 0.01; 115-min tracks matched 37–100% of the time depending on how closely their motion follows the collar signal, 15-min tracks never (< `min_samples`)
- Used by reconcile.py's Kinetic Matcher step, `match_identity.py` and `pipeline_check.py kinetic`, so all give identical results for the same data and params

### `match_identity.py`
- Thin standalone CLI over `kinetic_match.match()` for exported CSVs: prints the per-track table (best cow, runner-up, margin, p, reason), the top candidates and the assignments, writes `tracks.csv` + an `animal_id` column
- Does not use drive_manager — never touches the DB; reads CSVs passed directly as arguments
- `run(tracks_path, kinetics_path="", behavior_path="", candidates=None)` → (assignment, scores) for library use
- Standalone CLI: `python3 match_identity.py --tracks tracks.csv --behavior behavior_data_X.csv [--kinetics kinetic_data_X.csv] [--candidates 8361,8446,... | roster.txt] --output ... [--scores_json ...] [--params ...]`


## Sensor Data

### `behavior_data_*.csv`
- Columns: AnimalId, datetime, f_1_2, f_2_3, v
- Interval: ~90 seconds
- Proprietary collar-derived behavioral features; per-window values (not cumulative). The Kinetic Matcher's default signal
- On Drive in `raw_data/collar_data/` under the farm's export name (see Collar files on Drive); optionally uploaded with `python3 drive_manager.py upload-behavior /path/to/dir/`
- Auto-discovered per session from Drive by the time window in the file name

### `kinetic_data_*.csv`
- Columns: AnimalId, datetime, KineticsCountX, KineticsCountY, KineticsCountZ, KineticsCountR
- Interval: ~15 minutes
- Cumulative accelerometer counts; deltas computed for matching and features
- On Drive in `raw_data/collar_data/` under the farm's export name; optionally uploaded with `python3 drive_manager.py upload-kinetics /path/to/dir/`
- Auto-discovered per session from Drive by the time window in the file name

---

## Three-Stage Pipeline

### Stage 1 — Inference (`track_and_dump.py`, per video or batch)
**Inputs:** Raw video(s), YOLO `.pt` models  
**Process:** Detect → Track (temp_id) → Pose (kps) → Embed (128D) → call reconcile.py  
**Outputs written (to Drive via drive_manager):**
- `raw_tracks` — append-only, one row per detection (scalar columns); arrays in Parquet
- `video_sessions` — one row per video file registered
- `processing_log.csv` — one row per processed video (batch audit trail)

**Key rule:** No identity resolution at inference time. Just save everything.

### Stage 2 — Post-processing (`reconcile.py`, once per video after Stage 1)
**Steps in order:**

| Name | Description | Legacy ID |
|---|---|---|
| **Collar Candidate Selector** | Given `session.start_dt` / `session.end_dt`, filter to AnimalIds with ΔKineticsCountR above threshold. Cows not in the pen are automatically excluded — no manual roster needed. | *(was Step 0)* |
| **Tracklet Stitching** | Join a cow's track fragments across short tracker dropouts (`tracklet_stitch.py`), by position, box size and timing only — no appearance, so detector-independent. A link A → B needs B to start after A's last frame (never on screen together) within `max_gap_s`, A's end and B's start (median box centre over `end_window_s`) within `max_dist + dist_per_s × gap` box sizes, and similar box sizes. Greedy one-to-one by distance → chains; ambiguous links (a rival within `ambiguity_margin`) and links joining two different manual assignments are skipped. Each chain is renamed to its first temp_id; links are recorded in `tracklet_stitches`. Raw temp_ids read back from storage are renamed the same way (embeds, the extractor via `merge_map`, cross_camera's motion tier via the table, and `session_assignments` has a row for every raw fragment so display_tracks shows the id). Calibrated by cutting gaps into ~700 real long tracks with all other tracks left in place: 90% of ≤3 s and 83% of 5–8 s dropouts rejoined, 1.4–3.4% wrong links. Velocity extrapolation was tested and gave no gain. On June 16 it joined 716 fragments on cam26 (3,032 → 2,316 temp_ids) and 101 on cam33_6. | — |
| **Noise Filter** | Drop noise-level temp_ids before any identity step (after stitching, so fragments get joined first): lasting < `noise_filter.min_duration_s` or with < `min_detections` rows. Manually assigned temp_ids are exempt. Dropped temp_ids leave tracks, embeds, and the extractor's pose galleries (TempPoseGallery would otherwise turn each into a match target for later sessions); rows stay in `raw_tracks`. On the June 16 sessions this removed 14–68% of temp_ids but 0.4–6% of detections. | — |
| **Kinetic Matcher** | track speed ↔ collar activity per collar window (behavior f_1_2/f_2_3/v by default, or ΔR) · Pearson r with clock-offset search · margin + permutation test · greedy one-to-one → temp_id ↔ AnimalId (`kinetic_match.py`, shared with `match_identity.py`) | *(was Step A)* |
| **Manual Merge** | Load `manual_assignments` from DB; manual overrides kinetic on conflict | *(was Step A.5)* |
| **Appearance Quality** | Weight per detection for every step that pools embeddings (`appearance_quality.py`): 0 below `min_px` box size (sqrt(w·h)), rising linearly to 1 at `full_px`; × `edge_weight` when the box touches the frame border (frame size from `video_sessions.frame_w/frame_h`; skipped when unknown). Weight-0 frames are dropped from the embeddings; every `min_embeds` / `min_slot_frames` threshold counts effective frames (sum of weights). A track's mean embedding is also outlier-trimmed (`appearance_quality.robust_mean`): frames whose cosine to the preliminary mean falls more than `trim_mad_k` robust SDs (1.4826 × MAD) below the median are dropped, at most `max_trim_frac` of the effective frames, only for tracks with ≥ `min_frames_for_trim`. Never used for positions or kinetics. | — |
| **Gallery preview** | In memory only: stored flat galleries plus this session's manual/kinetic ids blended in, so the Cosine Resolver can match a fragment to a cow confirmed earlier in the same session. Nothing saved. | *(was Step B)* |
| **Cosine Resolver** | 3-tier query per unresolved temp_id: (1) flat real_id gallery, (2) pose-conditioned real_id gallery, (3) TempPoseGallery — cross-session, **cross-camera** temp matching (cows move freely between cameras, so this is not restricted to one). If a match to a real_id is found → assign it. If a match to another temp_id is found → inherit the id `session_assignments` has for it, or mint a new synthetic id (the other session's temp_id is recorded as a link row). A temp_id's embeds are split by camera mode and each mode's mean is only compared with that mode's galleries; real-id steps (1–2) run in every mode the temp_id has ≥ `min_embeds` in (most embeds first) before any temp-gallery match (3). Its matches reach the galleries in the Gallery commit (below), in every mode with enough frames. Falls back to kinetics-only if all galleries are empty. | *(was Step C)* |
| **Boundary Rendezvous** | Cows crossing between cameras 26/33/38 are linked via known shared-zone polygons (`camera_topology` in `cross_camera.py`). A session's track dwelling in a shared zone past a dwell threshold is staged in `boundary_observations`; a matching observation from the zone's other camera triggers an immediate cross-camera resolve, scored by a tiered hierarchy — both-sides-kinetic → cosine → motion-magnitude correlation → single-cow-in-zone sanity check — mirroring reconcile's own kinetic-over-appearance trust order, with two new, lower-priority tiers for cases reconcile never had to handle before. Order-agnostic: works regardless of which camera's session is processed first, or how long apart. Matches on the flat embedding, not the pose-conditioned one, so it resolves in time for Sensor Sequencer to include the result. | *(was Step C.5)* |
| **Synthetic id resolution** | A temp_id that now has a real id R from a trusted source (`identity.resolve_synthetic_sources`: manual, kinetic, boundary_rendezvous — not cosine) but had synthetic id S on record — from an earlier run of this session, or as a link from another session that paired its track with this one, checked for every raw fragment — proves S = R. Backpropagation then rewrites S → R in the timeline (every session), `temp_id_merges`, `manual_assignments` and `session_assignments`, deletes S's reid_registry row and moves S's pose history into R's ledger (one `synthetic` row per slot). This run's temp_ids holding S get R, so the Duplicate Resolver below merges or separates them. An S claimed by two different cows is left alone (logged). | — |
| **Duplicate Resolver** | When several temp_ids claim the same AnimalId, rank them by the source of their id (manual > kinetic > boundary_rendezvous > cosine), then frame count. Fragments never on screen together in different spots are the same animal split by the tracker: merged into the winner, embed rows remapped. A temp_id on screen at the same time as the winner in a different spot is a different animal: it loses the id and stays unassigned. A run replaces the session's `temp_id_merges` rows from earlier runs. | *(was Step A.6)* |
| **Gallery commit** | The run's **single** flat-gallery update, once every id is final (merged fragments pooled under their winner). Per temp_id and camera mode: robust, quality-weighted mean → recorded as this session's row in the gallery contribution ledger (`gallery_ledger.py`, table `gallery_contributions`); the cow's vector is rebuilt as the weighted mean of all its active rows (see `reid_registry`). The session's rows from earlier runs are replaced as a whole, so a re-run applies nothing twice and a cow it no longer contributes to is rebuilt without it. A contribution whose cosine with the cow's current vector is below `gallery.contribution.drift_gate_cosine` is held for review instead. Synthetic ids and source weight 0 never contribute. A cosine id contributes only if it clears the margin gate (`gallery.cosine_gate`): cosine to the cow ≥ `cosine_resolver.threshold` + `threshold_margin`, and ≥ every other cow + `second_best_margin`; the pose slots follow that decision. The id itself is assigned either way. Writes reid_registry. | — |
| **ID-switch check** | Every track of the session — assigned, synthetic and unresolved; a stitched chain counts as one track — in each camera mode with ≥ `id_switch.min_frames`: its outlier-trimmed frames are split into two groups (spherical 2-means), and it is flagged in `id_switch_flags` when the groups are well separated (`min_gap`), the smaller holds ≥ `min_cluster_frac`, and in frame order one group comes before a single switch frame and the other after it (≤ `max_interleave_frac` of the frames on the wrong side). One cow whose two sides look different alternates through the track and fails that last test. Review only. | — |
| **Identity record** | Writes `session_assignments` (identity_record.py): one row per raw temp_id of the session with its final id and source, plus link rows for other sessions' temp_ids tied to a synthetic id this run. Replaces everything the session wrote before. Raises each cow's `reid_registry.match_method` to the best source seen (never lowers it). | — |
| **Sensor Sequencer** | Δf_12/f_23/v/kinR → forward-fill to video time grid | *(was Step D)* |
| **Vision Feature Extractor** | Load kps from Parquet → classify posture + facing per frame → aggregate to window scalars → write to timeline → update pose-conditioned gallery | *(was Step B-vision)* |
| **Timeline Writer** | Fill `embed_mean` per (cow, window), then insert rows into `resolved_cow_timeline` (replacing the session's earlier rows) | *(was Step E)* |

**Output written:** `resolved_cow_timeline` — central join table

**Key rule:** Kinetic matching is always the primary confirmation signal. Cosine resolver is secondary (heals switches, handles cross-video). Both run post-hoc, never during inference.

### Stage 3 — Model (`scripts/model/`)
**Inputs:** collar exports, calving ledger, `cow_timeline.parquet` of a solve run  
**Process:** one record per calving, aligned to the calving time → cross-validated model and baselines  
**Output:** risk of an assisted calving and of twins at 24, 12, 6, 4, 2 and 1 h before calving, and the 3-class view (no vet class: none in the 2026 ledger)

---

## Databases (14 total)

### `cow_registry` — static lookup
- real_id (PK), breed, parity, pen_id, collar_id, baseline_window
- Used for: sensor normalization baseline, static feature injection

### `video_sessions` — one row per video file
- session_id (PK), video_path, camera_id, start_dt, end_dt, collar_csv_path
- **is_night** (bool) — majority camera mode over the video, written by track_and_dump.py. **Summary only** — reconcile routes on the per-row `raw_tracks.is_night`.
- **night_frame_fraction** (REAL) — fraction of frames in grayscale/IR mode (0 < x < 1 ⇒ the camera switched during the video)
- **frame_w, frame_h** (INTEGER) — video frame size in px, written by track_and_dump.py; used by the appearance-quality edge check (NULL for sessions tracked before it existed → check skipped)

### `collar_signals` — raw sensor time-series
- AnimalId (FK → cow_registry), datetime, signal_type ('behavior'|'kinetic')
- f_1_2, f_2_3, v (behavior) + kin_X, kin_Y, kin_Z, kin_R (kinetics)
- Ingested separately from video pipeline

### `raw_tracks` — append-only inference output
- session_id (FK → video_sessions), frame_index, frame_datetime, temp_id
- bbox (x1/y1/x2/y2), cx, cy, det_conf
- embed (JSON), kps (JSON flat list[57]), kps_norm (JSON), kps_conf (REAL), kps_kconf (JSON)
- **is_night** (INTEGER) — camera mode at this frame: 1 = grayscale/IR, 0 = colour, NULL = tracked before per-frame detection existed (reconcile then applies the legacy clock fallback and warns). Added to older DBs automatically by `init_db()` in both scripts.
- **Note:** `embed_parquet_row` and `kps_parquet_row` are integer pointers into the session Parquet files — the canonical array store. JSON columns are a convenience fallback.

### `manual_assignments` — operator overrides
- session_id, temp_id, real_id, note, created_dt
- Written by `assign_identity.py`; consumed by reconcile.py's Manual Merge step
- Manual assignments override kinetic matches on conflict

### `reid_registry` — one row per confirmed real identity
- real_id (PK = AnimalId from collar)
- **gallery_embed_day[128]** — flat gallery vector from daytime frames (RGB), rebuilt from `gallery_contributions`; fallback vector
- **gallery_embed_night[128]** — same for night/IR frames (grayscale)
- gallery_n_day, gallery_n_night — active ledger contributions behind each vector
- gallery_conf_day, gallery_conf_night — quality score
- last_updated_day_dt, last_updated_night_dt
- known_temp_ids — **deprecated, no longer written**; replaced by `session_assignments`. Copied into it once (as `legacy` rows) when that table is first created
- first_seen_dt
- match_method — the **best** source that has ever identified the cow, by `identity.source_priority`: `manual` | `kinetic` | `boundary_rendezvous` | `cosine`; raised, never lowered. `synthetic` for synthetic ids; rows from before may hold `cosine_day` / `cosine_night` (rank as cosine)
- Updated by reconcile.py after each video

**Per-cow gallery — two layers:**

The primary gallery is the **pose-conditioned 8-slot gallery** stored in `gallery_pose_{day|night}.npy` (outside SQLite). Each cow gets up to 8 independent 128D vectors — one per (posture × facing) combination:

```
slot 0: standing × left       slot 4: lying × left
slot 1: standing × right      slot 5: lying × right
slot 2: standing × toward     slot 6: lying × toward
slot 3: standing × away       slot 7: lying × away
```

Only frames where both `posture_conf` and `facing_conf` meet the threshold contribute to a slot. Unpopulated slots are absent (not zero) — the cosine resolver's 3-level fallback handles sparsity:
1. Query exact slot (e.g. `standing_left`)
2. Fall back to same posture, any facing (e.g. all `standing_*` populated slots, take max cosine)
3. Fall back to all populated slots across both postures (equivalent to flat gallery)

The **flat gallery** (`gallery_embed_day/night` in SQLite + `gallery_{day|night}.npy`) is the mean-pool of all session embeddings regardless of pose. It is the Level 3 fallback and is also used during early sessions before pose slots are populated.

**Update rule — contribution ledger (per slot, and for flat; real ids):**

Every session's contribution to a (cow, modality, flat-or-slot) key is stored as its own row in `gallery_contributions`; the gallery vector is recomputed from those rows on every change, never accumulated as a running EMA:
```
weight(row) = source_weight × 0.5^(age_days / half_life_days) × n_effective_frames^frames_weight_power
vector      = L2( Σ weight × row.vector / Σ weight )     over active rows, weight ≥ min_weight
```
- Old contributions fade by elapsed days (`half_life_days` 180); stronger evidence counts more (source weight, frames^0.5). Exponential decay keeps two rows' weight ratio constant, so a stored vector stays correct between commits.
- **Re-runs replace, never stack:** a run sets aside all of its session's earlier rows for that gallery, records its new ones, and rebuilds any cow it no longer contributes to (re-assigned, below `min_embeds`, slot lost). `--dry_run` previews exactly what a real run would do.
- **Drift gate:** each row stores `drift` = cosine(cow's vector from the other rows, this row). Below `drift_gate_cosine` the row is `held_for_review` and doesn't count until approved. The gate is below `cosine_resolver.threshold`, so it guards kinetic / manual / boundary ids that contradict the cow's appearance — a cosine id has already matched this gallery. The gate depends on processing ORDER: a re-run is gated against the gallery as it stands then, so re-running a session after others were committed can change its stored `drift` (and in principle its held/active status). Re-running the same session twice in a row changes nothing.
- **Exact removal:** `python3 gallery_ledger.py reject ID` (or `--session S --real_id R` for one session's whole contribution to one cow) takes it out and rebuilds; a human approve/reject survives re-runs of that session. `remove` deletes the row, but the next re-run writes it again.
- **Pre-ledger galleries:** the first commit to a key whose gallery holds a vector but has no rows seeds that vector as one `legacy` row (`legacy_seed_frames` 200), so deploying the ledger didn't reset every cow to one session.
- Synthetic ids and TempPoseGallery are scratch space and keep the plain EMA (`gallery.ema_alpha`). When a synthetic id resolves to a real cow, each of its pose slots joins her ledger as one `synthetic` row (pseudo-session `__synthetic__<id>`, source weight `synthetic_merge_alpha`, `legacy_seed_frames` effective frames) — drift-gated and removable like any other row.
- Routing is **per frame** (`raw_tracks.is_night`): day frames update day galleries only, night frames night galleries only. A session that spans the camera's colour↔IR switch updates both — that is how the night gallery learns cows first confirmed in daylight (and vice versa)
- Galleries **never** cross-contaminate across modalities
- reconcile uploads **both** modalities' gallery files after every run (a mixed session, a backprop fold or a temp-gallery purge can touch either)
- One flat commit per run, after every identity step (Gallery commit), and one pose commit in the Vision Feature Extractor; `gallery.source_weights[source]` — manual/kinetic 1.0, boundary_rendezvous 0.5 (inferred across cameras), cosine 0.5 (self-referential — weight conservatively); synthetic ids never
- Session means are appearance-quality-weighted and outlier-trimmed (`appearance_quality.py`); `min_embeds` counts effective frames

### `resolved_cow_timeline` — central join table
- reconcile **replaces** a session's rows on every run (delete + insert in one transaction) — re-runs such as `assign_identity.py --run_reconcile` no longer append a second copy
- real_id (FK → reid_registry, nullable), window_start_dt, session_id
- modality_mask (bitmask: 1=sensor_ok | 2=vision_ok | 4=reid_ok)
- **Sensor cols** (forward-filled): d_f12, d_f23, d_v, d_kin_x, d_kin_y, d_kin_z, d_kin_r
- **Vision cols** (derived from kps by `vision_features/` — currently populated for posture/facing; remaining cols NULL pending future extractors):
  - spine_angle (kp2→kp3→kp4) — *pending*
  - pelvic_tilt (kp7 ↔ kp10) — *pending*
  - tail_elevation (kp5/kp6 vs kp4) — *pending*
  - limb_symmetry (L/R hock distance ratio) — *pending*
  - head_drop (nose/forehead vs withers) — *pending — indices from this note are stale after the 26-kp switch (old kp0/kp1 vs kp2 was nose/forehead vs withers; new kp2 is eye_L, not withers — withers is now kp4). Needs re-deriving against the new KP enum before implementing, not a literal index swap.*
  - lying_flag (bbox aspect ratio heuristic) — *pending (superseded by lying_fraction)*
  - restlessness (variance of spine_angle over window) — *pending*
  - kps_coverage (mean conf across 26 kp — reliability indicator) — *pending*
  - **embed_mean** (JSON list[128]) — ✓ active: robust, appearance-quality-weighted mean of all the cow's frames in the window (all her temp_ids), in ONE camera mode — the one with more effective frames; NULL below `timeline.embed_mean_min_frames`
  - **embed_mean_is_night** (int) — ✓ active: that camera mode (1 = IR). Day and night embeddings aren't comparable
  - **lying_fraction** (float [0,1] — fraction of confident frames lying) — ✓ active
  - **posture_transitions** (int — standing↔lying switches in window) — ✓ active
  - **facing_dominant** (str — modal facing direction) — ✓ active
  - **facing_entropy** (float [0,1] — spread of facing distribution) — ✓ active
- Raw kps arrays stay in `raw_tracks` / Parquet — not copied here

### `calving_ledger` — ground truth
- event_id (PK), real_id (FK → reid_registry), calving_dt, outcome
- outcome enum: `Unassisted` | `Assisted` | `Twin` | `Veterinarian`
- source_farm, source_file, ingested_at — audit trail
- Written by `calving_ledger_ingest.py`; consumed by Stage 3 dataset builder

### `calving_features` — per-calving model input features (1:1 with calving_ledger)
- event_id (PK, FK → calving_ledger)
- **Direct from ledger:** parity, gestation_days, days_in_milk, dry_days, milk_at_dryoff, dry_off_scc, n_calves
- **Derived from calving_dt:** calving_hour, calving_month, calving_season
- **Derived from notes:** is_breech
- **Cross-event (prior calving for same cow):** days_since_last_calving, prior_outcome, prior_n_calves
- notes_raw — cleaned free-text
- All feature columns are nullable — missing data is a first-class value, not an error
- Schema is additive: new farm-specific columns trigger `ALTER TABLE ADD COLUMN` automatically

### `boundary_observations` — cross-camera rendezvous staging
- id (PK), camera_id, zone_pair_id, session_id, temp_id
- enter_time, exit_time, frames_in_zone, flat_embedding (JSON)
- resolved_animal_id (nullable), resolved_confidence (nullable)
- status: `pending` | `matched` | `no_match_found`
- match_kind, match_animal_id, partner_obs_id — the pairing's outcome, recorded on **both** rows when matched
- Re-running a session deletes only its own `pending` rows (nobody used them) and stages afresh. A crossing already `matched` or `no_match_found` is not re-staged — the partner side is no longer pending — and a matched one's recorded outcome is re-applied to this session's assignment (manual/kinetic ids still win). So the session that ran *first* also picks up the cross-camera id when re-run. Rows matched before outcomes were recorded can't be re-applied (logged).
- Written and consumed entirely by `cross_camera.py` (Boundary Rendezvous) — a row is a candidate crossing waiting for its counterpart from the zone's other camera, however long that takes
- A `pending` row is only ever finalized as `no_match_found` once the partner camera has an actually-processed session fully covering its time range with nothing matching — never by a timeout

### `cross_camera_conflicts` — cross-camera identity disputes
- id (PK), real_id, session_a, session_b, camera_a, camera_b
- overlap_window_start, overlap_window_end, zone_check_passed
- confidence_a, confidence_b, status: `resolved_by_confidence` | `needs_review`
- Written by `cross_camera.py` only when two sessions on different cameras independently claim the same real_id for a pairing that isn't zone-consistent (a genuine conflict, not ordinary corroboration)
- `needs_review` rows need a human — the confidence gap was too close to call automatically

### `gallery_contributions` — gallery contribution ledger
- One row per (session_id, real_id, modality, gallery `'flat'|'pose'`, slot_idx) — slot_idx −1 for flat, 0–7 for pose slots; UNIQUE on those five
- source (`manual` | `kinetic` | `boundary_rendezvous` | `cosine` | `legacy` | `synthetic` — a resolved synthetic id's pose history), source_weight (snapshot), n_effective_frames, vector (JSON list[128]), drift, created_dt
- status: `active` | `held_for_review` | `rejected`; reviewed_dt set by a human decision (carried over to re-runs)
- session_id `__legacy__` = a pre-ledger gallery vector seeded on first use
- Written by reconcile.py (flat) and the Vision Feature Extractor (pose) via `gallery_ledger.SessionCommit`; reviewed with the `gallery_ledger.py` CLI

### `id_switch_flags` — likely tracker ID switches (review queue)
- session_id, temp_id, real_id (NULL = unresolved, negative = synthetic), modality, n_effective_frames, trim_frac, split_gap, split_cluster_frac, interleave_frac, switch_frame, created_dt, reviewed; UNIQUE(session_id, temp_id, modality)
- Written by the ID-switch check (see Stage 2) for every track of the session; `switch_frame` is the frame_index where the second animal takes over — jump there in display_tracks.py to review
- Never acts on anything; a re-run replaces the session's flags

### `tracklet_stitches` — tracklet stitching log
- One row per stitched fragment: session_id, loser_tid (raw temp_id that was renamed), root_tid (the chain's first temp_id, which it now carries), prev_tid (fragment it was linked to directly), gap_s, dist (box sizes), size_ratio, created_dt
- UNIQUE(session_id, loser_tid); reconcile replaces a session's rows on every run
- Read by cross_camera.py's motion tier to load every fragment of a track

### `session_assignments` — which id each temp_id got (identity_record.py)
- session_id, temp_id (**raw**, as in raw_tracks), final_temp_id (after stitching + Duplicate Resolver; NULL on link rows), real_id (AnimalId or negative synthetic id), source (`manual` | `kinetic` | `boundary_rendezvous` | `cosine` | `legacy`), written_by, created_dt; PK (session_id, temp_id, written_by)
- One row per raw temp_id of an identified track, so every fragment of a stitched or merged track has one
- **Link rows:** when the Cosine Resolver mints a synthetic id for a track of this session and an unresolved track of another session, the other session's temp_id is recorded with session_id = that session, written_by = this one
- A reconcile run replaces every row it wrote before (written_by = its session) — own rows and links — so nothing goes stale. A lookup prefers the session's own row, else the newest link
- Read by display_tracks.py, assign_identity.py and the Cosine Resolver's temp-gallery step; synthetic → real backprop rewrites real_id here
- Created on first use and backfilled from `reid_registry.known_temp_ids`; a (session, temp_id) that known_temp_ids gave two different ids is skipped and its session named in the log — re-run it

### `temp_id_merges` — duplicate-claim log
- session_id, winner_tid, loser_tid, real_id, winner_reason, loser_reason, merged_dt, action
- Written by reconcile.py's Duplicate Resolver step when two temp_ids are assigned the same AnimalId
- winner_reason / loser_reason: the **source** of each temp_id's id — `'manual'` | `'kinetic'` | `'boundary_rendezvous'` | `'cosine'`
- action:
  - `'merged'` — same animal split by the tracker; `loser_tid` embed/track rows are remapped to `winner_tid`
  - `'unassigned_cooccurring'` — on screen at the same time as the winner in a different spot, so a different animal; `loser_tid` lost the id and stays unassigned (its rows are not pooled)
- UNIQUE on (session_id, loser_tid) — a loser can only be merged once per session

---

## Pose Keypoint Index Map (26 kp)

Replaced the original 19-kp scheme in Nov 2026 — full rebuild, not an extension; indices are
**not** backward-compatible with any 19-kp Parquet data (see Key Design Decision 3 / Storage
Architecture). Source: Roboflow project `cow-pose-estimation-2` v2 (`_annotations_coco.json`),
`data.yaml`: `kpt_shape: [26, 3]`.

```
0  nose          1  eye_R           2  eye_L           3  neck
4  withers       5  spine_mid       6  sacrum          7  tail_base
8  tail_mid      9  tail_tip       10  shoulder_L     11  carpus_L
12 fetlock_fore_L  13 hoof_fore_L  14  shoulder_R     15  carpus_R
16 fetlock_fore_R 17 hoof_fore_R   18  hip_L          19  hock_L
20 fetlock_back_L 21 hoof_back_L   22  hip_R          23  hock_R
24 fetlock_back_R 25 hoof_back_R
```

Skeleton (bone connectivity, used by `display_tracks.py`'s pose overlay) comes directly from
the same `_annotations_coco.json`'s `skeleton` array, converted from 1-indexed to 0-indexed —
not hand-drawn. `BACK_KPS` (the four landmarks `facing.py`'s spine axis uses) is still
`(withers, spine_mid, sacrum, tail_base)`, same four body parts as the old scheme, now at
indices 4/5/6/7 instead of 2/3/4/5.

**19-kp scheme (historical, for anyone diffing old sessions' Parquet files):**
```
0  nose          1  forehead      2  withers       3  spine_mid
4  sacrum        5  tail_base     6  tail_tip       7  shoulder_L
8  elbow_L       9  fetlock_fore_L  10 shoulder_R  11 elbow_R
12 fetlock_fore_R  13 hock_R      14 hock_L        15 fetlock_hind_L
16 fetlock_hind_R  17 udder_center  18 neck
```

---

## New machine (another laptop, university station, cloud VM, Colab/Kaggle)

1. **Repo** at the same commit as the laptop: `git clone https://github.com/AntonAvst/vcf-ctp ~/thesis_workspace/vcf-ctp && cd ~/thesis_workspace/vcf-ctp && git checkout <commit>`.
2. **Python packages:** `pip install -r requirements.txt`. For identical versions, generate a lock on the laptop (`pip freeze > requirements-lock.txt`) and install that instead; install torch built for the machine's CUDA version first (pytorch.org selector) — Colab/Kaggle already have it.
3. **Model files not in git:** copy `models/cow_seg/run14/weights/best.pt` and `models/embedder/embedder_proj_v1.npz` from the laptop to the same paths; check them with `sha256sum` against `FROZEN_v1.txt`. The runner refuses to start if they (or params.yaml, or the pose model) differ from the reference on Drive.
4. **rclone** with a remote named `thesis_google_drive` (as in `config/cli.yaml`): copy `~/.config/rclone/rclone.conf` from the laptop (it holds the Drive token — keep it private), or `rclone config` and, on a machine without a browser, `rclone authorize "drive"` on the laptop. Check: `rclone lsf thesis_google_drive:vcf_ctp_data/raw_data/videos/`.
5. **GPU check:** `python3 -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"`.
6. **Run** in tmux: `cd scripts && python3 batch_runner.py run --drive-videos --machine station --workers 2 [--dates …]`; watch with `python3 batch_runner.py board`. Disk: one video + its outputs (~0.6× the video) + `--min-free-gb` (25; lower it on small disks); `--host-path` only matters under WSL.
7. **Colab / Kaggle:** `scripts/utils/colab_batch.ipynb` does steps 1–6 in a notebook. A session lasts at most ~12 h; when it ends, run `python3 batch_runner.py release <name>` from any machine, or the claims lapse after 2 h.

## Typical Workflow

```bash
# 0. Collar CSVs: put the farm's exports in Drive vcf_ctp_data/raw_data/collar_data/
#    under their own names (web page), or upload from the PC:
python3 drive_manager.py upload-kinetics ~/thesis_workspace/raw_data/CollarData/
python3 drive_manager.py upload-behavior ~/thesis_workspace/raw_data/CollarData/

# 1a. Single video — inference + reconcile (collar CSVs auto-discovered;
#     models + thresholds from config/params.yaml, QA output from config/cli.yaml)
python3 track_and_dump.py \
    --source ~/thesis_workspace/raw_data/calving/refet_33_S20241221070000_E20241221080000.ts

# 1b. Batch — all videos in a directory (models loaded once, runs sequentially)
python3 track_and_dump.py --source ~/thesis_workspace/raw_data/calving/

# 2. Validate visually (opens http://localhost:5000 in browser;
#    overlays: config/cli.yaml → display_tracks:)
python3 display_tracks.py \
    --video ~/thesis_workspace/raw_data/calving/refet_33_S20241221070000_E20241221080000.ts

# 3. If kinetics unavailable — assign manually after watching display_tracks.py
python3 assign_identity.py \
    --session cam33_6_S20260616100001_E20260616110000 \
    --assign  2:7507  1:6366  71:7513 \
    --note    "manual — no kinetics for this date" \
    --run_reconcile

# 4. Re-run reconcile standalone (e.g. after tuning thresholds in params.yaml)
python3 reconcile.py --session cam33_6_S20260616100001_E20260616110000
    # add --dry_run to test without writing
    # add --params config/params_strict.yaml to try other thresholds

# 5. Ingest calving ledger (once per farm file — idempotent)
python3 calving_ledger_ingest.py \
    --file  ~/thesis_workspace/raw_data/gazit_calving_events_202505_202605.xlsx \
    --farm  gazit
    # add --dry_run to validate without writing
    # add --overwrite to re-ingest an already-loaded file

# 6. Validate config after editing
python3 config.py

# 6a. Debug + calibrate (see Testing & Calibration)
python3 pipeline_check.py all --out report.txt              # [--session S] [--truth manual|kinetic|all] [--behavior X.csv]
python3 pipeline_check.py review --export queue.csv         # then fill 'verdict', and: review --ingest queue.csv

# 6b. Review gallery contributions held by the drift gate, and ID-switch flags
python3 gallery_ledger.py list-pending                     # [--real_id 7507]
python3 gallery_ledger.py approve 42                        # or reject 42 / remove 42
python3 gallery_ledger.py reject --session cam33_6_S20260616100001_E20260616110000 --real_id 7507
python3 gallery_ledger.py show 7507 --modality day --gallery flat   # [--gallery pose --slot 3]
python3 gallery_ledger.py list-id-switch-flags              # [--all]
python3 gallery_ledger.py review-id-switch-flag 5

# 7. Check sync status / recover from failures
python3 drive_manager.py status
python3 drive_manager.py retry-buffer
```

---

## Testing & Calibration (`pipeline_check.py`)

One read-only tool for three jobs; every report is short plain text (paste it into a chat or notes). It never writes the DB, galleries or params. By default it pulls the DB from Drive like the other scripts; `--db / --outputs / --gallery_dir` use local copies instead.

**Debugging — does each feature do what it should on real data?**
- `summary` — per session: detections, stitched chains, merges, ids by source, links, gallery contributions by status, ID-switch flags, timeline fill (modality bits, embed_mean).
- `selfcheck` — invariants across every feature, PASS / WARN / FAIL with examples: galleries == ledger rebuild (flat + pose), reid_registry mirror, every recorded temp_id exists, fragments carry their chain's id, link rows, synthetic ids not dangling, match_method ≥ its evidence, manual labels honoured (or WARN: re-run needed), merges consistent, flags point at real frames, one timeline row per (session, cow, window), aligned windows, embed_mean well-formed; keypoints match `schema.N_KP` (a session written by a smaller pose model padded with repeats is a FAIL); sessions tracked with the params `save_every` (mixing is a WARN); frame-count thresholds converted to seconds at the real row rate (WARN while they still have their save_every-1 values); camera-zone polygons inside the frame, with the share of the frame each covers.
- `snapshot --out X.json` + `diff A.json B.json` — the whole pipeline state minus timestamps. Re-run idempotency: re-run the SAME session twice in a row, then diff — must be identical (a re-run after other sessions were committed may legitimately change `drift` only). Dry-run safety: snapshot → `--dry_run` → snapshot → identical. Param change: see exactly what moved.

**Calibration — ground truth is pluggable (`--truth manual | kinetic | all`)**
- Now: manual labels (`assign_identity.py --assign`) on the long tracks of a few sessions — no reconcile needed for labels. A chain whose fragments carry different labels is reported (wrong stitch link or wrong label).
- `kinetic` scores the collar matcher (`kinetic_match.py`, the configured signal) against the labels without running reconcile: per labeled stable track, where the true cow ranks among the collars, the best candidate with its r / margin / p, and right / wrong / rejected; then a sweep of `corr_threshold` × `min_margin` × `max_p`. Collar data is found on Drive per session exactly as reconcile finds it (`drive_manager.load_collar_data`, by time window); sessions without it are skipped. `--behavior X.csv` / `--kinetics X.csv` use local files instead (required with `--db`). After reconcile runs, `--truth kinetic` / `all` uses kinetic ids as extra ground truth, and `labels` lists manual-vs-kinetic disagreements.
- `quality` (no labels) `min_px` / `full_px` / `edge_weight`: per box-size bin, how often a frame is closer to its own track (out-of-sample: the other half of the track) than to every track on screen at the same time. Win rate is averaged per track; bins with < 5 tracks never drive a suggestion.
- `trim` (no labels) robust mean: trimmed share per track, tracks hitting the cap, and (with labels) whether trimming moves tracks toward their cow.
- `cosine` — `cosine_resolver.threshold`, `gallery.cosine_gate` margins, `drift_gate_cosine`: labeled tracks scored against per-cow references from OTHER tracks, cross-session (the real case) and any-other-track.
- `idswitch` — `min_gap` / `max_interleave_frac`: false flags on labeled tracks, detection of artificial switches (two different cows' tracks spliced), false flags on same-cow splices.
- `window` — `embed_mean_min_frames`.
- `boundary` — `cross_camera.*`: every Boundary Rendezvous pairing judged right / wrong by the labels (per match kind), plus missed crossings (the same labeled cow in both zones of a pair within the motion window, not paired). Needs the SAME cow labeled with the SAME id on both cameras.
- `posture` — `vision.posture`: per camera, the box aspect-ratio distribution (two modes and the valley the uncertain band should sit on), the current standing / lying / uncertain and facing shares, and the limb-extension fallback tested on frames whose box shape is unambiguous: the box is reshaped into the uncertain band (same centre and diagonal) so the real `posture.py` decides from the legs alone, scored against the box-shape call, with sweeps of the spine pair, the bbox pair and `min_limb_weight` (cells: share decided | share right). These are the EASY frames — accuracy on truly ambiguous frames comes from the review queue.

**Review — what only watching the video can judge:** `review --export queue.csv` lists ID-switch flags (at `switch_frame`), held gallery contributions, cosine / boundary / kinetic / synthetic ids, merges, co-occurring separations, a sample of stitch links, Boundary Rendezvous pairs (both cameras' commands, at the zone-entry moment), posture frames decided by the legs (`posture_limb_*`) and by the box shape (`posture_ar_*`), facing per direction (`facing_*`, per camera) and label conflicts — each with the `display_tracks.py --start` command and a blank `verdict` (y / n / ?). `review --ingest queue.csv` gives precision per category.

**Order of work:** (0) `selfcheck` right after tracking — keypoints, sampling, zones; (1) reconcile the sessions, then re-run one twice → `diff` identical; (2) label long tracks in display_tracks (the same cow gets the same id on every camera and video) → `assign_identity --assign`, re-run reconcile → `labels`; (3) `all` → adjust params.yaml → re-run reconcile → `diff` to see the effect; (4) `review --export`, watch, `--ingest`; (5) kinetics uploaded → `kinetic` appears in `all`, then `--truth all`.

**Cannot be calibrated with current data:** `gallery.contribution.half_life_days` / `frames_weight_power` (need weeks–months per cow); `legacy_seed_frames` and the known_temp_ids backfill (only matter for galleries built before the ledger — none here). Posture / facing thresholds (`vision.posture`, `vision.facing`) need frames labeled in the video; Boundary Rendezvous needs cross-camera ground truth. The new limb-extension posture fallback (`limb_extended_min_ratio_spine` / `limb_folded_max_ratio_spine` / `limb_extended_min_ratio_bbox` / `limb_folded_max_ratio_bbox` / `min_limb_weight` / `limb_resolved_conf_scale`) is pure anatomical-reasoning placeholders, not fit to any labeled data — plot each ratio's distribution against known standing/lying frames before trusting it. The bbox-normalized pair is a rougher guess than the spine pair.

## Key Design Decisions

1. **No ReID during inference** — temp_ids saved raw; all identity resolution is post-hoc in reconcile.py
2. **Wall-clock as universal join key** — frame_datetime links video to collar data; filename `_S<timestamp>` is the source
3. **Arrays in Parquet, never SQLite blobs** — embed[128], kps[26×3], kps_kconf[26] live in per-session Parquet files; SQLite holds integer row pointers
4. **real_id is nullable** — pipeline doesn't block on unresolved identities; modality_mask signals quality
5. **Two-stage identity resolution** — kinetic matching (primary) confirms AnimalId; cosine resolver (secondary) heals temp_id switches and enables cross-video, cross-camera continuity. Cosine resolver uses a 3-tier query: flat gallery → pose-conditioned gallery → TempPoseGallery (cross-session, cross-camera temp matching)
6. **Manual assignment as first-class fallback** — `assign_identity.py` writes to `manual_assignments`; reconcile merges these with kinetic results, manual taking priority
7. **Duplicate Resolver ranks by provenance** — every step records which source set each temp_id's id (`provenance` in `reconcile.run()`), and duplicate claims are ranked manual > kinetic > boundary_rendezvous > cosine, the same trust order as the rest of the pipeline. Ranking only changes the outcome when the claimants were on screen together in different spots (a real conflict — the loser is unassigned); otherwise they're one animal and get merged whichever wins, with the loser's embed rows remapped before gallery rebuild. Uses the same co-occurrence rule as the Cosine Resolver (frame tolerance + IoU ≥ 0.3 means a handoff, not a conflict).
8. **Pose raw data stays in raw_tracks / Parquet** — reconcile.py extracts scalar features into resolved_cow_timeline; raw kps recomputable any time
9. **Sensor temporal mismatch handled by forward-fill** — behavior ~90s, kinetics ~15min → upsampled into video time grid in resolved_cow_timeline
10. **kps_coverage column** — tells the model how reliable vision features are per window (partial occlusion awareness)
11. **display_tracks.py is the integration testbed** — use it to visually validate identity assignments before committing to feature extraction
12. **Dual day/night gallery, two layers per cow** — each cow has a flat fallback vector (`gallery_embed_{day|night}` in SQLite) and up to 8 pose-conditioned vectors (`gallery_pose_{day|night}.npy`). The 8-slot gallery is the primary query target; the flat vector is the Level 3 fallback when all pose slots are empty. Modalities never cross-contaminate. Modality is the camera's own mode per frame (see 25), not the session.
13. **Pluggable vision feature extractor** — `vision_features/` is a self-contained package; adding a new feature means one new file in `features/` and two lines in `extractor.py`; no other files change
14. **Pose-conditioned 8-slot gallery** — 8 slots per cow per modality = {standing, lying} × {left, right, toward, away}. Only high-confidence classified frames contribute to each slot. Cosine resolver queries exact slot first, then degrades gracefully to posture-level then flat. Galleries build up progressively — early sessions use flat fallback; discrimination improves automatically as slots populate.
15. **Synthetic IDs for unresolved cows** — when a temp_id matches another temp_id cross-session but no real_id is known yet, reconcile.py mints a negative synthetic id (from `synthetic_id_counter.npy`). The synthetic id propagates consistently until a later run gives one of its tracks a real AnimalId from a trusted source (manual, kinetic or boundary — not appearance alone); the Synthetic id resolution step then folds it into that cow everywhere (timeline rows of every session, identity record, pose history). This used to sit inside the Cosine Resolver, where it could never trigger.
16. **Drive as single source of truth** — all structured data lives on Google Drive (`thesis_google_drive:vcf_ctp_data`). Local disk is a write buffer only. drive_manager.py enforces this via dirty flags that block read scripts from running against stale Drive data.
17. **Collar CSVs auto-discovered by time window** — reconcile.py calls `load_collar_data()`, which lists Drive's `raw_data/collar_data/` and reads the time window from each file's own export name (no renaming on upload — the farm's names are kept); big exports are split into a local per-day cache once. Overlapping files are merged and deduplicated. No `--kinetics` argument needed in normal operation. (Before Dec 2026, upload renamed files to `<kind>_data_s<start>-e<end>__...` in `collar_data/`; that folder and those names are no longer read.)
18. **Batch processing with single model load** — track_and_dump.py accepts a directory as `--source`. Models and DB are loaded once; `process_video()` is called per file. A `processing_log.csv` on Drive records every video processed, its outcome, and performance metrics.
19. **Pluggable calving ledger adapters** — each farm's ledger format is parsed by a dedicated `BaseAdapter` subclass. Farm-specific column names, date formats, language of outcome values, and derivation rules are fully isolated in the adapter. The orchestrator (`calving_ledger_ingest.py`) only calls `parse()`. Adding a new farm = one new file in `adapters/`, zero changes elsewhere.
20. **Calving features split from ground truth** — `calving_ledger` holds only the label (outcome + identity + datetime). `calving_features` holds all model input features keyed on `event_id`. The two tables evolve independently: new farms can introduce new feature columns via auto-migration without touching existing rows or code.
21. **Boundary rendezvous instead of a batch cross-camera pass** — processing is strictly serial but not time-ordered (a batch might process camera 33's whole day before camera 26 even starts, and a camera's feed can be entirely missing for a period). Rather than waiting for all three cameras to finish a shared time window, `cross_camera.py` stages qualifying boundary-zone tracks in `boundary_observations` and triggers a match the moment a partner observation shows up, however much later that is. A pending observation is only finalized as unmatched once the partner camera has an *actually-processed* session that fully covers it and still found nothing — proof of absence, not a timeout guess.
22. **No "keep the better view" rule for same-slot boundary overlap** — considered and dropped. The idea: when two cameras see the same cow in the same posture/facing slot at the same moment, keep only the higher-quality view instead of blending both into the gallery. It doesn't fit how the gallery is built. `build_slot_embeds` averages every confident frame of a cow in a slot across the **whole session**, and `PoseGallery.update()` runs once per (cow, slot) per session — so the shared-zone moment is only a few seconds inside an average of minutes to hours of frames. Skipping the "worse" update would discard that camera's entire session of frames for the slot, not just the overlap. A frame-level version (drop only the overlapping frames) is possible, but serial processing means it only works one way: the later session can hold back its own frames, and while the contribution ledger (26) can now remove an earlier session's contribution exactly, it does so per slot per session, not per overlapping frame. The effect being corrected — a few seconds counted twice — is too small to justify that.
23. **session_id = filename stem, camera name swapped for an ASCII code** — built in exactly one place, `make_session_id()` in `track_and_dump.py` (which `display_tracks.py` imports). `רפת 33_6_S20260616100001_E20260616110000.mp4` → `cam33_6_S20260616100001_E20260616110000`. One id per file, and the same id every time that file is processed, so re-running a video replaces its own rows and two files can never collide. ASCII with no spaces, so `--session $SES` works without quoting and nothing displays right-to-left. Camera names and codes live in `params.yaml` → `cameras` (one list, shared with reconcile and cross_camera). An unrecognized camera still gets a unique id — unsafe characters are replaced and a short hash of the original name is appended — plus a warning to add it to the map. Replaced the old `<camera_id>_<start time>` format, which dropped the segment number, needed shell quoting, and fell back to `<camera>_unknown` for any filename without a timestamp — giving every such video from one camera the same id, so processing the second deleted the first one's tracks. session_id is an opaque key: nothing parses it, use `video_sessions.camera_id` / `start_dt` for camera and time.
24. **Two config files, strict, no code defaults** — `params.yaml` (what is computed) and `cli.yaml` (how it runs / QA output), loaded by `config.py` into frozen typed objects; unknown or missing keys are errors. One value per concept: e.g. a single `cosine_resolver.threshold` used by both the Cosine Resolver and Boundary Rendezvous, a single `cameras` list. Structural constants that stored data depends on stay fixed in `schema.py`. Safety switches (`--dry_run`, `--bypass_upload_check`) stay one-shot flags so they can't be left on in a file. Each session keeps a copy of the params it ran with, and `processing_log.csv` records the hash.
25. **Day/night = the camera's mode, per frame, from the pixels** — replaced the clock rule (`session.night_*`), which labelled a whole session at once and drifts with the season (sunset moves by ~3 h between June and December). The cameras switch to grayscale themselves, so the pixels are ground truth: track_and_dump.py labels every frame (colour-pixel fraction + debounce) and stores it per row in `raw_tracks.is_night`. Everything downstream routes per row — Gallery Builder, Cosine Resolver, the pose-gallery update, backprop — so a video that switches mid-way is split correctly instead of being shoved into one modality. Per-row rather than per-session also means a dusk-crossing track whose identity is confirmed in daylight populates that cow's night gallery for free. A re-run purges the session's entries from **both** temp galleries first, so a session whose labels changed doesn't leave stale entries in the other modality's file. The clock rule survives only as a fallback for rows tracked before this existed.
26. **Galleries are rebuilt from a contribution ledger, not accumulated by EMA** — the EMA could neither be re-run safely (each run applied its update again) nor corrected (a wrong match stayed blended in forever). Each session's contribution is a row in `gallery_contributions`; the vector is a decayed, evidence-weighted mean of the rows, recomputed on change. A re-run replaces all of its session's rows (including contributions it no longer makes), a per-cow drift gate holds sudden jumps for review, human decisions survive re-runs, and removal is exact. Scoped to real ids: synthetic ids and the TempPoseGallery are short-lived scratch space and keep the EMA.
27. **Robust track mean + ID-switch flag, review only** — a track's mean embedding drops outlier frames (robust z-score on cosine to the mean, capped) everywhere embeddings are pooled. Every track's frames are also tested for the signature of a tracker ID switch — two clearly different groups, one before a single frame and the other after it — and flagged in `id_switch_flags`. Requiring the before/after split is what separates a switch from one cow whose two sides look different (those groups alternate). Flagged tracks are not split or unassigned automatically: a wrong split would corrupt two cows' histories, so a human decides, starting from `switch_frame`.
28. **Identity record per session, replaced on every run** — `known_temp_ids` was an append-only JSON list per cow, so a re-run that changed a temp_id's id left the old one behind, and readers got whichever entry they scanned first. `session_assignments` is a table keyed by (session, raw temp_id, writer) that each run rewrites wholesale, including its links into other sessions. `match_method` is deliberately the opposite — a monotonic summary ("best evidence ever seen"); the current truth for any session is in the table.
29. **Cosine ids are gated before they teach the gallery, not before they are assigned** — an appearance match that is barely above the threshold, or nearly as close to another cow, would otherwise feed the gallery that produced it and pull it toward the wrong cow. The gate sits at the Gallery commit, so it covers flat, pose-slot and temp-gallery-inherited matches alike, and it scores against each cow's vector without this session's earlier runs (a re-run can't vouch for itself). Kept as a gate rather than `source_weights.cosine: 0` so clear cosine matches still enrich galleries across sessions; setting the weight to 0 remains a config-only switch.
30. **Limb-extension as a posture fallback, not a competitor to aspect ratio** — bbox AR stays the primary posture signal; a new per-leg geometric check (shoulder/hip→hoof pixel distance ÷ a body-scale reference, using the 26-kp scheme's named joints) only activates for frames AR already calls `UNCERTAIN`, and only when at least one leg's keypoints clear a confidence floor — frames with all four legs too occluded to measure stay `UNCERTAIN` rather than guessing. The reference is withers↔sacrum spine length when confidently visible, falling back to the bbox diagonal when it isn't — spine keypoints are exactly the ones most likely low-confidence while the cow is actually lying, so the fallback covers the cases the signal is most needed for. Spine- and bbox-normalized ratios are on different scales and use separate threshold pairs (`*_spine` / `*_bbox`), never compared against one shared number. Confidence for limb-resolved frames is deliberately scaled down (`limb_resolved_conf_scale`) relative to a clean AR call either way. All four thresholds are unvalidated placeholders pending labeled data (see Calibration); the bbox pair is a rougher guess than the spine pair, having no direct anatomical precedent to reason from.
31. **Frozen embedder projection** — Embedder128's 576→128 linear layer is untrained, and was re-drawn at random by `nn.Linear` every time `track_and_dump.py` started, so embeddings from different runs lived in different coordinate systems and cosine between them was meaningless (within one run they were consistent, which is why it went unnoticed). It is now generated once under a fixed seed (`embedder_proj.py`), stored as a small `.npz` in git, loaded on every run, and its content hash is stored per session. Option chosen over storing the raw 576-d backbone features (which would allow training a real re-ID head later without re-tracking, at ~150 GB more Drive): simplest change, storage unchanged; improving the embedder later means re-tracking.
32. **One DB per video during tracking** — at 860 camera-hours the canonical DB would reach ~20 GB and be pulled and pushed whole for every video, and two processes could never share it. In `db_mode: session` each video writes `outputs/<sid>/tracks.db`; the canonical DB is untouched during Phase 1. Identity (Phase 2) is redesigned as a global step over all sessions' tracklets rather than a per-video, order-dependent reconcile, so `raw_tracks` need never be merged into one file.

---

## Storage Architecture

### Decision: SQLite + Parquet + Google Drive

**Database engine:** SQLite for all structured tables. Zero infrastructure, full SQL, pandas-native.  
**Array storage:** Parquet files (pyarrow) for embed[128], kps[26×3], kps_kconf[26] — one file pair per session. SQLite stores integer row pointers, never raw blobs.  
**Cloud storage:** Google Drive via rclone (`thesis_google_drive` remote). drive_manager.py handles all sync.  
**Raw video:** Local disk only — not synced. Re-processable from source.

### Storage budget (per hour of video processed)
| Artifact | Size/hour |
|---|---|
| Parquet embeds (embed[128] float32, Snappy) | ~180 MB |
| Parquet keypoints (kps[26×3] + kps_kconf) | ~110 MB *(scaled from the old 19-kp ~80 MB by array width; not re-measured against real 26-kp output yet)* |
| resolved_cow_timeline (scalar features) | ~20 MB |
| SQLite DB (all structured tables) | negligible |
| reid_gallery .npy flat (total, not per hour) | ~1 MB |
| reid_gallery .npy pose-conditioned (total, not per hour) | ~8 MB |
| **Total processed output per hour** | **~280 MB** |

### Directory layout
```
~/thesis_workspace/vcf-ctp/
  models/                                   # local model weights (params.yaml models:)
  scripts/
    config.py                               # loader for config/*.yaml — import in all scripts
    config/
      params.yaml                           # algorithm / pipeline settings
      cli.yaml                              # run behaviour, QA output, storage
      bytetrack.yaml                        # ultralytics tracker configs
      botsort.yaml
    drive_manager.py                        # Drive I/O layer — import in all scripts
    reconcile.py
    kinetic_match.py                        # Kinetic Matcher — shared by reconcile.py and match_identity.py
    tracklet_stitch.py                      # Tracklet Stitching — called by reconcile.py
    appearance_quality.py                   # per-frame appearance weight + robust mean / ID-switch check
    gallery_ledger.py                       # gallery contribution ledger + review CLI — reconcile, extractor
    pipeline_check.py                       # debugging + calibration + review queue (read-only)
    identity_record.py                      # session_assignments + match_method — reconcile, display_tracks, assign_identity
    cross_camera.py                         # Boundary Rendezvous — called by reconcile.py, not standalone
    track_and_dump.py
    display_tracks.py
    match_identity.py
    assign_identity.py
    calving_ledger_ingest.py                # ledger ingestion orchestrator
    adapters/
      __init__.py
      base_adapter.py                       # abstract base — farm adapter contract
      gazit_adapter.py                      # Gazit farm parsing logic
    vision_features/
      __init__.py
      schema.py
      extractor.py
      features/
        __init__.py
        posture.py
        facing.py
      gallery/
        __init__.py
        pose_conditioned.py
  data/                                     # LOCAL write buffer (drive_manager managed)
    calving_project.db                      # pulled from Drive before each batch
    outputs/<session_id>/                   # deleted by batch_runner.py once verified on Drive
      tracks.db                             # db_mode session: this video's raw_tracks + video_sessions row
      embeds_part*.parquet
      kps_part*.parquet
      run_info.json                         # models + hashes, params hash, versions, counts
      crops/                                # optional — local only if crops_local
      qa_masks/                             # optional — only if save_masks; QA/visualization
        masks_part*.parquet                 #   only, NEVER uploaded to Drive, read by display_tracks.py draw_masks
    reid_gallery/                           # pulled from Drive before reconcile
    collar_data/                            # per-day Parquet caches of collar CSVs: <csv stem>/<YYYY-MM-DD>.parquet
  .buffer/                                  # LOCAL only — never uploaded
    db_sync_status.json                     # dirty flag for DB
    parquet_sync_status.json                # dirty flag for parquet files
    gallery_sync_status.json                # dirty flag for gallery files
    upload_log_staging.csv                  # append-only; flushed to Drive at end of batch
    _batch_log_staging.csv                  # processing_log rows staged locally
    upload_failures.log                     # failure log
    bypass_warnings.log                     # log of --bypass_upload_check usages
    pending/                                # buffered failed uploads
      <timestamp>_<filename>               # copy of file to retry
      <timestamp>_<filename>.meta.json     # dest, caller, attempt count, error

thesis_google_drive:vcf_ctp_data/           # Google Drive (source of truth)
  calving_project.db
  outputs/<session_id>/
    tracks.db                               # db_mode session: this video's raw_tracks + video_sessions row
    embeds_part*.parquet
    kps_part*.parquet
    run_info.json                           # models + hashes (incl. embedder projection), versions, counts
    track_log.txt                           # the tracking log (batch_runner.py)
    params_track.yaml                       # params used by track_and_dump.py
    params_reconcile.yaml                   # params used by the latest reconcile run
    crops/                                  # uploaded unless crops_local
    # qa_masks/ is intentionally NEVER here — local-only QA artifact, see track_and_dump.py
  reid_gallery/
    gallery_day.npy
    gallery_night.npy
    gallery_pose_day.npy
    gallery_pose_night.npy
    temp_gallery_pose_day.npy
    temp_gallery_pose_night.npy
    synthetic_id_counter.npy
  raw_data/collar_data/                     # storage.collar_folder — farm export names kept
    kinetic_data_<farm>_<YYYYMMDD>_<HHMM>-<HHMM>.csv
    behavior_data_<farm>_<YYYYMMDD>_<YYYYMMDD>.csv
  models/
    cow_detector/best.pt
    cow_pose/best.pt
  upload_log.csv                            # permanent audit trail of all uploads
  processing_log.csv                        # one row per processed video (batch log)

raw_data/videos/                            # LOCAL ONLY — never synced
```


---

## Milestone Schedule
| Milestone | Target | Status |
|---|---|---|
| Pose Estimation | March 29, 2026 | ✓ Done |
| Sensor Pipeline | April 12, 2026 | ✓ Done |
| Re-Identification Module | May 3, 2026 | ✓ Done |
| Vision Feature Extraction | May 29, 2026 | ✓ Done |
| Database pipeline + cloud storage | June 5, 2026 | ✓ Done |
| Calving Ledger Ingestion | June 14, 2026 | ✓ Done |
| Working Pipeline | June 20, 2026 | — |
| Temporal Prediction Model | July 26, 2026 | — |
| Model Retraining and Fine-tuning | August 30, 2026 | — |
| Empirical Evaluation | September 30, 2026 | — |
| Research Paper | October 30, 2026 | — |
| Thesis Document | November 30, 2026 | — |

---

## ToDo
- [ ] **Batch Phase 1** — track all 17 Drive zips (~382 GB, ~860 camera-hours) with `batch_runner.py`, plus re-track the 5 sessions tracked before the projection was frozen (June 17 ×3 via `--local-videos`, July 21 ×2 come with their zip).
- [ ] **Phase 2 — global identity (identity module)**, replaces reconcile's per-session flow, cosine resolver, temp galleries, synthetic ids and duplicate resolver. Needs collar data for the tracked dates (none on Drive yet for 30 Jun – 1 Jul).
  - [x] Per-session summary — `summarize_session.py` (per raw `temp_id`, no identity decisions), run by `batch_runner.py` before local outputs are deleted, `--from-drive` for sessions already tracked
  - [x] `solve_identities.py` part 1 — stitching (short + still), noise filter, duplicates, constraint statistics; run folders with decision tables and `run.json`
  - [x] `solve_identities.py` part 2 — hand-label, appearance and collar anchors, spread both ways in time under the constraints, collar check of joined stretches; held-out hand labels by track or by cow
  - [x] Pen filter — exclusion zones per camera and a minimum box size, before stitching (`pen_filter:`)
  - [ ] `heal_switches.py` — proof of concept written, tested on artificial swaps; check on 12 Jul sessions against the hand labels, then decide whether the solve uses it
  - [ ] Collar rounds on real collar data (12 Jul): keep them if they confirm or name stretches, else `collar.stretch_rounds: 0`
  - [x] Stitching error rate — measured from the hand labels in `identity_metrics.py` (replaces checking `audit_stitches.csv` by eye)
  - [x] `build_cow_timeline.py` — cow × window timeline with `modality_mask` for the model (feature registry; vision features from the summaries only — keypoint geometry would need new summaries)
  - [x] `identity_metrics.py` — held-out test, link error rates, what-if settings, thesis figures
  - [ ] Calving-type model: code written and tested on made-up data (`scripts/model/`); run on the real windows, then again after the solve runs on all July days
  - [x] `pipeline_metrics.py` — thesis figures and tables on every pipeline stage
  - [ ] Fix the clock of videos holding fewer frames than their named span (camera 38, up to 99 min)
  - [x] `display_tracks.py` reads per-session `tracks.db`; [ ] `assign_identity.py`, `pipeline_check.py` still read the canonical DB
- [ ] Scale the frame-count thresholds for `sampling.save_every: 3` (`noise_filter.min_detections`, `gallery.min_embeds`, `cosine_resolver.min_embeds`, `vision.min_slot_frames`, `robust_mean.min_frames_for_trim`, `id_switch.min_frames`, `timeline.embed_mean_min_frames`) — still their save_every-1 values, so each now requires 3× the time; `pipeline_check selfcheck` prints them in seconds. Or convert them to seconds in params so they follow save_every.

  - [ ] Calibrate `appearance_quality.min_px` / `full_px` once embeddings are available: per-frame agreement with its track's mean vs box size, per camera. 24 / 96 are provisional (June 16 boxes: median ~40 px).
- [x] Gate cosine matches before they update a gallery — `gallery.cosine_gate` (Key Design Decision 29)
  - [ ] Calibrate `threshold_margin` / `second_best_margin`: on kinetically confirmed tracks, compare the margin a cosine query would have had for right vs. wrong cows
- [ ] Move from strict hierarchical override to a fused confidence score once ≥3–4 matching signals exist, keeping manual as a hard override.
- [ ] Configurable ID-matching hierarchy (e.g. manual > kinetic = cosine > ocr) with tie-break rules.
  - [ ] Calibrate `gallery.contribution.drift_gate_cosine` on the stored `drift` of kinetic contributions; consider a per-cow adaptive threshold (from each cow's own drift history) instead of one global value
- [x] Robust session mean + ID-switch flag — `appearance_quality.robust_mean` / `id_switch`, flags in `id_switch_flags` (Key Design Decision 27)
  - [ ] Calibrate `id_switch.min_gap` / `max_interleave_frac` on real switches
---
- [ ] retrain pose estimator — **in progress**, new 26-kp scheme (`cow-pose-estimation-2` v2, Roboflow, Nov 2026; see Pose Keypoint Index Map). Masked vs. raw crops as training input still undecided (masked-crop training would be an out-of-distribution shift for the current pose model).
  - [ ] Training run in progress (YOLOv8n-pose, backbone-transfer from COCO-pretrained weights); first attempt OOM-killed by WSL2 at epoch 4, resumed with lower `--workers`/`--batch`.
  - [ ] Validate the trained model (pose mAP, qualitative spot-check) before pointing `params.yaml` → `models.pose` at it — the old 19-kp model stays in production until then.
  - [ ] Calibrate the new limb-extension thresholds and re-validate `vision.posture` / `vision.facing` against the new scheme — see Calibration.
  - [ ] Old sessions' 19-wide `kps.parquet` files are not migrated; still no versioning strategy for mixed-width historical data once the new model goes live.
- [ ] Cross-check a Boundary Rendezvous pairing against independent identity claims already on record elsewhere (non-adjacent-camera conflict case) — explicitly deferred, not yet designed
- [ ] decide what to do with clumping — **blocked on evaluation**, see below
---
- [x] **convert yolo detector with yolo segmentor**
  - [ ] **No dedicated held-out clumped/touching-cow eval set was built** (explicit decision, not an oversight) — the standard random `test` split (~86 images) is the only current signal on clumping performance, and it may under-represent clumped frames since they're rare in the data. **Clumping-fix quality is therefore still unverified** — this is the open item blocking "decide what to do with clumping" above
  - [ ] Tracker mask-IoU — still box-IoU only (ByteTrack/BoT-SORT default); only worth escalating if ID-switch rate is still bad after the segmentation swap, per original plan
  - [ ] Coat-pattern fingerprinting
# RESUME_SCRIPT_DESIGN.md

Design notes for `resume_full_yolo_dataset.py`, the resume-safe companion to
`create_full_yolo_dataset.py`.

## What this script does

It finishes the interrupted full YOLO dataset extraction for the train and val
splits only, reusing output already on disk whenever that output verifies, and
regenerating only what is missing or invalid. It never reads
`synthetic_test_videos.csv`, never touches the 331 test videos, never modifies
`create_full_yolo_dataset.py`, the archive, the split CSVs, or the pilot
dataset, and it never starts training.

## Preserved extraction logic

The following are reproduced verbatim from the verified original script:

- `FRAME_STEP = 10` sampling over `data['base'][::FRAME_STEP]`.
- Frame alignment: `video_frame = json_iteration - annotations_start_offset`,
  keeping only frames in `[0, no_frames)`.
- Annotation lookup by video basename against the ZIP's
  `synthetic_videos/annotations/**.json` index (same basename mapping and the
  same `'synthetic_videos/annotations' in name and name.endswith('.json')`
  filters). A gzip-decompression fallback covers `.json.gz` payloads.
- Class mapping derived from `annotation_classes.yaml` in archive order,
  restricted to the five vehicle classes Car, Truck, Bus, Motorcycle, Van
  (original tags 14, 15, 16, 18, 29), excluding Pedestrian (12) and Bicycle
  (19). The derived mapping is compared against a snapshot stored in the
  progress file; any drift aborts the run.
- Bounding box validation (degenerate and out-of-frame rejection) and YOLO
  conversion to `class_id cx cy w h`, normalized by CSV width/height, with the
  same `%.6f` formatting. Frames with no remaining labels are still written
  with an empty label file (negative samples).
- Output naming: `images/{split}/{video}_frame{idx:06d}.jpg` and matching
  `labels/{split}/....txt`; per-video temp MP4 written as `temp_{video}` inside
  the output directory.

## Recovery model

Persistent state lives in `full_yolo_dataset/resume_progress.json` plus one
small JSON shard per finished video under
`full_yolo_dataset/resume_progress_shards/{split}/{video}.json`.

- The index file stores the frame step, an archive fingerprint, the class
  mapping snapshot, and the completed-video lists per split. Shards store each
  video's status, the sampled frame indices that were verified written, frames
  whose decode failed (recorded so a video cannot block resume forever),
  object/class statistics, and that video's `frame_source_mapping.csv` rows.
- A video is marked `completed` only after every expected sampled frame either
  has a verified image+label pair on disk or was recorded unreadable, and the
  label of every written pair parses as valid YOLO (5 fields, class id 0-4,
  normalized values in range). "Some images exist" is never sufficient.
- On every start, completed videos are re-verified (annotation re-read, frame
  coverage recomputed, every recorded pair rechecked). Any failure demotes the
  video to pending and only that video's outputs are regenerated.
- Terminal skips mirror the original behavior for videos with no annotation or
  an undecodable MP4; they are recorded once so they are not retried forever.
  Partial files from earlier runs are preserved untouched and listed in the
  shard as `partial_frames` for the audit trail.
- Progress (shard + index + mapping rows) is committed after every single
  completed video, with atomic `temp -> os.replace` writes and `fsync`, so an
  interruption at any point loses at most the video in flight.

## Reuse vs regeneration

For each pending video, the script recomputes its expected frame set from the
annotation JSON, then classifies each expected frame's image/label pair:

- Valid pair: adopted as-is (no overwrite), counted in statistics and mapping.
- Missing or invalid pair: regenerated. The video's MP4 is extracted to
  `temp_{video}` exactly once, the missing frames are decoded and written, each
  `cv2.imwrite` return value is checked (a `False` return raises and leaves the
  video pending), labels are rewritten, and each fresh pair is re-verified
  before the video is committed.

This means the ~20k existing train images are validated and reused frame by
frame; only incomplete or damaged videos trigger decoding work.

## Incremental mapping CSV

`full_yolo_dataset/frame_source_mapping.csv` is appended (header created on
first write, file flushed and fsynced) immediately after each completed video,
with the original column set. Rows for a video being regenerated are first
removed via one atomic rewrite, so no duplicates or stale rows survive. If the
CSV is ever missing or its header is wrong, `--rebuild-mapping` regenerates it
entirely from the shards. `data.yaml`, `class_mapping.json`, and
`audit_report.md` are rewritten idempotently after each batch, so they exist and
stay current even after an abrupt stop.

## Hygiene guards

- A recent-activity guard refuses to start (without `--force`) when any output
  file or leftover `temp_*.mp4` changed within the last 10 minutes
  (`--recent-activity-minutes`), which detects a concurrently running
  extraction before any file is touched.
- Leftover `temp_*.mp4` files are swept at startup (with try/finally removal
  around every video decode as well).
- The synthetic test split is excluded at the argparse level; there is no code
  path that reads it.

## Usage

```powershell
# 1. Report only: what is complete, what would be regenerated, leftovers,
#    and whether another extraction appears active. Writes nothing.
.\venv\Scripts\python.exe resume_full_yolo_dataset.py --dry-run
.\venv\Scripts\python.exe resume_full_yolo_dataset.py --dry-run --split val

# 2. Resume training extraction in small batches (train first).
.\venv\Scripts\python.exe resume_full_yolo_dataset.py --split train --batch-size 5

# Optional caps / stricter verification:
.\venv\Scripts\python.exe resume_full_yolo_dataset.py --split train --batch-size 10 --max-videos 50
.\venv\Scripts\python.exe resume_full_yolo_dataset.py --split train --deep-verify

# 3. After train finishes, process validation separately.
.\venv\Scripts\python.exe resume_full_yolo_dataset.py --split val --batch-size 5

# 4. Optional: rebuild the mapping CSV from progress shards.
.\venv\Scripts\python.exe resume_full_yolo_dataset.py --rebuild-mapping
```

Rerunning the same command at any time is safe and cheap: completed videos are
skipped after verification, and work continues from the first pending video.

## Operational note

At design time the original `create_full_yolo_dataset.py` was still running
(python.exe with that command line, growing `images/train` counts and rotating
`temp_*.mp4` leftovers), and `labels/train` held a few more files than
`images/train`, which is consistent with an interrupted double run leaving
stray label files. Stop or finish the original run before starting the resume
script; the activity guard will also block a premature start. The resume pass
adopts valid existing pairs and rewrites only invalid or missing ones, so stray
or partial files are reconciled video by video.

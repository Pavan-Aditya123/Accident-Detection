#!/usr/bin/env python3
"""
Resume-safe continuation of the full YOLO dataset extraction.

Companion to create_full_yolo_dataset.py. It reproduces that script's verified
annotation parsing, frame alignment, class mapping, and FRAME_STEP=10 sampling
exactly, and adds:

  * video-level resume backed by a persistent progress JSON plus per-video shards
  * completion marked only after every expected sampled frame of a video has a
    verified image/label pair on disk (or was recorded as unreadable)
  * incomplete videos are regenerated video-by-video; outputs of verified
    completed videos are preserved untouched
  * incremental frame_source_mapping.csv appends (fsynced per completed video)
  * batch processing with a configurable batch size; train first, val separate
  * the synthetic test split is never read or extracted
  * try/finally temp-file cleanup and cv2.imwrite return-value checking
  * a dry-run mode that reports planned work without changing anything

The original script, the archive, the split CSVs, and the pilot dataset are
opened read-only (or not at all) and are never modified. No training is started.

Usage examples:
    python resume_full_yolo_dataset.py --dry-run
    python resume_full_yolo_dataset.py --split train --batch-size 5
    python resume_full_yolo_dataset.py --split val --batch-size 5
    python resume_full_yolo_dataset.py --rebuild-mapping
"""

import argparse
import csv
import gzip
import io
import json
import os
import sys
import time
import traceback
import zipfile
from collections import defaultdict

try:
    import cv2
except ImportError as exc:  # pragma: no cover
    sys.exit(f'ERROR: cv2 is required: {exc}')

try:
    import yaml
except ImportError as exc:  # pragma: no cover
    sys.exit(f'ERROR: yaml is required: {exc}')

# ---------------------------------------------------------------------------
# Configuration (mirrors create_full_yolo_dataset.py)
# ---------------------------------------------------------------------------

ZIP_PATH = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip'
FULL_OUTPUT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\full_yolo_dataset'
SPLITS_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\dataset_splits'
FRAME_STEP = 10  # Sample every 10th frame (same as pilot and original script)

PROGRESS_FILE = os.path.join(FULL_OUTPUT_DIR, 'resume_progress.json')
PROGRESS_SHARD_DIR = os.path.join(FULL_OUTPUT_DIR, 'resume_progress_shards')
MAPPING_CSV = os.path.join(FULL_OUTPUT_DIR, 'frame_source_mapping.csv')
DATA_YAML = os.path.join(FULL_OUTPUT_DIR, 'data.yaml')
CLASS_MAPPING_JSON = os.path.join(FULL_OUTPUT_DIR, 'class_mapping.json')
AUDIT_REPORT = os.path.join(FULL_OUTPUT_DIR, 'audit_report.md')

MAPPING_FIELDNAMES = [
    'frame_filename', 'source_video', 'video_frame_idx',
    'json_iteration', 'split', 'num_objects',
]

# CORRECTED class mapping based on annotation_classes.yaml
# 14: Car, 15: Truck, 16: Bus, 18: Motorcycle, 29: Van
ROAD_USER_CLASSES = {
    14: 'Car',
    15: 'Truck',
    16: 'Bus',
    18: 'Motorcycle',
    29: 'Van',
}

# Classes to exclude
# 12: Pedestrian, 19: Bicycle
EXCLUDED_CLASSES = {
    12: 'Pedestrian',
    19: 'Bicycle',
}

# Terminal statuses: recorded in progress so a video is never retried forever.
STATUS_COMPLETED = 'completed'
STATUS_NO_ANNOTATION = 'skipped_no_annotation'
STATUS_CORRUPT_VIDEO = 'skipped_corrupt_video'
TERMINAL_STATUSES = {STATUS_NO_ANNOTATION, STATUS_CORRUPT_VIDEO}

EXPECTED_SPLIT_COUNTS = {'train': 1548, 'val': 332}

# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def atomic_write_text(path, text):
    tmp = path + '.tmp_write'
    with open(tmp, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    tmp = path + '.tmp_write'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def safe_unlink(path):
    try:
        if os.path.exists(path):
            os.remove(path)
    except OSError as exc:
        print(f'    WARNING: could not remove temp file {path}: {exc}')


def shard_path(split, video_name):
    return os.path.join(PROGRESS_SHARD_DIR, split, video_name + '.json')


def read_split_csv(split):
    path = os.path.join(SPLITS_DIR, f'{split}_videos.csv')
    with open(path, 'r', encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    expected = EXPECTED_SPLIT_COUNTS.get(split)
    if expected is not None and len(rows) != expected:
        print(f'WARNING: {path} has {len(rows)} rows, expected {expected}.')
    return rows


# ---------------------------------------------------------------------------
# Progress state
# ---------------------------------------------------------------------------


def new_progress(zip_stat):
    return {
        'version': 1,
        'frame_step': FRAME_STEP,
        'zip_path': ZIP_PATH,
        'zip_size': zip_stat.st_size,
        'zip_mtime': zip_stat.st_mtime,
        'class_mapping': None,  # filled after derivation from the archive
        'splits': {
            'train': {'completed_keys': []},
            'val': {'completed_keys': []},
        },
    }


def load_progress():
    if not os.path.exists(PROGRESS_FILE):
        return None
    try:
        with open(PROGRESS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (OSError, ValueError) as exc:
        print(f'ERROR: progress file {PROGRESS_FILE} is unreadable ({exc}).')
        print('       Review resume_progress_shards/ before deleting or renaming it.')
        return None


def load_shards(progress):
    shards = {}
    for split in ('train', 'val'):
        for key in progress['splits'][split]['completed_keys']:
            path = shard_path(split, key)
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    shards[(split, key)] = json.load(f)
            except (OSError, ValueError) as exc:
                print(f'WARNING: missing/unreadable progress shard {path} ({exc}); '
                      f'{split} video {key} will be reprocessed.')
    return shards


def save_progress(progress):
    os.makedirs(os.path.dirname(PROGRESS_FILE), exist_ok=True)
    atomic_write_json(PROGRESS_FILE, progress)


def save_shard(split, video_name, record):
    path = shard_path(split, video_name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    atomic_write_json(path, record)


# ---------------------------------------------------------------------------
# Class mapping and annotation index (logic preserved from original script)
# ---------------------------------------------------------------------------


def derive_class_mapping(zf):
    with zf.open('annotation_classes.yaml') as f:
        classes_yaml = yaml.safe_load(f.read().decode('utf-8'))

    original_to_yolo = {}
    yolo_to_original = {}
    yolo_to_name = {}

    yolo_id = 0
    for original_id, class_name in classes_yaml['names'].items():
        original_id = int(original_id)
        if original_id in ROAD_USER_CLASSES:
            original_to_yolo[original_id] = yolo_id
            yolo_to_original[yolo_id] = original_id
            yolo_to_name[yolo_id] = ROAD_USER_CLASSES[original_id]
            yolo_id += 1

    if sorted(yolo_to_name.values()) != sorted(ROAD_USER_CLASSES.values()):
        sys.exit('ERROR: derived class mapping does not match the five vehicle classes.')
    return original_to_yolo, yolo_to_original, yolo_to_name


def build_json_index(zf):
    """Same basename index the original script builds."""
    all_json_files = [n for n in zf.namelist()
                      if 'synthetic_videos/annotations' in n and n.endswith('.json')]
    actual_annotation_files = [n for n in all_json_files if n.count('/') >= 3]
    json_by_basename = {}
    for json_path in actual_annotation_files:
        basename = json_path.split('/')[-1]
        if basename in json_by_basename and \
                json_by_basename[basename] != json_path:
            print(f'WARNING: duplicate annotation basename {basename}; '
                  f'keeping the later entry {json_path}.')
        json_by_basename[basename] = json_path  # last wins, as in the original
    return json_by_basename


def read_annotation(zf, json_path):
    """Read a JSON annotation entry, tolerating gzip-compressed payloads."""
    raw = zf.read(json_path)
    try:
        return json.loads(raw.decode('utf-8'))
    except ValueError:
        return json.loads(gzip.decompress(raw).decode('utf-8'))


# ---------------------------------------------------------------------------
# Frame expectation and output verification
# ---------------------------------------------------------------------------


def frame_paths(split, video_name, video_frame_idx):
    frame_filename = f'{video_name}_frame{video_frame_idx:06d}.jpg'
    image_path = os.path.join(FULL_OUTPUT_DIR, 'images', split, frame_filename)
    label_path = os.path.join(FULL_OUTPUT_DIR, 'labels', split,
                              frame_filename.replace('.jpg', '.txt'))
    return frame_filename, image_path, label_path


def parse_label_file(label_path):
    """(ok, reason). An empty label file is valid (negative sample)."""
    try:
        with open(label_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
    except OSError as exc:
        return False, f'unreadable: {exc}'
    if not text:
        return True, ''
    for lineno, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if len(parts) != 5:
            return False, f'line {lineno}: expected 5 fields'
        try:
            cls = int(parts[0])
            values = [float(v) for v in parts[1:]]
        except ValueError:
            return False, f'line {lineno}: non-numeric field'
        if cls < 0 or cls > 4:
            return False, f'line {lineno}: class id {cls} out of range'
        for v in values:
            if not (0.0 <= v <= 1.0 + 1e-6):
                return False, f'line {lineno}: normalized value out of range'
    return True, ''


def verify_pair(image_path, label_path, deep_verify=False):
    """Validate one sampled frame's image/label pair without writing anything."""
    if not os.path.isfile(image_path):
        return False, 'missing image'
    if not os.path.isfile(label_path):
        return False, 'missing label'
    try:
        if os.path.getsize(image_path) == 0:
            return False, 'empty image file'
    except OSError as exc:
        return False, f'image stat failed: {exc}'
    if deep_verify:
        if cv2.imread(image_path) is None:
            return False, 'image not decodable'
    ok, reason = parse_label_file(label_path)
    if not ok:
        return False, f'label invalid ({reason})'
    return True, ''


def sampled_frames(data, offset, total_frames):
    """Return [(json_iteration, video_frame_idx, iter_data), ...] exactly as
    the original script iterates: data['base'][::FRAME_STEP] with the alignment
    formula video_frame = json_iteration - annotations_start_offset."""
    pairs = []
    if 'base' in data:
        for iter_data in data['base'][::FRAME_STEP]:
            iter_num = iter_data.get('iteration', 0)
            video_frame_idx = iter_num - offset
            if video_frame_idx < 0 or video_frame_idx >= total_frames:
                continue
            pairs.append((iter_num, video_frame_idx, iter_data))
    return pairs


def verify_completed_video(split, record, expected_pairs, deep_verify=False):
    """A recorded-complete video stays complete only if outputs still verify."""
    if record.get('frame_step') != FRAME_STEP:
        return False, 'recorded with a different FRAME_STEP'
    expected_idx = {idx for _, idx, _ in expected_pairs}
    covered = set(record.get('written_frames', []))
    covered.update(record.get('unreadable_frames', []))
    if not expected_idx.issubset(covered):
        return False, 'expected frame set no longer covered by record'
    for idx in record.get('written_frames', []):
        _, image_path, label_path = frame_paths(split, record['source_video'], idx)
        ok, reason = verify_pair(image_path, label_path, deep_verify)
        if not ok:
            return False, f'frame {idx}: {reason}'
    return True, ''


# ---------------------------------------------------------------------------
# YOLO label conversion (identical rules to the original script)
# ---------------------------------------------------------------------------


def convert_objects_to_yolo(objects, video_width, video_height,
                            original_to_yolo, yolo_to_name, counters):
    yolo_labels = []
    if video_width <= 0 or video_height <= 0:
        return yolo_labels
    for obj in objects:
        bbox = obj.get('2d_bbox', [])
        tag = obj.get('tag', None)

        if tag is None:
            continue

        if tag in EXCLUDED_CLASSES:
            counters['excluded_objects'] += 1
            counters['excluded_class_distribution'][EXCLUDED_CLASSES[tag]] += 1
            continue

        if tag not in original_to_yolo:
            continue

        if len(bbox) == 2 and all(isinstance(p, list) for p in bbox):
            x1, y1 = bbox[0]
            x2, y2 = bbox[1]

            if x1 >= x2 or y1 >= y2:
                counters['rejected_boxes'] += 1
                continue

            if x1 < 0 or y1 < 0 or x2 > video_width or y2 > video_height:
                counters['rejected_boxes'] += 1
                continue

            center_x = (x1 + x2) / 2 / video_width
            center_y = (y1 + y2) / 2 / video_height
            width = (x2 - x1) / video_width
            height = (y2 - y1) / video_height

            yolo_class_id = original_to_yolo[tag]
            yolo_labels.append(
                f'{yolo_class_id} {center_x:.6f} {center_y:.6f} '
                f'{width:.6f} {height:.6f}'
            )
            counters['class_distribution'][yolo_to_name[yolo_class_id]] += 1
    return yolo_labels


# ---------------------------------------------------------------------------
# Mapping CSV (incremental)
# ---------------------------------------------------------------------------


class MappingStore:
    """Incremental frame_source_mapping.csv writer.

    Rows are appended and fsynced after every completed video, so an
    interruption never loses completed mappings. Stale rows belonging to a
    video being regenerated are removed with one atomic rewrite; the in-memory
    buffer keeps that rewrite consistent with everything appended so far.
    """

    def __init__(self, path):
        self.path = path
        self.rows = []
        self.on_disk_sources = set()
        self.on_disk_filenames = set()

    def load(self):
        if not os.path.exists(self.path):
            return
        try:
            with open(self.path, 'r', encoding='utf-8', newline='') as f:
                reader = csv.DictReader(f)
                if reader.fieldnames != MAPPING_FIELDNAMES:
                    print(f'WARNING: {self.path} has an unexpected header; '
                          f'rows will be rebuilt from progress shards.')
                    return
                self.rows = [row for row in reader if row.get('frame_filename')]
        except (OSError, csv.Error) as exc:
            print(f'WARNING: could not read {self.path} ({exc}); mapping '
                  f'rows will be rebuilt from progress shards.')
            return
        for row in self.rows:
            split = row.get('split')
            source = row.get('source_video')
            if split and source:
                self.on_disk_sources.add((split, source))
            if row.get('frame_filename'):
                self.on_disk_filenames.add(row['frame_filename'])

    def rewrite_from_rows(self):
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=MAPPING_FIELDNAMES)
        writer.writeheader()
        writer.writerows(self.rows)
        atomic_write_text(self.path, buf.getvalue())

    def drop_rows_for(self, split, source_video):
        before = len(self.rows)
        self.rows = [row for row in self.rows
                     if not (row.get('split') == split
                             and row.get('source_video') == source_video)]
        self.on_disk_sources.discard((split, source_video))
        if len(self.rows) != before:
            # Rows already persisted are stale for this video: full rewrite.
            self.rewrite_from_rows()

    def append_rows(self, rows):
        if not rows:
            return
        accepted = []
        for row in rows:
            filename = row['frame_filename']
            if filename in self.on_disk_filenames:
                print(f'    WARNING: mapping row for {filename} already exists; '
                      f'keeping the existing row.')
                continue
            self.on_disk_filenames.add(filename)
            self.rows.append(row)
            accepted.append(row)
        if not accepted:
            return
        header_needed = not os.path.exists(self.path)
        with open(self.path, 'a', encoding='utf-8', newline='') as f:
            if header_needed:
                csv.DictWriter(f, fieldnames=MAPPING_FIELDNAMES).writeheader()
            writer = csv.DictWriter(f, fieldnames=MAPPING_FIELDNAMES)
            for row in accepted:
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())

    def rebuild_from_shards(self, shards):
        rebuilt = []
        for (split, _key), record in sorted(shards.items()):
            rebuilt.extend(record.get('mapping_rows', []))
        self.rows = rebuilt
        self.on_disk_filenames = {row['frame_filename'] for row in rebuilt}
        self.on_disk_sources = {(row['split'], row['source_video'])
                                for row in rebuilt}
        self.rewrite_from_rows()
        print(f'Rebuilt {self.path} with {len(rebuilt)} rows.')


# ---------------------------------------------------------------------------
# Metadata outputs (idempotent, derived from progress state)
# ---------------------------------------------------------------------------


def aggregate_stats(progress, shards):
    stats = {
        'train_videos': len(progress['splits']['train']['completed_keys']),
        'val_videos': len(progress['splits']['val']['completed_keys']),
        'train_frames': 0, 'val_frames': 0,
        'train_objects': 0, 'val_objects': 0,
        'rejected_boxes': 0, 'excluded_objects': 0, 'empty_labels': 0,
        'corrupted_videos': 0,
        'class_distribution': defaultdict(int),
        'excluded_class_distribution': defaultdict(int),
        'train_skipped_no_annotation': 0, 'val_skipped_no_annotation': 0,
        'train_skipped_corrupt': 0, 'val_skipped_corrupt': 0,
    }
    for (split, _key), record in shards.items():
        prefix = 'train' if split == 'train' else 'val'
        stats[f'{prefix}_frames'] += len(record.get('written_frames', []))
        stats[f'{prefix}_objects'] += record.get('objects', 0)
        stats['rejected_boxes'] += record.get('rejected_boxes', 0)
        stats['excluded_objects'] += record.get('excluded_objects', 0)
        stats['empty_labels'] += record.get('empty_labels', 0)
        stats['corrupted_videos'] += record.get('corrupt_video', 0)
        if record.get('status') == STATUS_NO_ANNOTATION:
            stats[f'{prefix}_skipped_no_annotation'] += 1
        if record.get('status') == STATUS_CORRUPT_VIDEO:
            stats[f'{prefix}_skipped_corrupt'] += 1
        for name, count in record.get('class_distribution', {}).items():
            stats['class_distribution'][name] += count
        for name, count in record.get('excluded_class_distribution', {}).items():
            stats['excluded_class_distribution'][name] += count
    return stats


def write_metadata(progress, shards, mapping_row_count):
    mapping_snapshot = progress['class_mapping']
    yolo_to_name = {int(k): v for k, v in mapping_snapshot['yolo_to_name'].items()}
    original_to_yolo = {int(k): v for k, v in mapping_snapshot['original_to_yolo'].items()}
    stats = aggregate_stats(progress, shards)

    os.makedirs(FULL_OUTPUT_DIR, exist_ok=True)

    data_yaml = {
        'path': FULL_OUTPUT_DIR,
        'train': 'images/train',
        'val': 'images/val',
        'names': yolo_to_name,
    }
    tmp_yaml = DATA_YAML + '.tmp_write'
    with open(tmp_yaml, 'w', encoding='utf-8') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_yaml, DATA_YAML)

    class_mapping = {
        'original_to_yolo': original_to_yolo,
        'yolo_to_original': {int(k): v for k, v
                             in mapping_snapshot['yolo_to_original'].items()},
        'yolo_to_name': yolo_to_name,
        'excluded_classes': dict(EXCLUDED_CLASSES),
    }
    atomic_write_json(CLASS_MAPPING_JSON, class_mapping)

    report_lines = [
        '# Full YOLO Dataset Audit Report (resume run)',
        '',
        '## Configuration',
        f'- Source archive: {ZIP_PATH}',
        f'- Output directory: {FULL_OUTPUT_DIR}',
        f'- Frame sampling step: {FRAME_STEP}',
        f'- Progress file: {PROGRESS_FILE}',
        '',
        '## Dataset Statistics',
        f'- Train videos completed: {stats["train_videos"]}',
        f'- Val videos completed: {stats["val_videos"]}',
        f'- Train frames: {stats["train_frames"]}',
        f'- Val frames: {stats["val_frames"]}',
        f'- Train objects: {stats["train_objects"]}',
        f'- Val objects: {stats["val_objects"]}',
        f'- Rejected bounding boxes: {stats["rejected_boxes"]}',
        f'- Excluded objects (pedestrian/bicycle): {stats["excluded_objects"]}',
        f'- Empty labels: {stats["empty_labels"]}',
        f'- Corrupted videos: {stats["corrupted_videos"]}',
        f'- Train videos skipped (no annotation): {stats["train_skipped_no_annotation"]}',
        f'- Val videos skipped (no annotation): {stats["val_skipped_no_annotation"]}',
        f'- Train videos skipped (corrupt): {stats["train_skipped_corrupt"]}',
        f'- Val videos skipped (corrupt): {stats["val_skipped_corrupt"]}',
        f'- Frame source mapping rows: {mapping_row_count}',
        '',
        '## Class Distribution (included)',
    ]
    for class_name, count in sorted(stats['class_distribution'].items()):
        report_lines.append(f'- {class_name}: {count}')
    report_lines.extend(['', '## Excluded Class Distribution'])
    for class_name, count in sorted(stats['excluded_class_distribution'].items()):
        report_lines.append(f'- {class_name}: {count}')
    report_lines.extend([
        '',
        '## Class Mapping',
        f'- Original tag -> YOLO ID: {original_to_yolo}',
        f'- YOLO ID -> Class name: {yolo_to_name}',
        '',
        '## Frame Mapping',
        '- Formula: video_frame = JSON_iteration - annotations_start_offset',
        '',
        '## Bounding Box Conversion',
        '- JSON: [[x1, y1], [x2, y2]] (pixel coordinates)',
        '- YOLO: class_id center_x center_y width height (normalized 0-1)',
        '',
        '## Validation',
        '- All frames from a video remain in the same split (video-level split)',
        '- Test set was not extracted (independent)',
        '- Zero overlap between train and val splits',
        '- Frame source mapping saved to frame_source_mapping.csv',
        '- Videos are marked completed only after image/label pair verification',
    ])
    atomic_write_text(AUDIT_REPORT, '\n'.join(report_lines) + '\n')


# ---------------------------------------------------------------------------
# Concurrency / hygiene guards
# ---------------------------------------------------------------------------


def find_leftover_temp_files():
    if not os.path.isdir(FULL_OUTPUT_DIR):
        return []
    return [os.path.join(FULL_OUTPUT_DIR, n)
            for n in os.listdir(FULL_OUTPUT_DIR)
            if n.startswith('temp_') and n.endswith('.mp4')]


def recent_output_activity(window_seconds):
    """Return the newest mtime among split outputs and temp files if it falls
    inside the activity window, else None."""
    mtimes = []
    for rel in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        d = os.path.join(FULL_OUTPUT_DIR, rel)
        if not os.path.isdir(d):
            continue
        for entry in os.scandir(d):
            try:
                mtimes.append(entry.stat().st_mtime)
            except OSError:
                continue
    for path in find_leftover_temp_files():
        try:
            mtimes.append(os.stat(path).st_mtime)
        except OSError:
            continue
    if not mtimes:
        return None
    newest = max(mtimes)
    return newest if (time.time() - newest) < window_seconds else None


def sweep_stale_temp_files(dry_run):
    leftovers = find_leftover_temp_files()
    for path in leftovers:
        if dry_run:
            print(f'  [dry-run] would delete leftover temp file: '
                  f'{os.path.basename(path)}')
            continue
        safe_unlink(path)
        print(f'  Removed leftover temp file: {os.path.basename(path)}')


# ---------------------------------------------------------------------------
# Per-video classification (used by dry-run) and processing
# ---------------------------------------------------------------------------


def summarize_video_state(split, sample, zf, json_by_basename, shards,
                          deep_verify):
    """Classify one split video without changing anything."""
    video_name = sample.get('rgb_path').split('/')[-1]
    expected_json_name = video_name.replace('.mp4', '.json')

    if expected_json_name not in json_by_basename:
        action_note = 'skip' if _has_terminal_record(
            split, video_name, shards, STATUS_NO_ANNOTATION) \
            else 'record-terminal-skip'
        return {'video_name': video_name, 'status': STATUS_NO_ANNOTATION,
                'action': action_note, 'expected_frames': 0, 'valid_pairs': 0,
                'missing_pairs': 0, 'reason': 'no annotation in archive'}

    offset = int(sample.get('annotations_start_offset', 0))
    total_frames = int(sample.get('no_frames', 0))

    try:
        data = read_annotation(zf, json_by_basename[expected_json_name])
    except (OSError, ValueError) as exc:
        return {'video_name': video_name, 'status': 'error', 'action': 'reprocess',
                'expected_frames': 0, 'valid_pairs': 0, 'missing_pairs': 0,
                'reason': f'annotation unreadable: {exc}'}

    pairs = sampled_frames(data, offset, total_frames)

    record = shards.get((split, video_name))
    if record and record.get('status') == STATUS_COMPLETED:
        ok, reason = verify_completed_video(split, record, pairs, deep_verify)
        if ok:
            return {'video_name': video_name, 'status': STATUS_COMPLETED,
                    'action': 'skip', 'expected_frames': len(pairs),
                    'valid_pairs': len(record.get('written_frames', [])),
                    'missing_pairs': 0, 'reason': 'verified complete'}
        return {'video_name': video_name, 'status': 'incomplete',
                'action': 'reprocess', 'expected_frames': len(pairs),
                'valid_pairs': None, 'missing_pairs': None,
                'reason': f'completed record failed verification: {reason}'}

    valid_pairs = 0
    for _iter_num, idx, _iter_data in pairs:
        _, image_path, label_path = frame_paths(split, video_name, idx)
        ok, _reason = verify_pair(image_path, label_path, deep_verify)
        if ok:
            valid_pairs += 1
    return {'video_name': video_name, 'status': 'incomplete',
            'action': 'reprocess', 'expected_frames': len(pairs),
            'valid_pairs': valid_pairs,
            'missing_pairs': len(pairs) - valid_pairs,
            'reason': 'not marked complete in progress file'}


def _has_terminal_record(split, video_name, shards, status):
    record = shards.get((split, video_name))
    return bool(record and record.get('status') == status)


def process_video(split, sample, zf, json_by_basename, original_to_yolo,
                  yolo_to_name, progress, shards, mapping_store, deep_verify):
    """Extract one video's outputs. Only this video's output files are touched."""
    video_name = sample.get('rgb_path').split('/')[-1]
    video_path = sample.get('rgb_path')

    counters = {
        'rejected_boxes': 0,
        'excluded_objects': 0,
        'excluded_class_distribution': defaultdict(int),
        'class_distribution': defaultdict(int),
    }

    expected_json_name = video_name.replace('.mp4', '.json')
    if expected_json_name not in json_by_basename:
        print(f'    WARNING: JSON not found for {video_name}, recording terminal skip.')
        record = _terminal_record(split, video_name, video_path,
                                  STATUS_NO_ANNOTATION)
        _commit_record(split, video_name, record, progress, shards, mapping_store)
        return record

    json_path = json_by_basename[expected_json_name]
    offset = int(sample.get('annotations_start_offset', 0))
    video_width = int(sample.get('width', 0))
    video_height = int(sample.get('height', 0))
    total_frames = int(sample.get('no_frames', 0))

    try:
        data = read_annotation(zf, json_path)
    except (OSError, ValueError) as exc:
        raise RuntimeError(f'annotation unreadable for {video_name}: {exc}')

    pairs = sampled_frames(data, offset, total_frames)

    # Split expected frames into reusable (verified on disk) and to-regenerate.
    reused = []
    todo = []
    for iter_num, idx, iter_data in pairs:
        _, image_path, label_path = frame_paths(split, video_name, idx)
        ok, _reason = verify_pair(image_path, label_path, deep_verify=False)
        if ok:
            reused.append((iter_num, idx, iter_data))
        else:
            todo.append((iter_num, idx, iter_data))

    written_frames = []
    unreadable_frames = []
    mapping_rows = []
    objects_total = 0
    empty_labels = 0

    def adopt_frame(iter_num, idx, iter_data):
        """Register a frame whose verified pair is on disk (reused or fresh)."""
        nonlocal objects_total, empty_labels
        yolo_labels = convert_objects_to_yolo(
            iter_data.get('objects', []), video_width, video_height,
            original_to_yolo, yolo_to_name, counters)
        objects_total += len(yolo_labels)
        if not yolo_labels:
            empty_labels += 1
        written_frames.append(idx)
        mapping_rows.append({
            'frame_filename': f'{video_name}_frame{idx:06d}.jpg',
            'source_video': video_name,
            'video_frame_idx': idx,
            'json_iteration': iter_num,
            'split': split,
            'num_objects': len(yolo_labels),
        })

    temp_video_path = os.path.join(FULL_OUTPUT_DIR, f'temp_{video_name}')

    if todo:
        with zf.open(video_path) as fsrc, open(temp_video_path, 'wb') as temp_f:
            temp_f.write(fsrc.read())
        cap = None
        try:
            cap = cv2.VideoCapture(temp_video_path)
            if not cap.isOpened():
                print(f'    WARNING: Could not open {video_name}, recording '
                      f'terminal skip.')
                record = _terminal_record(split, video_name, video_path,
                                          STATUS_CORRUPT_VIDEO)
                record['corrupt_video'] = 1
                record['expected_frames'] = len(pairs)
                # Keep an audit trail of partial outputs left by earlier runs;
                # they are preserved untouched, never treated as completion.
                record['partial_frames'] = [idx for _n, idx, _d in reused]
                _commit_record(split, video_name, record, progress, shards,
                               mapping_store)
                return record

            for iter_num, idx, iter_data in todo:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ret, frame = cap.read()
                if not ret:
                    unreadable_frames.append(idx)
                    continue

                yolo_labels = convert_objects_to_yolo(
                    iter_data.get('objects', []), video_width, video_height,
                    original_to_yolo, yolo_to_name, counters)

                frame_filename, image_path, label_path = frame_paths(
                    split, video_name, idx)
                if not cv2.imwrite(image_path, frame):
                    raise RuntimeError(f'cv2.imwrite failed for {image_path}')
                if not os.path.isfile(image_path) or \
                        os.path.getsize(image_path) == 0:
                    raise RuntimeError(
                        f'image write not verifiable for {image_path}')
                with open(label_path, 'w', encoding='utf-8') as lf:
                    if yolo_labels:
                        lf.write('\n'.join(yolo_labels))
                    else:
                        empty_labels += 1

                ok, reason = verify_pair(image_path, label_path,
                                         deep_verify=deep_verify)
                if not ok:
                    raise RuntimeError(
                        f'post-write verification failed for frame {idx}: {reason}')
                objects_total += len(yolo_labels)
                mapping_rows.append({
                    'frame_filename': frame_filename,
                    'source_video': video_name,
                    'video_frame_idx': idx,
                    'json_iteration': iter_num,
                    'split': split,
                    'num_objects': len(yolo_labels),
                })
                written_frames.append(idx)
        finally:
            if cap is not None:
                cap.release()
            safe_unlink(temp_video_path)

    # Frames whose existing outputs already verify are adopted as-is.
    for iter_num, idx, iter_data in reused:
        adopt_frame(iter_num, idx, iter_data)

    # Final completeness check before marking the video completed.
    expected_idx = {idx for _, idx, _ in pairs}
    covered = set(written_frames) | set(unreadable_frames)
    missing = expected_idx - covered
    if missing:
        raise RuntimeError(
            f'{video_name}: frames {sorted(missing)} still missing after processing')
    for idx in written_frames:
        _, image_path, label_path = frame_paths(split, video_name, idx)
        ok, reason = verify_pair(image_path, label_path, deep_verify)
        if not ok:
            raise RuntimeError(
                f'{video_name}: final verification failed for frame {idx}: {reason}')

    record = {
        'status': STATUS_COMPLETED,
        'split': split,
        'source_video': video_name,
        'rgb_path': video_path,
        'frame_step': FRAME_STEP,
        'offset': offset,
        'width': video_width,
        'height': video_height,
        'no_frames': total_frames,
        'expected_frames': len(pairs),
        'written_frames': written_frames,
        'unreadable_frames': unreadable_frames,
        'objects': objects_total,
        'empty_labels': empty_labels,
        'rejected_boxes': counters['rejected_boxes'],
        'excluded_objects': counters['excluded_objects'],
        'class_distribution': dict(counters['class_distribution']),
        'excluded_class_distribution': dict(counters['excluded_class_distribution']),
        'corrupt_video': 0,
        'partial_frames': [],
        'mapping_rows': mapping_rows,
    }
    _commit_record(split, video_name, record, progress, shards, mapping_store)
    return record


def _terminal_record(split, video_name, video_path, status):
    return {
        'status': status,
        'split': split,
        'source_video': video_name,
        'rgb_path': video_path,
        'frame_step': FRAME_STEP,
        'expected_frames': 0,
        'written_frames': [],
        'unreadable_frames': [],
        'objects': 0,
        'empty_labels': 0,
        'rejected_boxes': 0,
        'excluded_objects': 0,
        'class_distribution': {},
        'excluded_class_distribution': {},
        'corrupt_video': 0,
        'partial_frames': [],
        'mapping_rows': [],
    }


def _commit_record(split, video_name, record, progress, shards, mapping_store):
    """Persist shard, progress index, and mapping rows after every video."""
    save_shard(split, video_name, record)
    shards[(split, video_name)] = record
    keys = progress['splits'][split]['completed_keys']
    if video_name not in keys:
        keys.append(video_name)
    if record.get('mapping_rows'):
        mapping_store.drop_rows_for(split, video_name)
        mapping_store.append_rows(record['mapping_rows'])
    save_progress(progress)


# ---------------------------------------------------------------------------
# Dry run
# ---------------------------------------------------------------------------


def run_dry_run(args, zf, json_by_basename, progress, shards, mapping_store):
    rows = read_split_csv(args.split)
    planned = {'skip': [], 'reprocess': [], 'record-terminal-skip': []}
    totals = {'expected_frames': 0, 'valid_pairs': 0, 'missing_pairs': 0}
    seen = set()

    for sample in rows:
        video_name = sample.get('rgb_path').split('/')[-1]
        if video_name in seen:
            print(f'  WARNING: duplicate video basename in split: {video_name}')
        seen.add(video_name)
        summary = summarize_video_state(args.split, sample, zf,
                                        json_by_basename, shards,
                                        args.deep_verify)
        planned[summary['action']].append(summary)
        if summary['action'] == 'reprocess':
            totals['expected_frames'] += summary['expected_frames']
            totals['valid_pairs'] += summary['valid_pairs'] or 0
            totals['missing_pairs'] += summary['missing_pairs'] or 0

    completed = [s for s in planned['skip']
                 if s['status'] == STATUS_COMPLETED]
    print()
    print('=' * 80)
    print(f'DRY RUN REPORT ({args.split} split; nothing will be changed)')
    print('=' * 80)
    print(f'Total videos in {args.split}_videos.csv          : {len(rows)}')
    print(f'Verified completed videos (will be skipped)     : {len(completed)}')
    print(f'Terminal skips already recorded                 : '
          f'{len(planned["skip"]) - len(completed)}')
    print(f'Videos to reprocess (incomplete or unrecorded)   : '
          f'{len(planned["reprocess"])}')
    print(f'Terminal skips that would be recorded            : '
          f'{len(planned["record-terminal-skip"])}')
    print(f'Sampled frames expected across those videos      : '
          f'{totals["expected_frames"]}')
    print(f'Existing verified image/label pairs reusable     : '
          f'{totals["valid_pairs"]}')
    print(f'Image/label pairs that would be regenerated       : '
          f'{totals["missing_pairs"]}')
    print(f'Existing mapping CSV rows                        : '
          f'{len(mapping_store.rows)}')

    leftovers = find_leftover_temp_files()
    print(f'Leftover temp MP4 files                          : {len(leftovers)}')
    for path in leftovers:
        print(f'  {os.path.basename(path)}')

    activity = recent_output_activity(args.recent_activity_minutes * 60)
    if activity is not None:
        print('RECENT ACTIVITY: outputs were modified within '
              f'{args.recent_activity_minutes} minutes, so another extraction '
              'run appears active; a real run would refuse without --force.')
    else:
        print('No recent output activity; a real run would be allowed to start.')

    show = planned['reprocess'][:args.list_limit]
    if show:
        print()
        print(f'First {len(show)} videos that would be reprocessed:')
        for summary in show:
            print(f'  {summary["video_name"]}: expected='
                  f'{summary["expected_frames"]}, valid_pairs='
                  f'{summary["valid_pairs"]}, regenerate='
                  f'{summary["missing_pairs"]} ({summary["reason"]})')
    print()
    print('DRY RUN COMPLETE. Nothing was written, deleted, or modified.')
    print('=' * 80)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(
        description='Resume the full YOLO dataset extraction safely.')
    parser.add_argument('--split', choices=['train', 'val'], default='train',
                        help='Split to process (train first, then val). '
                             'The synthetic test split is never extracted.')
    parser.add_argument('--batch-size', type=int, default=5,
                        help='Number of videos processed per batch (default 5).')
    parser.add_argument('--max-videos', type=int, default=0,
                        help='Stop after this many videos (0 = no limit).')
    parser.add_argument('--dry-run', action='store_true',
                        help='Report planned work without changing any file.')
    parser.add_argument('--force', action='store_true',
                        help='Bypass the recent-activity safety guard.')
    parser.add_argument('--deep-verify', action='store_true',
                        help='Also cv2.imread-decode images during verification.')
    parser.add_argument('--recent-activity-minutes', type=int, default=10,
                        help='Refuse to run if outputs changed within this window.')
    parser.add_argument('--rebuild-mapping', action='store_true',
                        help='Rebuild frame_source_mapping.csv from progress '
                             'shards and exit.')
    parser.add_argument('--list-limit', type=int, default=20,
                        help='Dry-run: how many reprocessable videos to list.')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be >= 1')
    if args.recent_activity_minutes < 0:
        parser.error('--recent-activity-minutes must be >= 0')
    if args.dry_run and args.rebuild_mapping:
        parser.error('--rebuild-mapping performs writes and cannot be combined '
                     'with --dry-run; run it without --dry-run.')
    return args


def main():
    args = parse_args()

    print('=' * 80)
    print('FULL YOLO DATASET EXTRACTION - RESUME MODE')
    print('=' * 80)
    print()
    print('Configuration:')
    print(f'  Source: {ZIP_PATH}')
    print(f'  Output: {FULL_OUTPUT_DIR}')
    print(f'  Split:  {args.split}')
    print(f'  Frame step: {FRAME_STEP}')
    print(f'  Batch size: {args.batch_size}')
    print(f'  Dry run: {args.dry_run}')
    print()

    if not os.path.isfile(ZIP_PATH):
        sys.exit(f'ERROR: archive not found: {ZIP_PATH}')

    # Refuse to run while another extraction appears active.
    if not args.dry_run and not args.rebuild_mapping:
        activity = recent_output_activity(args.recent_activity_minutes * 60)
        if activity is not None and not args.force:
            sys.exit(
                'ERROR: dataset outputs were modified within the last '
                f'{args.recent_activity_minutes} minutes, which indicates '
                'another extraction process may still be running. Resolve '
                'that first, or pass --force to override.')

    mapping_store = MappingStore(MAPPING_CSV)
    mapping_store.load()

    zip_stat = os.stat(ZIP_PATH)
    progress = load_progress()
    resume_fresh = progress is None
    if progress is None:
        progress = new_progress(zip_stat)

    if progress.get('frame_step') != FRAME_STEP:
        sys.exit('ERROR: progress file records frame_step='
                 f'{progress.get("frame_step")}; refusing to run with {FRAME_STEP}.')
    if progress.get('zip_size') != zip_stat.st_size:
        print('WARNING: archive size differs from the progress record.')

    read_only = args.dry_run
    if not read_only:
        os.makedirs(PROGRESS_SHARD_DIR, exist_ok=True)
        for rel in ('images/train', 'images/val', 'labels/train', 'labels/val'):
            os.makedirs(os.path.join(FULL_OUTPUT_DIR, rel), exist_ok=True)

    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        original_to_yolo, yolo_to_original, yolo_to_name = derive_class_mapping(zf)

        print('Included classes:')
        for yid, name in yolo_to_name.items():
            print(f'  YOLO ID {yid}: {name} '
                  f'(original tag {yolo_to_original[yid]})')
        print()

        snapshot = {
            'original_to_yolo': {str(k): v for k, v in original_to_yolo.items()},
            'yolo_to_original': {str(k): v for k, v in yolo_to_original.items()},
            'yolo_to_name': {str(k): v for k, v in yolo_to_name.items()},
        }
        if progress.get('class_mapping') and progress['class_mapping'] != snapshot:
            sys.exit('ERROR: class mapping snapshot in the progress file differs '
                     'from the archive; refusing to continue.')
        progress['class_mapping'] = snapshot

        json_by_basename = build_json_index(zf)
        print(f'JSON annotation files: {len(json_by_basename)}')

        shards = load_shards(progress)

        if resume_fresh and not read_only:
            save_progress(progress)

        if args.rebuild_mapping:
            mapping_store.rebuild_from_shards(shards)
            write_metadata(progress, shards, len(mapping_store.rows))
            print('Mapping rebuild complete.')
            return

        if args.dry_run:
            sweep_stale_temp_files(dry_run=True)
            run_dry_run(args, zf, json_by_basename, progress, shards,
                        mapping_store)
            return

        sweep_stale_temp_files(dry_run=False)

        rows = read_split_csv(args.split)

        # Plan: skip terminal records and verified-complete videos.
        pending = []
        seen = set()
        for sample in rows:
            video_name = sample.get('rgb_path').split('/')[-1]
            if video_name in seen:
                print(f'WARNING: duplicate video basename in split: {video_name}; '
                      f'processing it once.')
                continue
            seen.add(video_name)

            record = shards.get((args.split, video_name))
            if record and record.get('status') in TERMINAL_STATUSES:
                continue

            if record and record.get('status') == STATUS_COMPLETED:
                expected_json_name = video_name.replace('.mp4', '.json')
                if expected_json_name not in json_by_basename:
                    continue
                offset = int(sample.get('annotations_start_offset', 0))
                total_frames = int(sample.get('no_frames', 0))
                try:
                    data = read_annotation(
                        zf, json_by_basename[expected_json_name])
                except (OSError, ValueError) as exc:
                    print(f'WARNING: cannot re-read annotation for {video_name} '
                          f'({exc}); scheduling reprocessing.')
                    pending.append(sample)
                    continue
                pairs = sampled_frames(data, offset, total_frames)
                ok, reason = verify_completed_video(
                    args.split, record, pairs, args.deep_verify)
                if ok:
                    continue
                print(f'    Completed record for {video_name} failed verification '
                      f'({reason}); scheduling reprocessing.')
            pending.append(sample)

        print(f'{args.split} videos: {len(rows)} total, {len(pending)} to process.')

        processed = 0
        failed = 0
        batch_no = 0
        start = 0
        while start < len(pending):
            if args.max_videos and processed >= args.max_videos:
                print('Reached --max-videos limit; stopping.')
                break
            batch = pending[start:start + args.batch_size]
            batch_no += 1
            print(f'\nBatch {batch_no}: {len(batch)} video(s)')
            for sample in batch:
                video_name = sample.get('rgb_path').split('/')[-1]
                try:
                    record = process_video(
                        args.split, sample, zf, json_by_basename,
                        original_to_yolo, yolo_to_name, progress, shards,
                        mapping_store, args.deep_verify)
                    frames = len(record.get('written_frames', []))
                    print(f'  {video_name}: {record["status"]} '
                          f'({frames} verified frames)')
                    processed += 1
                except Exception as exc:
                    failed += 1
                    print(f'    ERROR processing {video_name}: {exc}')
                    traceback.print_exc()
                    print('    This video stays pending; rerun the script to retry.')
            write_metadata(progress, shards, len(mapping_store.rows))
            start += len(batch)
            remaining = max(len(pending) - start, 0)
            print(f'Batch {batch_no} done. Progress saved. '
                  f'{remaining} video(s) remain in this split.')

        write_metadata(progress, shards, len(mapping_store.rows))

        print()
        print('=' * 80)
        print(f'RESUME RUN COMPLETE FOR SPLIT: {args.split}')
        print(f'Videos processed this run : {processed}')
        print(f'Videos failed this run   : {failed}')
        print(f'Videos still pending     : {max(len(pending) - processed - failed, 0)}')
        print(f'Progress file            : {PROGRESS_FILE}')
        print('=' * 80)
        if failed:
            print('Rerun this script with the same arguments to retry failures.')
        elif processed < len(pending):
            print('Rerun this script with the same arguments to continue.')
        elif args.split == 'train':
            print('Next step when ready: python resume_full_yolo_dataset.py '
                  '--split val')


if __name__ == '__main__':
    main()

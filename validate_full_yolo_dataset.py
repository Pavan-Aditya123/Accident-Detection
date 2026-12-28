#!/usr/bin/env python3
"""
Independent, read-only validator for full_yolo_dataset.

Checks the train and validation splits for:
  1.  JPG image readability (PIL open + verify + full decode)
  2.  Matching image/TXT filenames (pairing per split)
  3.  Missing labels and missing images
  4.  YOLO label format: exactly 5 fields per non-empty line
  5.  Class IDs: integers in [0, 4]
  6.  Bounding-box values: numeric, finite, normalized to [0, 1]
  7.  Bounding-box width and height strictly greater than zero
  8.  Duplicate image filenames and duplicate label filenames
  9.  Per-class object counts (compared against audit_report.md)
  10. Empty label files

The script is strictly read-only with respect to the dataset: it never
modifies, deletes, renames, regenerates, or moves any dataset file. It does
not open the source ZIP, does not touch the reserved test split, and does not
train anything. The only file it writes is the report
`independent_validation_report.md` in the project root.

Directory iteration uses os.scandir streaming; per-split filename sets are the
only sizable in-memory structure (needed for duplicate and pairing checks).

Run it with the project virtual environment:
    .\\venv\\Scripts\\python.exe validate_full_yolo_dataset.py
"""

import argparse
import math
import os
import sys
import time
from collections import Counter, defaultdict

try:
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    sys.exit(f'ERROR: Pillow is required: {exc}')

PROJECT_DIR = r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System'
DATASET_DIR = os.path.join(PROJECT_DIR, 'full_yolo_dataset')
REPORT_PATH = os.path.join(PROJECT_DIR, 'independent_validation_report.md')

SPLITS = ('train', 'val')

CLASS_NAMES = {
    0: 'Car',
    1: 'Truck',
    2: 'Bus',
    3: 'Motorcycle',
    4: 'Van',
}

# Class counts recorded in audit_report.md, used for the comparison check.
AUDIT_CLASS_COUNTS = {
    'Car': 723167,
    'Truck': 183693,
    'Bus': 26289,
    'Motorcycle': 36999,
    'Van': 0,
}

# Stated dataset sizes, used for an informational cross-check.
STATED_SPLIT_SIZES = {'train': 55687, 'val': 11716}

MAX_EXAMPLES = 20  # sample listings per problem category in the report
PROGRESS_EVERY = 5000


def ensure_problem_buckets(split, problems):
    """Pre-create every problem bucket for a split so mutation sites can
    never raise KeyError, and normalize to lists (robust if `problems`
    arrives as a plain dict or a defaultdict)."""
    buckets = [
        f'{split}: unreadable images',
        f'{split}: duplicate image filenames',
        f'{split}: duplicate label filenames',
        f'{split}: stray non-JPG files in images dir',
        f'{split}: stray non-TXT files in labels dir',
        f'{split}: empty label files',
        f'{split}: label format violations',
        f'{split}: missing labels',
        f'{split}: missing images',
    ]
    for key in buckets:
        problems.setdefault(key, [])


def add_problems(problems, key, entries):
    """Extend a problem bucket safely whether or not the key exists."""
    if not entries:
        return
    problems.setdefault(key, []).extend(entries)


def image_dir(split):
    return os.path.join(DATASET_DIR, 'images', split)


def label_dir(split):
    return os.path.join(DATASET_DIR, 'labels', split)


def stream_dir(path):
    """Yield entry names for regular files in a directory (streaming)."""
    if not os.path.isdir(path):
        return
    with os.scandir(path) as it:
        for entry in it:
            if entry.is_file(follow_symlinks=False):
                yield entry.name


def scan_split_filenames(split, problems):
    """Stream both split directories once and collect filename sets."""
    ensure_problem_buckets(split, problems)
    img_names = set()
    lbl_names = set()
    stray_images = []
    stray_labels = []

    for name in stream_dir(image_dir(split)):
        if name.lower().endswith('.jpg'):
            if name in img_names:
                add_problems(problems,
                             f'{split}: duplicate image filenames', [name])
            else:
                img_names.add(name)
        else:
            stray_images.append(name)

    for name in stream_dir(label_dir(split)):
        if name.lower().endswith('.txt'):
            if name in lbl_names:
                add_problems(problems,
                             f'{split}: duplicate label filenames', [name])
            else:
                lbl_names.add(name)
        else:
            stray_labels.append(name)

    add_problems(problems, f'{split}: stray non-JPG files in images dir',
                 stray_images)
    add_problems(problems, f'{split}: stray non-TXT files in labels dir',
                 stray_labels)
    return img_names, lbl_names


def check_image_readability(split, img_names, problems):
    """Open, verify, and fully decode every JPG; count unreadable files."""
    unreadable = []
    checked = 0
    for name in sorted(img_names):
        path = os.path.join(image_dir(split), name)
        try:
            with Image.open(path) as img:
                img.verify()  # header/structure checks
            with Image.open(path) as img:
                img.load()    # full decode; catches truncated files
        except Exception as exc:
            unreadable.append(f'{name} ({type(exc).__name__}: {exc})')
        checked += 1
        if checked % PROGRESS_EVERY == 0:
            print(f'    [{split}] decoded {checked}/{len(img_names)} images...')
    ensure_problem_buckets(split, problems)
    add_problems(problems, f'{split}: unreadable images', unreadable)
    return checked


def validate_label_file(path):
    """Validate one YOLO label file.

    Returns (objects_by_class Counter, empty_label bool, violations list).
    Whitespace-only files count as empty labels (valid negative samples);
    every non-empty line must be exactly 5 fields: class cx cy w h.
    """
    class_counts = Counter()
    violations = []
    has_content = False
    try:
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            for lineno, raw_line in enumerate(f, 1):
                line = raw_line.strip()
                if not line:
                    continue
                has_content = True
                parts = line.split()
                if len(parts) != 5:
                    violations.append(f'line {lineno}: {len(parts)} fields '
                                      f'(expected exactly 5)')
                    continue
                cls_text, coords_text = parts[0], parts[1:]
                try:
                    cls = int(cls_text)
                except ValueError:
                    violations.append(f'line {lineno}: class id '
                                      f'{cls_text!r} is not an integer')
                    continue
                if cls < 0 or cls > 4:
                    violations.append(f'line {lineno}: class id {cls} outside '
                                      f'range 0-4')
                    continue
                try:
                    cx, cy, w, h = (float(v) for v in coords_text)
                except ValueError:
                    violations.append(f'line {lineno}: non-numeric bounding-box '
                                      f'field in {coords_text!r}')
                    continue
                values = (cx, cy, w, h)
                if any(math.isnan(v) or math.isinf(v) for v in values):
                    violations.append(f'line {lineno}: non-finite value in '
                                      f'{coords_text!r}')
                    continue
                if any(v < 0.0 or v > 1.0 for v in values):
                    violations.append(f'line {lineno}: value outside [0,1] in '
                                      f'{coords_text!r}')
                    continue
                if w <= 0.0 or h <= 0.0:
                    violations.append(f'line {lineno}: width/height not > 0 in '
                                      f'{coords_text!r}')
                    continue
                class_counts[cls] += 1
    except OSError as exc:
        violations.append(f'unreadable label file: {exc}')
    return class_counts, (not has_content), violations


def validate_split_labels(split, lbl_names, problems, class_totals):
    """Stream every label file; accumulate per-class counts and violations."""
    empty_labels = []
    format_violations = []
    checked = 0
    for name in sorted(lbl_names):
        path = os.path.join(label_dir(split), name)
        class_counts, is_empty, violations = validate_label_file(path)
        if is_empty:
            empty_labels.append(name)
        for violation in violations:
            if len(format_violations) < 100000:
                format_violations.append(f'{name}: {violation}')
        for cls, count in class_counts.items():
            class_totals[CLASS_NAMES[cls]] += count
        checked += 1
        if checked % PROGRESS_EVERY == 0:
            print(f'    [{split}] validated {checked}/{len(lbl_names)} labels...')
    ensure_problem_buckets(split, problems)
    add_problems(problems, f'{split}: empty label files', empty_labels)
    add_problems(problems, f'{split}: label format violations', format_violations)


def build_checks(problems, stats):
    """Turn collected problems and stats into ordered PASS/FAIL results."""
    checks = []

    def record(name, condition, fail_examples=None, detail=''):
        status = 'PASS' if condition else 'FAIL'
        checks.append({'name': name, 'status': status, 'detail': detail})
        if not condition and fail_examples:
            checks[-1]['examples'] = fail_examples[:MAX_EXAMPLES]

    for split in SPLITS:
        tag = split.upper()
        record(f'[{tag}] JPG image readability (PIL verify + decode)',
               not problems.get(f'{split}: unreadable images'),
               problems.get(f'{split}: unreadable images'),
               f"{stats['images_decoded'][split]} images opened and fully decoded")

        missing_labels = problems.get(f'{split}: missing labels', [])
        missing_images = problems.get(f'{split}: missing images', [])
        pair_detail = (f"{stats['image_count'][split]} images, "
                       f"{stats['label_count'][split]} labels; "
                       f'{len(missing_labels)} images without labels, '
                       f'{len(missing_images)} labels without images')
        record(f'[{tag}] image/label filename pairing',
               not missing_labels and not missing_images,
               missing_labels + missing_images, pair_detail)

        record(f'[{tag}] missing labels',
               not missing_labels, missing_labels,
               f'{len(missing_labels)} images have no matching TXT label')
        record(f'[{tag}] missing images',
               not missing_images, missing_images,
               f'{len(missing_images)} labels have no matching JPG image')

        record(f'[{tag}] duplicate image filenames',
               not problems.get(f'{split}: duplicate image filenames'),
               problems.get(f'{split}: duplicate image filenames'),
               f"{len(problems.get(f'{split}: duplicate image filenames', []))} "
               f'duplicates found while scanning')
        record(f'[{tag}] duplicate label filenames',
               not problems.get(f'{split}: duplicate label filenames'),
               problems.get(f'{split}: duplicate label filenames'),
               f"{len(problems.get(f'{split}: duplicate label filenames', []))} "
               f'duplicates found while scanning')

        record(f'[{tag}] YOLO label format (5 fields, class 0-4, '
               f'finite normalized boxes, w/h > 0)',
               not problems.get(f'{split}: label format violations'),
               problems.get(f'{split}: label format violations'),
               f"{len(problems.get(f'{split}: label format violations', []))} "
               f'violating lines/files')

        record(f'[{tag}] stray files in split directories',
               not problems.get(f'{split}: stray non-JPG files in images dir')
               and not problems.get(f'{split}: stray non-TXT files in labels dir'),
               (problems.get(f'{split}: stray non-JPG files in images dir', [])
                + problems.get(f'{split}: stray non-TXT files in labels dir', [])),
               'unexpected non-JPG/non-TXT entries reported if present')

        stated = STATED_SPLIT_SIZES.get(split)
        actual = stats['image_count'][split]
        record(f'[{tag}] split size matches stated count',
               actual == stated, None,
               f'found {actual} images, stated {stated}')

        record(f'[{tag}] filename-stem pairing sanity '
               f'(stem-set comparison both directions)',
               stats['pairing_sane'][split]
               and not problems.get(f'{split}: missing labels')
               and not problems.get(f'{split}: missing images'),
               None,
               f"{stats['matching_stems'][split]} stems shared by the image "
               f"and label directories; {stats['image_count'][split]} images; "
               f"{stats['label_count'][split]} labels")

        record(f'[{tag}] empty label files (negative samples)',
               True, None,
               f"{len(problems.get(f'{split}: empty label files', []))} empty "
               f'label files (informational; empty labels are valid)')

    # Cross-split duplicate basenames (video-level split integrity signal).
    cross_dupes = sorted(stats['train_image_stems'] & stats['val_image_stems'])
    record('[CROSS] duplicate basenames across train and val',
           not cross_dupes, cross_dupes,
           f'{len(cross_dupes)} basenames appear in both splits')

    # Per-class counts and comparison against audit_report.md.
    lines = []
    comparison_failures = []
    for cls in sorted(CLASS_NAMES):
        name = CLASS_NAMES[cls]
        independent = stats['class_totals'].get(name, 0)
        audited = AUDIT_CLASS_COUNTS.get(name, 0)
        match = 'MATCH' if independent == audited else 'MISMATCH'
        if independent != audited:
            comparison_failures.append(
                f'{name}: independent {independent} vs audit {audited} '
                f'(diff {independent - audited:+d})')
        lines.append(f'  class {cls} ({name}): {independent} objects '
                     f'[audit: {audited}, {match}]')
    record('[CLASSES] per-class object counts vs audit_report.md',
           not comparison_failures, comparison_failures,
           '\n'.join(lines))
    return checks


def write_report(checks, stats, problems, elapsed, report_path):
    passed = sum(1 for c in checks if c['status'] == 'PASS')
    failed = [c for c in checks if c['status'] == 'FAIL']
    overall = 'PASS' if not failed else 'FAIL'

    lines = []
    lines.append('# Independent Validation Report: full_yolo_dataset')
    lines.append('')
    lines.append('- Validator: validate_full_yolo_dataset.py (read-only)')
    lines.append(f'- Dataset directory: {DATASET_DIR}')
    lines.append(f'- Splits checked: {", ".join(SPLITS)}')
    lines.append('- Source ZIP, reserved test split, and all dataset files were '
                 'not opened for writing, moving, renaming, deleting, or '
                 'regeneration.')
    lines.append(f'- Elapsed time: {elapsed:.1f} s')
    lines.append(f'- Overall result: **{overall}** '
                 f'({passed} checks passed, {len(failed)} failed)')
    lines.append('')

    lines.append('## Split inventory')
    lines.append('')
    lines.append('| Split | Images | Labels | Empty labels | Unreadable images |')
    lines.append('|---|---|---|---|---|')
    for split in SPLITS:
        lines.append(
            f'| {split} | {stats["image_count"][split]} '
            f'| {stats["label_count"][split]} '
            f'| {len(problems.get(f"{split}: empty label files", []))} '
            f'| {len(problems.get(f"{split}: unreadable images", []))} |')
    lines.append('')

    lines.append('## Per-class object counts')
    lines.append('')
    lines.append('| Class | Independent count | audit_report.md | Result |')
    lines.append('|---|---|---|---|')
    for cls in sorted(CLASS_NAMES):
        name = CLASS_NAMES[cls]
        independent = stats['class_totals'].get(name, 0)
        audited = AUDIT_CLASS_COUNTS.get(name, 0)
        result = 'MATCH' if independent == audited else 'MISMATCH'
        lines.append(f'| {cls} ({name}) | {independent} | {audited} | {result} |')
    lines.append('')
    lines.append(f'Total objects counted independently: '
                 f'{sum(stats["class_totals"].values())}')
    lines.append(f'Total objects recorded in audit_report.md: '
                 f'{sum(AUDIT_CLASS_COUNTS.values())}')
    lines.append('')

    lines.append('## Check results')
    lines.append('')
    for check in checks:
        lines.append(f'- **{check["status"]}** {check["name"]}')
        if check.get('detail'):
            for detail_line in check['detail'].splitlines():
                if detail_line.strip():
                    lines.append(f'    - {detail_line.strip()}')
        examples = check.get('examples')
        if examples:
            lines.append(f'    - Examples (first {len(examples)}):')
            for example in examples:
                lines.append(f'        - {example}')
    lines.append('')

    lines.append('## Notes')
    lines.append('')
    lines.append('- Empty label files are valid YOLO negative samples; they '
                 'are reported as an informational count, not a failure.')
    lines.append('- Image readability uses Pillow `verify()` followed by a full '
                 '`load()` decode, which also detects truncated files.')
    lines.append('- Class-count comparison is against the numbers embedded in '
                 'this validator (sourced from audit_report.md): '
                 + ', '.join(f'{k}={v}' for k, v in AUDIT_CLASS_COUNTS.items()) + '.')
    lines.append('')

    with open(report_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))
    return overall, passed, failed


def parse_args():
    parser = argparse.ArgumentParser(
        description='Read-only independent validation of full_yolo_dataset.')
    parser.add_argument('--report', default=REPORT_PATH,
                        help=f'Path for the markdown report '
                             f'(default: {REPORT_PATH}).')
    parser.add_argument('--skip-image-decode', action='store_true',
                        help='Verify image headers only (faster); full decode '
                             'is the default.')
    return parser.parse_args()


def main():
    args = parse_args()

    print('=' * 80)
    print('INDEPENDENT VALIDATION: full_yolo_dataset (read-only)')
    print('=' * 80)
    print(f'Dataset: {DATASET_DIR}')
    print(f'Report: {args.report}')
    print()

    for path in (image_dir('train'), image_dir('val'),
                 label_dir('train'), label_dir('val')):
        if not os.path.isdir(path):
            sys.exit(f'ERROR: expected directory is missing: {path}')

    started = time.time()
    problems = defaultdict(list)
    stats = {
        'images_decoded': {s: 0 for s in SPLITS},
        'image_count': {s: 0 for s in SPLITS},
        'label_count': {s: 0 for s in SPLITS},
        'class_totals': Counter(),
        'train_image_stems': set(),
        'val_image_stems': set(),
    }

    for split in SPLITS:
        print(f'[{split.upper()}] streaming directory listings...')
        img_names, lbl_names = scan_split_filenames(split, problems)

        img_stems = {os.path.splitext(n)[0] for n in img_names}
        lbl_stems = {os.path.splitext(n)[0] for n in lbl_names}
        stats[f'{split}_image_stems'] = img_stems
        stats[f'{split}_label_stems'] = lbl_stems
        stats['image_count'][split] = len(img_names)
        stats['label_count'][split] = len(lbl_names)

        # Pairing compares stems against stems, in both directions.
        missing_label_stems = img_stems - lbl_stems
        missing_image_stems = lbl_stems - img_stems
        missing_labels = sorted(f'{stem}.jpg' for stem in missing_label_stems)
        missing_images = sorted(f'{stem}.txt' for stem in missing_image_stems)
        add_problems(problems, f'{split}: missing labels', missing_labels)
        add_problems(problems, f'{split}: missing images', missing_images)

        # Independent sanity signal for the pairing logic itself: the number of
        # stems shared by both directories must equal the count of images, the
        # count of labels, and both stem-set sizes. Any inequality means a
        # duplicate, an extension mismatch, or a pairing bug.
        stats.setdefault('matching_stems', {})[split] = len(
            img_stems & lbl_stems)
        pairing_sane = (len(img_stems & lbl_stems) == len(img_stems)
                        == len(lbl_stems) == len(img_names) == len(lbl_names))
        stats.setdefault('pairing_sane', {})[split] = pairing_sane

        print(f'[{split.upper()}] checking {len(img_names)} images with PIL '
              f'(verify + full decode)...')
        stats['images_decoded'][split] = check_image_readability(
            split, img_names, problems) if not args.skip_image_decode \
            else _verify_headers_only(split, img_names, problems)

        print(f'[{split.upper()}] validating {len(lbl_names)} label files...')
        validate_split_labels(split, lbl_names, problems,
                              stats['class_totals'])

    checks = build_checks(problems, stats)
    overall, passed, failed = write_report(
        checks, stats, problems, time.time() - started, args.report)

    print()
    print('=' * 80)
    print('VALIDATION SUMMARY')
    print('=' * 80)
    for split in SPLITS:
        tag = split.upper()
        print(f'{tag}: images={stats["image_count"][split]}, '
              f'labels={stats["label_count"][split]}, '
              f'empty_labels='
              f'{len(problems.get(f"{split}: empty label files", []))}, '
              f'unreadable_images='
              f'{len(problems.get(f"{split}: unreadable images", []))}')
    print('Per-class object counts (independent vs audit):')
    for cls in sorted(CLASS_NAMES):
        name = CLASS_NAMES[cls]
        independent = stats['class_totals'].get(name, 0)
        audited = AUDIT_CLASS_COUNTS.get(name, 0)
        marker = 'MATCH' if independent == audited else 'MISMATCH'
        print(f'  {name:<10} independent={independent:<8} audit={audited:<8} '
              f'{marker}')
    print()
    for check in checks:
        print(f'[{check["status"]}] {check["name"]}')
    print()
    print(f'OVERALL: {overall} ({passed} passed, {len(failed)} failed)')
    print(f'Report written to: {args.report}')
    print('=' * 80)
    if failed:
        sys.exit(1)


def _verify_headers_only(split, img_names, problems):
    """--skip-image-decode path: Pillow verify() without full decode."""
    unreadable = []
    checked = 0
    for name in sorted(img_names):
        path = os.path.join(image_dir(split), name)
        try:
            with Image.open(path) as img:
                img.verify()
        except Exception as exc:
            unreadable.append(f'{name} ({type(exc).__name__}: {exc})')
        checked += 1
        if checked % PROGRESS_EVERY == 0:
            print(f'    [{split}] verified {checked}/{len(img_names)} image '
                  f'headers...')
    ensure_problem_buckets(split, problems)
    add_problems(problems, f'{split}: unreadable images', unreadable)
    return checked


if __name__ == '__main__':
    main()

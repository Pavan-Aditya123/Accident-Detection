"""Transient validator for CEATC Step 1 modules (deleted after use).

Runs the ceatc package against the two existing ByteTrack CSVs, writes
feature outputs under ceatc_runs/features only, and reports PASS/FAIL
validation results. No models, datasets, or existing outputs are touched.
"""

import csv
import math
import statistics
import sys
from dataclasses import asdict, fields
from pathlib import Path

sys.path.insert(0, r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System')

from tqdm import tqdm

from ceatc.io.tracks import TrackDataset, TrackParseError
from ceatc.motion.trajectories import build_track_trajectories, geometry_of
from ceatc.reliability.track_quality import compute_all, quality_rows

ROOT = Path(r'D:\Projects\Accident detection\AI-Smart-Accident-Detection-System')
OUT = ROOT / 'ceatc_runs' / 'features'
OUT.mkdir(parents=True, exist_ok=True)

INPUTS = {
    'accident': (ROOT / 'testing' / 'bytetrack_pilot_Town07'
                 / 'tracking_results.csv', 20.0),
    'negative': (ROOT / 'testing' / 'bytetrack_negative_2'
                 / 'tracking_results.csv', 30.0),
}

checks = []


def check(name, condition, detail=''):
    status = 'PASS' if condition else 'FAIL'
    checks.append((status, name, detail))
    print(f'[{status}] {name}' + (f' :: {detail}' if detail else ''))


def write_csv(path, rows, fieldnames):
    with open(path, 'w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f'wrote {path} ({len(rows)} rows)')


def speed_windows(samples, windows):
    """Window mean/median px/s using only consecutive-frame steps."""
    consecutive = [s for s in samples if s.frame_gap == 1]
    result = {}
    for lo, hi in windows:
        values = [s.speed_px_per_second for s in consecutive
                  if lo <= s.frame <= hi]
        if values:
            result[(lo, hi)] = (statistics.mean(values),
                                statistics.median(values), len(values))
    return result


datasets = {}
trajectories = {}
qualities = {}

for tag, (path, fps) in INPUTS.items():
    print(f'\n== loading {tag}: {path} (fps={fps}) ==')
    dataset = TrackDataset.load_csv(path)
    datasets[tag] = dataset
    check(f'{tag}: observations preserved',
          len(dataset.observations) == (1112 if tag == 'accident' else 3769),
          f'{len(dataset.observations)} rows')
    check(f'{tag}: unique track IDs',
          len(dataset.track_ids) == (6 if tag == 'accident' else 138),
          f'{len(dataset.track_ids)} ids')
    frame_range = (dataset.frame_min, dataset.frame_max)
    expected_range = (0, 308) if tag == 'accident' else (0, 393)
    check(f'{tag}: frame range', frame_range == expected_range,
          f'{frame_range[0]}-{frame_range[1]}')

    grouped = dataset.by_track()
    samples = []
    motion_fields = [f.name for f in fields(
        __import__('ceatc.motion.trajectories', fromlist=['MotionSample'])
        .MotionSample)]
    for track_id in tqdm(sorted(grouped), desc=f'{tag} trajectories',
                         unit='track'):
        samples.extend(build_track_trajectories(grouped[track_id], fps))
    trajectories[tag] = samples
    check(f'{tag}: trajectory samples equal observations',
          len(samples) == len(dataset.observations),
          f'{len(samples)} samples')
    first_notes = sum(1 for s in samples
                      if s.note == 'first observation of track; '
                      'no previous observation')
    check(f'{tag}: exactly one first-observation note per track',
          first_notes == len(dataset.track_ids), f'{first_notes} notes')
    duplicate_notes = sum(1 for s in samples if 'duplicate-frame' in s.note)
    check(f'{tag}: no duplicate-frame observations', duplicate_notes == 0,
          f'{duplicate_notes} duplicates')
    missing_motion = sum(1 for s in samples if s.prev_frame is None)
    check(f'{tag}: unavailable motion explicitly marked',
          missing_motion == len(dataset.track_ids),
          f'{missing_motion} marked rows')

    quality_list = compute_all(dataset, fps)
    qualities[tag] = quality_list
    write_csv(OUT / f'reliability_{tag}.csv', quality_rows(quality_list),
              [f.name for f in fields(
                  __import__('ceatc.reliability.track_quality',
                             fromlist=['TrackQuality']).TrackQuality)])
    write_csv(OUT / f'trajectory_{tag}.csv', [asdict(s) for s in samples],
              motion_fields)

# --- Negative-control continuity statistics (definitions that match) ------

neg = qualities['negative']
check('negative: tracks with <= 5 observed frames',
      sum(1 for q in neg if q.observed_frames <= 5) == 54,
      f'{sum(1 for q in neg if q.observed_frames <= 5)}')
check('negative: tracks with <= 10 observed frames',
      sum(1 for q in neg if q.observed_frames <= 10) == 74,
      f'{sum(1 for q in neg if q.observed_frames <= 10)}')
check('negative: tracks with any missing frames',
      sum(1 for q in neg if q.missing_frames > 0) == 77,
      f'{sum(1 for q in neg if q.missing_frames > 0)}')
check('negative: tracks with max missing gap > 5 frames',
      sum(1 for q in neg if q.max_missing_gap > 5) == 30,
      f'{sum(1 for q in neg if q.max_missing_gap > 5)}')
supplementary_step_gt5 = sum(1 for q in neg if q.max_missing_gap >= 5)

# --- Accident pilot pair 4-6 and track speed reproduction ---------------

acc = datasets['accident']
grouped = acc.by_track()


def centre(observation):
    geometry = geometry_of(observation)
    return geometry.cx, geometry.cy


track4 = {o.frame: o for o in grouped[4]}
track6 = {o.frame: o for o in grouped[6]}
common = sorted(set(track4) & set(track6))
distances = {f: math.hypot(*(a - b for a, b in
                             zip(centre(track4[f]), centre(track6[f]))))
             for f in common}
min_frame = min(distances, key=distances.get)
check('accident: pair 4-6 minimum centre distance ~143.3 px at frame 113',
      min_frame == 113 and abs(distances[113] - 143.3) < 0.05,
      f'min {distances[min_frame]:.1f} px at frame {min_frame}; '
      f'frame 113 distance {distances[113]:.1f} px')

WINDOWS = [(80, 109), (110, 119), (120, 151), (152, 190)]
EXPECTED_4 = {(80, 109): (242.40, 239.62), (110, 119): (120.92, 71.40),
              (120, 151): (3.89, 3.48), (152, 190): (1.58, 0.54)}
EXPECTED_6 = {(80, 109): (324.92, 325.06), (110, 119): (170.19, 165.79),
              (120, 151): (3.76, 2.80), (152, 190): (0.32, 0.28)}

for track_id, expected in ((4, EXPECTED_4), (6, EXPECTED_6)):
    samples = build_track_trajectories(grouped[track_id], 20.0)
    measured = speed_windows(samples, WINDOWS)
    ok = all(abs(measured[w][0] - expected[w][0]) < 0.01
             and abs(measured[w][1] - expected[w][1]) < 0.01
             for w in WINDOWS)
    detail = '; '.join(
        f'{lo}-{hi}: mean {measured[(lo, hi)][0]:.2f} '
        f'median {measured[(lo, hi)][1]:.2f}'
        for lo, hi in WINDOWS)
    check(f'accident: track {track_id} speed windows reproduce legacy values',
          ok, detail)

# Methodological comparison for negative tracks (gap-aware vs legacy).
for track_id in (41, 127):
    samples = build_track_trajectories(grouped_neg := datasets['negative']
                                       .by_track()[track_id], 30.0)
    measured = speed_windows(samples, [(52, 80), (81, 100), (101, 120)])
    print(f'[INFO] negative track {track_id} gap-aware consecutive-only '
          f'speeds: '
          + '; '.join(f'{lo}-{hi}: {v[0]:.2f}/{v[1]:.2f}'
                      for (lo, hi), v in measured.items()))

# --- Malformed-input behaviour -------------------------------------------

def expect_parse_error(name, header, rows):
    try:
        TrackDataset.load_rows(header, rows)
    except TrackParseError as exc:
        check(name, True, str(exc)[:90])
        return
    check(name, False, 'no TrackParseError raised')


expect_parse_error('malformed: wrong header rejected',
                   ['frame', 'track_id', 'oops'], [['0', '1', 'x']])
expect_parse_error('malformed: degenerate bbox rejected',
                   ['frame', 'track_id', 'class', 'confidence',
                    'x1', 'y1', 'x2', 'y2'],
                   [['0', '1', 'Car', '0.9', '10', '10', '5', '20']])
expect_parse_error('malformed: empty input rejected',
                   ['frame', 'track_id', 'class', 'confidence',
                    'x1', 'y1', 'x2', 'y2'], [])
expect_parse_error('malformed: non-numeric field rejected',
                   ['frame', 'track_id', 'class', 'confidence',
                    'x1', 'y1', 'x2', 'y2'],
                   [['0', '1', 'Car', 'abc', '10', '10', '20', '20']])

# --- Summary file ---------------------------------------------------------

failed = [c for c in checks if c[0] == 'FAIL']
summary = OUT / 'validation_summary.md'
lines = [
    '# CEATC Step 1 Validation Summary',
    '',
    'Modules: ceatc.io.tracks, ceatc.motion.trajectories, '
    'ceatc.reliability.track_quality.',
    'Inputs (read-only):',
    f'- {INPUTS["accident"][0]} (fps 20)',
    f'- {INPUTS["negative"][0]} (fps 30)',
    '',
    '## Checks',
    '',
]
for status, name, detail in checks:
    lines.append(f'- **{status}** {name}' + (f' — {detail}' if detail else ''))
lines.extend([
    '',
    '## Methodological notes',
    '',
    '- Speeds are gap-aware: displacement between successive observed frames '
    'divided by the actual frame gap, then multiplied by video FPS. Missing '
    'observations are never treated as consecutive frames and are never '
    'interpolated.',
    '- The legacy accident-track speed windows were originally computed with '
    'the same consecutive-frame convention, so they reproduce exactly here '
    'for tracks 4 and 6 (dense coverage).',
    '- The legacy negative-pair speeds (tracks 41/127) were computed with a '
    'gap-ignoring convention (displacement x FPS regardless of gap), which '
    'inflates values across missing frames. This validator deliberately does '
    'NOT reproduce those numbers; the printed gap-aware values are the '
    'canonical CEATC convention. This is the documented methodological '
    'difference, not a validation failure.',
    '- Supplementary (not pass/fail): tracks whose maximum missing gap is '
    f'>= 5 frames number {supplementary_step_gt5}; the pass/fail statistic '
    'uses the previously established "> 5 missing frames" definition.',
    '- No thresholds, weights, classifications, models, or dataset writes are '
    'involved in Step 1.',
    '',
    f'Overall: {"PASS" if not failed else "FAIL"} '
    f'({len(checks) - len(failed)} passed, {len(failed)} failed).',
    '',
    '## Output files',
    '',
    f'- reliability_accident.csv, reliability_negative.csv '
    f'(per-track reliability) in {OUT}',
    f'- trajectory_accident.csv, trajectory_negative.csv '
    f'(per-observation motion) in {OUT}',
])
summary.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(f'\nwrote {summary}')
print(f'OVERALL: {"PASS" if not failed else "FAIL"} '
      f'({len(checks) - len(failed)} passed, {len(failed)} failed)')
sys.exit(1 if failed else 0)

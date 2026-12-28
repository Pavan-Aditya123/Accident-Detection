# CEATC Step 1 Validation Summary

Modules: ceatc.io.tracks, ceatc.motion.trajectories, ceatc.reliability.track_quality.
Inputs (read-only):
- D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\testing\bytetrack_pilot_Town07\tracking_results.csv (fps 20)
- D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\testing\bytetrack_negative_2\tracking_results.csv (fps 30)

## Checks

- **PASS** accident: observations preserved — 1112 rows
- **PASS** accident: unique track IDs — 6 ids
- **PASS** accident: frame range — 0-308
- **PASS** accident: trajectory samples equal observations — 1112 samples
- **PASS** accident: exactly one first-observation note per track — 6 notes
- **PASS** accident: no duplicate-frame observations — 0 duplicates
- **PASS** accident: unavailable motion explicitly marked — 6 marked rows
- **PASS** negative: observations preserved — 3769 rows
- **PASS** negative: unique track IDs — 138 ids
- **PASS** negative: frame range — 0-393
- **PASS** negative: trajectory samples equal observations — 3769 samples
- **PASS** negative: exactly one first-observation note per track — 138 notes
- **PASS** negative: no duplicate-frame observations — 0 duplicates
- **PASS** negative: unavailable motion explicitly marked — 138 marked rows
- **PASS** negative: tracks with <= 5 observed frames — 54
- **PASS** negative: tracks with <= 10 observed frames — 74
- **PASS** negative: tracks with any missing frames — 77
- **PASS** negative: tracks with max missing gap > 5 frames — 30
- **PASS** accident: pair 4-6 minimum centre distance ~143.3 px at frame 113 — min 143.3 px at frame 113; frame 113 distance 143.3 px
- **PASS** accident: track 4 speed windows reproduce legacy values — 80-109: mean 242.40 median 239.62; 110-119: mean 120.92 median 71.40; 120-151: mean 3.89 median 3.48; 152-190: mean 1.58 median 0.54
- **PASS** accident: track 6 speed windows reproduce legacy values — 80-109: mean 324.92 median 325.06; 110-119: mean 170.19 median 165.79; 120-151: mean 3.76 median 2.80; 152-190: mean 0.32 median 0.28
- **PASS** malformed: wrong header rejected — tracking CSV header does not match the required schema ['frame', 'track_id', 'class', 'con
- **PASS** malformed: degenerate bbox rejected — row 2: degenerate bounding box (x1=10.0, y1=10.0, x2=5.0, y2=20.0); require x2 > x1 and y2
- **PASS** malformed: empty input rejected — tracking CSV contains no data rows (source: <stream>)
- **PASS** malformed: non-numeric field rejected — row 2: field 'confidence' is not numeric (value 'abc')

## Methodological notes

- Speeds are gap-aware: displacement between successive observed frames divided by the actual frame gap, then multiplied by video FPS. Missing observations are never treated as consecutive frames and are never interpolated.
- The legacy accident-track speed windows were originally computed with the same consecutive-frame convention, so they reproduce exactly here for tracks 4 and 6 (dense coverage).
- The legacy negative-pair speeds (tracks 41/127) were computed with a gap-ignoring convention (displacement x FPS regardless of gap), which inflates values across missing frames. This validator deliberately does NOT reproduce those numbers; the printed gap-aware values are the canonical CEATC convention. This is the documented methodological difference, not a validation failure.
- Supplementary (not pass/fail): tracks whose maximum missing gap is >= 5 frames number 37; the pass/fail statistic uses the previously established "> 5 missing frames" definition.
- No thresholds, weights, classifications, models, or dataset writes are involved in Step 1.

Overall: PASS (25 passed, 0 failed).

## Output files

- reliability_accident.csv, reliability_negative.csv (per-track reliability) in D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\ceatc_runs\features
- trajectory_accident.csv, trajectory_negative.csv (per-observation motion) in D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\ceatc_runs\features

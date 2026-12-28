# Test Set Reservation Report

## Executive Summary

An independent synthetic test set of 331 videos has been reserved from the ACCIDENT Benchmark dataset. This test set is completely disjoint from the pilot training/validation dataset and will serve as the held-out evaluation set for the YOLO26s accident detection model.

## Dataset Overview

### Source Archive
- **Path:** `datasets/act/archive.zip`
- **Total synthetic videos:** 2,211
- **Total real videos:** 2,027

### Pilot Dataset (Existing)
- **Location:** `pilot_yolo_dataset`
- **Videos:** 100 (80 train, 20 val)
- **Selection seed:** 42
- **Purpose:** Initial training and validation

### Test Set (Reserved)
- **Videos:** 331
- **Selection seed:** 123
- **Purpose:** Independent evaluation (never used for training/validation)

## Selection Methodology

### Step 1: Identify Pilot Dataset Videos
- Replicated the pilot dataset selection logic using seed 42
- Randomly shuffled the 2,211 synthetic videos
- Selected the first 100 videos
- Extracted video names for exclusion

### Step 2: Exclude Pilot Videos
- Removed the 100 pilot videos from the pool
- Remaining pool: 2,111 videos

### Step 3: Select Test Videos
- Used a different random seed (123) for independence
- Randomly shuffled the remaining 2,111 videos
- Selected the first 331 videos
- Ensured diversity through random sampling

### Step 4: Verify Zero Overlap
- Compared pilot video names with test video names
- Confirmed zero overlap
- Status: **VERIFIED**

## Distribution Analysis

### Pilot Dataset Distribution

**By Accident Type:**
- t-bone: 21 (21%)
- rear-end: 42 (42%)
- sideswipe: 19 (19%)
- head-on: 17 (17%)
- single: 1 (1%)

**By Weather:**
- night: 23 (23%)
- clear: 20 (20%)
- wet: 23 (23%)
- rain: 19 (19%)
- sunset: 15 (15%)

### Test Set Distribution

**By Accident Type:**
- rear-end: 105 (31.7%)
- head-on: 80 (24.2%)
- sideswipe: 70 (21.1%)
- t-bone: 61 (18.4%)
- single: 15 (4.5%)

**By Weather:**
- clear: 82 (24.8%)
- night: 72 (21.8%)
- sunset: 67 (20.2%)
- wet: 63 (19.0%)
- rain: 47 (14.2%)

### Diversity Assessment
The test set maintains good diversity across:
- All 5 accident types represented
- All 5 weather conditions represented
- No single type or weather dominates (>32% max)
- Distribution roughly proportional to overall dataset

## Files Generated

### 1. synthetic_test_videos.csv
**Location:** `dataset_splits/synthetic_test_videos.csv`

**Columns:**
- rgb_path: Path to video in archive
- annotations_path: Path to JSON annotation in archive
- type: Accident type
- weather: Weather condition
- no_frames: Total video frames
- width: Video width (1920)
- height: Video height (1080)
- accident_frame: Frame where accident occurs
- annotations_start_offset: Offset for frame mapping

**Rows:** 331

### 2. test_set_metadata.json
**Location:** `dataset_splits/test_set_metadata.json`

**Contents:**
- test_seed: 123
- pilot_seed: 42
- num_test_videos: 331
- num_pilot_videos: 100
- total_synthetic_videos: 2211
- remaining_after_pilot: 2111
- selection_method: Random sampling with fixed seed after excluding pilot videos
- pilot_video_names: List of 100 pilot video names
- test_video_names: List of 331 test video names
- overlap_count: 0
- overlap_videos: []

## Verification Results

### Overlap Check
- Pilot videos: 100
- Test videos: 331
- Overlap: **0**
- Status: **NO OVERLAP - VERIFIED**

### Integrity Checks
- All test videos exist in metadata-synthetic.csv
- All test videos have corresponding annotation paths
- No test video appears in pilot dataset
- Random seeds are different (42 vs 123)
- Selection method is reproducible

## Usage Guidelines

### Important Restrictions
1. **Test videos must never be used for training**
2. **Test videos must never be used for validation**
3. **Test videos must only be used for final model evaluation**
4. **Do not extract test videos until final evaluation**
5. **Do not generate YOLO labels for test set until final evaluation**

### Reproducibility
To reproduce the exact same test set:
1. Use seed 42 to identify pilot videos
2. Exclude those 100 videos from the pool
3. Use seed 123 to select 331 videos from remaining pool
4. The resulting set will be identical

## Next Steps

1. **Training Phase:** Use pilot dataset (80 train, 20 val)
2. **Model Development:** Train YOLO26s on pilot dataset
3. **Validation:** Monitor performance on pilot val set
4. **Final Evaluation:** Extract and process test set only when ready for final evaluation
5. **Reporting:** Report test set performance as the final metric

## Conclusion

The synthetic test set has been successfully reserved with:
- 331 distinct videos
- Zero overlap with pilot dataset
- Good diversity across accident types and weather
- Reproducible selection methodology
- Clear documentation and metadata

The test set is ready for use when the model is ready for final evaluation.

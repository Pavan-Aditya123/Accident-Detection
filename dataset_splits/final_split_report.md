# Final Train/Val/Test Split Report

## Executive Summary

The final video-level train/validation/test split for YOLO26s training has been created from the ACCIDENT Benchmark synthetic dataset. The split includes the existing pilot dataset and preserves the independent test set, with zero overlap between all three splits.

## Dataset Overview

### Source
- **Archive:** `datasets/act/archive.zip`
- **Total synthetic videos:** 2,211

### Final Split Configuration
- **Train:** 1,548 videos (includes 80 pilot train videos)
- **Validation:** 332 videos (includes 20 pilot val videos)
- **Test:** 331 videos (independent test set, unchanged)
- **Total:** 2,211 videos

### Split Ratios
- Train: 70.0%
- Validation: 15.0%
- Test: 15.0%

## Selection Methodology

### Step 1: Recover Pilot Dataset Videos
- Used seed 42 to replicate pilot dataset selection
- Identified 80 pilot training videos
- Identified 20 pilot validation videos
- Extracted video names for exclusion

### Step 2: Preserve Test Set
- Read existing `synthetic_test_videos.csv` (331 videos)
- Preserved exactly as-is
- No modifications to test set

### Step 3: Calculate Remaining Pool
- Excluded: 80 pilot train + 20 pilot val + 331 test = 431 videos
- Remaining pool: 1,780 videos

### Step 4: Select Additional Videos
- Used seed 456 for final split selection
- Randomly shuffled remaining 1,780 videos
- Selected 1,468 for additional training
- Selected 312 for additional validation

### Step 5: Verify Zero Overlap
- Train-Val overlap: 0
- Train-Test overlap: 0
- Val-Test overlap: 0
- Status: **VERIFIED**

## Distribution Analysis

### Training Set (1,548 videos)

**By Accident Type:**
- rear-end: 556 (35.9%)
- head-on: 417 (26.9%)
- sideswipe: 277 (17.9%)
- t-bone: 254 (16.4%)
- single: 44 (2.8%)

**By Weather:**
- clear: 364 (23.5%)
- sunset: 324 (20.9%)
- wet: 314 (20.3%)
- night: 301 (19.4%)
- rain: 245 (15.8%)

### Validation Set (332 videos)

**By Accident Type:**
- rear-end: 133 (40.1%)
- head-on: 91 (27.4%)
- sideswipe: 58 (17.5%)
- t-bone: 43 (13.0%)
- single: 7 (2.1%)

**By Weather:**
- night: 76 (22.9%)
- sunset: 70 (21.1%)
- clear: 69 (20.8%)
- wet: 67 (20.2%)
- rain: 50 (15.1%)

### Test Set (331 videos)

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

### Distribution Assessment
- All 5 accident types represented in all splits
- All 5 weather conditions represented in all splits
- Distributions are roughly proportional across splits
- No single type or weather dominates (>40% max in any split)
- Good diversity maintained

## Files Generated

### 1. train_videos.csv
**Location:** `dataset_splits/train_videos.csv`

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
- split: 'train'

**Rows:** 1,548

### 2. val_videos.csv
**Location:** `dataset_splits/val_videos.csv`

**Columns:** Same as train_videos.csv

**Rows:** 332

### 3. synthetic_test_videos.csv
**Location:** `dataset_splits/synthetic_test_videos.csv`

**Status:** Unchanged from previous reservation

**Rows:** 331

### 4. final_split_metadata.json
**Location:** `dataset_splits/final_split_metadata.json`

**Contents:**
- pilot_seed: 42
- final_seed: 456
- target_train: 1548
- target_val: 332
- target_test: 331
- actual_train: 1548
- actual_val: 332
- actual_test: 331
- pilot_train_count: 80
- pilot_val_count: 20
- additional_train_count: 1468
- additional_val_count: 312
- total_synthetic: 2211
- train_val_overlap: 0
- train_test_overlap: 0
- val_test_overlap: 0
- Distribution statistics

## Verification Results

### Count Verification
- Target train: 1,548 → Actual: 1,548 ✓
- Target val: 332 → Actual: 332 ✓
- Target test: 331 → Actual: 331 ✓
- Total: 2,211 ✓

### Overlap Verification
- Train-Val overlap: 0 ✓
- Train-Test overlap: 0 ✓
- Val-Test overlap: 0 ✓

### Pilot Dataset Preservation
- Pilot train videos: 80 included in train set ✓
- Pilot val videos: 20 included in val set ✓
- Test set: 331 videos unchanged ✓

### Reproducibility
To reproduce the exact same split:
1. Use seed 42 to identify pilot videos (first 100)
2. Split pilot: first 80 = train, last 20 = val
3. Use seed 456 to shuffle remaining 1,780 videos
4. Select first 1,468 = additional train
5. Select next 312 = additional val
6. Test set from existing synthetic_test_videos.csv

## Usage Guidelines

### Training Phase
1. Use `train_videos.csv` for YOLO26s training
2. Extract videos and convert annotations to YOLO format
3. Use frame mapping: `video_frame = JSON_iteration - annotations_start_offset`
4. Apply class mapping: Car=14→0, Truck=15→1, Bus=16→2, Motorcycle=18→3, Van=29→4

### Validation Phase
1. Use `val_videos.csv` for validation during training
2. Monitor metrics on val set
3. Do not use val videos for training

### Test Phase
1. Use `synthetic_test_videos.csv` for final evaluation only
2. Extract and process test set only when ready for final evaluation
3. Report test set performance as the final metric
4. Never use test videos for training or validation

## Next Steps

1. **Dataset Conversion:** Convert train_videos.csv to full YOLO dataset
2. **Model Training:** Train YOLO26s on training set
3. **Validation:** Monitor performance on validation set
4. **Final Evaluation Process:**
   - When model is ready, extract test set videos
   - Convert test annotations to YOLO format
   - Run inference on test set
   - Report final metrics

## Important Notes

1. **Test Set Independence:** The 331-video test set is completely independent and must never be used for training or validation.

2. **Pilot Dataset Integration:** The existing pilot dataset (80 train, 20 val) is integrated into the final splits, ensuring continuity with previous work.

3. **Frame-Level Consistency:** All frames from a single video remain in the same split (video-level split).

4. **Reproducibility:** The split is fully reproducible using the documented seeds and methodology.

5. **No Data Leakage:** Zero overlap between splits ensures no data leakage during training.

## Conclusion

The final train/val/test split has been successfully created with:
- 1,548 training videos
- 332 validation videos
- 331 test videos (independent)
- Zero overlap between all splits
- Good diversity across accident types and weather
- Full reproducibility
- Clear documentation

The split is ready for YOLO26s dataset conversion and model training.

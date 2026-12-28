# ACCIDENT Benchmark 2026 Dataset Inspection Report

**Date:** December 7, 2026  
**Project:** AI-Based Intelligent Road Accident Detection and Severity Assessment System  
**Dataset Source:** Kaggle - ACCIDENT Benchmark 2026  
**Dataset Location:** `D:\Projects\Accident detection\AI-Smart-Accident-Detection-System\datasets\act\archive.zip`

---

## 1. ZIP File Information

| Property | Value |
|----------|-------|
| **Filename** | archive.zip |
| **Compressed Size** | 16,758,864,720 bytes (15.61 GB) |
| **Uncompressed Size** | 20,158,641,093 bytes (18.77 GB) |
| **Total Files** | 6,452 |
| **Corruption Status** | No CRC errors detected |

---

## 2. Dataset Folder Structure

```
archive.zip
├── annotation_classes.yaml
├── metadata-real.csv
├── metadata-synthetic.csv
├── real_videos/
│   └── [2,027 MP4 video files]
└── synthetic_videos/
    ├── videos/
    │   ├── rear-end/
    │   │   └── [Town03, Town04, Town05, Town06, Town07, Town10HD videos]
    │   ├── sideswipe/
    │   │   └── [Town04, Town05, Town06 videos]
    │   ├── single/
    │   │   └── [Town07, Town10HD videos]
    │   └── t-bone/
    │       └── [Town03, Town07, Town10HD videos]
    └── annotations/
        └── [JSON.GZ annotation files]
```

---

## 3. Video Counts and Categories

| Category | Count | Total Size | Avg Size | Min Size | Max Size |
|----------|-------|------------|----------|----------|----------|
| **Real CCTV Videos** | 2,027 | 4.58 GB | 2.43 MB | 25 KB | 40.9 MB |
| **Synthetic CARLA Videos** | 2,213 | 10.93 GB | 5.31 MB | 828 KB | 27.0 MB |
| **Total Videos** | 4,240 | 15.51 GB | - | - | - |

### Accident Type Breakdown

**Real Videos (from metadata-real.csv):**
- rear-end
- t-bone
- single

**Synthetic Videos (from metadata-synthetic.csv):**
- rear-end
- sideswipe
- single
- t-bone

---

## 4. Real vs Synthetic Video Separation

✅ **Clearly separated** into distinct directories:
- `real_videos/` - Contains all real CCTV footage
- `synthetic_videos/` - Contains all CARLA simulator footage

**Key Differences:**
- Real videos: Variable quality (Very_Poor, Poor), mixed resolutions (1080p, 4K), actual geographic regions (Georgia, Virginia, World)
- Synthetic videos: Consistent quality, fixed resolution (1080p), CARLA town maps (Town03, Town04, Town05, Town06, Town07, Town10HD)

---

## 5. Annotation Availability and Formats

### Available Annotation Files

1. **annotation_classes.yaml** - Class definitions for semantic segmentation
2. **metadata-real.csv** - Real video metadata and annotations
3. **metadata-synthetic.csv** - Synthetic video metadata and annotations
4. **synthetic_videos/annotations/*.json.gz** - Per-video frame-level annotations (compressed JSON)

### Annotation Classes (23 categories)

```
0: Unlabeled          12: Pedestrian      20: Static
1: Roads              13: Rider           21: Dynamic
2: SideWalks          14: Car             22: Other
3: Building           15: Truck           29: Van
4: Wall               16: Bus
5: Fence              17: Train
6: Pole               18: Motorcycle
7: TrafficLight       19: Bicycle
8: TrafficSign
9: Vegetation
10: Terrain
11: Sky
```

### Metadata Structure

**Real Videos (metadata-real.csv):**
- Columns: path, type, rollover, accident_time, accident_frame, center_x, center_y, x1, y1, x2, y2, region, scene_layout, weather, day_time, quality, no_frames, duration, height, width, split_in_distribution, split_geo_aware
- Total entries: 2,029 (including header)

**Synthetic Videos (metadata-synthetic.csv):**
- Columns: rgb_path, annotations_path, type, accident_time, accident_frame, center_x, center_y, x1, y1, x2, y2, map, weather, camera_position, no_frames, duration, height, width, annotations_start_offset
- Total entries: 2,213 (including header)

---

## 6. Temporal and Spatial Information

### ✅ Available Information

| Information Type | Real Videos | Synthetic Videos |
|------------------|-------------|------------------|
| **Accident Time (seconds)** | ✅ Yes | ✅ Yes |
| **Accident Frame Number** | ✅ Yes | ✅ Yes |
| **Bounding Box (x1, y1, x2, y2)** | ✅ Yes | ✅ Yes |
| **Center Point (center_x, center_y)** | ✅ Yes | ✅ Yes |
| **Collision Category** | ✅ Yes | ✅ Yes |
| **Trajectory Information** | ❌ No | ❌ No |
| **Frame-level Annotations** | ❌ No | ✅ Yes (JSON.GZ) |

### Collision Categories

- **rear-end** - Rear-end collisions
- **t-bone** - T-bone (side) collisions
- **sideswipe** - Sideswipe collisions (synthetic only)
- **single** - Single-vehicle accidents

---

## 7. Environmental Metadata Availability

### Weather Conditions

| Condition | Real Videos | Synthetic Videos |
|-----------|-------------|------------------|
| **normal** | ✅ Yes | - |
| **clear** | - | ✅ Yes |
| **rain** | - | ✅ Yes |
| **wet** | - | ✅ Yes |
| **night** | ✅ Yes | ✅ Yes |
| **sunset** | - | ✅ Yes |

### Lighting Conditions (Day Time)

- **day** - Daytime
- **night** - Nighttime
- **sunset** - Sunset (synthetic only)

### Scene Layout

- **highway** - Highway scenes
- **signalized_intersection** - Signalized intersections
- Various CARLA town maps (Town03, Town04, Town05, Town06, Town07, Town10HD)

### Geographic Regions (Real Videos Only)

- Georgia
- Virginia
- World

### Camera Positions (Synthetic Videos Only)

- Multiple camera angles (numeric IDs 0-68)

---

## 8. License and Redistribution Information

❌ **No README file found**  
❌ **No license file found**  
❌ **No documentation file found**

**Note:** The dataset was downloaded from Kaggle. License and redistribution terms must be verified on the Kaggle dataset page before using in research or publications.

---

## 9. Data Quality Assessment

### Corrupted Files
- ✅ **No corruption detected** - ZIP CRC validation passed

### Duplicate Files
- ✅ **No duplicate filenames found**

### Video Quality (Real Videos)
- Quality ratings: Very_Poor, Poor
- Mixed resolutions: 1080p (1920x1080, 1584x1080) and 4K (3840x2160)
- Variable durations: 5.92s to 29.97s

### Video Quality (Synthetic Videos)
- Consistent resolution: 1080p (1920x1080)
- Consistent quality
- Variable durations: ~19-25 seconds

---

## 10. Missing Information and Limitations

### Missing for Research Pipeline

1. **Trajectory Information** - No vehicle trajectory data available
2. **Non-accident Videos** - All videos contain accidents; no negative samples
3. **Frame-level Annotations for Real Videos** - Only bounding box at accident frame
4. **Severity Labels** - No accident severity classification
5. **License Information** - Not included in archive
6. **Documentation** - No README or usage guide

### Limitations for YOLO + ByteTrack/BoT-SORT + CEATC Pipeline

1. **No Negative Samples** - Cannot train binary accident/non-accident classifier
2. **Limited Bounding Boxes** - Only accident frame bounding box, not per-frame tracking
3. **No Trajectory Data** - CEATC collision verification may require trajectory synthesis
4. **Weather Coverage** - Real videos only have "normal" weather; limited day/night coverage
5. **Quality Variance** - Real videos have poor quality ratings

---

## 11. Recommendations for Next Dataset

Based on the research objective to build a unified road accident video dataset for training YOLO + ByteTrack/BoT-SORT + CEATC pipeline across different lighting and weather conditions:

### Required Features for Next Dataset

1. **Non-accident Videos** - Negative samples for binary classification
2. **Per-frame Bounding Boxes** - For object tracking across entire video
3. **Vehicle Trajectories** - For CEATC collision verification
4. **Accident Severity Labels** - For severity assessment
5. **Diverse Weather Conditions** - Rain, fog, snow, clear (for real videos)
6. **Better Quality Real Videos** - Higher resolution and clarity
7. **Clear License Terms** - Academic/research use permitted

### Suggested Datasets to Consider

1. **CAD (Car Accident Dataset)** - Contains accident and non-accident videos
2. **A3D (Anomaly Detection in Driving)** - Has diverse weather conditions
3. **DADA (Dresden Accident Dataset)** - Frame-level annotations
4. **YouTube-based datasets** - For additional real-world footage

### Current Dataset Suitability

**ACCIDENT Benchmark 2026 is suitable for:**
- ✅ Accident detection training (positive samples only)
- ✅ Collision type classification (rear-end, t-bone, sideswipe, single)
- ✅ Weather-condition training (synthetic videos)
- ✅ Day/night condition training

**ACCIDENT Benchmark 2026 is NOT suitable for:**
- ❌ Binary accident/non-accident classification
- ❌ Multi-object tracking (limited bounding boxes)
- ❌ Trajectory-based collision verification
- ❌ Severity assessment (no severity labels)

---

## 12. Summary

The ACCIDENT Benchmark 2026 dataset provides a substantial collection of 4,240 accident videos (2,027 real, 2,213 synthetic) with temporal accident timestamps, collision categories, and bounding boxes. The dataset is well-organized with clear separation between real and synthetic videos. However, it lacks non-accident samples, per-frame annotations, trajectory information, and severity labels, which are critical for the complete YOLO + ByteTrack/BoT-SORT + CEATC pipeline.

**Recommendation:** Use this dataset for accident detection and collision type classification, but supplement with additional datasets that provide negative samples, per-frame tracking annotations, and trajectory data for the complete research pipeline.

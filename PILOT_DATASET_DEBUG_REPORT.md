# PILOT DATASET DEBUG REPORT

## Executive Summary

The initial pilot dataset creation failed due to three critical issues:
1. **Incorrect class mapping** - Used wrong tag IDs from annotation_classes.yaml
2. **Insufficient video selection** - Only 25 videos selected instead of 100 due to flawed selection logic
3. **Zero frames processed** - All frames were filtered out due to incorrect class tags

After debugging and fixing these issues, a 2-video test successfully extracted 96 frames with 1,338 object annotations.

## Issues Identified

### Issue 1: Incorrect Class Mapping

**Problem:**
- Original script mapped tag IDs based on assumed values
- Used tag 13 for "Rider" instead of tag 18 for "Motorcycle"
- Used tag 2 for "Car" instead of tag 14

**Root Cause:**
- Script did not read the actual annotation_classes.yaml file
- Assumed tag IDs without verification

**Correct Mapping from annotation_classes.yaml:**
```
0: Unlabeled
1: Roads
2: SideWalks
3: Building
4: Wall
5: Fence
6: Pole
7: TrafficLight
8: TrafficSign
9: Vegetation
10: Terrain
11: Sky
12: Pedestrian
13: Rider
14: Car
15: Truck
16: Bus
17: Train
18: Motorcycle
19: Bicycle
20: Static
21: Dynamic
22: Other
29: Van
```

**Corrected Road-User Classes:**
- Car: tag 14 → YOLO ID 0
- Truck: tag 15 → YOLO ID 1
- Bus: tag 16 → YOLO ID 2
- Motorcycle: tag 18 → YOLO ID 3
- Van: tag 29 → YOLO ID 4

**Corrected Excluded Classes:**
- Pedestrian: tag 12
- Bicycle: tag 19

### Issue 2: Insufficient Video Selection

**Problem:**
- Requested 100 videos but only 25 were selected
- Selection logic used type-weather grouping
- Only 25 unique type-weather combinations exist in the dataset

**Root Cause:**
- Script selected one video per (accident_type, weather) group
- Did not account for multiple videos within the same group

**Fix:**
- Changed from group-based selection to random selection
- Randomly samples 100 videos from the 2,211 available
- Maintains diversity through random sampling with fixed seed

### Issue 3: Zero Frames Processed

**Problem:**
- All 25 selected videos processed 0 frames
- No object annotations were generated
- 74 excluded objects were reported (from class filtering)

**Root Cause:**
- Incorrect class tags caused all objects to be filtered out
- Original script used tag IDs that didn't match actual object tags
- Objects with tags 14, 15, 16, 18, 29 were not recognized as valid classes

**Verification:**
- Diagnostic test showed sample object tags: [15, 14, 15, 14, 14]
- These correspond to Truck, Car, Truck, Car, Car
- Original script's target tags [2, 3, 4, 13, 29] did not match any actual objects

## Test Results (2 Videos)

### Configuration
- Videos tested: 2
- Train/Val split: 0.8/0.2
- Random seed: 42
- Frame sampling: Every 10th frame

### Results
- **Total frames extracted:** 96
- **Total object annotations:** 1,338
- **Rejected bounding boxes:** 0
- **Excluded objects (pedestrian/bicycle):** 34

### Class Distribution (Included)
- Car: 912
- Truck: 310
- Bus: 72
- Motorcycle: 44
- Van: 0 (not present in test videos)

### Class Distribution (Excluded)
- Bicycle: 34
- Pedestrian: 0

### Frame Mapping Verification
- Formula: `video_frame = JSON_iteration - annotations_start_offset`
- Tested on 3 videos
- All calculated frame indices were within valid range
- OpenCV successfully decoded frames at calculated indices

### Bounding Box Validation
- Format: `[[x1, y1], [x2, y2]]` (pixel coordinates)
- All boxes had valid ordering (x1 < x2, y1 < y2)
- All boxes were within frame boundaries (1920x1080)
- No boxes rejected during conversion

## Fixes Applied

1. **Read annotation_classes.yaml** to obtain correct tag IDs
2. **Updated class mapping** to use verified tag IDs
3. **Changed video selection** from group-based to random sampling
4. **Fixed excluded class tags** to match actual YAML values
5. **Added diagnostic logging** to track frame processing

## Next Steps

1. Run full 100-video dataset creation using fixed script
2. Verify final dataset statistics
3. Validate random sample of images and labels
4. Proceed to YOLO26s training if validation succeeds

## Conclusion

The root causes have been identified and fixed. The 2-video test demonstrates that:
- Frame extraction works correctly
- Class mapping is now accurate
- Bounding box conversion is valid
- YOLO label files are generated correctly

The fixed script is ready for full 100-video dataset creation.

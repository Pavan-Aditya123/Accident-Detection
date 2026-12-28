# YOLO26 / ByteTrack Exploratory Experiment Report

Project: `D:\Projects\Accident detection\AI-Smart-Accident-Detection-System`
Report file: `research_reports\YOLO26_ByteTrack_Exploratory_Experiment_Report.md`

This report documents completed work only. It was produced by read-only
inspection of existing artifacts; nothing was retrained, re-run, or modified.
Numbers are tagged with their verification status:

- **[V-artifact]** — value read directly from an existing artifact file.
- **[V-csv]** — value recomputed from an existing CSV and reproduced exactly.
- **[V-method]** — value reproduced exactly once the generating convention was
  reconstructed; the convention itself is documented below.
- **[U]** — unverified locally: reported value with no local artifact that
  states it, or a method/provenance that could not be confirmed.

---

## 1. Executive Summary

Two lines of exploratory work were completed.

First, YOLO26n and YOLO26s were trained under an identical 10-epoch
configuration (image size 640, batch 32, workers 2, seed 42, deterministic
training, Kaggle Tesla T4 **[U for GPU model]**) on the four-vehicle-class
accident benchmark. YOLO26s achieved higher vehicle-detection quality on both
the validation split and the independent held-out 331-video test set, at the
cost of slower inference and longer training time. These are
**vehicle-detection metrics, not accident-event-detection metrics**: the models
localize Car/Truck/Bus/Motorcycle bounding boxes; nothing in this experiment
classifies whether an accident occurred.

Second, an exploratory ByteTrack pipeline (YOLO26s + ByteTrack) was run on one
positive accident video and one negative control video. In the accident video,
the two interacting track identities showed a rapid pixel-speed decline from
hundreds of px/s to single-digit px/s, with a minimum centre distance at frame
113 and sustained post-contact near-zero motion. The negative control showed
heavier tracker fragmentation and, for the examined track pair, continued
motion rather than a sustained slowdown. However, the negative pair also
achieved closer normalized proximity and far higher bbox overlap than the
accident pair, demonstrating that proximity and overlap alone are
insufficient accident indicators.

A set of CEATC feature candidates (relative approach, sudden deceleration,
post-interaction motion abnormality, temporal persistence) is documented
strictly as hypotheses for future validation. No weights, thresholds,
severity scores, or validated CEATC detection performance exist at this stage;
the CEATC acronym is not expanded anywhere in this project's artifacts.

Evidence base is narrow: one positive and one negative video were examined in
motion detail, per-class test metrics are not stored as local numeric
artifacts, and the accident pilot video is itself a member of the reserved
test split (see Limitations).

---

## 2. Experiment Objectives

1. Compare YOLO26n and YOLO26s as vehicle detectors on the same benchmark
   data, configuration, and hardware, to inform detector selection for the
   accident-detection pipeline.
2. Integrate ByteTrack with the trained YOLO26s detector and verify end-to-end
   video tracking on synthetic accident footage.
3. Explore whether trajectory-derived motion and interaction signals
   distinguish a known accident video from a negative control video.
4. Derive candidate features for a future CEATC accident-detection component
   without prematurely fixing thresholds or weights.

---

## 3. Dataset and Experimental Setup

### 3.1 Dataset and splits **[V-artifact]**

Source: synthetic "ACCIDENT Benchmark" videos (2,211 total videos), extracted
previously into YOLO-format image/label datasets with a five-class extraction
(Car, Truck, Bus, Motorcycle, Van) and a verified zero Van instances, leaving
four populated classes: 0 Car, 1 Truck, 2 Bus, 3 Motorcycle.

Split metadata (`dataset_splits\final_split_metadata.json`) **[V-artifact]**:
train 1,548 videos; validation 332 videos; test 331 videos; all pair-wise
overlaps zero; seeds pilot 42 / final 456; accident-type and weather
distributions recorded per split. Reserved test metadata
(`dataset_splits\test_set_metadata.json`) **[V-artifact]**: 331 test videos,
100 pilot videos, zero overlap between pilot and test.

Local full dataset (`full_yolo_dataset`): train 55,687 JPGs / labels, val
11,716 JPGs / labels **[V-artifact, previously verified]**. Local pilot
dataset (`pilot_yolo_dataset`): train 2,949, val 716 images **[V-artifact]**.

Independent held-out test set (used only for the Kaggle evaluation, not for
training or validation): 331 videos **[V-artifact]**; 11,725 images and
173,705 vehicle instances **[U]** (no local numeric artifact states these
counts; the test split is not extracted locally, and the stored
`predictions.json` files were not parsed for this report).

### 3.2 Kaggle training configuration **[V-artifact: `args.yaml` for both models]**

| Setting | Value (identical for YOLO26n and YOLO26s) |
|---|---|
| Epochs | 10 |
| Image size | 640 |
| Batch size | 32 |
| Workers | 2 |
| Seed | 42 |
| Deterministic | true |
| Optimizer | auto (LR schedule auto-selected; lr0 0.01, lrf 0.01 recorded) |
| AMP | true |
| Cache | false |
| Patience | 100 (no early stopping within 10 epochs) |
| Augmentation | mosaic 1.0, fliplr 0.5, HSV defaults, translate 0.1, scale 0.5, erasing 0.4; **close_mosaic 0** |
| Device / platform | device "0"; paths under `/kaggle/working/...` (Kaggle execution context) |
| Dataset config | `/kaggle/working/accident_yolo.yaml` — path `/kaggle/working/accident_yolo`, train `images/train`, val `images/val`, names 0 Car / 1 Truck / 2 Bus / 3 Motorcycle |

Model-specific inputs: `model: yolo26n.pt` vs `model: yolo26s.pt`; run names
`YOLO26n` / `YOLO26s`; everything else in the recorded args is identical
between the two runs **[V-artifact]**.

### 3.3 Local RTX 3050 context (separate from the Kaggle comparison)

Local one-epoch pilot benchmarks on the RTX 3050 Laptop GPU also exist
(`runs\benchmark\yolo26s_pilot_one_epoch*`, `yolo26n_pilot_one_epoch`) with
their own `benchmark_metrics.json` files **[V-artifact]**. They used batch 2 /
workers 2 (and one batch-4 variant), the pilot dataset, and measured
YOLO26s 10.10 img/s vs YOLO26n 10.64 img/s training throughput with ~2x VRAM
difference in YOLO26s's favor being absent (YOLO26n used ~0.44 GB peak
allocated vs ~0.84 GB). These local runs are context only; they are not the
comparison reported in Section 4 and must not be conflated with it.

---

## 4. YOLO26n vs YOLO26s Results

### 4.1 Validation results after 10 epochs

Primary source: `trained_models\yolo26_Comparison\YOLO26_Comparison_Artifacts\
EXPERIMENT_SUMMARY.txt` **[V-artifact]** (values below match it exactly, and
match the values supplied for this report):

| Metric | YOLO26n | YOLO26s |
|---|---|---|
| Precision | 0.89604 | 0.91094 |
| Recall | 0.69711 | 0.76435 |
| mAP50 | 0.76962 | 0.83129 |
| mAP50-95 | 0.57703 | 0.65388 |
| Inference | 1.1 ms/image | 2.6 ms/image |
| Peak GPU memory | 5.14 GB | 8.97 GB |
| Training time | 93.34 minutes | 164.21 minutes |

Inference speed, peak GPU memory, and the Kaggle Tesla T4 hardware identity
are **[U]**: they appear in the summary/report values but no local artifact
records them, and `args.yaml` records only `device: "0"` with Kaggle paths.

Per-epoch CSVs (`models\YOLO26n\results.csv`,
`models\YOLO26s\results.csv`) **[V-artifact]** contain 10 epochs each and
confirm monotone metric improvement. Their epoch-10 rows differ slightly from
the summary values, indicating the summary came from a separate final
validation pass (provenance **[U]**):

| Epoch-10 CSV value | YOLO26n | YOLO26s |
|---|---|---|
| Precision | 0.89631 | 0.91010 |
| Recall | 0.69802 | 0.76636 |
| mAP50 | 0.77051 | 0.83213 |
| mAP50-95 | 0.57933 | 0.65741 |
| Cumulative training time (CSV `time` column) | 5,558.97 s = 92.65 min | 9,792.72 s = 163.21 min |

The reported training times (93.34 / 164.21 min) exceed the CSV cumulative
times by ~0.7 / ~1.0 minute respectively, consistent with final-validation
overhead included in the reported figure; this explanation is a hypothesis,
not a verified mechanism.

### 4.2 Independent held-out test results (331 videos)

Artifacts exist (`trained_models\yolo26_Comparison\
YOLO26_Independent_Test_Results\YOLO26n_test\` and `YOLO26s_test\`, including
curve SVGs, confusion matrices, val-batch images, and large
`predictions.json` files) **[V-artifact for file existence]**, but no local
numeric summary file stores the test metrics. The values below are therefore
**[U]** (reported values, artifacts present but not numerically verified
locally):

| Metric | YOLO26n | YOLO26s |
|---|---|---|
| Precision | 0.8846 | 0.9112 |
| Recall | 0.6963 | 0.7697 |
| mAP50 | 0.7684 | 0.8320 |
| mAP50-95 | 0.5740 | 0.6552 |
| Inference | 2.6 ms/image | 7.5 ms/image |

Test-set scale: 331 videos **[V-artifact]**; 11,725 images and 173,705
vehicle instances **[U]**.

### 4.3 Per-class mAP50 **[U]**

| Class | YOLO26n | YOLO26s |
|---|---|---|
| Car | 0.860 | 0.904 |
| Truck | 0.837 | 0.887 |
| Bus | 0.879 | 0.908 |
| Motorcycle | 0.498 | 0.629 |

Textual scale (reported values, unverified):

```
YOLO26n  Car         |#########----------- 0.860
YOLO26s  Car         |#########----------- 0.904
YOLO26n  Truck       |########------------ 0.837
YOLO26s  Truck       |#########----------- 0.887
YOLO26n  Bus         |#########----------- 0.879
YOLO26s  Bus         |##########---------- 0.908
YOLO26n  Motorcycle  |#####--------------- 0.498
YOLO26s  Motorcycle  |######-------------- 0.629
```

Motorcycle is the weakest class for both models, consistent with the
previously documented motorcycle box-size and video-clustering concerns.
Per-class values are not stored in any local numeric artifact; the curve SVGs
and confusion matrices are qualitative only.

### 4.4 Interpretation scope

All metrics above are vehicle-detection metrics (bounding-box localization of
the four vehicle classes). They are **not** accident-event detection metrics:
neither model was trained or evaluated to classify whether a collision
occurred. YOLO26s is the higher-quality detector on both validation and the
reported held-out test evaluation; YOLO26n is faster at inference and cheaper
in memory. Detector choice for an accident pipeline remains a speed/quality
trade-off, and final selection should also weigh the 100-epoch local training
plan already prepared for both models.

---

## 5. ByteTrack Integration

Scripts: `testing\run_bytetrack_pilot.py` (accident pilot) and
`testing\run_negative_bytetrack.py` (negative control) **[V-artifact,
inspected]**.

Verified methodology from the scripts:
- Detector: YOLO26s fine-tuned weights loaded from
  `trained_models\yolo26_Comparison\YOLO26_Comparison_Artifacts\models\
  YOLO26s\weights\best.pt` (file exists, 20,288,133 bytes) **[V-artifact]**.
- Tracking: Ultralytics `model.track(...)` with `tracker="bytetrack.yaml"`,
  `persist=True`, `conf=0.25`; the accident pilot also sets `iou=0.5` and
  `device=0`; the negative run sets `imgsz=640`.
- Outputs: annotated MP4 plus per-detection CSV with columns
  `frame, track_id, class, confidence, x1, y1, x2, y2`.

Accident pilot outputs (`testing\bytetrack_pilot_Town07\`):
`tracking_results.csv`, `tracked_output.mp4`, extracted source video,
`contact_sheet.jpg`, and frame stills (frames 110-160) **[V-artifact]**.

Negative-control outputs (`testing\bytetrack_negative_2\`):
`tracking_results.csv`, `tracked_output.mp4`,
`tracked_output_with_ids.mp4`, and
`pair_interaction_analysis.csv` **[V-artifact]**.

Track IDs are tracker-generated identity labels produced by ByteTrack. They
are **not** ground-truth accident-actor identities, and no ground-truth
identity annotations were used anywhere in this analysis.

---

## 6. Accident Video Analysis

Video: `testing\bytetrack_pilot_Town07\Town07_t-bone_clear_03.mp4`.
OpenCV probe **[V-csv]**: 309 frames, 20.00 FPS, 1920 x 1080.

Run-level statistics **[V-csv, recomputed from
`tracking_results.csv`]**: 1,112 tracked detections; 6 unique track IDs;
frame coverage spanning frames 0-308 (309 frames). Reported processing speed
18.84 FPS average **[U]** (printed to console at run time; not stored in an
artifact). "309/309 frames processed" is consistent with the CSV frame range
**[V-csv]**.

Tracks 4 and 6 were selected for exploratory interaction analysis.

Contact timing references, kept strictly distinct:
- The user visually identified physical contact around frame 115 (~5.75 s at
  20 FPS). This is a visual observation **[U]**; frame stills exist as
  artifacts but the timing itself was not machine-verified.
- The dataset annotation lists iteration 152 (~7.6 s) for this video
  **[U]** (not re-derived from the archive for this report). Frame indices
  and annotation iterations use different references (frame =
  iteration − annotations_start_offset in this dataset's alignment), so these
  two timestamps must not be assumed to define the same event boundary.

### 6.1 Pixel-speed profiles (FPS = 20)

Recomputed from CSV centres using consecutive-frame displacement x 20
**[V-csv: reproduced to the exact reported values]**:

| Track | Window (frames) | Mean px/s | Median px/s |
|---|---|---|---|
| 4 | 80-109 | 242.40 | 239.62 |
| 4 | 110-119 | 120.92 | 71.40 |
| 4 | 120-151 | 3.89 | 3.48 |
| 4 | 152-190 | 1.58 | 0.54 |
| 6 | 80-109 | 324.92 | 325.06 |
| 6 | 110-119 | 170.19 | 165.79 |
| 6 | 120-151 | 3.76 | 2.80 |
| 6 | 152-190 | 0.32 | 0.28 |

Both tracks fall from hundreds of px/s to single-digit px/s across the
110-119 boundary and remain near zero afterwards. These are image-plane
pixel speeds derived from bounding-box centre displacement; they are **not
physical speeds in km/h**, and they are not comparable across cameras,
resolutions, or frame rates without calibration or normalization.

### 6.2 Centre-distance series (tracks 4 and 6)

Recomputed from CSV **[V-csv: exact match]**:

| Frame | Centre distance (px) | Recomputed IoU |
|---|---|---|
| 108 | 240.0 | 0.000 |
| 110 | 188.5 | 0.000 |
| 112 | 146.1 | 0.044 |
| 113 | 143.3 | 0.056 |
| 115 | 145.4 | 0.068 |
| 120 | 153.6 | 0.072 |
| 125 | 154.2 | 0.075 |

Additional recomputed pair facts **[V-csv]**: minimum centre distance
143.3 px at frame 113; maximum bbox IoU 0.082; frames with IoU > 0: 198; the
two tracks co-occur in 275 frames overall.

Interpretation (supported by the measurements above): rapid approach
(240.0 -> 188.5 -> 146.1 px within four frames), minimum centre distance at
frame 113, then a stabilized distance (~145-154 px). Together with the
speed collapse in Section 6.1 this is supporting evidence of an interaction
consistent with a collision; it is **not proof of physical contact**, and no
ground-truth contact annotation was used.

### 6.3 Bounding-box observations during the approach/contact interval

Recomputed at 5-frame sample points over frames 100-125 **[V-csv]**:

- Track 4 width ranges roughly 94-105 px across the samples (reported range
  "approximately 103-105 px during the approach" is consistent with the
  later samples: 102.9 at frame 110 and 104.6 at frame 115); its height
  increases steadily, ~157 px at frame 100 to ~188 px at frames 120-125.
- Track 6 width grows from ~198 px at frame 100 to a sampled peak of
  ~264.9 px at frame 115, with height rising from ~107 px to ~199.7 px by
  frame 120.

These are detector-box geometry changes in the image plane. They must not be
described as vehicle deformation: perspective changes as the vehicles approach
the camera, and detector box jitter can equally explain width/height growth.

---

## 7. Negative-Control Analysis

Video: `runs\detect\results\video_test\2.mp4`.
OpenCV probe **[V-csv]**: 394 frames, 30.00 FPS, 720 x 1280 (portrait).
The user visually confirmed it contains no accident **[U: visual judgment,
not machine-verified]**.

ByteTrack run statistics **[V-csv, recomputed from
`testing\bytetrack_negative_2\tracking_results.csv`]**: 3,769 tracked
detections; 138 unique track IDs; frame range 0-393 (394 frames). Reported
processing speed 12.64 FPS **[U]** (console-printed at run time).

### 7.1 Tracking continuity limitations

Recomputed from the CSV **[V-csv]**:

| Statistic | Recomputed value |
|---|---|
| Tracks lasting <= 5 frames | 54 |
| Tracks lasting <= 10 frames | 74 |
| Tracks with missing frames (any gap in observations) | 77 |
| Tracks with more than 5 missing frames between consecutive observations (frame step > 6) | 30 |
| Tracks with frame step > 5 between consecutive observations | 37 |

The reported "30 tracks had a maximum gap greater than 5 frames" is verified
under the convention "more than 5 missing frames" (frame step > 6). Under the
alternative convention "frame step > 5" the count is 37; both numbers are
reported here to avoid ambiguity. Missing detections must not be called ID
switches: no ground-truth identity annotations were used, so no ID-switch rate
was measured anywhere in this work.

### 7.2 Negative pair analysis (tracks 41 and 127)

Track extents **[V-csv]**: track 41 observed over frames 13-142 (82 observed
frames); track 127 over frames 52-120 (45 observed frames).

Reported window statistics (FPS basis 30) **[V-method: reproduced exactly once
the generating convention was reconstructed]**:

| Track | Window (frames) | Mean px/s | Median px/s |
|---|---|---|---|
| 41 | 52-80 | 61.37 | 58.16 |
| 41 | 81-100 | 198.52 | 94.83 |
| 41 | 101-120 | 236.97 | 148.45 |
| 127 | 52-80 | 93.35 | 87.00 |
| 127 | 81-100 | 358.00 | 320.24 |
| 127 | 101-120 | 357.37 | 187.67 |

Reconstructed convention: per-successive-observation centre displacement
multiplied by the video FPS (30 here), without dividing by the observation
gap. This inflates apparent speed across missing frames; the accident-track
values in Section 6.1 are unaffected because those tracks have dense
consecutive-frame coverage (both conventions coincide there). Any future
cross-video feature must use a single gap-aware convention.

Qualitative observation: both negative tracks generally continued moving
(accelerating windows) rather than exhibiting the sustained near-zero-motion
plateau seen in the accident pair.

---

## 8. Accident vs Negative Comparison

Pair-level facts:

| Measurement | Accident pair (4 & 6) | Negative pair (41 & 127) |
|---|---|---|
| Common co-occurrence frames | 275 **[V-csv]** | 33 **[V-csv]** |
| Minimum centre distance (raw px) | 143.3 at frame 113 **[V-csv]** | 22.8 **[V-csv]** |
| Minimum normalized centre distance | 0.542 **[U]** (no local artifact; normalization convention not reconstructed for this pair) | 0.1998 **[V-artifact]** |
| Maximum bbox IoU | 0.082 **[V-csv]** | 0.358 **[V-artifact]** |
| Frames with bbox overlap (IoU > 0) | 198 **[V-csv]** | 31 of 33 common frames **[V-artifact]** |
| Motion outcome | Speed collapse to ~1-4 px/s, sustained **[V-csv]** | Continued motion, accelerating windows **[V-method]** |

Negative-pair values come from
`testing\bytetrack_negative_2\pair_interaction_analysis.csv` row
`41,127,33,22.845...,0.199826...,0.495710...,31,0.358030...,0.152222...`
**[V-artifact]**; the same file's global minima/maxima (min normalized
distance 0.1998, max IoU 0.3580) coincide with this pair across all 279
analyzed pairs **[V-artifact]**. The normalization convention behind the
"normalized distance" column was not reconstructed exactly (raw-to-normalized
scaling is consistent with a bbox-size-based normalizer, e.g., a mean bbox
diagonal of the pair), so the accident pair's normalized 0.542 remains **[U]**
even though its raw 143.3 px minimum is verified.

Key finding: the negative pair is *closer* (raw and normalized) and overlaps
far more in bbox terms than the accident pair, yet no accident occurred in
that video. Proximity, normalized distance, and bbox overlap are therefore
insufficient standalone accident indicators; the distinguishing signal in
this two-video sample was the post-interaction sustained-motion collapse
combined with a rapid approach preceding it.

---

## 9. Proposed CEATC Feature Candidates (hypotheses only)

These are candidate features motivated by the observations above. They are
**not** implemented, weighted, thresholded, or validated. The CEATC acronym is
not expanded anywhere in the project artifacts and is not invented here.

1. **Relative vehicle approach.** Role: capture the closing speed between two
   track centres preceding an interaction (the 240 -> 188.5 -> 146 px
   sequence). Limitations: pixel-space closing speed depends on camera
   geometry, resolution, and frame rate; ordinary overtaking or crossing
   traffic also produces approach.
2. **Sudden deceleration.** Role: capture the sharp drop from hundreds of
   px/s to low px/s seen in both accident tracks around frames 110-119.
   Limitations: ordinary stopping at junctions, congestion, and camera-view
   changes can mimic deceleration; detector-box jitter and tracker dropouts
   contaminate centre displacement.
3. **Post-interaction motion abnormality.** Role: capture sustained near-zero
   or abnormal motion after close approach (frames 120-190 in the accident
   pair). Limitations: stopped-but-undamaged vehicles (signals, congestion)
   look identical in image-plane speed; distinguishing them likely requires
   longer temporal context or scene priors.
4. **Temporal persistence of abnormal interaction.** Role: require the
   abnormal state to persist (tens of frames), which the accident pair showed
   and the examined negative pair did not. Limitations: persistent slow
   motion also occurs in dense traffic; persistence thresholds are unknown
   until more positives/negatives are analyzed.

No feature weights, thresholds, severity scores, classification accuracy, or
validated detection performance exist. None are stated.

---

## 10. Limitations

1. Sample size: exactly one positive accident video and one negative video
   were examined in detailed motion/interaction analysis. All CEATC-related
   observations are anecdotal at this evidence level.
2. Test-split hygiene: the accident pilot video
   `Town07_t-bone_clear_03.mp4` is a member of the reserved 331-video test
   split (`dataset_splits\test_set_metadata.json` lists it among
   `test_video_names`) **[V-artifact]**. It was used read-only for
   exploratory tracking visualization, not for detector training or
   validation, but any future CEATC evaluation must exclude it from test
   scoring (or re-draw the split) because it has already influenced feature
   ideation.
3. Cross-camera comparability: the accident video is 1920x1080 @ 20 FPS and
   the negative control is 720x1280 @ 30 FPS. Pixel speeds and distances are
   not directly comparable across them; camera calibration or a suitable
   normalization (e.g., bbox-size-based scale) is required for meaningful
   cross-camera motion analysis.
4. Behavioral confounds: ordinary stopping, congestion, and junction
   behaviour can resemble post-collision motion; the negative-control sample
   does not yet include such scenes systematically.
5. Tracker fragmentation: in the negative video, 74 of 138 tracks lasted 10
   frames or fewer and 77 tracks had missing observations. Fragmentation and
   gaps bias trajectory-derived features; the negative-pair speed numbers
   specifically used a gap-ignoring convention that inflates speeds across
   missing frames.
6. Contact-timing ground truth: visual frame-115 contact and annotation
   iteration 152 are distinct references and neither was machine-verified;
   consistent ground-truth contact timing extraction is still needed.
7. Unverified numeric blocks: Kaggle GPU identity/peak memory, inference
   latencies, processing FPS figures, held-out test metrics and per-class
   mAP50 values, and the accident pair's normalized minimum distance have no
   local numeric artifact backing them.
8. Metric provenance nuance: Kaggle summary validation metrics differ
   slightly (third-fourth decimal) from the epoch-10 CSV rows, and reported
   training times exceed CSV cumulative times by ~0.7-1.0 minute; the
   summary's exact evaluation pass is undocumented.
9. Vehicle-detection metrics are not accident-event metrics; nothing in this
   work measures accident-detection accuracy.

---

## 11. Current Implementation Status

- Detection models: YOLO26n and YOLO26s 10-epoch comparison weights,
  per-epoch CSVs, curves, and args are stored under
  `trained_models\yolo26_Comparison\YOLO26_Comparison_Artifacts\models\...`
  **[V-artifact]**; independent-test artifact directories exist under
  `YOLO26_Independent_Test_Results\YOLO26n_test\` and `YOLO26s_test\`
  **[V-artifact]**.
- Local long-run training is prepared but **not started**:
  `train_yolo26s.py` / `train_yolo26n.py` (100 epochs, batch 2, patience 20,
  seed 0, pinned augmentation, resume via
  `runs\detect\yolo26*_vehicle_4class\weights\last.pt`) with matching
  configs `configs\yolo26*_vehicle_4class_full.yaml`
  **[V-artifact, audited]**.
- Local hardware benchmarks exist for both models on the pilot dataset
  (`runs\benchmark\...`) **[V-artifact]**.
- Tracking/analysis scripts exist under `testing\` for the pilot and negative
  runs and for trajectory/pair analyses (see Section 13) **[V-artifact]**;
  outputs exist under `testing\bytetrack_pilot_Town07\` and
  `testing\bytetrack_negative_2\` **[V-artifact]**.
- CEATC: no implementation, no thresholds, no weights, no evaluation.
- Unrelated historical local training runs (`results\detection\accident_severity-2`,
  `night_traffic-2`, `yolo26_baseline`: YOLO26n, 100 epochs, batch 8, other
  datasets) exist on disk **[V-artifact]**; they predate this comparison and
  are not part of the reported experiments.

---

## 12. Recommended Next Experiments

1. Expand the motion-analysis sample: stratified selection of positive
   accident videos (across t-bone / rear-end / head-on / sideswipe and
   weather conditions) and matched negatives, including deliberate
   stopping/congestion/junction scenes, applying the same track-pair
   analysis.
2. Extract ground-truth contact timing consistently from the dataset
   annotation JSONs (using the established iteration-offset alignment), and
   compare it against tracker-derived interaction minima across videos.
3. Adopt a single gap-aware speed convention (divide displacement by elapsed
   frame time, interpolating or excluding gaps) and recompute all trajectory
   speeds; document the normalization for cross-camera use (bbox-size-based
   scale or camera calibration/homography where available).
4. Reduce tracker fragmentation before feature extraction: tune ByteTrack
   parameters and/or apply minimum-track-length filters, then re-measure
   continuity statistics.
5. Prototype CEATC feature extraction on the expanded sample; only after
   positives/negatives both number in the dozens should candidate thresholds
   or weights be explored, validated on held-out videos, and reported with
   accident-event detection metrics (precision/recall/latency), not
   vehicle-detection metrics.
6. Keep the reserved test split untouched for detector scoring; exclude the
   already-used `Town07_t-bone_clear_03.mp4` from any future CEATC test
   scoring or re-draw the split before final evaluation.
7. For the long local training runs, proceed with YOLO26s first (higher
   measured quality; near-identical local training throughput to YOLO26n on
   this GPU), keeping `train_yolo26n.py` available for a controlled
   comparison run if compute allows.

---

## 13. Reproducibility: scripts, inputs, outputs

| Script | Input | Output |
|---|---|---|
| `testing\run_bytetrack_pilot.py` | `datasets\act\archive.zip` (video entry `synthetic_videos/videos/t-bone/Town07_t-bone_clear_03.mp4`); YOLO26s best weights under `trained_models\...\models\YOLO26s\weights\best.pt` | `testing\bytetrack_pilot_Town07\Town07_t-bone_clear_03.mp4`, `tracked_output.mp4`, `tracking_results.csv` |
| `testing\run_negative_bytetrack.py` | `runs\detect\results\video_test\2.mp4`; same YOLO26s weights | `testing\bytetrack_negative_2\tracked_output.mp4`, `tracked_output_with_ids.mp4`, `tracking_results.csv` |
| `testing\create_contact_sheet.py` | pilot video / tracking outputs | `testing\bytetrack_pilot_Town07\contact_sheet.jpg`, `frame_110..160.jpg` stills |
| `testing\analyze_individual_trajectories.py`, `analyze_post_event_motion.py`, `analyze_relative_motion.py`, `accident_motion_only.py`, `inspect_slowdown_timeline.py` | pilot `tracking_results.csv` | console-reported motion statistics (accident-track speed windows verified by recomputation) |
| `testing\analyze_track_pair.py`, `compare_accident_pair.py`, `inspect_contact_frames.py`, `inspect_contact_boxes.py`, `inspect_contact_motion.py` | pilot `tracking_results.csv` | accident-pair distance/IoU/bbox observations (raw values verified by recomputation) |
| `testing\analyze_negative_tracking.py`, `analyze_negative_motion.py`, `render_negative_tracking.py` | negative `tracking_results.csv` | continuity statistics (verified by recomputation) and rendered outputs |
| `testing\analyze_negative_pairs.py`, `compare_negative_speed.py`, `inspect_negative_pair_boxes.py`, `compare_relative_motion.py`, `final_motion_comparison.py` | negative `tracking_results.csv` | `testing\bytetrack_negative_2\pair_interaction_analysis.csv` (279 pair rows; header `track_a,track_b,common_frames,min_distance_px,min_normalized_distance,mean_normalized_distance,overlap_frames,max_iou,mean_iou`) and console analyses |
| Kaggle comparison training (not a local script artifact) | `accident_yolo.yaml` dataset config (stored copy: `trained_models\yolo26_Comparison\YOLO26_Comparison_Artifacts\configuration\accident_yolo.yaml`), `yolo26n.pt` / `yolo26s.pt` | `models\YOLO26n\` and `models\YOLO26s\` artifact directories (args.yaml, results.csv, curves, weights), `EXPERIMENT_SUMMARY.txt`, `YOLO26_Independent_Test_Results\YOLO26n_test\` / `YOLO26s_test\` |
| Local training (prepared, not run) | `configs\yolo26s_vehicle_4class_full.yaml`, `configs\yolo26n_vehicle_4class_full.yaml`, `full_yolo_dataset`, `yolo26s.pt` / `yolo26n.pt` | (future) `runs\detect\yolo26s_vehicle_4class\`, `runs\detect\yolo26n_vehicle_4class\` |
| Local benchmark scripts | pilot dataset via `configs\yolo26s_vehicle_4class_pilot.yaml`; local weights | `runs\benchmark\yolo26s_pilot_one_epoch[\_b4[\_2]]\benchmark_metrics.json`, `runs\benchmark\yolo26n_pilot_one_epoch\benchmark_metrics.json` |

Dataset/split metadata inputs: `dataset_splits\train_videos.csv` (1,548),
`dataset_splits\val_videos.csv` (332),
`dataset_splits\synthetic_test_videos.csv` (331),
`dataset_splits\final_split_metadata.json`,
`dataset_splits\test_set_metadata.json` **[V-artifact]**.

End of report.

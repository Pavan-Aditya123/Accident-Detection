# CEATC Architecture Documentation

## Overview

CEATC (Computer vision-based Accident Evidence and Temporal Consistency) is an offline video analysis pipeline for accident detection from ByteTrack tracking outputs. The pipeline processes vehicle trajectories, assesses track reliability, extracts motion and interaction features, verifies accidents, assesses apparent visual severity, and generates explainable AI reports.

---

## Overall Architecture and Data Flow

```
ByteTrack CSV (frame, track_id, class, confidence, x1, y1, x2, y2)
        ↓
TrackDataset.load_csv()
        ↓
build_trajectories() → Dict[track_id, List[TrajectoryPoint]]
        ↓
assess_track() → ReliabilityResult (per track)
        ↓
compute_motion_features() → List[MotionStep] (per track)
        ↓
extract_pair_features() → PairFeatures (per track pair)
extract_single_vehicle_features() → SingleVehicleFeatures (per track)
        ↓
VerificationEngine.verify_single_vehicle() → VerificationResult
VerificationEngine.verify_pair() → VerificationResult
        ↓
assess_single_vehicle() → SeverityResult
assess_pair() → SeverityResult
        ↓
generate_single_vehicle_report() → IncidentReportData
generate_pair_report() → IncidentReportData
        ↓
IncidentReportGenerator.to_markdown() → Markdown report
```

---

## Module Descriptions

### 1. Input/Output Layer (`ceatc/io/`)

#### `tracks.py`
**Purpose**: Load ByteTrack CSV files and parse tracking observations.

**Classes**:
- `TrackObservation`: Single detection observation (frame, track_id, class, confidence, bbox).
- `TrackDataset`: Container for all observations with CSV loading and validation.

**Input Format**:
```csv
frame,track_id,class,confidence,x1,y1,x2,y2
0,1,car,0.95,100,200,300,400
1,1,car,0.92,105,205,305,405
...
```

**Output**: `TrackDataset` with observations grouped by track_id.

#### `trajectories.py`
**Purpose**: Convert observation sequences into trajectory points with gap handling.

**Functions**:
- `build_trajectories(dataset)`: Converts TrackDataset to Dict[track_id, List[TrajectoryPoint]].
- `geometry_of(trajectory)`: Computes bounding-box center, diagonal, and area per frame.

**Output**: `TrajectoryPoint` records with frame, bbox, center, diagonal, area.

---

### 2. Motion Layer (`ceatc/motion/`)

#### `trajectories.py`
**Purpose**: Gap-aware trajectory geometry computation.

**Classes**:
- `MotionSample`: Frame-to-frame motion data (displacement, direction, speed, acceleration).

**Functions**:
- `build_track_trajectories(trajectory, max_gap_frames)`: Builds motion samples with explicit gap handling.

**Design**: Missing observations are never interpolated. Gaps larger than `max_gap_frames` break the motion chain.

---

### 3. Reliability Layer (`ceatc/reliability/`)

#### `track_quality.py`
**Purpose**: Compute descriptive per-track reliability statistics.

**Classes**:
- `ReliabilityResult`: Five reliability indicators (detection_confidence, track_continuity, missing_observations, bbox_consistency, identity_consistency).

**Functions**:
- `compute_track_quality(trajectory)`: Computes all five indicators.
- `compute_all(trajectories)`: Computes reliability for all tracks.

**Indicators** (each normalized to [0, 1]):
1. `detection_confidence`: Mean detection confidence across observed frames.
2. `track_continuity`: Ratio of observed frames to full span (first_frame to last_frame).
3. `missing_observations`: Complement of gap severity (1 when every frame observed).
4. `bbox_consistency`: 1 - CoV(bbox diagonal), clamped to [0, 1].
5. `identity_consistency`: Always `None` (no ground-truth identity available from ByteTrack CSV alone).

**Note**: Class changes are recorded as `class_change_count` but not used for identity consistency.

---

### 4. Motion Features (`ceatc/motion_features.py`)

**Purpose**: Extract motion features from trajectory points.

**Classes**:
- `MotionStep`: Frame-to-frame motion data (displacement_px, direction_deg, speed_px_per_sec, acceleration_px_per_sec2).

**Functions**:
- `compute_motion_features(trajectory_points, fps, max_gap_frames, min_displacement_px)`: Computes motion steps.

**Design Decisions**:
- Speed = displacement / elapsed_seconds, where elapsed_seconds = frame_gap / fps.
- Measurements across gaps larger than `max_gap_frames` are marked `None`.
- Direction is `None` when displacement < `min_displacement_px`.
- Acceleration is computed only between two valid speed measurements.
- All values are in pixel-space, not real-world units.

---

### 5. Interaction Features (`ceatc/interaction_features.py`)

**Purpose**: Extract pair-wise interaction features for vehicle pairs.

**Classes**:
- `SingleVehicleFeatures`: Motion evidence for single-vehicle accident candidates.
- `PairFeatures`: Interaction evidence for multi-vehicle accident candidates.

**Functions**:
- `extract_single_vehicle_features(trajectory, motion_steps, event_frame, window_start, window_end)`: Extracts single-vehicle features.
- `extract_pair_features(trajectory_a, trajectory_b, motion_steps_a, motion_steps_b, event_frame, window_start, window_end)`: Extracts pair features.

**Features** (all Optional[float], None means not computable):
- Speed drop ratio, direction change magnitude, post-event motion abnormality.
- Normalized proximity, bbox overlap (IoU), relative approach speed.
- Temporal persistence of evidence.

**Note**: Proximity and overlap are supporting evidence only, never proof of contact.

---

### 6. Verification Module (`ceatc/verification.py`)

**Purpose**: Decision logic for confirming or rejecting accident candidates.

**Classes**:
- `VerificationOutcome`: Enum (CONFIRMED, REJECTED, INSUFFICIENT_EVIDENCE).
- `VerificationResult`: Verification outcome, evidence score, and human-readable reason.
- `VerificationEngine`: Applies configurable weights and thresholds to features.

**Functions**:
- `verify_single_vehicle(features, reliability)`: Verifies single-vehicle candidates.
- `verify_pair(features, reliability_a, reliability_b)`: Verifies multi-vehicle candidates.

**Design**:
- Evidence is accumulated temporally across frames.
- Track reliability gates evidence consideration.
- Configurable weights and thresholds allow tuning.
- Duplicate alerts are prevented by tracking confirmed state.

**Outcomes**:
- `CONFIRMED`: Sufficient motion/interaction evidence with acceptable reliability.
- `REJECTED`: Evidence contradicts accident hypothesis or reliability too low.
- `INSUFFICIENT_EVIDENCE`: Neither confirmed nor rejected (missing data, ambiguous signals).

---

### 7. Severity Module (`ceatc/severity.py`)

**Purpose**: Apparent visual severity assessment based on kinematic evidence.

**Classes**:
- `SeverityLevel`: Enum (LOW, MODERATE, HIGH).
- `SeverityResult`: Severity level, score, and explanation.
- `SeverityConfig`: Configurable weights and thresholds.

**Functions**:
- `assess_single_vehicle(features, reliability)`: Assesses single-vehicle severity.
- `assess_pair(features, reliability_a, reliability_b)`: Assesses multi-vehicle severity.

**Design**:
- Severity based on motion evidence, not vehicle count alone.
- Missing or unreliable evidence handled gracefully.
- Weights and thresholds are configurable and marked as provisional.
- Does NOT infer injuries, deaths, physical damage, or actual collision force.

**Note**: Severity is "apparent visual severity" based on observable kinematic evidence only.

---

### 8. XAI Report Module (`ceatc/xai_report.py`)

**Purpose**: Generate structured, human-readable incident reports.

**Classes**:
- `IncidentReportData`: Structured report data (metadata, verification, severity, motion evidence).
- `IncidentReportGenerator`: Template-based report generation.

**Functions**:
- `generate_single_vehicle_report(...)`: Creates single-vehicle incident report.
- `generate_pair_report(...)`: Creates multi-vehicle incident report.
- `to_markdown(incident_data)`: Converts report to Markdown format.

**Design**:
- Only includes information actually supplied by CEATC modules.
- Never invents causes, injuries, damage, or real-world consequences.
- Clearly distinguishes observations from algorithmic interpretations.
- Handles missing fields gracefully.

**Output**: Markdown report + structured data for frontend display.

---

### 9. Main Pipeline (`ceatc/pipeline.py`)

**Purpose**: Orchestrate all CEATC modules into a single analysis pipeline.

**Classes**:
- `PipelineConfig`: Configuration for all pipeline components.
- `PipelineResult`: Aggregated result (incidents, rejected candidates, errors).
- `CEATCPipeline`: Main pipeline orchestrator.

**Methods**:
- `analyze_video(csv_path, fps, camera_id, cctv_location, event_frame, window_start, window_end)`: Full pipeline execution.

**Pipeline Steps**:
1. Load tracking CSV via `TrackDataset.load_csv()`.
2. Build trajectories via `build_trajectories()`.
3. Assess track reliability via `assess_track()`.
4. Compute motion features via `compute_motion_features()`.
5. Extract interaction features via `extract_pair_features()` and `extract_single_vehicle_features()`.
6. Verify candidates via `VerificationEngine`.
7. Assess severity via `assess_pair()` and `assess_single_vehicle()`.
8. Generate XAI reports via `generate_pair_report()` and `generate_single_vehicle_report()`.

**Branches**:
- Single-vehicle analysis: Tracks with sudden deceleration, direction changes, or post-event motion abnormality.
- Multi-vehicle analysis: Track pairs with proximity, overlap, and relative approach evidence.

**Output**: `PipelineResult` with:
- `single_vehicle_incidents`: List of `IncidentReportData`.
- `multi_vehicle_incidents`: List of `IncidentReportData`.
- `rejected_single_vehicle`: Count of rejected single-vehicle candidates.
- `rejected_multi_vehicle`: Count of rejected multi-vehicle candidates.
- `errors`: List of error messages.

---

### 10. Video Runner (`ceatc/video_runner.py`)

**Purpose**: Connect video input to CEATC pipeline.

**Classes**:
- `VideoRunnerConfig`: Configuration for video processing and pipeline.
- `VideoRunner`: Runs YOLO26s + ByteTrack on video and feeds results to CEATCPipeline.

**Methods**:
- `run(video_path, fps, camera_id, cctv_location, event_frame, window_start, window_end)`: Full video processing.

**Steps**:
1. Load YOLO26s model.
2. Run YOLO26s + ByteTrack on video.
3. Generate tracking CSV with columns: frame, track_id, class, confidence, x1, y1, x2, y2.
4. Extract FPS from video if not provided.
5. Call `CEATCPipeline.analyze_video()` with CSV path and FPS.
6. Return `PipelineResult`.

**Output**: Tracking CSV saved to `ceatc_runs/` directory, `PipelineResult` returned.

---

## Configuration

### PipelineConfig (`ceatc/pipeline.py`)
```python
@dataclass(frozen=True)
class PipelineConfig:
    verification_config: VerificationConfig
    severity_config: SeverityConfig
    max_gap_frames: int = 3
    min_displacement_px: float = 2.0
    min_common_frames_for_pair: int = 5
    max_centre_distance_px: float = 200.0
```

### VerificationConfig (`ceatc/verification.py`)
```python
@dataclass(frozen=True)
class VerificationConfig:
    # Evidence weights
    speed_drop_weight: float = 0.4
    direction_change_weight: float = 0.3
    proximity_weight: float = 0.2
    overlap_weight: float = 0.1
    
    # Thresholds
    min_evidence_score: float = 0.6
    min_reliability_score: float = 0.5
```

### SeverityConfig (`ceatc/severity.py`)
```python
@dataclass(frozen=True)
class SeverityConfig:
    # Severity weights
    speed_drop_weight: float = 0.5
    direction_change_weight: float = 0.3
    post_event_motion_weight: float = 0.2
    
    # Thresholds
    high_threshold: float = 0.7
    moderate_threshold: float = 0.4
```

### VideoRunnerConfig (`ceatc/video_runner.py`)
```python
@dataclass(frozen=True)
class VideoRunnerConfig:
    model_path: str
    detection_confidence: float = 0.25
    iou_threshold: float = 0.45
    tracker: str = "bytetrack.yaml"
    output_dir: str = "ceatc_runs"
    pipeline_config: Optional[PipelineConfig] = None
```

---

## Input/Output Formats

### Input: ByteTrack CSV
```csv
frame,track_id,class,confidence,x1,y1,x2,y2
0,1,car,0.95,100,200,300,400
1,1,car,0.92,105,205,305,405
2,1,car,0.90,110,210,310,410
...
```

### Output: PipelineResult
```python
@dataclass
class PipelineResult:
    camera_id: Optional[str]
    cctv_location: Optional[str]
    fps: float
    total_tracks: int
    total_observations: int
    single_vehicle_incidents: List[IncidentReportData]
    multi_vehicle_incidents: List[IncidentReportData]
    rejected_single_vehicle: int
    rejected_multi_vehicle: int
    errors: List[str]
```

### Output: IncidentReportData
```python
@dataclass
class IncidentReportData:
    incident_id: Optional[str]
    camera_id: Optional[str]
    cctv_location: Optional[str]
    timestamp: Optional[datetime]
    accident_type: str  # "SINGLE_VEHICLE" or "MULTI_VEHICLE"
    track_ids: List[int]
    verification_outcome: Optional[VerificationOutcome]
    verification_reason: str
    verification_evidence_score: float
    severity_level: Optional[SeverityLevel]
    severity_score: float
    severity_reason: str
    # ... motion evidence fields
```

---

## Track Reliability Handling

1. **Computation**: Five indicators computed per track (detection_confidence, track_continuity, missing_observations, bbox_consistency, identity_consistency).

2. **Normalization**: Each indicator normalized to [0, 1].

3. **Combined Score**: Weighted mean of available indicators (re-normalized if some are unavailable).

4. **Gating**: Verification engine uses reliability score to gate evidence consideration. Low-reliability tracks may be rejected even if motion evidence suggests an accident.

5. **Identity Consistency**: Always `None` in this implementation (no ground-truth identity available). Class changes are recorded as `class_change_count` for debugging.

---

## Single-Vehicle Analysis

**Candidates**: Tracks with sudden deceleration, sharp direction changes, or post-event motion abnormality.

**Features**:
- Speed drop ratio (pre-event to post-event).
- Direction change magnitude.
- Post-eventmotion abnormality (near-zero motion after event frame).

**Verification**: Confirmed if motion evidence exceeds threshold AND reliability is acceptable.

**Severity**: Based on magnitude of speed drop and direction change.

**Output**: `IncidentReportData` with single-vehicle incident details.

---

## Multi-Vehicle Analysis

**Candidates**: Track pairs with:
- Minimum common frames (`min_common_frames_for_pair`).
- Centre distance within threshold (`max_centre_distance_px`).

**Features**:
- Normalized proximity (centre distance / bbox diagonal).
- Bbox overlap (IoU).
- Relative approach speed.
- Temporal persistence of proximity.

**Verification**: Confirmed if interaction evidence exceeds threshold AND both tracks have acceptable reliability.

**Severity**: Based on proximity, overlap, and relative approach speed.

**Output**: `IncidentReportData` with multi-vehicle incident details (both track IDs).

---

## Temporal Verification Outcomes

### CONFIRMED
- Sufficient motion/interaction evidence.
- Acceptable track reliability.
- Evidence persists temporally (not a single-frame artifact).

### REJECTED
- Evidence contradicts accident hypothesis (e.g., continued motion, no proximity).
- Reliability too low to trust evidence.
- Class changes suggest tracker fragmentation.

### INSUFFICIENT_EVIDENCE
- Neither confirmed nor rejected.
- Missing data (gaps, short tracks).
- Ambiguous signals (evidence below threshold, but not contradictory).

---

## Severity Assessment

**Levels**:
- `LOW`: Minor kinematic evidence (small speed drop, gradual direction change).
- `MODERATE`: Moderate kinematic evidence (noticeable speed drop, sharp direction change).
- `HIGH`: Strong kinematic evidence (large speed drop, abrupt direction change, sustained post-event motion abnormality).

**Basis**: Apparent visual severity from kinematic evidence only. Does NOT infer injuries, deaths, physical damage, or actual collision force.

**Provisional Thresholds**: Configurable via `SeverityConfig`. Not experimentally calibrated.

---

## XAI Report Generation

**Template-Based**: Uses deterministic templates without external LLMs.

**Content**:
- Metadata (incident ID, camera, location, timestamp).
- Verification outcome and reason.
- Severity level and explanation.
- Motion evidence (speed, acceleration, direction changes).
- Interaction evidence (proximity, overlap, relative approach).
- Track reliability indicators.

**Format**: Markdown for display, structured data for programmatic access.

**Constraints**:
- Never invents causes, injuries, damage, or real-world consequences.
- Clearly distinguishes observations from interpretations.
- Handles missing fields gracefully.

---

## Limitations

1. **Pixel-Only Measurements**: All speeds and displacements are in image-plane pixels. Not real-world speeds or distances.

2. **No Ground-Truth Identity**: Identity consistency cannot be computed from ByteTrack CSV alone.

3. **Provisional Thresholds**: Verification and severity thresholds are configurable but not experimentally calibrated.

4. **No Injury/Damage Inference**: Severity is apparent visual severity only. Does not infer injuries, deaths, or physical damage.

5. **No Cause/Fault Detection**: Verification confirms or rejects accident candidates based on motion evidence. Does not detect accident cause or fault.

6. **Gap Handling**: Large gaps break motion chains. No interpolation of missing observations.

7. **Single-Camera Analysis**: No multi-camera fusion or 3D reconstruction.

8. **Synthetic Dataset**: Trained on synthetic accident footage. Generalization to real-world CCTV unknown.

---

## Integration with Backend

**Server Integration** (`server.py`):
```python
from ceatc.video_runner import VideoRunner, VideoRunnerConfig
from ceatc.pipeline import PipelineConfig, PipelineResult

# When use_ceatc=True
runner = VideoRunner(config)
result = runner.run(video_path, fps, camera_id=camera_id, cctv_location=location)
```

**Alert Storage**:
- XAI reports stored in `EMERGENCY_ALERTS._xai_reports[incident_id]`.
- Incident IDs stored in alert record as `incident_ids` list.
- XAI report retrieved via `/api/xai-report/{alert_id}?incident_id={incident_id}`.

---

## Status

**Implemented**: All CEATC modules are implemented and integrated.

**Unverified**: Runtime behavior, pipeline execution on real video, and experimental performance results have not been collected.

**Next Steps**: Runtime testing to verify pipeline execution, collect experimental results, and calibrate thresholds.

# System Architecture

Technical architecture reference for the **AI-Based Intelligent Road Accident Detection and Severity Assessment System**.

> **Scope & Status:** Describes the active source code structure and interfaces. **All detection, verification, and severity thresholds are provisional starting values**, and runtime/end-to-end behavior remains **unverified**. This document supersedes the older `CEATC_ARCHITECTURE.md`.

---

## 1. End-to-End Active Pipeline

```mermaid
flowchart TD
    A["CCTV Video (Upload or Sample MP4)"] --> B["VideoRunner (ceatc/video_runner.py)<br/>YOLO26s + ByteTrack"]
    B --> C["Tracking CSV + Annotated MP4<br/>(ceatc_runs/)"]
    C --> D["TrackDataset.load_csv()<br/>(ceatc/io/tracks.py, allow_empty + bbox clip)"]
    D --> E["build_trajectories()<br/>(ceatc/io/trajectories.py)"]
    E --> F["Preprocessing & Normalization<br/>(trajectory_detection/preprocessing.py)"]
    F --> G["Multi-Vehicle & Single-Vehicle Detectors<br/>(auto anchor frame t₀)"]
    G --> H["TrajectoryVerifier<br/>(FP guards + temporal persistence + dedup)"]
    H -->|CONFIRMED| I["Adapters & Kinematic-First Severity<br/>(trajectory_detection/adapters.py)"]
    H -->|INSUFFICIENT_EVIDENCE| J["Unverified Candidates<br/>(excluded from alerts & PDF)"]
    H -->|REJECTED| K["Rejected Candidates<br/>(counts + reasons)"]
    I --> L["XAI Report Generator<br/>(ceatc/xai_report.py)"]
    L --> M["Police Investigation PDF<br/>(ceatc/report_pdf.py, post-confirm only)"]
    L --> N["FastAPI Backend (server.py)<br/>→ Web Dashboard (static/)"]
    M --> N
```

---

## 2. Detection & Tracking Layer

### Object Detectors
- **YOLO26s (`yolo26s.pt`):** Primary vehicle detector configured in `server.py` via `VideoRunnerConfig(model_path=str(ROOT_DIR / "yolo26s.pt"))`.
- **YOLO26n (`yolo26n.pt`):** Lightweight comparison baseline trained under the same 10-epoch benchmark configuration.
- **Populated classes (4):** `0: Car`, `1: Truck`, `2: Bus`, `3: Motorcycle`.
- **Metric distinction:** YOLO metrics reported in `research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md` measure **vehicle bounding-box localization**, not accident-event classification.

### ByteTrack Integration (`ceatc/video_runner.py`)
`VideoRunner.run()` executes a single YOLO26s + `model.track(..., tracker="bytetrack.yaml", persist=True)` pass that:
1. Validates coordinates are finite, clips bounding boxes to `[0, frame_w]` / `[0, frame_h]` (or `>= 0` if dimensions unavailable), and skips degenerate boxes (`x2 <= x1` or `y2 <= y1`).
2. Writes tracking CSV rows with exact schema: `frame,track_id,class,confidence,x1,y1,x2,y2`.
3. Renders YOLO boxes/labels plus `ID:{track_id}` overlays to an MP4 (`avc1` FourCC) in `ceatc_runs/`.
4. Calls `TrajectoryPipeline.analyze_video()` and attaches `result.annotated_video_path`.

---

## 3. Shared Data, Motion & Reliability Layers (`ceatc/`)

Reused directly by `trajectory_detection/` without duplication:

| Module | Key Types / Functions | Responsibility |
|---|---|---|
| `ceatc/io/tracks.py` | `TrackDataset`, `TrackObservation`, `TrackParseError` | Schema-strict ByteTrack CSV reader. With `allow_empty=True`, valid header-only CSVs return 0 observations without failing. With `skip_invalid_boxes=True`, clips coordinates and skips degenerate rows while counting `skipped_invalid_boxes`. |
| `ceatc/io/trajectories.py` | `TrajectoryPoint`, `build_trajectories()` | Groups observations by `track_id`, sorts by frame, attaches `(cx, cy, width, height)`, preserves gaps without interpolation. |
| `ceatc/motion_features.py` | `MotionStep`, `compute_motion_features()` | Gap-aware pixel displacement, direction (gated on `min_displacement_px`), speed (`px/s`), and acceleration (`px/s²`). Gaps `> max_gap_frames` produce `None`. |
| `ceatc/track_quality.py` | `ReliabilityResult`, `IndicatorValues`, `assess_track()` | Computes normalized `[0, 1]` indicators (`detection_confidence`, `track_continuity`, `missing_observations`, `bbox_consistency`, `identity_consistency=None`), `class_change_count`, and re-normalized `combined_score`. |
| `ceatc/verification.py` | `VerificationOutcome`, `VerificationState`, `VerificationResult` | Shared enums and result dataclass consumed by `TrajectoryVerifier` and `IncidentReportGenerator`. |
| `ceatc/severity.py` | `SeverityLevel`, `AssessmentState`, `SeverityResult` | Shared severity enums and result dataclass returned by kinematic-first severity functions. |
| `ceatc/interaction_features.py` | `PairFeatures`, `SingleVehicleFeatures` | Used strictly as reporting DTOs passed into `IncidentReportGenerator`. |

---

## 4. Trajectory-Based Detection & Verification (`trajectory_detection/`)

### 4.1 Preprocessing & Normalization (`preprocessing.py`)
- Computes per-frame bounding-box diagonal `diag = hypot(width, height)` as local vehicle scale.
- Converts raw speeds (`px/s`) into dimensionless `speed_norm` (vehicle-lengths/s), applies a **gap-aware rolling median** (`smoothing_window=3`) that never bridges gaps `> max_gap_frames`, and computes gap-aware normalized acceleration `accel_norm` (vehicle-lengths/s²).
- Applies FPS-relative windows around candidate anchor frame `t₀`:
  - Pre-event: `[t₀ - pre_window_s, t₀ - 1]`
  - Impact/transition: `[t₀ - impact_half_window_s, t₀ + impact_half_window_s]`
  - Post-event: `[t₀ + 1, t₀ + post_window_s]`
- Runs a **global track pre-filter** (`passes_global_track_gate()`) to drop short/fragmented tracks before pair generation, and a **window-local reliability gate** (`assess_local_reliability()`) around `t₀`.

### 4.2 Multi-Vehicle Detection (`interaction_detector.py`)
- `find_suspicious_pairs()` filters track pairs by minimum shared frames and loose spatial overlap/proximity (`d_norm <= max_pair_d_norm` or `IoU > 0`).
- **Automatic anchor `t₀`:** Frame of minimum smoothed normalized centre distance `d_norm`.
- Extracts: `closing_rate_norm` (pre-window approach), pre-/post-event median normalized speed drop & ratio, peak normalized deceleration in impact window, peak heading change (gated on movement speed & gap), post-event abnormal-slowing persistence, and supporting-only `min_d_norm`, `max_iou`, `mean_iou`, `frames_with_overlap`.

### 4.3 Single-Vehicle Detection (`single_vehicle_detector.py`)
- **Automatic anchor `t₀`:** Frame with highest combined instantaneous normalized deceleration and heading-change anomaly (while moving above noise floor).
- Extracts pre-/post-event median normalized speed drop & ratio, peak normalized deceleration, max/mean heading change, post-event persistence, and window continuity diagnostics.

### 4.4 Temporal Verification & False-Positive Guards (`verifier.py`)
`TrajectoryVerifier` runs three stages and records human-readable component reasons:

1. **Hard guards:**
   - **Duplicate cooldown:** Merges repeat events on the same track(s) within `dedup_cooldown_s`.
   - **Pair-over-SV suppression:** Suppresses single-vehicle events for tracks already explained by a confirmed pair overlapping `t₀`.
   - **Local reliability & pre/post sufficiency:** Requires local reliability/continuity and `min_pre_samples` / `min_post_samples` valid speed observations → else `INSUFFICIENT_EVIDENCE`.
   - **Static-scene guard:** Rejects tracks already slow/stationary prior to `t₀`.
   - **Close-passing / occlusion guard (pairs):** Rejects overlap/proximity when both tracks maintain speed (`> close_passing_post_speed_ratio`) without heading deflection.
   - **Active-closing guard (pairs):** Rejects pairs without positive closing rate (`< min_closing_rate_norm`).
   - **Normal braking / traffic stop guard:** Requires abrupt deceleration spike **or** heading deflection around `t₀` and sufficient speed drop.
   - **Sharp-turn guard (single vehicle):** Rejects brisk turns that retain speed (`post_speed_ratio > sharp_turn_post_speed_ratio`).
   - **Temporal persistence guard:** Abnormal slowing must persist for `>= max(min_persist_frames, round(min_persist_seconds * fps))` frames and `>= min_persist_ratio` of valid post-window frames.
2. **Weighted kinematic scoring (`[0, 1]`, re-normalized over available features):**
   - **Multi-vehicle:** Primary kinematics (`closing`, `speed_drop`, `persistence`, `decel`, `heading`) are evaluated first. Spatial support (`proximity` / `IoU`) is capped at `pair_spatial_support_weight = 0.08` and **only** blended in when `primary_score >= pair_min_primary_kinematic_score`.
   - **Single-vehicle:** Uses `speed_drop`, `decel`, `heading`, and `persistence` with a stricter confirmation threshold.
3. **Strict bucket separation (`pipeline.py`):**
   - `CONFIRMED` → `single_vehicle_incidents` / `multi_vehicle_incidents` (`IncidentReportData`).
   - `INSUFFICIENT_EVIDENCE` → `insufficient_single_vehicle` / `insufficient_multi_vehicle` (`CandidateDecision`, never promoted to alerts or PDFs).
   - `REJECTED` → `rejected_single_vehicle_candidates` / `rejected_multi_vehicle_candidates` (plus integer counters `rejected_single_vehicle` / `rejected_multi_vehicle`).
   - Fatal exceptions → `analysis_status = "failed"`, `analysis_error = str(exc)`, and confirmed incident lists cleared.

### 4.5 Provisional Default Configuration (`trajectory_detection/config.py`)

> **All values below are uncalibrated provisional defaults.**

| Config Dataclass | Key Defaults |
|---|---|
| `WindowConfig` | `pre_window_s=1.5`, `impact_half_window_s=0.35`, `post_window_s=1.5`, `min_pre_samples=5`, `min_post_samples=5`, `max_gap_frames=3`, `min_displacement_px=2.0`, `smoothing_window=3` |
| `TrackQualityConfig` | `min_track_frames=10`, `min_track_seconds=0.5`, `min_global_reliability=0.50`, `min_global_continuity=0.60`, `min_local_reliability=0.55`, `min_local_continuity=0.60`, `max_local_gap_frames=3` |
| `PairDetectionConfig` | `min_common_frames=5`, `min_common_seconds=0.25`, `max_pair_d_norm=2.0`, `min_closing_rate_norm=0.15`, `min_impact_decel_norm=1.0`, `min_heading_change_deg=20.0`, `abnormal_speed_ratio=0.35`, `min_moving_speed_norm=0.15`, `min_primary_speed_drop=0.35` |
| `SingleVehicleConfig` | `min_moving_speed_norm=0.20`, `min_impact_decel_norm=1.5`, `min_heading_change_deg=25.0`, `min_speed_drop_for_confirm=0.45`, `abnormal_speed_ratio=0.35` |
| `VerificationConfig` | Pair weights: `closing=0.18`, `speed_drop=0.28`, `persistence=0.22`, `decel=0.14`, `heading=0.10`, `spatial_support=0.08` (gated by `0.45`). SV weights: `speed_drop=0.30`, `decel=0.25`, `heading=0.25`, `persistence=0.20`. Persistence: `min_persist_frames=5`, `min_persist_seconds=0.5`, `min_persist_ratio=0.60`. Thresholds: pair `0.60` / `0.40`, SV `0.65` / `0.45`, `dedup_cooldown_s=2.0`. |
| `KinematicSeverityConfig` | Pair weights: `speed_drop=0.34`, `decel=0.26`, `persistence=0.20`, `heading=0.12`, `spatial_support=0.08`. SV weights: `decel=0.35`, `speed_drop=0.30`, `heading=0.20`, `persistence=0.15`. Boundaries: `moderate_threshold=0.40`, `high_threshold=0.70`, `reliability_threshold=0.50`, `min_evidence_features=2`. |

---

## 5. Adapters, Severity, XAI & Police PDF

- **`trajectory_detection/adapters.py`:**
  - `pair_event_to_features()` / `single_vehicle_event_to_features()` map events into `PairFeatures` / `SingleVehicleFeatures` DTOs.
  - `assess_pair_kinematic()` / `assess_single_vehicle_kinematic()` produce **kinematic-first** `SeverityResult` records (replacing the older proximity/IoU-heavy defaults in `ceatc/severity.py`).
  - `format_video_timestamp(anchor_frame, fps)` formats video-relative timestamps (`T+HH:MM:SS.mmm (video-relative; frame <t0> @ <fps> FPS)`) without inventing a calendar date.
  - `build_incident_report()` passes features, local reliability, verification, severity, `event_frame=anchor_frame`, `timestamp`, `video_time_seconds`, and `fps` to `IncidentReportGenerator`.
- **`ceatc/xai_report.py`:**
  - Stores `detection_confidence_scores` and `mean_detection_confidence` strictly from `ReliabilityResult.indicators.detection_confidence` (real YOLO observation confidence, separate from `verification_evidence_score`).
  - Supports `timestamp: Optional[Union[datetime, str]]`, labeling wall-clock vs. video-relative timestamps explicitly in Markdown output.
- **`ceatc/report_pdf.py`:**
  - Pure standard-library A4 PDF generator (`Helvetica` / `Helvetica-Bold`, WinAnsi/Latin-1 text normalization).
  - Main sections (1–8) remain blank templates for police completion (FIR, collision checkboxes, vehicles/drivers, victims, contributing factors, hospital/CCTV, investigating officer); real wall-clock date/time remains blank when only video-relative time is available.
  - **Supplementary Annexure A** holds algorithmic evidence, video-relative timestamp, mean YOLO detection confidence (separate from verification evidence score), tracking IDs, and video references.
  - Saved under `ceatc_runs/reports/Police_Investigation_Form_{incident_id}.pdf` and reused across repeated downloads.

---

## 6. FastAPI Backend (`server.py`)

### API Endpoints
| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Serves `static/index.html` (no-cache headers). |
| `GET` | `/api/cameras` | Lists `DEMO_CAMERAS` (`C01`–`C06`). |
| `GET` | `/api/sample-videos` | Lists `*.mp4` files in `runs/detect/results/video_test/`. |
| `POST` | `/api/analyze` | Accepts `file` or `sample_filename`, `camera_id`, `location`; generates per-analysis `run_id`; runs `VideoRunner` + `TrajectoryPipeline`; maps severity (`HIGH` > `MODERATE` > `LOW`, fallback `MODERATE` if no confirmed incidents or undetermined); computes `average_confidence` from `mean_detection_confidence` (fallback `0.0`); assigns unique incident IDs (`{base_id}_{run_id}`); returns HTTP `500` with `analysis_status: "failed"` on fatal failure (no alerts/reports created). |
| `GET` | `/api/alerts` | Returns all in-memory `EMERGENCY_ALERTS`. |
| `GET` | `/api/alerts/{alert_id}` | Returns one alert record. |
| `POST` | `/api/alerts` | Updates an existing alert to `SENT_TO_POLICE` or creates a manual record. |
| `PATCH` | `/api/alerts/{alert_id}` | Generic status updater (`ACKNOWLEDGED` / `RESPONSE_IN_PROGRESS` / `RESOLVED` / `DISPATCHED`). |
| `POST` | `/api/alerts/{alert_id}/notify-police` | Sets `incident_status = "SENT_TO_POLICE"`. |
| `POST` / `PATCH` | `/api/alerts/{alert_id}/police-confirm` | Sets `incident_status = "POLICE_CONFIRMED"` (unlocks PDF generation). |
| `POST` / `PATCH` | `/api/alerts/{alert_id}/police-reject` | Sets `incident_status = "POLICE_REJECTED"`. |
| `POST` / `PATCH` | `/api/alerts/{alert_id}/hospital-acknowledge` (`/acknowledge`) | Sets `incident_status = "RESPONSE_IN_PROGRESS"`. |
| `POST` / `PATCH` | `/api/alerts/{alert_id}/resolve` (`/dispatch`) | Sets `incident_status = "RESOLVED"`. |
| `POST` | `/api/reset` | Clears in-memory `EMERGENCY_ALERTS` and `XAI_REPORTS` and resets camera status to `ONLINE`. |
| `GET` | `/api/xai-report/{alert_id}` | Optional `incident_id` query param. Returns Markdown report, `available_incidents`, and `incident_data` (including `timestamp`, `timestamp_type`, `video_time_seconds`, `mean_detection_confidence`, `total_incidents = len(incident_ids)`). |
| `GET` | `/api/xai-report/{alert_id}/pdf` | Requires `POLICE_CONFIRMED` (`403` otherwise). Validates `incident_id` and track-ID consistency (`parts[1]` = `MV`/`SV`, `parts[2]`/`parts[3]` = track IDs). Prevents concurrent writes via `PDF_GENERATION_IN_PROGRESS`. Generates or reuses cached PDF. |

### Static Mounts
- `/static` → `static/` (includes uploaded videos under `/static/uploads/...`)
- `/samples` → `runs/detect/results/video_test/` (mounted if folder exists)
- `/ceatc-media` → `ceatc_runs/` (annotated MP4s & tracking CSVs)

### In-Memory State
- `EMERGENCY_ALERTS: List[dict]`
- `XAI_REPORTS: dict` (keyed by unique `incident_id`: `{camera_id}_MV_{a}_{b}_{run_id}` or `{camera_id}_SV_{id}_{run_id}`)
- `PDF_GENERATION_IN_PROGRESS: set`

---

## 7. Frontend Dashboard (`static/`)

- **Highway Authority View (`#view-highway-dashboard`):**
  - Leaflet map (`#highway-map`) and camera matrix (`#camera-matrix-grid`).
  - Video upload/sample selector (`#cctv-file-input`, `#sample-video-buttons`) and preview player.
  - **Analyze for Accident** button calls `POST /api/analyze`.
  - `#ai-result-container` renders confirmed incident cards (or no-accident card) with:
    - **Unverified Candidates (Insufficient Evidence)** (`renderInsufficientEvidenceSummary()`) — isolated from alerts, notifications, and PDFs; defaults missing fields to `0`.
    - **Analysis Warnings (Non-Fatal)** (`renderAnalysisWarnings()`) — renders `ceatc_result.errors` (HTML-escaped) and `skipped_invalid_boxes > 0` when present.
    - **View XAI Report** button on confirmed cards only (calls `viewXaiReport(alertId, getFirstIncidentIdForAlert(alertId))`).
    - Annotated and original video modals, map focus, and **Notify Police** action.
- **Police Control Room View (`#view-police-dashboard`):**
  - Incoming and confirmed incidents list (`SENT_TO_POLICE` and `POLICE_CONFIRMED`).
  - Side-by-side annotated ByteTrack footage and incident location map.
  - **View XAI Report** (`#btn-police-view-xai`, shown for valid incident IDs and non-failed analyses).
  - **Confirm Accident** / **Reject / False Detection** actions before confirmation.
  - Incident selector dropdown (when multiple incidents exist) and **Generate Report** (`#btn-police-generate-report`) PDF download button after `POLICE_CONFIRMED`.
- Polling runs every `1500 ms` against `GET /api/alerts` with DOM-preserving card rendering.

---

## 8. Known Architectural Limitations

- **Provisional thresholds:** All numeric parameters in `trajectory_detection/config.py` require empirical calibration on expanded positives and hard negatives (stopping, congestion, overtaking, sharp turns).
- **Camera-plane measurements:** Normalization by bbox diagonal mitigates resolution differences but does not correct perspective distortion or produce physical km/h speeds.
- **Video-relative timestamps:** No real-world CCTV clock/epoch is assumed; wall-clock date/time remains blank in the PDF template unless externally supplied.
- **In-memory storage:** Alerts and XAI report objects do not survive server restarts (generated PDF files remain on disk).
- **Single-camera offline processing:** No multi-camera fusion, re-ID embeddings, or live RTSP streaming.
- **Legacy naming retained:** Compatibility keys such as `CEATC_AVAILABLE`, `CEATC_RUNS_DIR`, `/ceatc-media`, `use_ceatc`, and `ceatc_result` remain in `server.py` / `static/js/app.js`.
- **Camera ID underscore assumption:** `download_xai_report_pdf()` splits `incident_id` on `"_"`, assuming camera IDs contain no underscores (true for current `C01`–`C06`).
- **Unverified runtime:** No automated tests or runtime validation have been executed on this architecture.

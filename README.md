# AI-Based Intelligent Road Accident Detection and Severity Assessment System

A highway CCTV accident-monitoring and decision-support system built around **YOLO26s** vehicle detection, **ByteTrack** multi-object tracking, and a **trajectory-based accident detection and temporal verification pipeline**. It provides an interactive web dashboard for **Highway Authority** monitoring and **Police Control Room** verification, explainable AI (XAI) incident reports, and printable police investigation form PDFs.

> **Status:** Implemented in source. **Runtime behavior, end-to-end execution, and detection accuracy thresholds remain unverified.**

---

## Purpose & Use Case

This project assists highway traffic authorities and police control rooms in reviewing CCTV footage for suspected road accidents:

- **Highway Authority Operator:** Monitors highway camera locations on an interactive map, uploads or selects CCTV clips, triggers automated analysis, reviews confirmed incidents alongside separate unverified-candidate counts and non-fatal analysis warnings, inspects annotated tracking video and XAI evidence, and notifies the Police Control Room.
- **Police Control Room Officer:** Reviews forwarded incidents with annotated and original CCTV footage, accident location map, and XAI incident report; confirms or rejects each incident; and generates/downloads a structured police investigation form PDF template after confirmation.

The system is designed as **decision support for human verification**—not autonomous legal adjudication or emergency dispatch.

---

## Active System Pipeline

```
CCTV Video Input (Upload or Sample)
        ↓
YOLO26s Vehicle Detection        (yolo26s.pt; YOLO26n kept as comparison baseline)
        ↓
ByteTrack Tracking & Track IDs   (bytetrack.yaml → tracking CSV + annotated MP4)
        ↓
Trajectory-Based Detection       (trajectory_detection/)
  • Gap-aware bbox-diagonal normalization & rolling-median smoothing
  • Track reliability gating (global & window-local)
  • Automatic event anchor frame (t₀) detection
  • Multi-vehicle interaction & single-vehicle anomaly analysis
        ↓
Temporal Verification            (TrajectoryVerifier)
  • Pre-/post-event observation sufficiency checks
  • False-positive guards (static scene, close passing, smooth braking, sharp turn)
  • Strict separation: CONFIRMED / INSUFFICIENT_EVIDENCE / REJECTED
        ↓
Kinematic-First Severity         (LOW / MODERATE / HIGH apparent visual severity)
        ↓
XAI Incident Report              (Markdown + structured IncidentReportData)
        ↓
Police Investigation PDF         (printable A4 template + Annexure A evidence)
        ↓
FastAPI Backend (server.py) → Web Dashboard (static/index.html, static/js/app.js)
```

For detailed module interfaces, feature definitions, provisional thresholds, and design rules, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

## Key Components

### 1. Object Detection & Tracking
- **YOLO26s (`yolo26s.pt`):** Primary vehicle detector used by `VideoRunner`.
- **YOLO26n (`yolo26n.pt`):** Lightweight comparison baseline trained under the same 10-epoch benchmark setup.
- **ByteTrack (`bytetrack.yaml`):** Maintains frame-to-frame vehicle track IDs and writes validated tracking CSV rows (`frame, track_id, class, confidence, x1, y1, x2, y2`) plus an annotated MP4 video in a single inference pass.
- **Important:** Reported YOLO26n vs. YOLO26s metrics in `research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md` are **vehicle-detection metrics** (Car, Truck, Bus, Motorcycle), **not** accident-event detection metrics.

### 2. Trajectory-Based Accident Detection (`trajectory_detection/`)
Replaces the earlier CEATC detection/verification logic while keeping reusable I/O, motion, reliability, severity, and reporting interfaces:
- **Normalized kinematics:** Distances, speeds, closing rates, and accelerations are normalized by bounding-box diagonal (vehicle-lengths, vehicle-lengths/s, vehicle-lengths/s²) to reduce resolution sensitivity.
- **Automatic event anchor (`t₀`):** Finds the minimum smoothed normalized centre distance for vehicle pairs and the peak normalized deceleration/heading anomaly for single vehicles.
- **Supporting-only spatial geometry:** Proximity and bounding-box IoU are used only for candidate selection and as a small capped supporting bonus (`0.08`, gated behind primary kinematic evidence)—never as primary accident evidence.
- **Temporal verification & false-positive guards:** Requires sufficient valid pre-event and post-event observations and sustained abnormal slowing; explicitly rejects static scenes, close passing/overlap without motion disruption, smooth braking/traffic stops without abrupt deceleration or heading deviation, and brisk sharp turns that retain speed.
- **Strict outcome separation:** Only `CONFIRMED` events become confirmed alerts, enter `XAI_REPORTS`, or enable PDF generation. `INSUFFICIENT_EVIDENCE` counts are surfaced separately on the dashboard as **Unverified Candidates (Insufficient Evidence)**, and `REJECTED` candidates are kept separate.
- **Edge-case reliability:** Valid header-only CSVs (zero detections) complete cleanly as zero-vehicle non-accident runs; out-of-frame/negative boxes are clipped and degenerate boxes are skipped; fatal pipeline failures return HTTP `500` with `analysis_status: "failed"` and never masquerade as normal traffic.

### 3. Severity Assessment & Explainable Reporting
- **Kinematic-first severity:** Produces `LOW`, `MODERATE`, or `HIGH` (or `UNDETERMINED`) **apparent visual severity** weighted primarily on speed drop, deceleration, persistence, and heading change (spatial support capped at `0.08`).
- **Real detection confidence:** `average_confidence` and report metadata report mean **YOLO detection confidence** from event-window track observations, kept distinct from the algorithmic `verification_evidence_score`.
- **Video-relative timestamps:** `IncidentReportData.timestamp` is populated from `(anchor_frame, fps)` as `T+HH:MM:SS.mmm (video-relative; frame <t0> @ <fps> FPS)`—never inventing a real-world calendar date or wall-clock time.
- **XAI Incident Report (`ceatc/xai_report.py`):** Template-based deterministic Markdown + structured `IncidentReportData`, accessible via the **View XAI Report** action on confirmed incident cards.
- **Police Investigation PDF (`ceatc/report_pdf.py`):** A4 printable template generated only after `POLICE_CONFIRMED`, keeping legal/driver/victim/injury/causation fields blank for police completion and placing algorithmic evidence in **Supplementary Annexure A**. Cached at `ceatc_runs/reports/Police_Investigation_Form_{incident_id}.pdf`.

### 4. Backend & Web Dashboard
- **FastAPI Backend (`server.py`):** Serves the dashboard, camera metadata (`C01`–`C06`), video upload/sample selection, `/api/analyze`, nearest-hospital lookup (`hospital_service.py` via OpenStreetMap Overpass with fallback), two-way alert workflow (`AI_VERIFIED` → `SENT_TO_POLICE` → `POLICE_CONFIRMED` / `POLICE_REJECTED` / `RESPONSE_IN_PROGRESS` / `RESOLVED`), unique per-analysis incident IDs (`{base_id}_{run_id}`), XAI report retrieval, and police PDF download.
- **Frontend Dashboard (`static/index.html`, `static/js/app.js`, `static/css/styles.css`):**
  - **Highway Authority View:** Interactive Leaflet camera map, camera matrix, video upload/sample selector, analysis progress HUD, confirmed incident cards, separate **Unverified Candidates (Insufficient Evidence)** panel, separate **Analysis Warnings (Non-Fatal)** panel (per-track errors and skipped invalid boxes), annotated/original video players, **View XAI Report** modal, and **Notify Police** action.
  - **Police Control Room View:** Incoming/confirmed incident list, annotated and original footage playback, incident location map, **View XAI Report** modal, **Confirm / Reject** actions, incident selector for multi-incident alerts, and **Generate Report** (PDF download) button after police confirmation.

---

## Project Structure

```text
AI-Smart-Accident-Detection-System/
├── trajectory_detection/       # Active trajectory-based detection & verification
│   ├── config.py               # Provisional configurable thresholds & weights
│   ├── preprocessing.py        # Normalization, gap-aware smoothing, reliability gates
│   ├── interaction_detector.py # Multi-vehicle anchor t₀ & interaction features
│   ├── single_vehicle_detector.py # Single-vehicle anchor t₀ & anomaly features
│   ├── verifier.py             # Temporal verification, FP guards & deduplication
│   ├── adapters.py             # Kinematic-first severity, timestamps & report bridge
│   └── pipeline.py             # TrajectoryPipeline & TrajectoryPipelineResult
├── ceatc/                      # Active shared tracking, I/O & reporting modules
│   ├── video_runner.py         # YOLO26s + ByteTrack → CSV + annotated MP4 runner
│   ├── io/                     # ByteTrack CSV loader (tracks.py) & TrajectoryPoint builder
│   ├── motion_features.py      # Gap-aware frame-to-frame motion computation
│   ├── track_quality.py        # Per-track reliability indicators & scoring
│   ├── severity.py             # Severity enums & SeverityResult data structure
│   ├── verification.py         # Verification enums & VerificationResult data structure
│   ├── interaction_features.py # PairFeatures / SingleVehicleFeatures reporting DTOs
│   ├── xai_report.py           # IncidentReportData & Markdown report generator
│   └── report_pdf.py           # Printable police investigation form PDF writer
├── static/                     # Frontend dashboard
│   ├── index.html
│   ├── css/styles.css
│   └── js/app.js
├── server.py                   # FastAPI backend API server
├── hospital_service.py         # OpenStreetMap nearest-hospital lookup
├── train_yolo26s.py            # Prepared local 100-epoch YOLO26s training script
├── train_yolo26n.py            # Prepared local 100-epoch YOLO26n training script
├── configs/                    # 4-class YOLO dataset YAML configs
├── dataset_splits/             # Train/val/test split CSVs and metadata JSONs
├── trained_models/             # Kaggle YOLO26n vs YOLO26s comparison artifacts
├── runs/benchmark/             # Local RTX 3050 1-epoch benchmark metrics
├── runs/detect/results/video_test/ # Sample MP4 videos mounted at /samples
├── research_reports/           # Exploratory experiment documentation
├── yolo26s.pt                  # Primary YOLO26s weights
├── yolo26n.pt                  # Baseline YOLO26n weights
├── requirements.txt            # Python dependencies
├── README.md                   # This overview
├── ARCHITECTURE.md             # Detailed technical architecture reference
└── SETUP.md                    # Installation and usage guide
```

> **Note on retained legacy/superseded files:** The retired three-model pipeline scripts (`inference_api.py`, `testing/integrated_video_test*.py`, `inference/*`), historical YOLO26n training runs (`results/detection/*`), superseded modules (`ceatc/pipeline.py`, `ceatc/motion/`, `ceatc/reliability/`), and old `CEATC_ARCHITECTURE.md` are **not** part of the active pipeline. They remain on disk untouched until archived or removed.

---

## Dataset & Model Artifacts

- **Source:** Synthetic "ACCIDENT Benchmark" (2,211 total videos), extracted into four populated vehicle classes: `0: Car`, `1: Truck`, `2: Bus`, `3: Motorcycle` (zero `Van` instances verified).
- **Splits (`dataset_splits/final_split_metadata.json`):**
  - Train: 1,548 videos (`full_yolo_dataset/`, 55,687 images/labels)
  - Validation: 332 videos (`full_yolo_dataset/`, 11,716 images/labels)
  - Reserved Test: 331 videos (`dataset_splits/test_set_metadata.json`)
- **Exploratory pilot & ByteTrack experiments:** `pilot_yolo_dataset/`, `testing/bytetrack_pilot_Town07/`, `testing/bytetrack_negative_2/`.
- **Details:** See [`research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md`](research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md).

---

## Quick Start

See [`SETUP.md`](SETUP.md) for full setup and troubleshooting instructions.

```bash
pip install -r requirements.txt
python server.py
```

Open `http://localhost:8000` in your browser, select a camera, upload a CCTV video (or select a sample clip), and click **Analyze for Accident**.

---

## Research Correctness & Limitations

- **Provisional thresholds:** All weights, window lengths, and thresholds in `trajectory_detection/config.py` are uncalibrated starting values.
- **Image-plane measurements:** Speeds, distances, and accelerations are pixel-space or bounding-box-diagonal-normalized values—not real-world km/h, meters, or physical collision forces.
- **Severity scope:** Reports apparent visual severity from observable kinematics only. Does not infer injuries, fatalities, damage, accident cause, or fault.
- **Timestamps:** Incident report timestamps are video-relative (`T+HH:MM:SS.mmm` from anchor frame `t₀` and FPS), not real-world wall-clock time.
- **Police PDF template:** Explicitly labeled as a template for police completion and review, not an officially issued government form.
- **In-memory alert state:** `EMERGENCY_ALERTS` and `XAI_REPORTS` live in memory and clear on server restart (generated PDFs persist in `ceatc_runs/reports/`).
- **Test-split hygiene:** `Town07_t-bone_clear_03.mp4` is part of the reserved test split and informed exploratory feature design; exclude it from final test scoring.
- **Unverified runtime:** End-to-end execution, video codec behavior (`avc1`), and detection performance have not yet been runtime-validated.

---

## Documentation

- [`README.md`](README.md) — Project overview and quick start.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Detailed pipeline, modules, API endpoints, and provisional configuration.
- [`SETUP.md`](SETUP.md) — Environment setup, running, and troubleshooting.
- [`research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md`](research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md) — YOLO26n vs. YOLO26s comparison and exploratory ByteTrack analysis.

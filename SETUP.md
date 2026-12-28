# Setup Guide

Step-by-step instructions for setting up and running the **AI-Based Intelligent Road Accident Detection and Severity Assessment System** using the active YOLO26s + ByteTrack + trajectory-based detection pipeline.

> **Status:** Runtime behavior, video encoding, and detection thresholds remain **unverified**.

---

## Prerequisites

- Python 3.8 or higher
- `pip`
- (Optional) NVIDIA GPU with CUDA support for faster YOLO26s + ByteTrack inference
- Internet access for browser CDN assets (TailwindCSS, Leaflet, Lucide icons) and OpenStreetMap map tiles / Overpass nearest-hospital lookup (fallback hospital entries exist for the six demo cameras)

---

## Dependencies

Install the packages listed in [`requirements.txt`](requirements.txt):

```bash
pip install -r requirements.txt
```

Packages in `requirements.txt`:
- **Deep Learning & Vision:** `torch`, `torchvision`, `opencv-python`, `ultralytics`
- **Data Processing:** `numpy`, `pillow`
- **Video Processing:** `imageio-ffmpeg` *(retained for compatibility with unarchived legacy scripts; active `VideoRunner` writes MP4s via OpenCV `VideoWriter`)*
- **Web Server:** `fastapi`, `uvicorn`, `python-multipart`

Frontend libraries (TailwindCSS, Leaflet, Lucide icons) are loaded via CDN in `static/index.html`—no Node.js / npm installation is required.

---

## Required Model Weights & Directories

Ensure the following exist in the project root (`AI-Smart-Accident-Detection-System/`):

- **`yolo26s.pt`** — Primary YOLO26s detector required by `server.py` (`POST /api/analyze`).
- **`yolo26n.pt`** — Lightweight baseline model (optional for comparison/training).
- **`trajectory_detection/`** — Active trajectory-based accident detection package.
- **`ceatc/`** — Active shared `video_runner.py`, `io/`, `motion_features.py`, `track_quality.py`, `xai_report.py`, `report_pdf.py`, and reporting DTOs/enums.
- **`static/`** — Dashboard frontend (`index.html`, `css/styles.css`, `js/app.js`).

Directories created automatically by `server.py` at startup if absent:
- `static/uploads/` (uploaded CCTV videos, served under `/static/uploads/...`)
- `ceatc_runs/` (generated tracking CSVs and annotated MP4s, served under `/ceatc-media/...`)
- `ceatc_runs/reports/` (cached police investigation form PDFs)

Sample test videos are loaded from `runs/detect/results/video_test/` (any `*.mp4` files present) and mounted under `/samples`.

---

## Environment Setup

1. Navigate to the project root:
   ```bash
   cd "D:\Projects\Accident detection\AI-Smart-Accident-Detection-System"
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   ```
   - **Windows (PowerShell/CMD):**
     ```bash
     venv\Scripts\activate
     ```
   - **Linux/macOS:**
     ```bash
     source venv/bin/activate
     ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Starting the Server

### Option 1: Direct Python execution
```bash
python server.py
```

### Option 2: Uvicorn CLI
```bash
uvicorn server:app --host 0.0.0.0 --port 8000 --reload
```

Open the dashboard at:
```
http://localhost:8000
```

---

## Using the Dashboard

### Highway Authority View
1. Select a camera (`C01`–`C06`) from the map or camera matrix.
2. Upload a CCTV video file or select a sample MP4 clip from `runs/detect/results/video_test/`.
3. Click **Analyze for Accident** (runs YOLO26s + ByteTrack + `TrajectoryPipeline` automatically—there is no legacy toggle).
4. Review the result card:
   - **Confirmed Accident:** Displays severity (`LOW`, `MODERATE`, or `HIGH`), mean YOLO detection confidence, nearest hospital (from OpenStreetMap or fallback), annotated tracking video, original video, **Map**, **View XAI Report**, and **Notify Police**.
   - **No Accident Detected:** Shown when zero incidents are confirmed (`accident_verified: false`), including valid zero-vehicle videos.
   - **Unverified Candidates (Insufficient Evidence):** Displayed separately whenever `insufficient_single_vehicle` or `insufficient_multi_vehicle` counts are returned. Never promoted to confirmed alerts or police reports.
   - **Analysis Warnings (Non-Fatal):** Displayed separately if non-fatal per-track errors (`ceatc_result.errors`) or skipped invalid/degenerate bounding boxes (`ceatc_result.skipped_invalid_boxes`) occur.
   - **Fatal Analysis Failure:** Backend returns HTTP `500` with `analysis_status: "failed"` and `analysis_error`; no alert or report is created, and the dashboard displays an error alert instead of a normal-traffic card.
5. Click **Notify Police** to forward a confirmed incident to the Police Control Room (`SENT_TO_POLICE`).

### Police Control Room View
1. Switch to the **Police Control Room** tab and select an incoming incident.
2. Inspect the annotated ByteTrack footage, original footage, incident location map, severity, and **View XAI Report** modal.
3. Click **Confirm Accident** (`POLICE_CONFIRMED`) or **Reject / False Detection** (`POLICE_REJECTED`).
4. After confirmation:
   - If the alert contains multiple incidents, choose the desired incident ID from the selector dropdown.
   - Click **Generate Report** to download `Police_Investigation_Form_{incident_id}.pdf` (cached under `ceatc_runs/reports/`).

### Resetting Demo State
Click **Reset Demo** (calls `POST /api/reset`) to clear in-memory `EMERGENCY_ALERTS` and `XAI_REPORTS` and restore demo camera statuses to `ONLINE`. Previously generated PDFs on disk under `ceatc_runs/reports/` are not deleted by reset.

---

## Configuration

| Area | File | What to Configure |
|---|---|---|
| Cameras & server port | `server.py` | `DEMO_CAMERAS`, `SAMPLE_VIDEOS_DIR`, Uvicorn host/port (`0.0.0.0:8000`) |
| Detector & ByteTrack | `server.py` / `ceatc/video_runner.py` | `VideoRunnerConfig` (`model_path`, `detection_confidence=0.25`, `iou_threshold=0.45`, `tracker="bytetrack.yaml"`, `output_dir="ceatc_runs"`) |
| Trajectory thresholds *(provisional)* | `trajectory_detection/config.py` | `WindowConfig`, `TrackQualityConfig`, `PairDetectionConfig`, `SingleVehicleConfig`, `VerificationConfig`, `KinematicSeverityConfig` |
| Nearest-hospital fallback | `hospital_service.py` | `OSM_CAMERA_HOSPITAL_MAP`, Overpass endpoints |
| Prepared 100-epoch training | `train_yolo26s.py`, `train_yolo26n.py` | Dataset YAMLs in `configs/yolo26*_vehicle_4class_full.yaml` |

---

## Prepared Local Model Training (Optional)

The scripts `train_yolo26s.py` and `train_yolo26n.py` are prepared for 100-epoch 4-class vehicle-detection training on `full_yolo_dataset/` (configured for a 4 GB CUDA GPU: `imgsz=640`, `batch=2`, `workers=2`, `amp=True`, `patience=20`). Refer to the docstrings inside those scripts and [`research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md`](research_reports/YOLO26_ByteTrack_Exploratory_Experiment_Report.md) before running manually.

---

## Troubleshooting

- **Port 8000 already in use:** Run `uvicorn server:app --port 8001`.
- **`YOLO26s model not found`:** Confirm `yolo26s.pt` exists in the project root directory.
- **`CEATC module not available` error from `/api/analyze`:** Verify both `ceatc/` (specifically `ceatc/video_runner.py` and shared modules) and `trajectory_detection/` are present and importable in your active virtual environment.
- **Annotated video unavailable in player:** `VideoRunner` uses OpenCV's `avc1` FourCC codec; if the local OpenCV build cannot open `avc1`, annotated MP4 writing is skipped silently and the UI falls back to the original video notice.
- **Dashboard styling or map tiles blank:** Check network access for TailwindCSS, Leaflet, Lucide CDNs, and OpenStreetMap tiles.
- **PDF download returns `403`:** PDF generation is intentionally restricted until the alert reaches `POLICE_CONFIRMED`.
- **Alert disappears after restarting server:** `EMERGENCY_ALERTS` and `XAI_REPORTS` are stored in memory only.

---

## Verification Status

Runtime execution, automated tests, end-to-end video analysis, browser playback, PDF rendering, and threshold calibration have **not** been executed or verified in this documentation update.

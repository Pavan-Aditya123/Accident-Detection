"""
FastAPI Server for AI Smart Accident Detection System Frontend Demo.
Provides API endpoints for camera management, video analysis via Python AI pipeline,
dynamic OpenStreetMap hospital lookup for emergency response metadata, and two-way emergency alert dispatch & acknowledgement workflow between Highway Authority and Police Control Room.
"""

import sys
import os
import re
import shutil
from pathlib import Path
from typing import Optional, List
import uuid
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

from hospital_service import find_nearest_hospital

# Import VideoRunner and TrajectoryPipeline types for accident analysis
try:
    from ceatc.video_runner import VideoRunner, VideoRunnerConfig
    from trajectory_detection.config import TrajectoryPipelineConfig
    from trajectory_detection.pipeline import TrajectoryPipelineResult
    CEATC_AVAILABLE = True
except ImportError:
    CEATC_AVAILABLE = False

app = FastAPI(title="National Highways AI Smart Accident Detection System")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.middleware("http")
async def add_no_cache_header(request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response

# Demo CCTV Camera Locations
DEMO_CAMERAS = [
    {
        "id": "C01",
        "name": "Camera C01",
        "highway": "NH-44",
        "location": "NH-44 KM 142 — Murthal Toll Plaza",
        "lat": 28.9892,
        "lng": 77.0706,
        "status": "ONLINE"
    },
    {
        "id": "C02",
        "name": "Camera C02",
        "highway": "NH-44",
        "location": "NH-44 KM 188 — Panipat Flyover North",
        "lat": 29.3909,
        "lng": 76.9635,
        "status": "ONLINE"
    },
    {
        "id": "C03",
        "name": "Camera C03",
        "highway": "NH-44",
        "location": "NH-44 KM 230 — Karnal Highway Junction",
        "lat": 29.6857,
        "lng": 76.9905,
        "status": "ONLINE"
    },
    {
        "id": "C04",
        "name": "Camera C04",
        "highway": "NH-48",
        "location": "NH-48 KM 45 — Gurgaon Expressway Interchange",
        "lat": 28.4595,
        "lng": 77.0266,
        "status": "ONLINE"
    },
    {
        "id": "C05",
        "name": "Camera C05",
        "highway": "NH-16",
        "location": "NH-16 KM 88 — Vizag Port Connector",
        "lat": 17.6868,
        "lng": 83.2185,
        "status": "ONLINE"
    },
    {
        "id": "C06",
        "name": "Camera C06",
        "highway": "NH-65",
        "location": "NH-65 KM 110 — Solapur Highway Bypass",
        "lat": 17.6599,
        "lng": 75.9064,
        "status": "ONLINE"
    }
]

# Shared In-Memory Emergency Alerts Store
EMERGENCY_ALERTS: List[dict] = []
XAI_REPORTS: dict = {}  # Stores IncidentReportData keyed by incident_id (CEATC only)
PDF_GENERATION_IN_PROGRESS: set = set()  # Prevents simultaneous PDF generation per incident

SAMPLE_VIDEOS_DIR = ROOT_DIR / "runs" / "detect" / "results" / "video_test"


@app.get("/api/cameras")
def get_cameras():
    """Returns list of CCTV demo cameras."""
    return {"status": "success", "cameras": DEMO_CAMERAS}


@app.get("/api/sample-videos")
def get_sample_videos():
    """Returns list of available sample CCTV test videos."""
    samples = []
    if SAMPLE_VIDEOS_DIR.exists():
        for f in SAMPLE_VIDEOS_DIR.glob("*.mp4"):
            samples.append({
                "filename": f.name,
                "url": f"/samples/{f.name}",
                "description": f"Sample Video {f.name}"
            })
    return {"status": "success", "samples": sorted(samples, key=lambda x: x["filename"])}


@app.post("/api/analyze")
async def analyze_cctv(
    file: Optional[UploadFile] = File(None),
    sample_filename: Optional[str] = Form(None),
    camera_id: str = Form("C03"),
    location: str = Form("NH-44 Demo Location")
):
    """
    Processes video using the active YOLO26s + ByteTrack + TrajectoryPipeline flow.
    If an accident is confirmed, dynamically queries OpenStreetMap for the nearest hospital
    but does NOT automatically create an alert. Highway Authority must manually notify Police.
    """
    # Stable per-analysis identifier used for upload filenames and incident IDs
    # so separate runs on the same camera/ByteTrack IDs never collide.
    run_id = uuid.uuid4().hex[:8]

    if file and file.filename:
        saved_filename = f"upload_{run_id}_{file.filename}"
        input_path = UPLOADS_DIR / saved_filename
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    elif sample_filename:
        input_path = SAMPLE_VIDEOS_DIR / sample_filename
        if not input_path.exists():
            raise HTTPException(status_code=404, detail=f"Sample video '{sample_filename}' not found.")
    else:
        raise HTTPException(status_code=400, detail="Please provide a video file upload or select a sample video.")

    try:
        if not CEATC_AVAILABLE:
            raise HTTPException(status_code=500, detail="CEATC module not available. Please ensure ceatc package is installed.")

        # Configure CEATC VideoRunner
        model_path = (
            ROOT_DIR
            / "trained_models"
            / "yolo26_Comparison"
            / "YOLO26_Comparison_Artifacts"
            / "models"
            / "YOLO26s"
            / "weights"
            / "best.pt"
        )
        if not model_path.exists():
            raise HTTPException(status_code=500, detail=f"YOLO26s model not found at {model_path}")

        ceatc_config = VideoRunnerConfig(
            model_path=str(model_path),
            detection_confidence=0.25,
            iou_threshold=0.60,
            output_dir=str(ROOT_DIR / "ceatc_runs")
        )

        runner = VideoRunner(ceatc_config)
        ceatc_result = runner.run(
            video_path=input_path,
            fps=None,  # Will extract from video
            camera_id=camera_id,
            cctv_location=location
        )

        # Compute video URLs: annotated CEATC output plus the original
        # uploaded/sample video, so the Police Control Room can play both.
        if sample_filename:
            original_video_url = f"/samples/{sample_filename}"
        else:
            original_video_url = f"/static/uploads/{saved_filename}"
        output_video_url = original_video_url
        annotated_video_url = ""
        annotated_path = Path(getattr(ceatc_result, "annotated_video_path", "") or "")
        if annotated_path.is_file() and annotated_path.stat().st_size > 0:
            annotated_name = annotated_path.name
            # Cache-buster guarantees the player requests this exact
            # generated annotated MP4 rather than any previously cached URL.
            annotated_video_url = (
                f"/ceatc-media/{annotated_name}?v={annotated_path.stat().st_mtime_ns}")

        # Distinguish failed analysis runs from completed zero-accident runs.
        analysis_failed = (
            getattr(ceatc_result, "analysis_status", "completed") == "failed"
            or bool(getattr(ceatc_result, "analysis_error", None))
        )
        analysis_status = "failed" if analysis_failed else "completed"
        analysis_error = (
            getattr(ceatc_result, "analysis_error", None)
            or ("; ".join(ceatc_result.errors) if analysis_failed and ceatc_result.errors else None)
        )

        # Never emit confirmed incidents when analysis failed.
        # Place multi-vehicle incidents before single-vehicle incidents while
        # preserving each category's ranked order so incident_ids[0] aligns
        # with the primary multi-vehicle incident when both exist.
        confirmed_incidents = (
            []
            if analysis_failed
            else (
                ceatc_result.multi_vehicle_incidents
                + ceatc_result.single_vehicle_incidents
            )
        )
        has_multi_confirmed = any(
            i.accident_type == "MULTI_VEHICLE" for i in confirmed_incidents
        )
        has_single_confirmed = any(
            i.accident_type == "SINGLE_VEHICLE" for i in confirmed_incidents
        )
        if not confirmed_incidents:
            overall_accident_type = "none"
        elif has_multi_confirmed:
            overall_accident_type = "multi_vehicle"
        elif has_single_confirmed:
            overall_accident_type = "single_vehicle"
        else:
            overall_accident_type = "none"
        severity_values = [
            i.severity_level.value
            for i in confirmed_incidents
            if i.severity_level is not None
        ]
        if not confirmed_incidents:
            overall_severity = "MODERATE"
        elif "HIGH" in severity_values:
            overall_severity = "HIGH"
        elif "MODERATE" in severity_values:
            overall_severity = "MODERATE"
        elif len(severity_values) == len(confirmed_incidents) and all(v == "LOW" for v in severity_values):
            overall_severity = "LOW"
        else:
            overall_severity = "MODERATE"

        # Derive YOLO detection confidence from confirmed incident track observations
        # (never substitute trajectory verification_evidence_score).
        det_conf_values = [
            float(i.mean_detection_confidence)
            for i in confirmed_incidents
            if getattr(i, "mean_detection_confidence", None) is not None
        ]
        average_confidence = (
            round(sum(det_conf_values) / len(det_conf_values), 3)
            if det_conf_values
            else 0.0
        )

        # Convert TrajectoryPipelineResult to response format
        result = {
            "accident_verified": len(confirmed_incidents) > 0,
            "analysis_status": analysis_status,
            "analysis_error": analysis_error,
            "camera_id": camera_id,
            "location": location,
            "output_video": output_video_url,  # Original uploaded/sample video for playback
            "original_video": original_video_url,
            "annotated_video": annotated_video_url,  # Annotated ByteTrack evidence video
            "average_confidence": average_confidence,
            "accident_type": overall_accident_type,
            "severity": overall_severity,
            "use_ceatc": True,
            "ceatc_result": {
                "total_tracks": ceatc_result.total_tracks,
                "total_observations": ceatc_result.total_observations,
                "single_vehicle_count": len(ceatc_result.single_vehicle_incidents),
                "multi_vehicle_count": len(ceatc_result.multi_vehicle_incidents),
                "insufficient_single_vehicle": len(ceatc_result.insufficient_single_vehicle),
                "insufficient_multi_vehicle": len(ceatc_result.insufficient_multi_vehicle),
                "rejected_single": ceatc_result.rejected_single_vehicle,
                "rejected_multi": ceatc_result.rejected_multi_vehicle,
                "skipped_invalid_boxes": getattr(ceatc_result, "skipped_invalid_boxes", 0),
                "errors": ceatc_result.errors
            }
        }

        if analysis_failed:
            result["hospital"] = None
            result["alert_id"] = None
            result["alert_created"] = False
            result["incident_status"] = "ANALYSIS_FAILED"
            return JSONResponse(
                status_code=500,
                content={
                    "status": "error",
                    "detail": analysis_error or "Trajectory analysis failed.",
                    "analysis_status": "failed",
                    "analysis_error": analysis_error or "Trajectory analysis failed.",
                    "result": result,
                },
            )

        # Store XAI reports under per-analysis unique incident IDs.
        # The run_id is appended as a suffix so existing PDF track-ID validation
        # (parts[1] == "MV"/"SV", parts[2]/parts[3] == track IDs) remains intact.
        incident_ids = []
        for incident in confirmed_incidents:
            base_id = incident.incident_id or f"{camera_id}_INC"
            unique_incident_id = f"{base_id}_{run_id}"
            incident.incident_id = unique_incident_id
            XAI_REPORTS[unique_incident_id] = incident
            incident_ids.append(unique_incident_id)

        # Dynamic OpenStreetMap Hospital selection on verified accident
        target_cam = next((c for c in DEMO_CAMERAS if c["id"] == camera_id), DEMO_CAMERAS[2])

        if result.get("accident_verified"):
            hospital_info = find_nearest_hospital(target_cam["lat"], target_cam["lng"])
            result["hospital"] = hospital_info

            # Create AI_VERIFIED incident in shared store
            alert_id = f"ALT-{str(uuid.uuid4())[:6].upper()}"
            now_str = datetime.now().strftime("%I:%M %p")

            alert_record = {
                "id": alert_id,
                "alert_id": alert_id,
                "from": "National Highways Authority",
                "alert": "Road Accident Detected",
                "camera_id": camera_id,
                "location": location,
                "accident_type": result.get("accident_type", "car_bike_accident"),
                "severity": result.get("severity", "MODERATE"),
                "confidence": result.get("average_confidence", 0.0),
                "video_url": result.get("output_video", ""),
                "annotated_video_url": result.get("annotated_video", ""),
                "original_video_url": result.get("original_video", ""),
                "timestamp": now_str,
                "hospital": hospital_info,
                "incident_status": "AI_VERIFIED",
                "police_acknowledged": False,
                "police_acknowledged_at": None,
                "police_acknowledged_by": None,
                "police_confirmed_at": None,
                "police_confirmed_by": None,
                "police_rejected": False,
                "police_rejected_at": None,
                "police_rejected_by": None,
                "acknowledged": False,
                "acknowledged_at": None,
                "acknowledged_by": None,
                "dispatch_status": "pending",
                "dispatched_at": None,
                "dispatched_by": None,
                "resolved": False,
                "resolved_at": None,
                "eta_minutes": None,
                "hospital_status": "PENDING",
                "recipients": [
                    hospital_info["name"] if hospital_info and hospital_info.get("name") else "Emergency Trauma Unit",
                    "Police Control Room"
                ],
                "incident_ids": incident_ids if result.get("use_ceatc") else None
            }
            EMERGENCY_ALERTS.insert(0, alert_record)

            result["alert_id"] = alert_id
            result["alert_created"] = True
            result["incident_status"] = "AI_VERIFIED"
        else:
            result["hospital"] = None
            result["alert_id"] = None
            result["alert_created"] = False
            result["incident_status"] = "NORMAL"

        return {"status": "success", "result": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"AI Pipeline Error: {str(e)}")


@app.get("/api/alerts")
def get_alerts():
    """Returns active emergency alerts for Hospital Dashboard, Police Control Room, and Highway Authority."""
    return {"status": "success", "success": True, "alerts": EMERGENCY_ALERTS}


@app.get("/api/alerts/{alert_id}")
def get_alert_by_id(alert_id: str):
    """Returns specific emergency alert by ID."""
    for alert in EMERGENCY_ALERTS:
        if alert.get("id") == alert_id or alert.get("alert_id") == alert_id:
            return {"status": "success", "success": True, "alert": alert}
    raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")


@app.post("/api/alerts")
def create_alert(alert_data: dict):
    """Notifies Police Control Room for an incident, updating status to SENT_TO_POLICE."""
    target_id = alert_data.get("alert_id") or alert_data.get("id")
    now_str = datetime.now().strftime("%I:%M %p")

    if target_id:
        for alert in EMERGENCY_ALERTS:
            if alert.get("id") == target_id or alert.get("alert_id") == target_id:
                alert["incident_status"] = "SENT_TO_POLICE"
                return {"status": "success", "success": True, "alert": alert}

    alert_id = target_id or f"ALT-{str(uuid.uuid4())[:6].upper()}"
    hospital_data = alert_data.get("hospital")

    alert_record = {
        "id": alert_id,
        "alert_id": alert_id,
        "from": alert_data.get("from", "National Highways Authority"),
        "alert": alert_data.get("alert", "Road Accident Detected"),
        "camera_id": alert_data.get("camera_id", "C03"),
        "location": alert_data.get("location", "Demo Location"),
        "accident_type": alert_data.get("accident_type", "car_bike_accident"),
        "severity": alert_data.get("severity", "MODERATE"),
        "confidence": alert_data.get("confidence", 0.0),
        "video_url": alert_data.get("video_url", ""),
        "timestamp": alert_data.get("timestamp", now_str),
        "hospital": hospital_data,
        "incident_status": "SENT_TO_POLICE",
        "police_acknowledged": False,
        "police_acknowledged_at": None,
        "police_acknowledged_by": None,
        "police_confirmed_at": None,
        "police_confirmed_by": None,
        "police_rejected": False,
        "police_rejected_at": None,
        "police_rejected_by": None,
        "acknowledged": False,
        "acknowledged_at": None,
        "acknowledged_by": None,
        "dispatch_status": "pending",
        "dispatched_at": None,
        "dispatched_by": None,
        "resolved": False,
        "resolved_at": None,
        "eta_minutes": None,
        "hospital_status": "PENDING",
        "recipients": [
            hospital_data["name"] if hospital_data and hospital_data.get("name") else "Emergency Trauma Unit",
            "Police Control Room"
        ]
    }
    EMERGENCY_ALERTS.insert(0, alert_record)
    return {"status": "success", "success": True, "alert": alert_record}


@app.post("/api/alerts/{alert_id}/notify-police")
def notify_police_api(alert_id: str):
    """Highway Authority operator notifies Police Control Room."""
    for alert in EMERGENCY_ALERTS:
        if alert.get("id") == alert_id or alert.get("alert_id") == alert_id:
            alert["incident_status"] = "SENT_TO_POLICE"
            return {"status": "success", "success": True, "alert": alert}
    raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")


@app.post("/api/alerts/{alert_id}/police-confirm")
@app.patch("/api/alerts/{alert_id}/police-confirm")
def police_confirm_incident_api(alert_id: str):
    """Police confirms the incident - changes status to POLICE_CONFIRMED and notifies Hospital."""
    now_str = datetime.now().strftime("%I:%M %p")
    for alert in EMERGENCY_ALERTS:
        if alert.get("id") == alert_id or alert.get("alert_id") == alert_id:
            alert["police_acknowledged"] = True
            alert["police_acknowledged_at"] = now_str
            alert["police_acknowledged_by"] = "Police Control Room"
            alert["police_confirmed_at"] = now_str
            alert["police_confirmed_by"] = "Police Control Room"
            alert["incident_status"] = "POLICE_CONFIRMED"
            alert["hospital_status"] = "NEW"
            return {"status": "success", "success": True, "alert": alert}
    raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")


@app.post("/api/alerts/{alert_id}/police-reject")
@app.patch("/api/alerts/{alert_id}/police-reject")
def police_reject_incident_api(alert_id: str):
    """Police rejects the incident as false detection - does NOT notify Hospital."""
    now_str = datetime.now().strftime("%I:%M %p")
    for alert in EMERGENCY_ALERTS:
        if alert.get("id") == alert_id or alert.get("alert_id") == alert_id:
            alert["police_rejected"] = True
            alert["police_rejected_at"] = now_str
            alert["police_rejected_by"] = "Police Control Room"
            alert["incident_status"] = "POLICE_REJECTED"
            alert["hospital_status"] = "CLOSED"
            return {"status": "success", "success": True, "alert": alert}
    raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")


@app.post("/api/alerts/{alert_id}/hospital-acknowledge")
@app.post("/api/alerts/{alert_id}/acknowledge")
@app.patch("/api/alerts/{alert_id}/acknowledge")
def acknowledge_alert_api(alert_id: str):
    """Marks alert as acknowledged by hospital - changes status to RESPONSE_IN_PROGRESS."""
    now_str = datetime.now().strftime("%I:%M %p")
    for alert in EMERGENCY_ALERTS:
        if alert.get("id") == alert_id or alert.get("alert_id") == alert_id:
            alert["acknowledged"] = True
            alert["acknowledged_at"] = now_str
            h_name = alert["hospital"]["name"] if alert.get("hospital") and alert["hospital"].get("name") else "Emergency Hospital"
            alert["acknowledged_by"] = h_name
            alert["hospital_status"] = "RESPONSE_IN_PROGRESS"
            alert["incident_status"] = "RESPONSE_IN_PROGRESS"
            return {"status": "success", "success": True, "alert": alert}
    raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")


@app.post("/api/alerts/{alert_id}/resolve")
@app.post("/api/alerts/{alert_id}/dispatch")
@app.patch("/api/alerts/{alert_id}/dispatch")
def resolve_alert_api(alert_id: str):
    """Marks emergency response as resolved - changes status to RESOLVED."""
    now_str = datetime.now().strftime("%I:%M %p")
    for alert in EMERGENCY_ALERTS:
        if alert.get("id") == alert_id or alert.get("alert_id") == alert_id:
            alert["resolved"] = True
            alert["resolved_at"] = now_str
            alert["dispatch_status"] = "dispatched"
            alert["dispatched_at"] = now_str
            h_name = alert["hospital"]["name"] if alert.get("hospital") and alert["hospital"].get("name") else "Emergency Hospital"
            alert["dispatched_by"] = h_name
            alert["hospital_status"] = "RESOLVED"
            alert["incident_status"] = "RESOLVED"
            dist = alert["hospital"]["distance_km"] if alert.get("hospital") and alert["hospital"].get("distance_km") else 3.5
            alert["eta_minutes"] = max(2, int(dist * 2.5))
            return {"status": "success", "success": True, "alert": alert}
    raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")


@app.patch("/api/alerts/{alert_id}")
def update_alert_status(alert_id: str, payload: dict):
    """Generic status updater endpoint."""
    new_status = payload.get("status")
    if new_status in ("ACKNOWLEDGED", "HOSPITAL_ACKNOWLEDGED", "RESPONSE_IN_PROGRESS"):
        return acknowledge_alert_api(alert_id)
    elif new_status in ("RESOLVED", "DISPATCHED"):
        return resolve_alert_api(alert_id)
    else:
        raise HTTPException(status_code=400, detail="Invalid status value.")


@app.post("/api/reset")
def reset_demo():
    """Resets shared in-memory emergency alerts and telemetry state."""
    global EMERGENCY_ALERTS
    EMERGENCY_ALERTS.clear()
    XAI_REPORTS.clear()
    for cam in DEMO_CAMERAS:
        cam["status"] = "ONLINE"
    return {"status": "success", "message": "Demo state reset successfully."}


@app.get("/api/xai-report/{alert_id}")
def get_xai_report(alert_id: str, incident_id: Optional[str] = None):
    """Returns XAI report for a specific alert (CEATC only).
    
    If incident_id is provided, returns that specific incident report.
    If not provided, returns the first incident report (backward compatible).
    """
    # Find alert by alert_id
    alert = None
    for a in EMERGENCY_ALERTS:
        if a.get("id") == alert_id or a.get("alert_id") == alert_id:
            alert = a
            break
    
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")
    
    # Get incident_ids from alert (CEATC only)
    incident_ids = alert.get("incident_ids")
    if not incident_ids or not isinstance(incident_ids, list) or len(incident_ids) == 0:
        raise HTTPException(status_code=404, detail=f"No CEATC incident IDs associated with alert '{alert_id}'.")
    
    # Check if XAI reports are available
    if not XAI_REPORTS:
        raise HTTPException(status_code=404, detail="No XAI reports available.")
    
    xai_reports = XAI_REPORTS
    
    # Select incident_id: use provided parameter or default to first
    if incident_id:
        if incident_id not in incident_ids:
            raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found in alert '{alert_id}'.")
    else:
        incident_id = incident_ids[0]
    
    # Retrieve the report
    if incident_id not in xai_reports:
        raise HTTPException(status_code=404, detail=f"XAI report for incident '{incident_id}' not found.")
    
    from ceatc.xai_report import IncidentReportGenerator
    
    incident_data = xai_reports[incident_id]
    markdown_report = IncidentReportGenerator.to_markdown(incident_data)
    
    return {
        "status": "success",
        "alert_id": alert_id,
        "incident_id": incident_id,
        "available_incidents": incident_ids,
        "markdown_report": markdown_report,
        "incident_data": {
            "incident_id": incident_data.incident_id,
            "camera_id": incident_data.camera_id,
            "cctv_location": incident_data.cctv_location,
            "timestamp": (
                incident_data.timestamp.isoformat()
                if hasattr(incident_data.timestamp, "isoformat")
                else incident_data.timestamp
            ) if incident_data.timestamp is not None else None,
            "timestamp_type": (
                "wall_clock"
                if hasattr(incident_data.timestamp, "isoformat")
                else ("video_relative" if incident_data.timestamp is not None else None)
            ),
            "video_time_seconds": getattr(incident_data, "video_time_seconds", None),
            "mean_detection_confidence": getattr(incident_data, "mean_detection_confidence", None),
            "accident_type": incident_data.accident_type,
            "track_ids": incident_data.track_ids,
            "verification_outcome": incident_data.verification_outcome.value if incident_data.verification_outcome else None,
            "severity_level": incident_data.severity_level.value if incident_data.severity_level else None,
            "total_incidents": len(incident_ids)
        }
    }


@app.get("/api/xai-report/{alert_id}/pdf")
def download_xai_report_pdf(alert_id: str, incident_id: Optional[str] = None):
    """Generate and download a permanent PDF XAI report for a police-confirmed CEATC incident.

    Requires the alert to have reached POLICE_CONFIRMED; report generation is
    intentionally unavailable before police confirmation.  When an alert carries
    multiple CEATC incidents, ``incident_id`` selects the exact report to render.
    """
    alert = None
    for candidate in EMERGENCY_ALERTS:
        if candidate.get("id") == alert_id or candidate.get("alert_id") == alert_id:
            alert = candidate
            break

    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found.")

    if alert.get("incident_status") != "POLICE_CONFIRMED":
        raise HTTPException(
            status_code=403,
            detail="Report generation is available only after police confirmation."
        )

    incident_ids = alert.get("incident_ids")
    if not incident_ids or not isinstance(incident_ids, list):
        raise HTTPException(
            status_code=404,
            detail=f"No CEATC incident IDs associated with alert '{alert_id}'."
        )

    if incident_id:
        if incident_id not in incident_ids:
            raise HTTPException(
                status_code=404,
                detail=f"Incident '{incident_id}' not found in alert '{alert_id}'."
            )
    else:
        incident_id = incident_ids[0]

    incident_data = XAI_REPORTS.get(incident_id)
    if incident_data is None:
        raise HTTPException(
            status_code=404,
            detail=f"Report data for incident '{incident_id}' is unavailable."
        )

    # Validate stored report identity, accident type, and track-ID consistency
    # without relying on fragile left-indexed underscore splitting.
    stored_incident_id = getattr(incident_data, "incident_id", None)
    if stored_incident_id != incident_id:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Incident ID mismatch: requested '{incident_id}', "
                f"but stored report carries '{stored_incident_id}'."
            ),
        )

    actual_track_ids = incident_data.track_ids if isinstance(incident_data.track_ids, list) else []
    if any(not isinstance(tid, int) or isinstance(tid, bool) for tid in actual_track_ids):
        raise HTTPException(
            status_code=500,
            detail=f"Invalid non-integer track IDs in report '{incident_id}': {actual_track_ids!r}.",
        )

    if incident_data.accident_type == "MULTI_VEHICLE":
        if len(actual_track_ids) != 2:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"MULTI_VEHICLE report '{incident_id}' must contain exactly 2 "
                    f"track IDs, found {len(actual_track_ids)}: {actual_track_ids!r}."
                ),
            )
    elif incident_data.accident_type == "SINGLE_VEHICLE":
        if len(actual_track_ids) != 1:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"SINGLE_VEHICLE report '{incident_id}' must contain exactly 1 "
                    f"track ID, found {len(actual_track_ids)}: {actual_track_ids!r}."
                ),
            )
    else:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Unsupported accident_type '{incident_data.accident_type}' "
                f"in report '{incident_id}'."
            ),
        )

    # When the incident ID encodes an MV/SV track suffix (supporting camera IDs
    # that contain underscores and optional 8-hex run_id suffixes), verify it
    # matches the stored accident type and track IDs strictly.
    if "_MV_" in incident_id or "_SV_" in incident_id:
        id_match = re.search(
            r"_(?:(MV)_(\d+)_(\d+)|(SV)_(\d+))(?:_[0-9a-fA-F]{8})?$",
            incident_id,
        )
        if not id_match:
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Could not parse track-ID suffix from incident '{incident_id}' "
                    f"for consistency validation."
                ),
            )
        if id_match.group(1) == "MV":
            if incident_data.accident_type != "MULTI_VEHICLE":
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"Accident type mismatch for incident '{incident_id}': "
                        f"ID indicates MULTI_VEHICLE, report has '{incident_data.accident_type}'."
                    ),
                )
            expected_ids = {int(id_match.group(2)), int(id_match.group(3))}
            if set(actual_track_ids) != expected_ids:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"Track ID mismatch for incident '{incident_id}': "
                        f"ID implies tracks {sorted(expected_ids)}, "
                        f"but report data contains tracks {actual_track_ids}."
                    ),
                )
        else:
            if incident_data.accident_type != "SINGLE_VEHICLE":
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"Accident type mismatch for incident '{incident_id}': "
                        f"ID indicates SINGLE_VEHICLE, report has '{incident_data.accident_type}'."
                    ),
                )
            expected_id = int(id_match.group(5))
            if actual_track_ids[0] != expected_id:
                raise HTTPException(
                    status_code=500,
                    detail=(
                        f"Track ID mismatch for incident '{incident_id}': "
                        f"ID implies track {expected_id}, "
                        f"but report data contains track {actual_track_ids[0]}."
                    ),
                )

    from ceatc.report_pdf import sanitize_filename_component

    # Stable, incident-specific filename matching write_incident_report_pdf().
    # Repeated requests reuse the same file rather than creating duplicates.
    reports_dir = ROOT_DIR / "ceatc_runs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    pdf_filename = f"Police_Investigation_Form_{sanitize_filename_component(incident_id)}.pdf"
    pdf_path = reports_dir / pdf_filename

    # Reuse an already generated, non-empty report. No automatic regeneration
    # occurs for polling, reselection, or repeated confirmation callbacks.
    if pdf_path.is_file() and pdf_path.stat().st_size > 0:
        return FileResponse(
            str(pdf_path),
            media_type="application/pdf",
            filename=pdf_path.name,
            headers={
                "Content-Disposition": f'attachment; filename="{pdf_path.name}"',
                "Cache-Control": "no-store",
            },
        )

    # Prevent simultaneous generation requests for the same incident.
    if incident_id in PDF_GENERATION_IN_PROGRESS:
        raise HTTPException(
            status_code=409,
            detail=f"A PDF report for incident '{incident_id}' is already being generated."
        )
    PDF_GENERATION_IN_PROGRESS.add(incident_id)

    try:
        from ceatc.xai_report import IncidentReportGenerator
        from ceatc.report_pdf import write_incident_report_pdf

        markdown_report = IncidentReportGenerator.to_markdown(incident_data)

        annotated_url = alert.get("annotated_video_url") or "Unavailable"
        original_url = alert.get("original_video_url") or alert.get("video_url") or "Unavailable"
        annotated_file_name = str(annotated_url).split("?")[0].rstrip("/").rsplit("/", 1)[-1]
        annotated_file_path = CEATC_RUNS_DIR / annotated_file_name

        pdf_path = write_incident_report_pdf(
            markdown_report,
            reports_dir,
            incident_id,
            report_data=incident_data,
            evidence_files={
                "Annotated CEATC evidence video (dashboard URL)": annotated_url,
                "Annotated CEATC evidence video (server file)":
                    str(annotated_file_path)
                    if annotated_file_name and annotated_file_path.is_file()
                    else "Unavailable",
                "Original CCTV footage (dashboard URL)": original_url,
                "Police investigation form (storage)":
                    f"ceatc_runs/reports/{pdf_filename}",
            },
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to generate PDF report for incident '{incident_id}': {exc}"
        )
    finally:
        PDF_GENERATION_IN_PROGRESS.discard(incident_id)

    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise HTTPException(
            status_code=500,
            detail=f"Generated PDF report is empty for incident '{incident_id}'."
        )

    return FileResponse(
        str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name,
        headers={
            "Content-Disposition": f'attachment; filename="{pdf_path.name}"',
            "Cache-Control": "no-store",
        },
    )


# Mount Static directory
STATIC_DIR = ROOT_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = STATIC_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

if SAMPLE_VIDEOS_DIR.exists():
    app.mount("/samples", StaticFiles(directory=str(SAMPLE_VIDEOS_DIR)), name="samples")

# Mount CEATC run outputs (annotated videos / tracking CSVs) for playback
CEATC_RUNS_DIR = ROOT_DIR / "ceatc_runs"
CEATC_RUNS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/ceatc-media", StaticFiles(directory=str(CEATC_RUNS_DIR)), name="ceatc-media")



@app.get("/")
def read_root():
    """Serves the main frontend dashboard HTML without caching."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(
            str(index_path),
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return HTMLResponse("<h1>National Highways AI Smart Accident Detection System API Server</h1>")


if __name__ == "__main__":
    print("[+] Starting National Highways AI Control Center Server on http://localhost:8000")
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)

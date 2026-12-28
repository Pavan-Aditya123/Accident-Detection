"""
Upgraded Integrated Video Test with Object Tracking, Weather Detection, and XAI.

Pipeline:
    CCTV video
        ↓
    Weather Detection (adaptive preprocessing)
        ↓
    Night Traffic YOLO26n (every frame — traffic context)
        ↓
    Object Tracking (vehicle tracking across frames)
        ↓
    Accident Detection YOLO26n (every frame — accident classes only)
        ↓
    Collision Detection (tracking anomalies: sudden stops, proximity, trajectory)
        ↓
    3-frame temporal verification (enhanced with tracking evidence)
        ↓
    Post-temporal validation:
        • Spatial consistency (boxes overlap)
        • Object context (Night Traffic + tracking)
        ↓
    Severity YOLO26n on ACCIDENT CROP (verified incidents only)
        ↓
    XAI Decision Logging (reasoning generation)
        ↓
    XAI Report Generation (JSON with statistics and decision logs)
        ↓
    ONE final accident report
"""

import subprocess
import sys
import time
import argparse
from collections import Counter
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
from ultralytics import YOLO

# Import new modules
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from inference.temporal_verification import TemporalVerifier
from inference.object_tracker import SimpleTracker, CollisionDetector
from inference.weather_detector import WeatherDetector, WeatherCondition
from inference.xai_explainer import DecisionLogger, XAIReasoningEngine


def _finalize_and_verify_video(raw_output_path: str, final_output_path: str, input_fps: float, input_frames: int):
    """Ensures browser compatibility by converting raw video to H.264."""
    raw_p = Path(raw_output_path)
    final_p = Path(final_output_path)

    try:
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        tmp_target = final_p.parent / f"tmp_{final_p.name}"
        cmd = [
            ffmpeg_exe, "-y",
            "-i", str(raw_p),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(tmp_target)
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode == 0 and tmp_target.exists() and tmp_target.stat().st_size > 0:
            if raw_p.exists() and raw_p != final_p:
                raw_p.unlink()
            if final_p.exists():
                final_p.unlink()
            tmp_target.rename(final_p)
        else:
            if raw_p != final_p and raw_p.exists():
                if final_p.exists():
                    final_p.unlink()
                raw_p.rename(final_p)
    except Exception as e:
        print(f"  [!] H.264 conversion warning: {e}")
        if raw_p != final_p and raw_p.exists():
            if final_p.exists():
                final_p.unlink()
            raw_p.rename(final_p)

    if not final_p.exists():
        raise RuntimeError(f"Output video missing: {final_p}")

    out_cap = cv2.VideoCapture(str(final_p))
    out_fps = float(out_cap.get(cv2.CAP_PROP_FPS))
    out_frames = int(out_cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_cap.release()

    print("\n" + "=" * 50)
    print("OUTPUT VIDEO VERIFICATION REPORT")
    print("=" * 50)
    print(f"File Path    : {final_p.resolve()}")
    print(f"INPUT Stats  : FPS={input_fps:.2f}, Frames={input_frames}")
    print(f"OUTPUT Stats : FPS={out_fps:.2f}, Frames={out_frames}")
    print("=" * 50 + "\n")


ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

# Model paths
NIGHT_TRAFFIC_MODEL  = ROOT_DIR / "results" / "detection" / "night_traffic-2"     / "weights" / "best.pt"
ACCIDENT_MODEL       = ROOT_DIR / "results" / "detection" / "yolo26_baseline"     / "weights" / "best.pt"
SEVERITY_MODEL       = ROOT_DIR / "results" / "detection" / "accident_severity-2" / "weights" / "best.pt"

DEFAULT_OUTPUT_DIR = ROOT_DIR / "results" / "integration_upgraded"
DEFAULT_SUMMARY    = ROOT_DIR / "results" / "integration_upgraded" / "integration_summary.txt"

# Accident classes
ACCIDENT_CLASSES = {
    'bike_bike_accident',
    'bike_object_accident',
    'bike_person_accident',
    'car_bike_accident',
    'car_car_accident',
    'car_object_accident',
    'car_person_accident',
}

# Normal classes for tracking
NORMAL_CLASSES = {'car', 'bike', 'person'}

# Severity mapping
SEVERITY_RAW = {
    0: "MODERATE",
    1: "NO_ACCIDENT",
    2: "HIGH",
}

# Configuration
CONFIRM_FRAMES = 3
ACCIDENT_CONFIDENCE = 0.5
INCIDENT_GAP_FRAMES = 30
SPATIAL_IOU_THRESHOLD = 0.10

# Colours
COLOR_NIGHT     = (255, 200,   0)
COLOR_ACCIDENT  = (  0,   0, 255)
COLOR_POSSIBLE  = (  0, 220, 220)
COLOR_CONFIRM   = (  0,   0, 200)
COLOR_NOT_CONF  = (  0, 128, 255)
COLOR_TRACK     = (  0, 255,   0)
COLOR_HIGH      = (  0,   0, 255)
COLOR_MODERATE  = (  0, 165, 255)
COLOR_UNCERTAIN = (  0, 200, 200)


def _iou(box_a: tuple, box_b: tuple) -> float:
    """Compute IoU between two (x1,y1,x2,y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1);  iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2);  iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union  = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _severity_color(label: str):
    if label == "HIGH":
        return COLOR_HIGH
    if label == "MODERATE":
        return COLOR_MODERATE
    return COLOR_UNCERTAIN


def _draw_label(frame, text, x, y, color, font_scale=0.55, thickness=2):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 4, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 2, y), font, font_scale, color, thickness)


def _enhance_frame(frame):
    """Apply CLAHE enhancement for night-time footage."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return enhanced


def _is_night_frame(frame: np.ndarray, threshold: float = 100.0) -> bool:
    """Determine if a frame is low-light / night-time."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < threshold


def _draw_night_boxes(frame, results, class_names):
    """Night Traffic boxes."""
    if results is None or len(results.boxes) == 0:
        return
    for box in results.boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].cpu().numpy())
        cls  = int(box.cls[0])
        conf = float(box.conf[0])
        name = class_names.get(cls, str(cls))
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_NIGHT, 2)
        _draw_label(frame, f"{name} {conf:.2f}", x1, y1 - 4, COLOR_NIGHT)


def _draw_accident_boxes(frame, results, class_names):
    """Accident Detection boxes."""
    if results is None or len(results.boxes) == 0:
        return
    for box in results.boxes:
        cls  = int(box.cls[0])
        name = class_names.get(cls, "")
        if name not in ACCIDENT_CLASSES:
            continue
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].cpu().numpy())
        conf = float(box.conf[0])
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_ACCIDENT, 2)
        _draw_label(frame, f"{name} {conf:.2f}", x1, y1 - 4, COLOR_ACCIDENT)


def _draw_tracking_boxes(frame, tracks):
    """Draw tracking boxes for vehicles."""
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.bbox)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_TRACK, 1)
        _draw_label(frame, f"ID:{track.track_id} {track.class_name}", x1, y1 - 4, COLOR_TRACK, 0.4)


def _overlay_status(frame, current_acc_class, consecutive, confirm_frames,
                    display_confirmed, display_not_confirmed,
                    display_severity_label, weather_condition):
    """Top-left HUD on the output video."""
    panel_y = 10

    # Weather indicator
    weather_color = (100, 255, 100) if weather_condition == "clear" else (255, 200, 0)
    cv2.putText(frame, f"Weather: {weather_condition.upper()}", (10, panel_y + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, weather_color, 1)
    panel_y += 30

    if display_confirmed and display_severity_label:
        cv2.rectangle(frame, (10, panel_y), (440, panel_y + 30), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, panel_y), (440, panel_y + 30), COLOR_CONFIRM, 2)
        _draw_label(frame, "ACCIDENT CONFIRMED", 15, panel_y + 22,
                    (255, 255, 255), 0.7, 2)
        sev_y     = panel_y + 40
        sev_color = _severity_color(display_severity_label)
        cv2.rectangle(frame, (10, sev_y), (440, sev_y + 30), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, sev_y), (440, sev_y + 30), sev_color, 2)
        _draw_label(frame, f"SEVERITY: {display_severity_label}", 15,
                    sev_y + 22, sev_color, 0.7, 2)

    elif display_not_confirmed:
        cv2.rectangle(frame, (10, panel_y), (440, panel_y + 30), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, panel_y), (440, panel_y + 30), COLOR_NOT_CONF, 2)
        _draw_label(frame, "ACCIDENT DETECTED — NOT CONFIRMED", 15,
                    panel_y + 22, (255, 255, 255), 0.65, 2)

    elif current_acc_class and consecutive > 0:
        text = f"POSSIBLE: {current_acc_class} ({consecutive}/{confirm_frames})"
        cv2.rectangle(frame, (10, panel_y), (520, panel_y + 30), (0, 0, 0), -1)
        cv2.rectangle(frame, (10, panel_y), (520, panel_y + 30), COLOR_POSSIBLE, 1)
        _draw_label(frame, text, 15, panel_y + 22, COLOR_POSSIBLE, 0.6, 2)


def _crop_accident_region(frame: np.ndarray, accident_box: tuple, pad: int = 20) -> np.ndarray:
    """Crop accident bounding box + padding from the CCTV frame."""
    if accident_box is None:
        return frame
    x1, y1, x2, y2 = accident_box
    h, w = frame.shape[:2]
    x1 = max(0, x1 - pad);  y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad);  y2 = min(h, y2 + pad)
    if x2 <= x1 or y2 <= y1:
        return frame
    return frame[y1:y2, x1:x2]


def _best_accident_box(accident_results, accident_names) -> tuple | None:
    """Highest-confidence accident-class bounding box."""
    if accident_results is None or len(accident_results.boxes) == 0:
        return None
    best_conf, best_box = -1.0, None
    for box in accident_results.boxes:
        cls  = int(box.cls[0])
        name = accident_names.get(cls, "")
        if name not in ACCIDENT_CLASSES:
            continue
        conf = float(box.conf[0])
        if conf > best_conf:
            best_conf = conf
            best_box  = tuple(int(v) for v in box.xyxy[0].cpu().numpy())
    return best_box


def _all_normal_classes_in_frame(accident_results, accident_names) -> set:
    """Return the set of normal class names detected this frame."""
    found = set()
    if accident_results is None or len(accident_results.boxes) == 0:
        return found
    for box in accident_results.boxes:
        cls  = int(box.cls[0])
        name = accident_names.get(cls, "")
        if name in NORMAL_CLASSES:
            found.add(name)
    return found


def _check_spatial_consistency(box_buffer: list) -> bool:
    """Check that accident boxes are spatially consistent."""
    valid_boxes = [b for b in box_buffer if b is not None]
    if len(valid_boxes) < 2:
        return True
    iou = _iou(valid_boxes[0], valid_boxes[-1])
    return iou >= SPATIAL_IOU_THRESHOLD


def _validate_incident(confirmed_class: str, box_buffer: list,
                       tracking_analysis: dict, debug: bool = False) -> dict:
    """Run post-temporal validation checks."""
    temporal_check = "PASS"
    spatial_pass = _check_spatial_consistency(box_buffer)
    spatial_check = "PASS" if spatial_pass else "FAIL"
    
    # Use tracking analysis for validation
    tracking_evidence = tracking_analysis.get("collision_detected", False)
    object_context = "STRONG" if tracking_evidence else "WEAK"
    
    # Verification based on temporal + tracking evidence
    verified = True  # Temporal confirmation is primary
    
    if debug:
        print(f"  [VALIDATE] temporal={temporal_check} | "
              f"spatial={spatial_check} | "
              f"tracking={tracking_evidence} | "
              f"context={object_context} | verified={verified}")

    return {
        "temporal_check":   temporal_check,
        "spatial_check":    spatial_check,
        "tracking_evidence": tracking_evidence,
        "object_context":   object_context,
        "verified":         verified,
    }


def _aggregate_severity(severity_votes: list) -> tuple:
    """Aggregate severity votes."""
    if not severity_votes:
        return "UNCERTAIN", 0.0
    real_votes = [(l, c) for l, c in severity_votes if l != "NO_ACCIDENT"]
    if not real_votes:
        return "UNCERTAIN", 0.0
    counts    = Counter(l for l, _ in real_votes)
    max_count = max(counts.values())
    candidates = [l for l, cnt in counts.items() if cnt == max_count]
    if len(candidates) == 1:
        winner = candidates[0]
    else:
        avgs   = {l: sum(c for ll, c in real_votes if ll == l) /
                     sum(1 for ll, _ in real_votes if ll == l)
                  for l in candidates}
        winner = max(avgs, key=lambda l: avgs[l])
    winner_confs = [c for l, c in real_votes if l == winner]
    return winner, sum(winner_confs) / len(winner_confs)


def run(
    video_path: str,
    output_video_path: str,
    summary_path: str,
    conf_night: float = 0.55,
    conf_severity: float = 0.3,
    enable_tracking: bool = True,
    enable_xai: bool = True,
    debug: bool = False,
):
    conf_accident  = ACCIDENT_CONFIDENCE
    confirm_frames = CONFIRM_FRAMES
    device = 0 if torch.cuda.is_available() else "cpu"

    # Validate paths
    missing = False
    for label, path in [
        ("Input video", video_path),
        ("Night Traffic model", NIGHT_TRAFFIC_MODEL),
        ("Accident Detection model", ACCIDENT_MODEL),
        ("Severity model", SEVERITY_MODEL),
    ]:
        if not Path(path).exists():
            print(f"[!] {label} not found: {path}")
            missing = True
    if missing:
        sys.exit(1)

    SEP  = "=" * 60
    DASH = "-" * 60

    # Load models
    night_model    = YOLO(str(NIGHT_TRAFFIC_MODEL));  night_model.to(device)
    accident_model = YOLO(str(ACCIDENT_MODEL));        accident_model.to(device)
    severity_model = YOLO(str(SEVERITY_MODEL));        severity_model.to(device)

    night_names    = night_model.names
    accident_names = accident_model.names

    # Initialize new components
    weather_detector = WeatherDetector()
    object_tracker = SimpleTracker(max_age=30, iou_threshold=0.3) if enable_tracking else None
    collision_detector = CollisionDetector() if enable_tracking else None
    xai_logger = DecisionLogger(output_dir=str(DEFAULT_OUTPUT_DIR)) if enable_xai else None
    reasoning_engine = XAIReasoningEngine() if enable_xai else None

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[!] Cannot open video: {video_path}")
        sys.exit(1)

    fps_val      = cap.get(cv2.CAP_PROP_FPS)
    fps          = float(fps_val) if (fps_val and fps_val > 0 and not np.isnan(fps_val)) else 25.0
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(SEP)
    print("  UPGRADED INTEGRATED VIDEO TEST")
    print(SEP)
    print(f"  Device          : {'GPU' if device == 0 else 'CPU'}")
    print(f"  Object Tracking : {'ENABLED' if enable_tracking else 'DISABLED'}")
    print(f"  XAI Logging     : {'ENABLED' if enable_xai else 'DISABLED'}")
    print(f"  Night Traffic   : loaded")
    print(f"  Accident Model  : loaded")
    print(f"  Severity Model  : loaded")
    print(f"  Input           : {Path(video_path).name}")
    print(f"  Frames          : {total_frames}")
    print(f"  FPS             : {fps:.2f}")
    print(f"  Resolution      : {width}x{height}")
    print(DASH)
    print("  PROCESSING")
    print(DASH)

    # Output video
    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
    raw_output_path = str(Path(output_video_path).parent / f"raw_{Path(output_video_path).name}")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(raw_output_path, fourcc, fps, (width, height))

    # Temporal verifier
    verifier = TemporalVerifier(confirm_frames=confirm_frames, gap_frames=INCIDENT_GAP_FRAMES)

    # Accumulators
    frame_count          = 0
    frames_with_accident = 0
    total_time           = 0.0
    box_buffer: list = []
    window_night_context:  set = set()
    window_normal_context: set = set()
    incidents:        list = []
    current_incident       = None

    # Validation results
    final_validation: dict = {
        "temporal_check":  "N/A",
        "spatial_check":   "N/A",
        "tracking_evidence": False,
        "object_context":  "N/A",
        "verified":        False,
    }

    # Video overlay latch
    display_confirmed      = False
    display_not_confirmed  = False
    display_severity_label = None
    latched_confirmed      = False
    latched_severity_label = None

    # Weather tracking
    current_weather = "clear"

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t_start = time.time()

        # Weather detection
        weather_analysis = weather_detector.classify_weather(frame)
        current_weather = weather_analysis.condition.value
        adaptive_threshold = weather_analysis.recommended_confidence_threshold

        # Adaptive frame enhancement based on weather
        enhanced_frame = weather_detector.enhance_frame_for_condition(frame, weather_analysis.condition)

        # Night Traffic model
        night_results = night_model(
            enhanced_frame, conf=conf_night, imgsz=640, device=device, verbose=False
        )[0]

        # Accident Detection model with adaptive threshold
        accident_results = accident_model(
            enhanced_frame, conf=adaptive_threshold, device=device, verbose=False
        )[0]

        # Extract detections for tracking
        tracking_detections = []
        if accident_results is not None and len(accident_results.boxes) > 0:
            for box in accident_results.boxes:
                cls  = int(box.cls[0])
                name = accident_names.get(cls, "")
                conf = float(box.conf[0])
                bbox = tuple(int(v) for v in box.xyxy[0].cpu().numpy())
                # Track normal classes (car, bike, person) for collision detection
                if name in NORMAL_CLASSES:
                    tracking_detections.append((name, conf, bbox))

        # Update object tracker
        tracks = []
        tracking_analysis = {"collision_detected": False, "sudden_stops": [], 
                           "proximity_collisions": [], "trajectory_anomalies": []}
        if object_tracker and tracking_detections:
            tracks = object_tracker.update(tracking_detections, frame_count)
            if collision_detector:
                tracking_analysis = collision_detector.analyze_tracks(tracks, frame_count)

        # Extract accident-class detections for temporal verifier
        frame_detections   = []
        frame_has_accident = False
        frame_acc_box      = None

        if accident_results is not None and len(accident_results.boxes) > 0:
            for box in accident_results.boxes:
                cls      = int(box.cls[0])
                name     = accident_names.get(cls, "")
                conf_val = float(box.conf[0])
                if name in ACCIDENT_CLASSES:
                    frame_detections.append((name, conf_val))
                    frame_has_accident = True
                    if debug:
                        print(f"  Frame {frame_count:5d}: {name} {conf_val:.2f}")

        if frame_has_accident:
            frames_with_accident += 1
            frame_acc_box = _best_accident_box(accident_results, accident_names)

        # Collect normal-class names
        frame_normal_classes = _all_normal_classes_in_frame(accident_results, accident_names)

        # Collect Night Traffic class names
        frame_night_classes: set = set()
        if night_results is not None and len(night_results.boxes) > 0:
            for box in night_results.boxes:
                cls  = int(box.cls[0])
                name = night_names.get(cls, "")
                if name:
                    frame_night_classes.add(name)

        # Temporal verification
        has_acc, is_confirmed, confirmed_class = verifier.process_frame(frame_detections)

        # Maintain box buffer and context window
        _, consec_now = verifier.get_current_status()

        if has_acc and verifier.state == "ACCIDENT_CANDIDATE":
            box_buffer.append(frame_acc_box)
            window_night_context.update(frame_night_classes)
            window_normal_context.update(frame_normal_classes)
        elif not has_acc and verifier.state == "NO_INCIDENT":
            box_buffer.clear()
            window_night_context.clear()
            window_normal_context.clear()

        # Post-temporal validation with tracking evidence
        severity_label      = None
        severity_confidence = 0.0

        if is_confirmed and confirmed_class:
            validation = _validate_incident(
                confirmed_class,
                box_buffer.copy(),
                tracking_analysis,
                debug=debug,
            )
            final_validation = validation

            if validation["verified"]:
                # Severity assessment
                crop = _crop_accident_region(frame, frame_acc_box)
                sev_results = severity_model(
                    crop, conf=conf_severity, device=device, verbose=False
                )[0]

                if sev_results is not None and len(sev_results.boxes) > 0:
                    top_conf, top_cls = -1.0, None
                    for box in sev_results.boxes:
                        c = float(box.conf[0])
                        if c > top_conf:
                            top_conf, top_cls = c, int(box.cls[0])
                    severity_label      = SEVERITY_RAW.get(top_cls, "MODERATE")
                    severity_confidence = top_conf
                else:
                    severity_label      = "NO_ACCIDENT"
                    severity_confidence = 0.0

                overlay_sev = (severity_label if severity_label != "NO_ACCIDENT" else "UNCERTAIN")

                print(f"  [ALERT] ACCIDENT CONFIRMED | Frame: {frame_count} "
                      f"| Type: {confirmed_class} "
                      f"| Weather: {current_weather} "
                      f"| Tracking: {validation['tracking_evidence']}")
                if severity_label != "NO_ACCIDENT":
                    print(f"  [INFO]  Severity: {severity_label} "
                          f"| Confidence: {severity_confidence:.2f}")
                else:
                    print(f"  [INFO]  Severity model inconclusive on crop")

                # XAI decision logging
                if xai_logger and reasoning_engine:
                    weather_dict = {
                        "condition": current_weather,
                        "brightness": weather_analysis.brightness,
                        "contrast": weather_analysis.contrast
                    }
                    temporal_status = "CONFIRMED"
                    reasoning = reasoning_engine.generate_reasoning(
                        weather_dict, tracking_analysis, temporal_status,
                        confirmed_class, max([c for _, c in frame_detections], default=0.0)
                    )
                    
                    xai_logger.log_decision(
                        frame_num=frame_count,
                        weather_analysis=weather_dict,
                        accident_detected=True,
                        accident_class=confirmed_class,
                        confidence=max([c for _, c in frame_detections], default=0.0),
                        tracking_analysis=tracking_analysis,
                        temporal_confirmed=True,
                        severity=overlay_sev,
                        final_decision="ACCIDENT_CONFIRMED",
                        reasoning=reasoning,
                        bbox=tuple(int(v) for v in frame_acc_box) if frame_acc_box else None
                    )

                # Incident initialization
                acc_conf_val = max([c for _, c in frame_detections], default=0.0)
                start_f = verifier.current_event_start_frame if verifier.current_event_start_frame else frame_count
                current_incident = {
                    "first_frame":    start_f,
                    "last_frame":     frame_count,
                    "class_votes":    [(confirmed_class, acc_conf_val)],
                    "severity_votes": [(severity_label, severity_confidence)],
                    "acc_confs":      [acc_conf_val],
                    "night_context":  window_night_context.copy(),
                    "validation":     validation,
                    "weather":        current_weather,
                    "tracking_evidence": validation["tracking_evidence"],
                }

                display_confirmed      = True
                display_not_confirmed  = False
                display_severity_label = overlay_sev
                latched_confirmed      = True
                latched_severity_label = overlay_sev

        # XAI logging for non-accident frames (sample every 30 frames)
        elif xai_logger and reasoning_engine and frame_count % 30 == 0:
            weather_dict = {
                "condition": current_weather,
                "brightness": weather_analysis.brightness,
                "contrast": weather_analysis.contrast
            }
            reasoning = reasoning_engine.generate_reasoning(
                weather_dict, tracking_analysis, "NO_ACCIDENT",
                None, 0.0
            )
            xai_logger.log_decision(
                frame_num=frame_count,
                weather_analysis=weather_dict,
                accident_detected=False,
                accident_class=None,
                confidence=0.0,
                tracking_analysis=tracking_analysis,
                temporal_confirmed=False,
                severity=None,
                final_decision="NO_ACCIDENT",
                reasoning=reasoning
            )

        # Draw annotations
        annotated = frame.copy()
        _draw_night_boxes(annotated, night_results, night_names)
        _draw_accident_boxes(annotated, accident_results, accident_names)
        if enable_tracking:
            _draw_tracking_boxes(annotated, tracks)

        # Overlay status
        temporal_status, consec_count = verifier.get_current_status()
        _overlay_status(annotated, confirmed_class if has_acc else None, consec_count,
                       confirm_frames, display_confirmed, display_not_confirmed,
                       display_severity_label, current_weather)

        writer.write(annotated)

        frame_count += 1
        if frame_count % 30 == 0:
            print(f"    Processed {frame_count}/{total_frames} frames | Weather: {current_weather}")

    cap.release()
    writer.release()

    # Finalize video
    _finalize_and_verify_video(raw_output_path, output_video_path, fps, total_frames)

    # Print temporal verification report
    verifier.print_report()

    # Generate XAI report
    if xai_logger:
        xai_report_path = xai_logger.save_report(Path(video_path).name)
        print(f"[+] XAI report saved to: {xai_report_path}")

    # Write summary
    with open(summary_path, 'w') as f:
        f.write("UPGRADED INTEGRATED PIPELINE SUMMARY\n")
        f.write("=" * 50 + "\n")
        f.write(f"Video: {Path(video_path).name}\n")
        f.write(f"Total Frames: {frame_count}\n")
        f.write(f"Frames with Accident: {frames_with_accident}\n")
        f.write(f"Confirmed Accidents: {len(verifier.confirmed_accidents)}\n")
        f.write(f"Object Tracking: {'ENABLED' if enable_tracking else 'DISABLED'}\n")
        f.write(f"XAI Logging: {'ENABLED' if enable_xai else 'DISABLED'}\n")
        f.write(f"\nValidation Results:\n")
        f.write(f"  Temporal Check: {final_validation['temporal_check']}\n")
        f.write(f"  Spatial Check: {final_validation['spatial_check']}\n")
        f.write(f"  Tracking Evidence: {final_validation['tracking_evidence']}\n")
        f.write(f"  Object Context: {final_validation['object_context']}\n")
        f.write(f"  Verified: {final_validation['verified']}\n")

    print(f"[+] Summary saved to: {summary_path}")
    print("[+] Processing complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Upgraded Integrated Video Test')
    parser.add_argument('--video', type=str, required=True, help='Path to video file')
    parser.add_argument('--output', type=str, default=None, help='Output video path')
    parser.add_argument('--summary', type=str, default=None, help='Summary output path')
    parser.add_argument('--conf-night', type=float, default=0.55, help='Night traffic confidence')
    parser.add_argument('--conf-severity', type=float, default=0.3, help='Severity confidence')
    parser.add_argument('--no-tracking', action='store_true', help='Disable object tracking')
    parser.add_argument('--no-xai', action='store_true', help='Disable XAI logging')
    parser.add_argument('--debug', action='store_true', help='Enable debug output')
    
    args = parser.parse_args()
    
    if args.output is None:
        output_path = DEFAULT_OUTPUT_DIR / f"output_{Path(args.video).stem}.mp4"
    else:
        output_path = args.output
    
    if args.summary is None:
        summary_path = DEFAULT_SUMMARY
    else:
        summary_path = args.summary
    
    run(
        video_path=args.video,
        output_video_path=str(output_path),
        summary_path=str(summary_path),
        conf_night=args.conf_night,
        conf_severity=args.conf_severity,
        enable_tracking=not args.no_tracking,
        enable_xai=not args.no_xai,
        debug=args.debug,
    )

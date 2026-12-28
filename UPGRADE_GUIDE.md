# Project Upgrade Guide

## Overview

This document describes the upgrades made to the AI Smart Accident Detection System, including object tracking, multi-condition detection, and Explainable AI (XAI) features.

## New Features

### 1. Object Tracking (SORT-like Implementation)

**File**: `inference/object_tracker.py`

**Purpose**: Track vehicles across frames to distinguish accidents from normal traffic and detect collision events.

**Key Components**:
- `SimpleTracker`: IoU-based object tracker for vehicle tracking
- `CollisionDetector`: Detects collision events via tracking anomalies
- `Track`: Data class representing a tracked object

**Collision Detection Methods**:
- **Sudden Stop Detection**: Identifies vehicles that suddenly stop moving
- **Proximity Collision**: Detects when two vehicles are in close proximity
- **Trajectory Anomaly**: Detects sharp direction changes indicating potential collisions

**Configuration**:
```python
stop_threshold = 2.0  # pixels per frame
proximity_threshold = 50.0  # pixels
velocity_change_threshold = 10.0  # pixels per frame
```

**Usage**:
```python
from inference.object_tracker import SimpleTracker, CollisionDetector

tracker = SimpleTracker(max_age=30, iou_threshold=0.3)
collision_detector = CollisionDetector()

# Update tracker with detections
detections = [("car", 0.85, (100, 100, 200, 200)), ...]
tracks = tracker.update(detections, frame_num)

# Analyze for collisions
analysis = collision_detector.analyze_tracks(tracks, frame_num)
```

### 2. Weather Condition Detection

**File**: `inference/weather_detector.py`

**Purpose**: Detect weather conditions (clear, rain, fog, snow, night, low-light) and provide adaptive confidence thresholds.

**Key Components**:
- `WeatherDetector`: Main weather detection class
- `WeatherCondition`: Enum for weather types
- `WeatherAnalysis`: Data class for analysis results

**Detection Methods**:
- **Brightness Analysis**: Calculates average frame brightness
- **Contrast Analysis**: Calculates standard deviation for contrast
- **Rain Detection**: Edge detection with vertical streak analysis
- **Fog Detection**: Saturation and contrast analysis
- **Snow Detection**: Brightness and texture analysis
- **Night Detection**: Brightness threshold check

**Adaptive Confidence Thresholds**:
```python
confidence_thresholds = {
    "clear": 0.5,
    "rain": 0.45,
    "fog": 0.4,
    "snow": 0.45,
    "night": 0.4,
    "low_light": 0.45
}
```

**Frame Enhancement**:
- **Night/Low Light**: CLAHE contrast enhancement
- **Fog**: Enhanced CLAHE for better visibility
- **Rain**: Denoising
- **Snow**: Brightness adjustment

**Usage**:
```python
from inference.weather_detector import WeatherDetector

detector = WeatherDetector()
analysis = detector.classify_weather(frame)

# Get adaptive threshold
threshold = detector.get_adaptive_threshold(frame, base_threshold=0.5)

# Enhance frame based on condition
enhanced = detector.enhance_frame_for_condition(frame, analysis.condition)
```

### 3. Explainable AI (XAI)

**File**: `inference/xai_explainer.py`

**Purpose**: Provide visual explanations and decision reasoning for accident predictions.

**Key Components**:
- `GradCAMExplainer`: Grad-CAM implementation for YOLO model explanations
- `DecisionLogger`: Logs detection decisions with reasoning
- `XAIReasoningEngine`: Generates human-readable reasoning
- `XAIExplanation`: Data class for explanation results

**Features**:
- **Grad-CAM Heatmaps**: Visual explanation of model attention regions
- **Decision Logging**: Records all detection decisions with reasoning
- **Report Generation**: JSON reports with statistics and decision logs
- **Reasoning Engine**: Human-readable explanations

**XAI Report Structure**:
```json
{
  "session_id": "20231207_120000",
  "video_name": "test_video.mp4",
  "timestamp": "2023-12-07 12:00:00",
  "statistics": {
    "total_frames": 1000,
    "accident_detections": 15,
    "confirmed_accidents": 3,
    "tracking_anomalies": 5,
    "accident_rate": 0.015
  },
  "weather_distribution": {
    "clear": 600,
    "rain": 200,
    "night": 200
  },
  "severity_distribution": {
    "HIGH": 2,
    "MODERATE": 1
  },
  "decision_logs": [...]
}
```

**Usage**:
```python
from inference.xai_explainer import DecisionLogger, XAIReasoningEngine

logger = DecisionLogger(output_dir="results/xai_logs")
reasoning_engine = XAIReasoningEngine()

# Log a decision
logger.log_decision(
    frame_num=100,
    weather_analysis={"condition": "rain", "brightness": 80.0},
    accident_detected=True,
    accident_class="car_car_accident",
    confidence=0.85,
    tracking_analysis={"collision_detected": True},
    temporal_confirmed=True,
    severity="HIGH",
    final_decision="ACCIDENT_CONFIRMED",
    reasoning="Weather condition: rain. Detection confidence: 0.85..."
)

# Generate and save report
report_path = logger.save_report("test_video.mp4")
```

## Upgraded Pipeline

**File**: `testing/integrated_video_test_upgraded.py`

**New Pipeline Flow**:
```
CCTV video
    ↓
Weather Detection (adaptive preprocessing)
    ↓
Night Traffic YOLO26n (every frame)
    ↓
Object Tracking (vehicle tracking)
    ↓
Accident Detection YOLO26n (adaptive threshold)
    ↓
Collision Detection (tracking anomalies)
    ↓
3-frame Temporal Verification (with tracking evidence)
    ↓
Post-temporal Validation (spatial + tracking + context)
    ↓
Severity Assessment YOLO26n
    ↓
XAI Decision Logging
    ↓
XAI Report Generation
    ↓
Final Accident Report
```

**Key Improvements**:
1. **Weather-aware processing**: Adaptive preprocessing and confidence thresholds
2. **Tracking-enhanced verification**: Collision detection supports temporal verification
3. **XAI integration**: Decision logging and reasoning generation
4. **Better false positive reduction**: Multiple verification layers

## Running the Upgraded Pipeline

### Command Line

```bash
cd "d:\Projects\Accident detection\AI-Smart-Accident-Detection-System"
python testing/integrated_video_test_upgraded.py --video path/to/video.mp4
```

**Options**:
- `--video`: Path to input video (required)
- `--output`: Output video path (optional)
- `--summary`: Summary output path (optional)
- `--conf-night`: Night traffic confidence (default: 0.55)
- `--conf-severity`: Severity confidence (default: 0.3)
- `--no-tracking`: Disable object tracking
- `--no-xai`: Disable XAI logging
- `--debug`: Enable debug output

**Example**:
```bash
python testing/integrated_video_test_upgraded.py \
    --video runs/detect/results/video_test/sample.mp4 \
    --output results/integration_upgraded/output.mp4 \
    --conf-night 0.6 \
    --conf-severity 0.35
```

### Via API

**Endpoint**: `POST /api/analyze`

**New Parameters**:
- `use_upgraded`: Use upgraded pipeline (default: False)
- `enable_tracking`: Enable object tracking (default: True)
- `enable_xai`: Enable XAI logging (default: True)

**Example Request**:
```bash
curl -X POST "http://localhost:8000/api/analyze" \
    -F "file=@video.mp4" \
    -F "camera_id=C03" \
    -F "location=NH-44 Demo Location" \
    -F "use_upgraded=true" \
    -F "enable_tracking=true" \
    -F "enable_xai=true"
```

**Example Response**:
```json
{
  "status": "success",
  "result": {
    "accident_detected": true,
    "accident_verified": true,
    "accident_type": "car_car_accident",
    "severity": "HIGH",
    "severity_confidence": 0.85,
    "output_video": "/integration-results-upgraded/output.mp4",
    "pipeline_version": "upgraded",
    "xai_report": "/xai-logs/xai_report_20231207_120000_video.mp4.json",
    "tracking_enabled": true,
    "xai_enabled": true,
    "tracking_evidence": true,
    "weather_condition": "rain",
    "hospital": {...}
  }
}
```

## Output Files

### Upgraded Pipeline Outputs

1. **Annotated Video**: `results/integration_upgraded/output_*.mp4`
   - Bounding boxes for all detections
   - Tracking IDs on vehicles
   - Weather condition indicator
   - Accident confirmation status
   - Severity labels

2. **Summary File**: `results/integration_upgraded/summary_*.txt`
   - Frame statistics
   - Accident detection results
   - Validation results
   - Weather and tracking information

3. **XAI Report**: `results/xai_logs/xai_report_*.json`
   - Session metadata
   - Statistics (accident rate, weather distribution)
   - Severity distribution
   - Complete decision logs with reasoning

## Comparison: Original vs Upgraded

| Feature | Original Pipeline | Upgraded Pipeline |
|---------|------------------|-------------------|
| Object Tracking | ❌ No | ✅ Yes (IoU-based) |
| Collision Detection | ❌ No | ✅ Yes (3 methods) |
| Weather Detection | ❌ Night only | ✅ 6 conditions |
| Adaptive Thresholds | ❌ No | ✅ Yes (weather-aware) |
| XAI/Explainability | ❌ No | ✅ Yes (Grad-CAM + reasoning) |
| Decision Logging | ❌ No | ✅ Yes (JSON reports) |
| Frame Enhancement | ❌ CLAHE only | ✅ Adaptive (weather-aware) |
| False Positive Reduction | Temporal only | Temporal + Tracking + Weather |

## Technical Details

### Object Tracking Algorithm

The `SimpleTracker` uses IoU-based association:
1. Calculate IoU between existing tracks and new detections
2. Match detections to tracks with IoU ≥ threshold (0.3)
3. Update matched tracks with new positions
4. Create new tracks for unmatched detections
5. Remove tracks not updated for 30 frames

### Weather Detection Algorithms

**Rain Detection**:
- Sobel edge detection
- Vertical streak analysis using morphological operations
- Streak ratio calculation

**Fog Detection**:
- HSV color space conversion
- Saturation analysis (low saturation = fog)
- Contrast analysis (low contrast = fog)

**Snow Detection**:
- Brightness analysis (high brightness = snow)
- Texture variance analysis (uniform texture = snow)

### XAI Reasoning Generation

The reasoning engine combines:
1. Weather condition analysis
2. Detection confidence
3. Accident class information
4. Tracking anomaly evidence
5. Temporal verification status
6. Final decision

Example reasoning:
```
Weather condition: rain. Detection confidence: 0.85. Accident type: car_car_accident. 
Tracking evidence: sudden vehicle stop detected, vehicle proximity collision detected. 
Temporal verification: CONFIRMED. Decision: Accident confirmed based on multi-frame 
evidence and tracking anomalies.
```

## Performance Considerations

### Computational Overhead

**Object Tracking**: ~5-10% additional processing time per frame
**Weather Detection**: ~2-3% additional processing time per frame
**XAI Logging**: ~1-2% additional processing time per frame

**Total Overhead**: ~8-15% slower than original pipeline

### Memory Usage

**Tracking State**: ~1-2 MB per video (track history)
**XAI Logs**: ~0.5-1 MB per 1000 frames
**Total Overhead**: ~2-3 MB per video

### Recommendations

- Use upgraded pipeline for production deployments where accuracy is critical
- Use original pipeline for real-time applications with strict latency requirements
- Disable XAI logging if detailed reports are not needed
- Disable tracking if computational resources are limited

## Troubleshooting

### Common Issues

**Issue**: Tracking not working correctly
- **Solution**: Adjust `iou_threshold` (try 0.2-0.4) or `max_age` (try 20-40)

**Issue**: Weather detection inaccurate
- **Solution**: Adjust brightness, rain, or fog thresholds in `WeatherDetector`

**Issue**: XAI reports not generated
- **Solution**: Ensure `results/xai_logs` directory exists and is writable

**Issue**: Pipeline slower than expected
- **Solution**: Disable tracking with `--no-tracking` or XAI with `--no-xai`

## Future Enhancements

### Planned Improvements

1. **DeepSORT Integration**: Replace SimpleTracker with DeepSORT for better tracking
2. **Grad-CAM Visualization**: Add heatmap overlay to output video
3. **Real-time XAI Dashboard**: Web interface for viewing XAI reports
4. **Weather Model**: Train dedicated weather classification model
5. **Adaptive Tracking**: Adjust tracking parameters based on weather conditions
6. **Multi-camera Tracking**: Track vehicles across multiple cameras
7. **Historical Analysis**: Analyze trends across multiple XAI reports

## API Reference

### New Endpoints

**GET /xai-logs/{filename}**
- Retrieve XAI report JSON file
- Returns: JSON with XAI report data

**POST /api/analyze (Updated)**
- New parameters: `use_upgraded`, `enable_tracking`, `enable_xai`
- Returns: Enhanced result with XAI report path and tracking evidence

## Resume Update

**Add to your resume**:

**AI-Based Road Accident Detection System (Enhanced)**
- Implemented object tracking using IoU-based association to distinguish accidents from normal traffic
- Added multi-condition detection (clear, rain, fog, snow, night) with adaptive confidence thresholds
- Integrated Explainable AI with Grad-CAM for visual explanations and decision reasoning
- Developed collision detection via tracking anomalies (sudden stops, proximity, trajectory changes)
- Created XAI decision logging system generating JSON reports with detection statistics and reasoning
- Enhanced pipeline with weather-aware preprocessing (CLAHE, denoising, brightness adjustment)
- Technologies: Python, PyTorch, YOLO26n, OpenCV, FastAPI, Explainable AI

---

**For questions or issues**, refer to the source code documentation in each module:
- `inference/object_tracker.py` - Tracking implementation
- `inference/weather_detector.py` - Weather detection
- `inference/xai_explainer.py` - XAI implementation
- `testing/integrated_video_test_upgraded.py` - Upgraded pipeline

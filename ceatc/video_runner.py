"""Video Runner - Connects video input to the trajectory-based detection pipeline.

Processes video files using YOLO26s with ByteTrack tracking, generates
tracking CSV in the format expected by TrackDataset, and passes results
to ``TrajectoryPipeline`` for trajectory-based accident analysis.
"""

from __future__ import annotations

import csv
import math
import cv2
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from ultralytics import YOLO

from trajectory_detection.config import TrajectoryPipelineConfig
from trajectory_detection.pipeline import (
    TrajectoryPipeline,
    TrajectoryPipelineResult,
)


# Allowed vehicle classes (case-insensitive match against model.names)
ALLOWED_VEHICLE_CLASSES: frozenset[str] = frozenset(
    {"car", "truck", "bus", "motorcycle"}
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoRunnerConfig:
    """Configuration for video processing."""

    # YOLO model settings
    model_path: str
    detection_confidence: float = 0.25
    iou_threshold: float = 0.60

    # ByteTrack settings
    tracker: str = "bytetrack.yaml"

    # Output settings
    output_dir: str = "ceatc_runs"

    # Pipeline configuration
    pipeline_config: Optional[TrajectoryPipelineConfig] = None


# ---------------------------------------------------------------------------
# Video runner
# ---------------------------------------------------------------------------


class VideoRunner:
    """Runs YOLO26s + ByteTrack on video and feeds results to TrajectoryPipeline."""

    def __init__(self, config: VideoRunnerConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        video_path: str | Path,
        fps: Optional[float] = None,
        *,
        camera_id: Optional[str] = None,
        cctv_location: Optional[str] = None,
        event_frame: Optional[int] = None,
        window_start: Optional[int] = None,
        window_end: Optional[int] = None,
    ) -> TrajectoryPipelineResult:
        """Process video and run the trajectory-based accident detection pipeline.

        Parameters
        ----------
        video_path:
            Path to input video file.
        fps:
            Video frame rate. If None, extracted from video metadata.
        camera_id:
            Optional camera identifier for reporting.
        cctv_location:
            Optional CCTV location description.
        event_frame:
            Accepted for backward compatibility with callers; ignored because
            ``TrajectoryPipeline`` detects candidate anchor frames automatically.
        window_start:
            Optional analysis window start frame.
        window_end:
            Optional analysis window end frame.

        Returns
        -------
        TrajectoryPipelineResult containing confirmed incidents, separate
        insufficient-evidence and rejected candidate lists, and
        ``annotated_video_path``.
        """
        video_path = Path(video_path)

        # Validate inputs
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if not Path(self.config.model_path).exists():
            raise FileNotFoundError(f"Model file not found: {self.config.model_path}")

        # Generate tracking CSV and annotated video in a single inference pass
        csv_path, annotated_video_path = self._generate_tracking_csv(video_path, fps)

        # Run trajectory-based detection pipeline
        pipeline = TrajectoryPipeline(self.config.pipeline_config)
        result = pipeline.analyze_video(
            csv_path=csv_path,
            fps=fps or self._extract_fps(video_path),
            camera_id=camera_id,
            cctv_location=cctv_location,
            event_frame=event_frame,
            window_start=window_start,
            window_end=window_end,
        )
        result.annotated_video_path = str(annotated_video_path)

        return result

    def _generate_tracking_csv(
        self, video_path: Path, fps: Optional[float]
    ) -> tuple[Path, Path]:
        """Generate ByteTrack CSV and an annotated MP4 from video using YOLO26s.

        Processes video frames sequentially with YOLO26s and ByteTrack tracking,
        extracts tracking data into the CSV format expected by TrackDataset, and
        writes an annotated video containing bounding boxes, class labels,
        confidence scores, and persistent ByteTrack IDs. Both outputs are
        produced from the same single inference pass.

        Returns (csv_path, annotated_video_path).
        """
        # Generate output paths
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_filename = f"{video_path.stem}_tracking_{timestamp}.csv"
        csv_path = self.output_dir / csv_filename
        annotated_filename = f"{video_path.stem}_annotated_{timestamp}.mp4"
        annotated_path = self.output_dir / annotated_filename

        # Load YOLO model and resolve allowed vehicle class IDs from its mapping
        model = YOLO(self.config.model_path)
        raw_names = model.names
        name_items = raw_names.items() if isinstance(raw_names, dict) else enumerate(raw_names)
        allowed_class_ids = sorted(
            int(cls_id)
            for cls_id, cls_name in name_items
            if str(cls_name).strip().lower() in ALLOWED_VEHICLE_CLASSES
        )
        if not allowed_class_ids:
            raise ValueError(
                f"Model at {self.config.model_path} exposes none of the expected "
                f"vehicle classes {sorted(ALLOWED_VEHICLE_CLASSES)}; found: {raw_names}"
            )
        allowed_class_id_set = set(allowed_class_ids)

        # Open video
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        try:
            # Get video properties (preserve original resolution/FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if fps is None:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if fps <= 0 or not fps or not math.isfinite(float(fps)):
                    raise RuntimeError(f"Invalid FPS from video: {fps}")
            out_fps = float(fps) if (fps and math.isfinite(float(fps)) and fps > 0) else 25.0
            writer = None
            if frame_w > 0 and frame_h > 0:
                writer = cv2.VideoWriter(
                    str(annotated_path),
                    cv2.VideoWriter_fourcc(*"avc1"),
                    out_fps,
                    (frame_w, frame_h),
                )
                if not writer.isOpened():
                    writer = None

            # Open CSV for writing
            with open(csv_path, 'w', newline='') as csvfile:
                writer_csv = csv.writer(csvfile)
                writer_csv.writerow(['frame', 'track_id', 'class', 'confidence', 'x1', 'y1', 'x2', 'y2'])

                # Process frames
                frame_num = 0
                while frame_num < total_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    frame_tracked_boxes = []
                    annotated_frame = frame

                    # Run tracking (restricted to resolved vehicle class IDs)
                    results = model.track(
                        frame,
                        conf=self.config.detection_confidence,
                        iou=self.config.iou_threshold,
                        classes=allowed_class_ids,
                        tracker=self.config.tracker,
                        persist=True,
                        verbose=False
                    )

                    # Render bounding boxes and a single non-clipping label ONLY
                    # for eligible tracked boxes written to the CSV. Avoiding
                    # result.plot() prevents duplicate/overlapping IDs and ensures
                    # excluded boxes never appear with stale or untracked labels.
                    if results and len(results) > 0:
                        result = results[0]
                        if result.boxes is not None:
                            for box in result.boxes:
                                # Get track ID
                                track_id = box.id
                                if track_id is None:
                                    continue  # Skip detections without track ID
                                track_id = int(track_id)

                                # Get class name and confidence (defensively restrict to allowed vehicle classes)
                                class_id = int(box.cls[0])
                                class_name = str(model.names[class_id])
                                if (
                                    class_id not in allowed_class_id_set
                                    or class_name.strip().lower() not in ALLOWED_VEHICLE_CLASSES
                                ):
                                    continue
                                confidence = float(box.conf[0])

                                # Get bounding box coordinates and clip to valid frame bounds
                                x1, y1, x2, y2 = box.xyxy[0].tolist()
                                x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
                                if not (
                                    math.isfinite(x1)
                                    and math.isfinite(y1)
                                    and math.isfinite(x2)
                                    and math.isfinite(y2)
                                ):
                                    continue  # Skip non-finite bounding box
                                if frame_w > 0 and frame_h > 0:
                                    x1 = max(0.0, min(float(frame_w), x1))
                                    y1 = max(0.0, min(float(frame_h), y1))
                                    x2 = max(0.0, min(float(frame_w), x2))
                                    y2 = max(0.0, min(float(frame_h), y2))
                                else:
                                    x1 = max(0.0, x1)
                                    y1 = max(0.0, y1)
                                    x2 = max(0.0, x2)
                                    y2 = max(0.0, y2)
                                if x2 <= x1 or y2 <= y1:
                                    continue  # Skip degenerate bounding box

                                # Write to CSV (original ByteTrack track_id preserved verbatim)
                                writer_csv.writerow([frame_num, track_id, class_name, confidence, x1, y1, x2, y2])

                                # Collect exact CSV-eligible detection for single-label rendering
                                frame_tracked_boxes.append(
                                    (x1, y1, x2, y2, track_id, class_name, confidence)
                                )

                    # Draw boxes and exactly one boundary-clamped label per
                    # CSV-eligible tracked vehicle, then write the frame.
                    if writer is not None:
                        if frame_tracked_boxes:
                            annotated_frame = frame.copy()
                            img_h, img_w = annotated_frame.shape[:2]
                            font = cv2.FONT_HERSHEY_SIMPLEX
                            font_scale = 0.5
                            font_thickness = 1
                            pad_x = 3
                            pad_y = 3

                            for bx1, by1, bx2, by2, track_id, class_name, confidence in frame_tracked_boxes:
                                rx1 = max(0, min(img_w - 1, int(round(bx1))))
                                ry1 = max(0, min(img_h - 1, int(round(by1))))
                                rx2 = max(0, min(img_w - 1, int(round(bx2))))
                                ry2 = max(0, min(img_h - 1, int(round(by2))))

                                cv2.rectangle(
                                    annotated_frame,
                                    (rx1, ry1),
                                    (rx2, ry2),
                                    (0, 255, 0),
                                    2,
                                )

                                label = f"ID:{track_id} {class_name} {confidence:.2f}"
                                (text_w, text_h), baseline = cv2.getTextSize(
                                    label, font, font_scale, font_thickness
                                )
                                box_w = text_w + 2 * pad_x
                                box_h = text_h + baseline + 2 * pad_y

                                # Horizontal clamp strictly within frame width
                                bg_x1 = max(0, min(max(0, img_w - box_w), rx1))
                                bg_x2 = min(img_w - 1, bg_x1 + box_w)

                                # Prefer placing above the bbox; if too close to
                                # the top edge, place inside below the top edge.
                                bg_y2 = ry1
                                bg_y1 = bg_y2 - box_h
                                if bg_y1 < 0:
                                    bg_y1 = max(0, min(max(0, img_h - box_h), ry1))
                                    bg_y2 = min(img_h - 1, bg_y1 + box_h)

                                text_x = bg_x1 + pad_x
                                text_y = min(
                                    img_h - baseline - 1,
                                    max(text_h + 1, bg_y2 - baseline - pad_y),
                                )

                                cv2.rectangle(
                                    annotated_frame,
                                    (bg_x1, bg_y1),
                                    (bg_x2, bg_y2),
                                    (0, 255, 0),
                                    -1,
                                )
                                cv2.putText(
                                    annotated_frame,
                                    label,
                                    (text_x, text_y),
                                    font,
                                    font_scale,
                                    (0, 0, 0),
                                    font_thickness,
                                    cv2.LINE_AA,
                                )
                        writer.write(annotated_frame)

                    frame_num += 1

        finally:
            if writer is not None:
                writer.release()
            cap.release()

        return csv_path, annotated_path

    def _extract_fps(self, video_path: Path) -> float:
        """Extract FPS from video metadata using OpenCV."""
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for FPS extraction: {video_path}")

        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps <= 0 or not fps or not math.isfinite(float(fps)):
                raise RuntimeError(f"Invalid FPS from video: {fps}")
            return float(fps)
        finally:
            cap.release()


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def analyze_video(
    video_path: str | Path,
    model_path: str,
    fps: Optional[float] = None,
    *,
    camera_id: Optional[str] = None,
    cctv_location: Optional[str] = None,
    event_frame: Optional[int] = None,
    window_start: Optional[int] = None,
    window_end: Optional[int] = None,
    config: Optional[VideoRunnerConfig] = None,
) -> TrajectoryPipelineResult:
    """Convenience function for one-shot video analysis.

    Parameters
    ----------
    video_path:
        Path to input video file.
    model_path:
        Path to YOLO26s model weights.
    fps:
        Video frame rate. If None, extracted from video metadata.
    camera_id:
        Optional camera identifier.
    cctv_location:
        Optional CCTV location.
    event_frame:
        Accepted for backward compatibility; ignored by ``TrajectoryPipeline``.
    window_start:
        Optional analysis window start.
    window_end:
        Optional analysis window end.
    config:
        Optional VideoRunnerConfig.

    Returns
    -------
    TrajectoryPipelineResult from the trajectory-based detection pipeline.
    """
    if config is None:
        config = VideoRunnerConfig(model_path=model_path)

    runner = VideoRunner(config)
    return runner.run(
        video_path=video_path,
        fps=fps,
        camera_id=camera_id,
        cctv_location=cctv_location,
        event_frame=event_frame,
        window_start=window_start,
        window_end=window_end,
    )

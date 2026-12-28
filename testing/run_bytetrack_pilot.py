import zipfile
import csv
from pathlib import Path

import cv2
from tqdm import tqdm
from ultralytics import YOLO

ROOT = Path.cwd()
ARCHIVE = ROOT / "datasets" / "act" / "archive.zip"
MODEL_PATH = ROOT / "trained_models" / "yolo26_Comparison" / "YOLO26_Comparison_Artifacts" / "models" / "YOLO26s" / "weights" / "best.pt"

OUTPUT = ROOT / "testing" / "bytetrack_pilot_Town07"
VIDEO_NAME = "Town07_t-bone_clear_03.mp4"
ARCHIVE_VIDEO = "synthetic_videos/videos/t-bone/" + VIDEO_NAME

VIDEO_PATH = OUTPUT / VIDEO_NAME
ANNOTATED_PATH = OUTPUT / "tracked_output.mp4"
CSV_PATH = OUTPUT / "tracking_results.csv"

if OUTPUT.exists():
    raise FileExistsError(f"Pilot output folder already exists: {OUTPUT}")

if not ARCHIVE.is_file() or not MODEL_PATH.is_file():
    raise FileNotFoundError("Archive or YOLO26s checkpoint not found.")

OUTPUT.mkdir(parents=True)

print("Extracting only the selected video...")
with zipfile.ZipFile(ARCHIVE, "r") as z:
    info = z.getinfo(ARCHIVE_VIDEO)
    with z.open(info) as src, open(VIDEO_PATH, "wb") as dst:
        while True:
            chunk = src.read(1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)

print(f"Extracted: {VIDEO_PATH}")
print(f"Video size: {VIDEO_PATH.stat().st_size:,} bytes")

cap = cv2.VideoCapture(str(VIDEO_PATH))
if not cap.isOpened():
    raise RuntimeError("Could not open extracted video.")

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Frames: {total_frames}, FPS: {fps:.2f}, Resolution: {width}x{height}")

writer = cv2.VideoWriter(
    str(ANNOTATED_PATH),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps if fps > 0 else 23,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Could not create annotated output video.")

print("\nLoading YOLO26s...")
model = YOLO(str(MODEL_PATH))

rows = []
unique_ids = set()
frames_with_tracks = 0
frame_number = 0

try:
    with tqdm(total=total_frames, desc="YOLO26s + ByteTrack", unit="frame") as progress:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                conf=0.25,
                iou=0.5,
                verbose=False,
                device=0
            )

            result = results[0]
            annotated = result.plot()
            writer.write(annotated)

            boxes = result.boxes
            if boxes is not None and len(boxes) > 0 and boxes.id is not None:
                frames_with_tracks += 1

                xyxy = boxes.xyxy.cpu().numpy()
                ids = boxes.id.int().cpu().tolist()
                classes = boxes.cls.int().cpu().tolist()
                confidences = boxes.conf.cpu().tolist()

                for bbox, track_id, cls_id, confidence in zip(
                    xyxy, ids, classes, confidences
                ):
                    unique_ids.add(track_id)
                    rows.append([
                        frame_number,
                        track_id,
                        model.names[cls_id],
                        round(float(confidence), 5),
                        *[round(float(v), 2) for v in bbox]
                    ])

            frame_number += 1
            progress.update(1)

finally:
    cap.release()
    writer.release()

with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    output = csv.writer(f)
    output.writerow([
        "frame", "track_id", "class", "confidence",
        "x1", "y1", "x2", "y2"
    ])
    output.writerows(rows)

print("\n========== BYTE TRACK PILOT SUMMARY ==========")
print("Frames processed:", frame_number)
print("Frames containing tracked vehicles:", frames_with_tracks)
print("Unique track IDs:", len(unique_ids))
print("Total tracked detections:", len(rows))
print("Tracking CSV:", CSV_PATH)
print("Annotated video:", ANNOTATED_PATH)
print("==============================================")

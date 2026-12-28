from pathlib import Path
from ultralytics import YOLO
import cv2
import pandas as pd
from tqdm import tqdm
import time

root = Path(".")
video = root / "runs/detect/results/video_test/2.mp4"
model_path = root / "trained_models/yolo26_Comparison/YOLO26_Comparison_Artifacts/models/YOLO26s/weights/best.pt"
output = root / "testing/bytetrack_negative_2"

output.mkdir(parents=True, exist_ok=True)

model = YOLO(str(model_path))
cap = cv2.VideoCapture(str(video))

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

cap.release()

writer = cv2.VideoWriter(
    str(output / "tracked_output.mp4"),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

rows = []
start_time = time.time()

results = model.track(
    source=str(video),
    tracker="bytetrack.yaml",
    stream=True,
    persist=True,
    conf=0.25,
    imgsz=640,
    verbose=False,
    save=False
)

for frame_no, result in enumerate(tqdm(results, total=total, desc="Negative video tracking")):
    frame = result.orig_img.copy()

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.int().cpu().numpy()
        classes = result.boxes.cls.int().cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        for box, track_id, cls, confidence in zip(boxes, ids, classes, confs):
            x1, y1, x2, y2 = box.tolist()
            rows.append({
                "frame": frame_no,
                "track_id": int(track_id),
                "class": model.names[int(cls)],
                "confidence": float(confidence),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2
            })

    writer.write(frame)

writer.release()

df = pd.DataFrame(rows)
df.to_csv(output / "tracking_results.csv", index=False)

print("\nNEGATIVE VIDEO TRACKING COMPLETE")
print("Frames:", total)
print("Tracked detections:", len(df))
print("Unique track IDs:", df.track_id.nunique() if not df.empty else 0)
print("Processing FPS:", round(total / (time.time() - start_time), 2))
print("Output:", output.resolve())

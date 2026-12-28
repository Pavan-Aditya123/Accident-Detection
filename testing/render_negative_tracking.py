import cv2
import pandas as pd
from pathlib import Path
from tqdm import tqdm

video = Path(r"runs\detect\results\video_test\2.mp4")
csv_path = Path(r"testing\bytetrack_negative_2\tracking_results.csv")
output = Path(r"testing\bytetrack_negative_2\tracked_output_with_ids.mp4")

df = pd.read_csv(csv_path)
cap = cv2.VideoCapture(str(video))

total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    str(output),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

grouped = {int(k): v for k, v in df.groupby("frame")}

for frame_no in tqdm(range(total), desc="Rendering tracking IDs"):
    ret, frame = cap.read()
    if not ret:
        break

    for row in grouped.get(frame_no, []).itertuples():
        x1, y1, x2, y2 = map(int, [row.x1, row.y1, row.x2, row.y2])
        label = f"ID {row.track_id} | {row._3}" if False else f"ID {row.track_id} | {row[3]}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, label, (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    writer.write(frame)

cap.release()
writer.release()

print("\nAnnotated video saved:", output.resolve())

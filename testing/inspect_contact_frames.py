import cv2
from pathlib import Path

video = Path(r"testing\bytetrack_pilot_Town07\Town07_t-bone_clear_03.mp4")
output = Path(r"testing\bytetrack_pilot_Town07")
frames = [110, 115, 120, 125, 140, 145, 150, 155, 160]

cap = cv2.VideoCapture(str(video))
print("FPS:", cap.get(cv2.CAP_PROP_FPS))

for n in frames:
    cap.set(cv2.CAP_PROP_POS_FRAMES, n)
    ok, frame = cap.read()
    if ok:
        path = output / f"frame_{n}.jpg"
        cv2.imwrite(str(path), frame)
        print(f"Saved: {path}")

cap.release()

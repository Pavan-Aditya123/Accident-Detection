import cv2
from pathlib import Path

folder = Path(r"testing\bytetrack_pilot_Town07")
frames = [110, 115, 120, 125, 140, 145, 150, 155, 160]
tiles = []

for n in frames:
    img = cv2.imread(str(folder / f"frame_{n}.jpg"))
    img = cv2.resize(img, (640, 360))
    cv2.putText(img, f"FRAME {n} ({n/20:.2f}s)", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    tiles.append(img)

sheet = cv2.vconcat([
    cv2.hconcat(tiles[i:i+3])
    for i in range(0, 9, 3)
])

cv2.imwrite(str(folder / "contact_sheet.jpg"), sheet)
print("Saved contact_sheet.jpg")

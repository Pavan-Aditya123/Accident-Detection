import pandas as pd
import numpy as np

path = r"testing\bytetrack_pilot_Town07\tracking_results.csv"
d = pd.read_csv(path)

a = d[d.track_id == 4].set_index("frame")
b = d[d.track_id == 6].set_index("frame")

common = a.index.intersection(b.index)
rows = []

for f in common:
    x = a.loc[f]
    y = b.loc[f]

    dx = (x.x1 + x.x2 - y.x1 - y.x2) / 2
    dy = (x.y1 + x.y2 - y.y1 - y.y2) / 2

    intersection_x = max(0, min(x.x2, y.x2) - max(x.x1, y.x1))
    intersection_y = max(0, min(x.y2, y.y2) - max(x.y1, y.y1))

    intersection = intersection_x * intersection_y
    area_a = (x.x2 - x.x1) * (x.y2 - x.y1)
    area_b = (y.x2 - y.y1) * (y.y2 - y.y1)
    union = area_a + area_b - intersection

    distance = np.hypot(dx, dy)
    iou = intersection / union if union > 0 else 0

    rows.append([f, distance, iou])

result = pd.DataFrame(
    rows,
    columns=["frame", "center_distance_px", "bbox_iou"]
)

print("TRACK 4 vs TRACK 6")
print("Frames compared:", len(result))
print("\nMeasurements around collision:")
print(
    result[result.frame.between(80, 200)]
    .iloc[::5]
    .round(3)
    .to_string(index=False)
)

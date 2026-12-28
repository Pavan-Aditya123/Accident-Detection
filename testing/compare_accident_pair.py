import pandas as pd
import numpy as np

def calculate_pair(path, id1, id2):
    d = pd.read_csv(path)
    a = d[d.track_id == id1].copy()
    b = d[d.track_id == id2].copy()

    m = a.merge(b, on="frame", suffixes=("_a", "_b"))

    distance = np.hypot(
        ((m.x1_a + m.x2_a) / 2) - ((m.x1_b + m.x2_b) / 2),
        ((m.y1_a + m.y2_a) / 2) - ((m.y1_b + m.y2_b) / 2)
    )

    diag_a = np.hypot(m.x2_a - m.x1_a, m.y2_a - m.y1_a)
    diag_b = np.hypot(m.x2_b - m.x1_b, m.y2_b - m.y1_b)
    normalized = distance / ((diag_a + diag_b) / 2 + 1e-9)

    ix1 = np.maximum(m.x1_a, m.x1_b)
    iy1 = np.maximum(m.y1_a, m.y1_b)
    ix2 = np.minimum(m.x2_a, m.x2_b)
    iy2 = np.minimum(m.y2_a, m.y2_b)

    intersection = np.maximum(0, ix2-ix1) * np.maximum(0, iy2-iy1)
    area_a = (m.x2_a-m.x1_a) * (m.y2_a-m.y1_a)
    area_b = (m.x2_b-m.x1_b) * (m.y2_b-m.y1_b)
    iou = intersection / (area_a + area_b - intersection + 1e-9)

    print("Common frames:", len(m))
    print("Minimum normalized distance:", round(normalized.min(), 3))
    print("Mean normalized distance:", round(normalized.mean(), 3))
    print("Overlap frames:", int((iou > 0).sum()))
    print("Maximum IoU:", round(iou.max(), 3))
    print("Mean IoU:", round(iou.mean(), 3))

print("ACCIDENT VIDEO - TRACKS 4 AND 6")
calculate_pair(
    r"testing\bytetrack_pilot_Town07\tracking_results.csv", 4, 6
)

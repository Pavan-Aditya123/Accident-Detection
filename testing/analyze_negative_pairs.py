import pandas as pd
import numpy as np
from itertools import combinations

d = pd.read_csv(r"testing\bytetrack_negative_2\tracking_results.csv")

d["cx"] = (d.x1 + d.x2) / 2
d["cy"] = (d.y1 + d.y2) / 2
d["box_diag"] = np.hypot(d.x2 - d.x1, d.y2 - d.y1)

tracks = {
    int(tid): t.copy()
    for tid, t in d.groupby("track_id")
}

results = []

for id1, id2 in combinations(tracks.keys(), 2):
    a = tracks[id1]
    b = tracks[id2]

    m = a.merge(b, on="frame", suffixes=("_a", "_b"))

    if len(m) < 20:
        continue

    distance = np.hypot(
        m.cx_a - m.cx_b,
        m.cy_a - m.cy_b
    )

    ix1 = np.maximum(m.x1_a, m.x1_b)
    iy1 = np.maximum(m.y1_a, m.y1_b)
    ix2 = np.minimum(m.x2_a, m.x2_b)
    iy2 = np.minimum(m.y2_a, m.y2_b)

    intersection = (
        np.maximum(0, ix2 - ix1) *
        np.maximum(0, iy2 - iy1)
    )

    area_a = (m.x2_a - m.x1_a) * (m.y2_a - m.y1_a)
    area_b = (m.x2_b - m.x1_b) * (m.y2_b - m.y1_b)

    iou = intersection / (area_a + area_b - intersection + 1e-9)

    scale = (m.box_diag_a + m.box_diag_b) / 2
    normalized_distance = distance / (scale + 1e-9)

    results.append({
        "track_a": id1,
        "track_b": id2,
        "common_frames": len(m),
        "min_distance_px": distance.min(),
        "min_normalized_distance": normalized_distance.min(),
        "mean_normalized_distance": normalized_distance.mean(),
        "overlap_frames": int((iou > 0).sum()),
        "max_iou": iou.max(),
        "mean_iou": iou.mean()
    })

out = pd.DataFrame(results)

print("=" * 70)
print("NEGATIVE VIDEO - VEHICLE PAIR INTERACTION ANALYSIS")
print("=" * 70)
print("Track pairs with at least 20 common frames:", len(out))

if len(out):
    print("\nCLOSEST TRACK PAIRS (NORMALIZED DISTANCE)")
    print(
        out.sort_values("min_normalized_distance")
        .head(20).round(3).to_string(index=False)
    )

    print("\nPAIRS WITH MOST OVERLAP FRAMES")
    print(
        out.sort_values("overlap_frames", ascending=False)
        .head(15).round(3).to_string(index=False)
    )

    out.to_csv(
        r"testing\bytetrack_negative_2\pair_interaction_analysis.csv",
        index=False
    )
    print("\nSaved pair analysis CSV.")
else:
    print("No qualifying track pairs found.")

print("\nANALYSIS COMPLETE")

import pandas as pd
import numpy as np
from pathlib import Path

d = pd.read_csv(r"testing\bytetrack_negative_2\tracking_results.csv")

print("=" * 65)
print("NEGATIVE VIDEO - VEHICLE MOTION ANALYSIS")
print("=" * 65)

results = []

for tid, t in d.groupby("track_id"):
    t = t.sort_values("frame").copy()

    if len(t) < 20:
        continue

    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2
    t["speed"] = np.hypot(t.cx.diff(), t.cy.diff())

    speed = t.speed.dropna()

    results.append({
        "track_id": tid,
        "class": t["class"].mode().iloc[0],
        "frames": len(t),
        "mean_speed": speed.mean(),
        "median_speed": speed.median(),
        "max_speed": speed.max(),
        "low_motion_pct": (speed < 1.0).mean() * 100,
        "confidence": t.confidence.mean()
    })

s = pd.DataFrame(results)

print("\nTracks analysed:", len(s))
print("\nOVERALL MOTION STATISTICS")
print(s[["mean_speed", "median_speed", "max_speed",
         "low_motion_pct", "confidence"]].describe().round(3))

print("\nTRACKS WITH HIGHEST LOW-MOTION PERCENTAGE")
print(s.sort_values("low_motion_pct", ascending=False)
      .head(15).round(3).to_string(index=False))

print("\nTRACKS WITH HIGHEST MEAN MOVEMENT")
print(s.sort_values("mean_speed", ascending=False)
      .head(10).round(3).to_string(index=False))

print("\nANALYSIS COMPLETE")

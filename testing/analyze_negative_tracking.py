import pandas as pd
import numpy as np
from pathlib import Path

path = Path(r"testing\bytetrack_negative_2\tracking_results.csv")
d = pd.read_csv(path)

print("=" * 65)
print("NEGATIVE VIDEO - TRACKING QUALITY ANALYSIS")
print("=" * 65)

print("\n1. GENERAL STATISTICS")
print("Total detections:", len(d))
print("Unique track IDs:", d.track_id.nunique())
print("Frames containing detections:", d.frame.nunique())
print("Average detections/frame:", round(len(d) / d.frame.nunique(), 2))
print("Average confidence:", round(d.confidence.mean(), 4))

stats = []

for tid, t in d.groupby("track_id"):
    frames = sorted(t.frame.unique())
    gaps = np.diff(frames)

    stats.append({
        "track_id": tid,
        "class": t["class"].mode().iloc[0],
        "first_frame": frames[0],
        "last_frame": frames[-1],
        "detected_frames": len(frames),
        "duration_frames": frames[-1] - frames[0] + 1,
        "missing_frames": int(np.maximum(gaps - 1, 0).sum()),
        "max_gap": int(max(gaps - 1, default=0)),
        "avg_confidence": t.confidence.mean()
    })

s = pd.DataFrame(stats)

print("\n2. TRACK DURATION")
print("Average detected frames/track:", round(s.detected_frames.mean(), 2))
print("Median detected frames/track:", s.detected_frames.median())
print("Tracks detected <= 5 frames:", (s.detected_frames <= 5).sum())
print("Tracks detected <= 10 frames:", (s.detected_frames <= 10).sum())
print("Tracks detected > 30 frames:", (s.detected_frames > 30).sum())

print("\n3. TRACK CONTINUITY")
print("Tracks with missing frames:", (s.missing_frames > 0).sum())
print("Tracks with maximum gap > 5:", (s.max_gap > 5).sum())
print("Total missing frames inside tracks:", s.missing_frames.sum())

print("\n4. LONGEST TRACKS")
print(s.sort_values("detected_frames", ascending=False)
      .head(15).round(3).to_string(index=False))

print("\n5. TRACK DURATION DISTRIBUTION")
print(pd.cut(
    s.detected_frames,
    bins=[0, 5, 10, 20, 30, 60, float("inf")],
    labels=["1-5", "6-10", "11-20", "21-30", "31-60", "60+"]
).value_counts(sort=False).to_string())

print("\nANALYSIS COMPLETE")

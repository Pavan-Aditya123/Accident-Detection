import pandas as pd
import numpy as np

def analyze_pair(label, path, id1, id2, event_frame=None):
    d = pd.read_csv(path)
    a = d[d.track_id == id1]
    b = d[d.track_id == id2]

    m = a.merge(b, on="frame", suffixes=("_a", "_b")).sort_values("frame")

    ax = (m.x1_a + m.x2_a) / 2
    ay = (m.y1_a + m.y2_a) / 2
    bx = (m.x1_b + m.x2_b) / 2
    by = (m.y1_b + m.y2_b) / 2

    distance = np.hypot(ax - bx, ay - by)

    da = np.hypot(m.x2_a - m.x1_a, m.y2_a - m.y1_a)
    db = np.hypot(m.x2_b - m.x1_b, m.y2_b - m.y1_b)

    m["normalized_distance"] = distance / ((da + db) / 2 + 1e-9)
    m["distance_change"] = m["normalized_distance"].diff()

    m["closing_speed"] = -m["distance_change"]
    m["closing_speed_smooth"] = m["closing_speed"].rolling(
        5, min_periods=3
    ).median()

    print("\n" + "=" * 65)
    print(label)
    print("=" * 65)
    print("Common frames:", len(m))
    print("Frame range:", int(m.frame.min()), "-", int(m.frame.max()))

    print("\nRelative movement:")
    print("Mean normalized distance:",
          round(m.normalized_distance.mean(), 3))
    print("Minimum normalized distance:",
          round(m.normalized_distance.min(), 3))
    print("Maximum closing speed:",
          round(m.closing_speed.max(), 3))
    print("Maximum separation speed:",
          round(-m.closing_speed.min(), 3))

    print("\nMovement segments:")
    if event_frame is not None:
        segments = [
            ("Before approach", 80, 109),
            ("Approach", 110, 119),
            ("Before annotated event", 120, event_frame - 1),
            ("After annotated event", event_frame, 190)
        ]
    else:
        segments = [
            ("First third", None, None),
            ("Middle third", None, None),
            ("Last third", None, None)
        ]

    if event_frame is None:
        n = len(m)
        segments = [
            ("First third", 0, max(0, n // 3 - 1)),
            ("Middle third", n // 3, max(n // 3, 2 * n // 3 - 1)),
            ("Last third", 2 * n // 3, n - 1)
        ]
        for name, start, end in segments:
            s = m.iloc[start:end + 1]
            if len(s) > 1:
                print(
                    name,
                    "| mean distance:", round(s.normalized_distance.mean(), 3),
                    "| mean closing speed:", round(s.closing_speed.mean(), 3),
                    "| min distance:", round(s.normalized_distance.min(), 3)
                )
    else:
        for name, start, end in segments:
            s = m[(m.frame >= start) & (m.frame <= end)]
            if len(s) > 1:
                print(
                    name,
                    f"(frames {start}-{end})",
                    "| mean distance:", round(s.normalized_distance.mean(), 3),
                    "| mean closing speed:", round(s.closing_speed.mean(), 3),
                    "| min distance:", round(s.normalized_distance.min(), 3)
                )

    print("\nSample timeline:")
    sample = m.iloc[::max(1, len(m) // 12)]
    print(sample[["frame", "normalized_distance",
                  "distance_change", "closing_speed_smooth"]]
          .round(3).to_string(index=False))


analyze_pair(
    "ACCIDENT VIDEO - TRACKS 4 AND 6",
    r"testing\bytetrack_pilot_Town07\tracking_results.csv",
    4, 6, 152
)

analyze_pair(
    "NORMAL TRAFFIC - TRACKS 41 AND 127",
    r"testing\bytetrack_negative_2\tracking_results.csv",
    41, 127
)

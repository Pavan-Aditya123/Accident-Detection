import pandas as pd
import numpy as np

def analyze_track(label, path, track_id, fps, event_frame=None):
    d = pd.read_csv(path)
    t = d[d.track_id == track_id].copy()
    t = t.sort_values("frame").drop_duplicates("frame")

    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2
    t["diagonal"] = np.hypot(t.x2 - t.x1, t.y2 - t.y1)

    t["frame_gap"] = t.frame.diff()
    t["dx"] = t.cx.diff()
    t["dy"] = t.cy.diff()

    t["speed_px_frame"] = (
        np.hypot(t.dx, t.dy) / t.frame_gap.replace(0, np.nan)
    )

    t["speed_px_sec"] = t.speed_px_frame * fps

    avg_diagonal = (t.diagonal + t.diagonal.shift(1)) / 2
    t["normalized_speed"] = (
        np.hypot(t.dx, t.dy) /
        (t.frame_gap * avg_diagonal + 1e-9)
    )

    direction = np.degrees(np.arctan2(t.dy, t.dx))
    direction_change = direction.diff()
    direction_change = (direction_change + 180) % 360 - 180
    t["direction_change"] = direction_change.abs()

    print("\n" + "=" * 65)
    print(label, "| TRACK", track_id)
    print("=" * 65)
    print("Detected frames:", len(t))
    print("Frame range:", int(t.frame.min()), "-", int(t.frame.max()))
    print("Average speed (px/sec):", round(t.speed_px_sec.mean(), 3))
    print("Median speed (px/sec):", round(t.speed_px_sec.median(), 3))
    print("Average normalized speed:", round(t.normalized_speed.mean(), 4))
    print("Median direction change (degrees):",
          round(t.direction_change.median(), 2))
    print("95th percentile direction change:",
          round(t.direction_change.quantile(.95), 2))

    if event_frame is not None:
        segments = [
            ("Before approach", 80, 109),
            ("Approach", 110, 119),
            ("Before event", 120, event_frame - 1),
            ("After event", event_frame, 190)
        ]
    else:
        n = len(t)
        segments = [
            ("First third", 0, n // 3 - 1),
            ("Middle third", n // 3, 2 * n // 3 - 1),
            ("Last third", 2 * n // 3, n - 1)
        ]

    print("\nSegment statistics:")
    for name, start, end in segments:
        if event_frame is None:
            s = t.iloc[start:end + 1]
        else:
            s = t[(t.frame >= start) & (t.frame <= end)]

        if len(s) > 1:
            print(
                name,
                "| speed px/sec:", round(s.speed_px_sec.mean(), 3),
                "| normalized speed:", round(s.normalized_speed.mean(), 4),
                "| median direction change:",
                round(s.direction_change.median(), 2)
            )

    print("\nLargest direction changes:")
    print(
        t.nlargest(8, "direction_change")[
            ["frame", "speed_px_sec", "normalized_speed",
             "direction_change"]
        ].round(3).to_string(index=False)
    )


accident_path = r"testing\bytetrack_pilot_Town07\tracking_results.csv"
negative_path = r"testing\bytetrack_negative_2\tracking_results.csv"

analyze_track("ACCIDENT VIDEO", accident_path, 4, 20, 152)
analyze_track("ACCIDENT VIDEO", accident_path, 6, 20, 152)

analyze_track("NORMAL TRAFFIC", negative_path, 41, 30)
analyze_track("NORMAL TRAFFIC", negative_path, 127, 30)

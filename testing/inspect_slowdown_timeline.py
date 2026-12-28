import pandas as pd
import numpy as np

def inspect(path, track_id, start, end, label):
    d = pd.read_csv(path)
    t = d[d.track_id == track_id].copy().sort_values("frame")
    t = t.drop_duplicates("frame")

    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2
    t["diag"] = np.hypot(t.x2 - t.x1, t.y2 - t.y1)

    gap = t.frame.diff()
    displacement = np.hypot(t.cx.diff(), t.cy.diff())

    t["speed"] = displacement / gap * (20 if "ACCIDENT" in label else 30)
    t["norm_speed"] = displacement / (
        gap * ((t.diag + t.diag.shift()) / 2) + 1e-9
    )
    t["smooth_speed"] = t.speed.rolling(5, center=True, min_periods=3).median()
    t["smooth_norm"] = t.norm_speed.rolling(5, center=True, min_periods=3).median()

    t = t[(t.frame >= start) & (t.frame <= end)]

    print("\n" + "=" * 65)
    print(label, "| TRACK", track_id)
    print("=" * 65)
    print(
        t[["frame", "speed", "smooth_speed",
           "norm_speed", "smooth_norm"]]
        .round(4).to_string(index=False)
    )

accident = r"testing\bytetrack_pilot_Town07\tracking_results.csv"
negative = r"testing\bytetrack_negative_2\tracking_results.csv"

inspect(accident, 4, 80, 180, "ACCIDENT")
inspect(accident, 6, 80, 180, "ACCIDENT")
inspect(negative, 41, 52, 120, "NORMAL TRAFFIC")
inspect(negative, 127, 52, 120, "NORMAL TRAFFIC")

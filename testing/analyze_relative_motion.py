import pandas as pd
import numpy as np

d = pd.read_csv(r"testing\bytetrack_pilot_Town07\tracking_results.csv")

for track_id in [4, 6]:
    t = d[d.track_id == track_id].copy()
    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2

    t = t.sort_values("frame")
    t["dx"] = t.cx.diff()
    t["dy"] = t.cy.diff()
    t["speed"] = np.hypot(t.dx, t.dy)

    print(f"\nTRACK {track_id}")
    for label, start, end in [
        ("Before approach", 80, 109),
        ("Approach", 110, 119),
        ("After annotated event", 152, 180)
    ]:
        section = t[t.frame.between(start, end)]
        print(
            label,
            "| Mean displacement:",
            round(section.speed.mean(), 3),
            "px/frame"
        )

import pandas as pd
import numpy as np

d = pd.read_csv(r"testing\bytetrack_pilot_Town07\tracking_results.csv")

for tid in [4, 6]:
    t = d[d.track_id == tid].sort_values("frame").copy()
    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2
    t["speed"] = np.hypot(t.cx.diff(), t.cy.diff())

    print(f"\nTRACK {tid}")

    for start, end in [(140, 151), (152, 170), (171, 190), (191, 220)]:
        section = t[t.frame.between(start, end)]
        print(
            f"Frames {start}-{end}:",
            f"Mean = {section.speed.mean():.3f} px/frame,",
            f"Max = {section.speed.max():.3f} px/frame"
        )

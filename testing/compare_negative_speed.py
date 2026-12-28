import pandas as pd
import numpy as np

d = pd.read_csv(r"testing\bytetrack_negative_2\tracking_results.csv")

for track_id in [41, 127]:
    t = d[d.track_id == track_id].sort_values("frame").copy()

    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2
    t["speed"] = np.sqrt(t.cx.diff()**2 + t.cy.diff()**2) * 30

    print(f"\nTRACK {track_id}")
    for start, end in [(52, 80), (81, 100), (101, 120)]:
        s = t[(t.frame >= start) & (t.frame <= end)]["speed"].dropna()
        if len(s):
            print(f"Frames {start}-{end}: "
                  f"mean={s.mean():.2f} px/s, "
                  f"median={s.median():.2f} px/s")

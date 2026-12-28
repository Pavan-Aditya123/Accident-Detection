import pandas as pd
import numpy as np

d = pd.read_csv(r"testing\bytetrack_pilot_Town07\tracking_results.csv")

for track_id in [4, 6]:
    t = d[d.track_id == track_id].sort_values("frame").copy()
    t["cx"] = (t.x1 + t.x2) / 2
    t["cy"] = (t.y1 + t.y2) / 2
    t["speed"] = np.sqrt(t.cx.diff()**2 + t.cy.diff()**2) * 20

    print(f"\nACCIDENT TRACK {track_id}")
    for start, end in [(80,109), (110,119), (120,151), (152,190)]:
        s = t[(t.frame >= start) & (t.frame <= end)]["speed"].dropna()
        print(f"{start}-{end}: mean={s.mean():.2f}, median={s.median():.2f} px/s")

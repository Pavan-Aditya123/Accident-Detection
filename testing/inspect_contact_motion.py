import pandas as pd
import math

d = pd.read_csv(r"testing\bytetrack_pilot_Town07\tracking_results.csv")
a = d[d.track_id == 4].set_index("frame")
b = d[d.track_id == 6].set_index("frame")

print("FRAME | T4 CENTER | T6 CENTER | DISTANCE")
for n in range(108, 126):
    if n in a.index and n in b.index:
        x = a.loc[n]
        y = b.loc[n]
        ax, ay = (x.x1+x.x2)/2, (x.y1+x.y2)/2
        bx, by = (y.x1+y.x2)/2, (y.y1+y.y2)/2
        distance = math.hypot(ax-bx, ay-by)
        print(f"{n} | ({ax:.1f},{ay:.1f}) | ({bx:.1f},{by:.1f}) | {distance:.1f}")

import pandas as pd

d = pd.read_csv(r"testing\bytetrack_pilot_Town07\tracking_results.csv")

for track_id in [4, 6]:
    print(f"\nTRACK {track_id}")
    t = d[d.track_id == track_id].set_index("frame")

    for n in range(108, 126):
        if n in t.index:
            r = t.loc[n]
            w = r.x2 - r.x1
            h = r.y2 - r.y1
            print(f"Frame {n}: width={w:.1f}, height={h:.1f}, "
                  f"bbox=({r.x1:.1f},{r.y1:.1f},{r.x2:.1f},{r.y2:.1f})")

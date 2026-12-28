import pandas as pd

d = pd.read_csv(r"testing\bytetrack_negative_2\tracking_results.csv")

pairs = [(41, 127)]

for a_id, b_id in pairs:
    print(f"\nNEGATIVE PAIR: {a_id} and {b_id}")

    for track_id in [a_id, b_id]:
        t = d[d.track_id == track_id].set_index("frame")
        print(f"\nTRACK {track_id}")

        for n in range(52, 121, 4):
            if n in t.index:
                r = t.loc[n]
                w = r.x2 - r.x1
                h = r.y2 - r.y1
                print(f"Frame {n}: width={w:.1f}, height={h:.1f}, "
                      f"center=({(r.x1+r.x2)/2:.1f},{(r.y1+r.y2)/2:.1f})")

import pandas as pd
import numpy as np

cases = {
    "ACCIDENT": {
        "path": r"testing\bytetrack_pilot_Town07\tracking_results.csv",
        "fps": 20,
        "tracks": [4, 6],
        "intervals": [(80, 109), (110, 119), (120, 151), (152, 190)]
    },
    "NEGATIVE": {
        "path": r"testing\bytetrack_negative_2\tracking_results.csv",
        "fps": 30,
        "tracks": [41, 127],
        "intervals": [(52, 80), (81, 100), (101, 120)]
    }
}

for name, cfg in cases.items():
    d = pd.read_csv(cfg["path"])
    print(f"\n{'='*55}\n{name}\n{'='*55}")

    for track_id in cfg["tracks"]:
        t = d[d.track_id == track_id].sort_values("frame").copy()
        t["cx"] = (t.x1 + t.x2) / 2
        t["cy"] = (t.y1 + t.y2) / 2
        t["speed"] = np.sqrt(t.cx.diff()**2 + t.cy.diff()**2) * cfg["fps"]

        print(f"\nTrack {track_id}")
        for start, end in cfg["intervals"]:
            s = t[(t.frame >= start) & (t.frame <= end)]["speed"].dropna()
            if len(s):
                print(f"{start}-{end}: mean={s.mean():.2f}, median={s.median():.2f} px/s")

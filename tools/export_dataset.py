"""Package collected data as an open dataset (images + labels CSV + splits + dataset card).

  aws s3 sync s3://<DataBucketName>/raw ./data/raw
  python tools/export_dataset.py --data ./data --out ./slipsense-dataset
  (then zip it and publish on Kaggle Datasets / Hugging Face / Zenodo)
"""
import argparse
import csv
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "model"))
from data import DEFAULT_WEATHER_KEYS, load_records, split_by_station  # noqa: E402

CARD = """# SlipSense winter road friction dataset

Roadside camera images from Finland paired with optical road friction sensor readings,
collected automatically every 15 minutes by SlipSense ({start} to {end} UTC).

- Images: {n_img} ({n_cam} camera views, {n_ws} road weather stations)
- Label: `friction_factor` in 0..1 = (grip - 0.09) / (0.82 - 0.09), clipped, where `grip` is the
  mean of the station's optical friction sensors (Vaisala DSC111/DSC211 scale). Same definition as
  Ojala & Alamikkotervo (2024), "Road Surface Friction Estimation for Winter Conditions Utilising
  General Visual Features" (WCamNet).
- Camera <-> station distance <= 1.5 km (column `distance_km`).
- Weather columns: {weather}
- Splits are by weather station (no station appears in two splits): train {n_tr}, val {n_va}, test {n_te}.

Files: `images/<preset>/<UTC time>.jpg`, `labels.csv` (all columns), `train.csv` / `val.csv` /
`test.csv` (`image,friction_factor`, the format the WCamNet repo expects).

## Source and license
Source: Fintraffic / Digitraffic (https://www.digitraffic.fi/en/), licensed under Creative Commons
Attribution 4.0 International (CC BY 4.0). This derived dataset is also released under CC BY 4.0.
Please credit "Fintraffic / digitraffic.fi" and "SlipSense" when using it.

Friction factor distribution (10 bins, 0 -> 1): {hist}
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    recs = load_records(a.data)
    if not recs:
        sys.exit("no records found under " + a.data)
    split = split_by_station(recs)
    which = {id(r): k for k, v in split.items() for r in v}
    os.makedirs(a.out, exist_ok=True)

    cols = ["image", "split", "captured_at", "preset", "camera_station", "camera_name", "camera_lat",
            "camera_lon", "weather_station", "weather_station_name", "distance_km", "grip",
            "friction_factor"] + DEFAULT_WEATHER_KEYS
    split_rows = {"train": [], "val": [], "test": []}
    with open(os.path.join(a.out, "labels.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in recs:
            rel = r["image_key"].replace("raw/images/", "images/", 1)
            dst = os.path.join(a.out, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(r["image_path"], dst)
            s = which[id(r)]
            wx = [(r.get("sensors", {}).get(k) or {}).get("value") for k in DEFAULT_WEATHER_KEYS]
            w.writerow([rel, s, r["captured_at"], r["preset"], r["camera_station"], r.get("camera_name"),
                        r.get("camera_lat"), r.get("camera_lon"), r["weather_station"],
                        r.get("weather_station_name"), r["distance_km"], r["grip"], r["friction_factor"]] + wx)
            split_rows[s].append((rel, r["friction_factor"]))
    for s, rows in split_rows.items():
        with open(os.path.join(a.out, s + ".csv"), "w", newline="") as f:
            csv.writer(f).writerows(rows)

    times = sorted(r["captured_at"] for r in recs)
    hist = Counter(min(int(r["friction_factor"] * 10), 9) for r in recs)
    card = CARD.format(start=times[0][:16], end=times[-1][:16], n_img=len(recs),
                       n_cam=len({r["preset"] for r in recs}), n_ws=len({r["weather_station"] for r in recs}),
                       weather=", ".join(DEFAULT_WEATHER_KEYS), n_tr=len(split["train"]),
                       n_va=len(split["val"]), n_te=len(split["test"]),
                       hist=[hist.get(i, 0) for i in range(10)])
    with open(os.path.join(a.out, "README.md"), "w") as f:
        f.write(card)
    print(f"exported {len(recs)} images to {a.out} at {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")


if __name__ == "__main__":
    main()

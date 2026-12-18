"""SlipSense data collector.

Every run:
  1. Reads Digitraffic road weather stations and their latest sensor values.
  2. Keeps stations that report a friction ("KITKA") value measured recently.
  3. Pairs each weathercam station with the nearest friction station (<= MAX_PAIR_KM).
  4. Downloads the latest image of every camera preset in those pairs to S3.
  5. Writes one JSON line per image (label + all station sensor values) to S3.

Runs as an AWS Lambda (Python 3.12, stdlib + boto3 only, no layers needed)
or locally:  python lambda_function.py --local ./out   (no AWS needed).

Environment variables (Lambda):
  BUCKET          S3 bucket name (required in Lambda)
  MAX_PAIR_KM     max camera <-> weather station distance, default 1.5
  MAX_LABEL_AGE_MIN  max age of friction reading vs. image, default 30
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

API = "https://tie.digitraffic.fi"
IMG = "https://weathercam.digitraffic.fi"
HEADERS = {
    # Digitraffic asks every client to identify itself.
    "Digitraffic-User": "SlipSense/WinterHacks",
    "Accept-Encoding": "gzip",
}
MAX_PAIR_KM = float(os.environ.get("MAX_PAIR_KM", "1.5"))
MAX_LABEL_AGE_MIN = float(os.environ.get("MAX_LABEL_AGE_MIN", "30"))
# Views saved per camera station each run. 1 keeps data volume manageable
# (~250 images per run); raise it for more data per camera.
PRESETS_PER_CAMERA = int(os.environ.get("PRESETS_PER_CAMERA", "1"))
# Vaisala DSC111/DSC211 "grip" range used in the paper, scaled to 0..1.
GRIP_MIN, GRIP_MAX = 0.09, 0.82


# ---------- HTTP helpers ----------
def _get(url, timeout=30):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
        return data


def get_json(path):
    return json.loads(_get(API + path))


# ---------- pure logic (unit-testable) ----------
def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def parse_time(s):
    if not s:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def is_friction_sensor(sv):
    """Numeric friction readings only.

    Digitraffic exposes KITKA1/KITKA2 (friction class / status) and KITKA1_LUKU /
    KITKA2_LUKU (the numeric grip value, "luku" = number). Only *_LUKU is the
    continuous grip factor used as the label.
    """
    name = (sv.get("name") or "").upper()
    return name.startswith("KITKA") and name.endswith("_LUKU")


def friction_factor(values):
    """Average friction readings of one station, scaled to 0..1 like the paper."""
    vals = [v for v in values if v is not None and 0 < v <= 1.5]
    if not vals:
        return None, None
    grip = sum(vals) / len(vals)
    f = (grip - GRIP_MIN) / (GRIP_MAX - GRIP_MIN)
    return grip, max(0.0, min(1.0, f))


def friction_stations(stations_geo, stations_data, now):
    """Return {station_id: {...}} for stations with a fresh friction reading."""
    coords = {}
    for feat in stations_geo.get("features", []):
        lon, lat = feat["geometry"]["coordinates"][:2]
        coords[feat["id"]] = (lat, lon, feat["properties"].get("name"))

    out = {}
    for st in stations_data.get("stations", []):
        sid = st["id"]
        if sid not in coords:
            continue
        sensors = st.get("sensorValues", [])
        fr = [s for s in sensors if is_friction_sensor(s)]
        if not fr:
            continue
        # Use only readings that are fresh.
        fresh = []
        for s in fr:
            t = parse_time(s.get("measuredTime"))
            if t and (now - t).total_seconds() <= MAX_LABEL_AGE_MIN * 60:
                fresh.append(s)
        grip, f = friction_factor([s.get("value") for s in fresh])
        if f is None:
            continue
        lat, lon, name = coords[sid]
        out[sid] = {
            "lat": lat, "lon": lon, "name": name,
            "grip": grip, "friction_factor": f,
            "friction_sensors": [s.get("name") for s in fresh],
            "sensors": {s.get("name"): {"value": s.get("value"), "unit": s.get("unit"),
                                        "measuredTime": s.get("measuredTime")}
                        for s in sensors},
        }
    return out


def pair_cameras(cam_geo, fr_stations):
    """Return list of (camera_feature, weather_station_id, distance_km)."""
    pairs = []
    for cam in cam_geo.get("features", []):
        lon, lat = cam["geometry"]["coordinates"][:2]
        best = None
        for sid, ws in fr_stations.items():
            d = haversine_km(lat, lon, ws["lat"], ws["lon"])
            if d <= MAX_PAIR_KM and (best is None or d < best[1]):
                best = (sid, d)
        if best:
            pairs.append((cam, best[0], best[1]))
    return pairs


def active_presets(cam_feature):
    presets = cam_feature["properties"].get("presets", [])
    return [p["id"] for p in presets if p.get("inCollection", True)]


# ---------- storage ----------
class S3Sink:
    def __init__(self, bucket):
        import boto3
        self.s3 = boto3.client("s3")
        self.bucket = bucket

    def put(self, key, body, ctype):
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=body, ContentType=ctype)


class LocalSink:
    def __init__(self, root):
        self.root = root

    def put(self, key, body, ctype):
        path = os.path.join(self.root, key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(body if isinstance(body, bytes) else body.encode())


# ---------- main ----------
def run(sink, max_images=None):
    now = datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")

    ws_geo = get_json("/api/weather/v1/stations")
    ws_data = get_json("/api/weather/v1/stations/data")
    cam_geo = get_json("/api/weathercam/v1/stations")

    fr = friction_stations(ws_geo, ws_data, now)
    pairs = pair_cameras(cam_geo, fr)

    jobs = []
    for cam, sid, dist in pairs:
        for preset in active_presets(cam)[:PRESETS_PER_CAMERA]:
            jobs.append((cam, preset, sid, dist))
    if max_images:
        jobs = jobs[:max_images]

    def fetch(job):
        cam, preset, sid, dist = job
        try:
            img = _get(f"{IMG}/{preset}.jpg", timeout=20)
        except Exception as e:  # camera offline etc.
            return None, f"{preset}: {e}"
        key = f"raw/images/{preset}/{stamp}.jpg"
        sink.put(key, img, "image/jpeg")
        ws = fr[sid]
        rec = {
            "image_key": key, "captured_at": now.isoformat(),
            "camera_station": cam["id"], "preset": preset,
            "camera_name": cam["properties"].get("name"),
            "camera_lat": cam["geometry"]["coordinates"][1],
            "camera_lon": cam["geometry"]["coordinates"][0],
            "weather_station": sid, "weather_station_name": ws["name"],
            "distance_km": round(dist, 3),
            "grip": ws["grip"], "friction_factor": round(ws["friction_factor"], 4),
            "friction_sensors": ws["friction_sensors"],
            "sensors": ws["sensors"],
        }
        return rec, None

    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(fetch, jobs))

    recs = [r for r, _ in results if r]
    errs = [e for _, e in results if e]
    if recs:
        body = "\n".join(json.dumps(r) for r in recs) + "\n"
        sink.put(f"raw/labels/{now:%Y-%m-%d}/{stamp}.jsonl", body, "application/json")

    summary = {
        "time": stamp, "friction_stations": len(fr), "paired_cameras": len(pairs),
        "images_saved": len(recs), "errors": len(errs),
        "friction_sensor_names": sorted({n for s in fr.values() for n in s["friction_sensors"]}),
        "friction_factor_hist_10bins": [sum(1 for s in fr.values() if min(int(s["friction_factor"] * 10), 9) == b)
                                        for b in range(10)],
        "sample_station": next(({"name": s["name"], "grip": s["grip"],
                                 "KITKA": {k: v["value"] for k, v in s["sensors"].items() if k.startswith("KITKA")}}
                                for s in fr.values()), None),
    }
    print(json.dumps(summary))
    for e in errs[:10]:
        print("WARN", e)
    return summary


def lambda_handler(event, context):
    return run(S3Sink(os.environ["BUCKET"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", help="save to this folder instead of S3")
    ap.add_argument("--max-images", type=int, help="limit downloads (quick test)")
    a = ap.parse_args()
    if not a.local:
        sys.exit("use --local <folder> to run outside Lambda")
    run(LocalSink(a.local), a.max_images)

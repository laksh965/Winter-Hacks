"""SlipSense live prediction Lambda (container image, CPU).

Every run: fetch latest camera images near road weather stations, predict
friction with the trained model, and write predictions to S3:
  predictions/latest.json, predictions/history/<UTC>.json

Also: writes a plain-language driver advisory with Amazon Bedrock (falls back to
a rule-based text if Bedrock is unavailable) and sends an SNS alert when the set
of icy cameras changes.

Env: BUCKET, MODEL_KEY (e.g. models/wcamnet_w.pth), MAX_VALIDATED (default 20),
     MAX_BLIND_SPOTS (default 20),
     WEATHER_RADIUS_KM (default 5), PRESETS (optional comma list to force cameras),
     BEDROCK_MODEL_ID (optional), ALERT_TOPIC_ARN (optional)
"""
import base64
import json
import os
import time
from datetime import datetime, timezone

import boto3
import torch

import collector as C
from predictor import Predictor, level

torch.set_num_threads(os.cpu_count() or 2)
s3 = boto3.client("s3")
BUCKET = os.environ["BUCKET"]
_pred = None


def predictor():
    """Returns the model, or None if no trained model has been uploaded yet."""
    global _pred
    if _pred is None:
        path = "/tmp/model.pth"
        try:
            s3.download_file(BUCKET, os.environ["MODEL_KEY"], path)
        except Exception as e:
            print("WARN model not available yet:", e)
            return None
        _pred = Predictor(path)
    return _pred


_img_pred = None


def image_predictor():
    """Image-only model for user-uploaded photos (no weather station next to them).
    Falls back to the fusion model with no weather inputs if it isn't uploaded."""
    global _img_pred
    if _img_pred is None:
        path = "/tmp/model_img.pth"
        try:
            s3.download_file(BUCKET, os.environ.get("IMG_MODEL_KEY", "models/wcamnet_img.pth"), path)
            _img_pred = Predictor(path)
        except Exception as e:
            print("WARN image-only model not available, using fusion model:", e)
            return predictor()
    return _img_pred


ADVICE = {
    "icy": "Very slippery, likely ice or packed snow. Drive well below the limit, keep a 6+ second gap, "
           "brake and steer gently, and avoid the trip if you can.",
    "slippery": "Reduced grip, likely snow, slush or wet ice in places. Slow down, keep at least a "
                "4-second gap and brake early.",
    "good": "Good grip, the road looks mostly dry or wet. Drive normally, but watch for shaded spots and bridges.",
}


def _http(code, doc):
    return {"statusCode": code, "headers": {"Content-Type": "application/json"}, "body": json.dumps(doc)}


def _num(v):
    try:
        return None if v in (None, "") else float(v)
    except (TypeError, ValueError):
        return None


def snow_cover(img_bytes):
    """Share of the road area (lower-middle of the photo) that is bright, colourless snow/ice."""
    import io
    import numpy as np
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((256, 256))).astype(np.int16)
    road = a[115:, 51:205]
    mn, mx = road.min(2), road.max(2)
    R, G, B = road[..., 0], road[..., 1], road[..., 2]
    chroma = mx - mn
    white = (mn > 150) & (chroma < 40)
    blue_white = (B >= R) & (B >= G) & (B > 160) & (mn > 95) & (chroma < 90)   # snow in shade / blue light
    return float((white | blue_white).mean())


# Snow-cover guard threshold. On our 2,749 labelled camera images, 0.4 flags 7.8% of
# good-grip images (and 35.5% of slippery/icy ones); 0.3 would flag 10.4%+.
SNOW_GUARD = 0.4


def analyze_http(event):
    """POST /analyze {"image": <base64 or data URL>, "air_temp"?: C, "road_temp"?: C}
    GET  /analyze  -> loads the models (the website calls this on page load to warm up)."""
    method = event.get("requestContext", {}).get("http", {}).get("method", "POST")
    if method == "GET":
        image_predictor()
        return _http(200, {"status": "warm"})
    t0 = time.time()
    try:
        body = event.get("body") or ""
        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode()
        req = json.loads(body)
        if req.get("preset"):  # "try a live camera": fetch the Digitraffic image server-side
            preset = str(req["preset"])
            if not (preset.isalnum() and len(preset) <= 12):
                return _http(400, {"error": "Bad camera id."})
            img = C._get(f"{C.IMG}/{preset}.jpg", timeout=15)
        else:
            img = base64.b64decode(req["image"].split(",", 1)[-1])
    except Exception:
        return _http(400, {"error": "Send JSON like {\"image\": \"<base64 JPEG/PNG>\"}."})
    if len(img) > 5_000_000:
        return _http(413, {"error": "Image too large (max 5 MB)."})
    air, road = _num(req.get("air_temp")), _num(req.get("road_temp"))
    try:
        if air is not None or road is not None:
            model = predictor() or image_predictor()
            sensors = {k: {"value": v} for k, v in (("ILMA", air), ("TIE_1", road)) if v is not None}
            name = "WCamNet-W (image + your temperatures)" if model is _pred else "WCamNet (image only)"
            f = model.predict(img, sensors)
        else:
            model = image_predictor()
            name = "WCamNet (image only)" if model is _img_pred else "WCamNet-W (image, no weather)"
            f = model.predict(img, {})
    except Exception as e:
        print("WARN analyze failed:", e)
        return _http(400, {"error": "Could not read that image. Try a JPEG or PNG photo of a road."})
    f = min(1.0, max(0.0, f))
    # The model was trained on elevated roadside cameras; bright first-person snow photos are
    # out of distribution and can come back as "good". Cap the estimate when the road is snow-covered.
    model_f = f
    try:
        snow = snow_cover(img)
    except Exception:
        snow = 0.0
    guard = False
    if snow >= SNOW_GUARD:
        cap = 0.45 - 0.25 * snow   # 40% snow -> 0.35 slippery, 80%+ -> icy
        if f > cap:
            f, guard = cap, True
    lv = level(f)
    advice = ADVICE[lv]
    if guard:
        advice = (f"About {round(snow * 100)}% of the road surface looks covered in snow or ice, so we capped the "
                  "model's estimate. This photo looks different from the road cameras the model was trained on. ") + advice
    if lv == "good" and road is not None and road <= 0.5:
        advice += " Road temperature is at or below freezing, so black ice is possible."
    return _http(200, {"friction": round(f, 3), "level": lv, "advice": advice, "model": name,
                       "air_temp": air, "road_temp": road, "ms": int((time.time() - t0) * 1000),
                       "model_friction": round(model_f, 3), "snow_cover": round(snow, 2), "snow_guard": guard})


def put_json(key, doc):
    s3.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(doc).encode(),
                  ContentType="application/json")


def rule_advisory(cams):
    icy = [c for c in cams if c["level"] == "icy"]
    slip = [c for c in cams if c["level"] == "slippery"]
    if not cams:
        return "No camera data right now."
    if not icy and not slip:
        return "Roads look mostly good across monitored cameras. Drive normally but stay alert in shaded spots."
    names = ", ".join(list(dict.fromkeys(c["name"] or c["preset"] for c in (icy or slip)))[:5])
    return (f"{len(icy)} icy and {len(slip)} slippery road sections detected (e.g. {names}). "
            "Reduce speed, keep at least a 4-second gap, and avoid hard braking or sharp steering.")


def bedrock_advisory(cams):
    model_id = os.environ.get("BEDROCK_MODEL_ID")
    if not model_id:
        return rule_advisory(cams), "rules"
    worst = sorted(cams, key=lambda c: c["friction_pred"])[:12]
    facts = [{k: c[k] for k in ("name", "friction_pred", "level", "kind", "air_temp", "road_temp")} for c in worst]
    prompt = ("You write short winter driving advisories for a road-safety map. "
              "Friction is 0 (ice) to 1 (dry asphalt). Using ONLY the data below, write 2-3 "
              "plain sentences for drivers: where it is most slippery and what to do. "
              "No markdown, no invented places.\n\n"
              f"Total cameras: {len(cams)}. Worst sections: {json.dumps(facts)}")
    try:
        br = boto3.client("bedrock-runtime")
        r = br.converse(modelId=model_id,
                        messages=[{"role": "user", "content": [{"text": prompt}]}],
                        inferenceConfig={"maxTokens": 220, "temperature": 0.3})
        return r["output"]["message"]["content"][0]["text"].strip(), "bedrock"
    except Exception as e:
        print("WARN bedrock failed, using rules:", e)
        return rule_advisory(cams), "rules"


def maybe_alert(cams, advisory):
    topic = os.environ.get("ALERT_TOPIC_ARN")
    if not topic:
        return False
    icy = sorted(c["preset"] for c in cams if c["level"] == "icy")
    try:
        prev = json.loads(s3.get_object(Bucket=BUCKET, Key="predictions/alert_state.json")["Body"].read())
    except Exception:
        prev = {"icy": []}
    if icy == prev.get("icy") or not icy:
        put_json("predictions/alert_state.json", {"icy": icy})
        return False
    names = list(dict.fromkeys(c["name"] or c["preset"] for c in cams if c["level"] == "icy"))[:10]
    boto3.client("sns").publish(
        TopicArn=topic, Subject=f"SlipSense: {len(icy)} icy road sections",
        Message=advisory + "\n\nIcy now: " + ", ".join(names))
    put_json("predictions/alert_state.json", {"icy": icy})
    return True


def nearest(lat, lon, stations, radius):
    best = None
    for sid, st in stations.items():
        d = C.haversine_km(lat, lon, st["lat"], st["lon"])
        if d <= radius and (best is None or d < best[1]):
            best = (sid, d)
    return best


def select_jobs(cam_geo, fr, all_ws, radius):
    """Pick camera presets to score this run.

    validated:  cameras with a friction sensor within MAX_PAIR_KM (we can check accuracy live)
    blind_spot: cameras with NO friction sensor nearby, but a weather station within `radius`
                (this is where SlipSense adds information that sensors alone don't give)
    Spread blind spots evenly over the country and interleave both kinds so a timeout
    never drops one kind entirely.
    """
    forced = [p for p in os.environ.get("PRESETS", "").split(",") if p]
    if forced:
        return [(cam, p, "validated" if any(C.haversine_km(cam["geometry"]["coordinates"][1],
                cam["geometry"]["coordinates"][0], s["lat"], s["lon"]) <= C.MAX_PAIR_KM
                for s in fr.values()) else "blind_spot")
                for cam in cam_geo["features"] for p in C.active_presets(cam) if p in forced]
    max_val = int(os.environ.get("MAX_VALIDATED", "20"))
    max_blind = int(os.environ.get("MAX_BLIND_SPOTS", "20"))
    paired_ids = set()
    validated = []
    for cam, _, _ in C.pair_cameras(cam_geo, fr):
        paired_ids.add(cam["id"])
        presets = C.active_presets(cam)
        if presets:
            validated.append((cam, presets[0], "validated"))  # one view per camera station
    blind = []
    for cam in sorted(cam_geo["features"], key=lambda c: (c["geometry"]["coordinates"][1], c["id"])):
        if cam["id"] in paired_ids:
            continue
        presets = C.active_presets(cam)
        lon, lat = cam["geometry"]["coordinates"][:2]
        if presets and nearest(lat, lon, all_ws, radius):
            blind.append((cam, presets[0], "blind_spot"))  # one view per camera station
    if len(blind) > max_blind:  # even spread south -> north
        step = len(blind) / max_blind
        blind = [blind[int(i * step)] for i in range(max_blind)]
    validated.sort(key=lambda j: (j[0]["geometry"]["coordinates"][1], j[0]["id"]))
    if len(validated) > max_val:  # even spread south -> north
        step = len(validated) / max_val
        validated = [validated[int(i * step)] for i in range(max_val)]
    jobs = []
    for i in range(max(len(validated), len(blind))):
        jobs += validated[i:i + 1] + blind[i:i + 1]
    return jobs


def live_metrics(cams, now):
    """Camera-vs-sensor accuracy for this run, plus a rolling history in S3."""
    pairs = [(c["friction_pred"], c["friction_sensor"]) for c in cams if c["friction_sensor"] is not None]
    if not pairs:
        cur = {"n": 0, "mae": None, "level_agreement": None}
    else:
        mae = sum(abs(p - s) for p, s in pairs) / len(pairs)
        agree = sum(level(p) == level(s) for p, s in pairs) / len(pairs)
        cur = {"n": len(pairs), "mae": round(mae, 3), "level_agreement": round(agree, 3)}
    try:
        hist = json.loads(s3.get_object(Bucket=BUCKET, Key="predictions/metrics.json")["Body"].read())
    except Exception:
        hist = {"history": []}
    if cur["n"]:
        hist["history"] = (hist["history"] + [{"t": now.isoformat(), **cur}])[-144:]
        put_json("predictions/metrics.json", hist)
    cur["history"] = hist["history"]
    return cur


def handler(event, context):
    if isinstance(event, dict) and "requestContext" in event:
        return analyze_http(event)  # photo upload from the website (HTTP API)
    t0 = time.time()
    now = datetime.now(timezone.utc)
    ws_geo = C.get_json("/api/weather/v1/stations")
    ws_data = C.get_json("/api/weather/v1/stations/data")
    cam_geo = C.get_json("/api/weathercam/v1/stations")

    # All stations with their sensors (for weather inputs) ...
    coords = {f["id"]: (f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0],
                        f["properties"].get("name")) for f in ws_geo["features"]}
    all_ws = {}
    for st in ws_data["stations"]:
        if st["id"] in coords:
            lat, lon, name = coords[st["id"]]
            all_ws[st["id"]] = {"lat": lat, "lon": lon, "name": name,
                                "sensors": {s.get("name"): {"value": s.get("value")}
                                            for s in st.get("sensorValues", [])}}
    # ... and stations with a fresh friction sensor reading (ground truth to compare).
    fr = C.friction_stations(ws_geo, ws_data, now)

    radius = float(os.environ.get("WEATHER_RADIUS_KM", "5"))
    jobs = select_jobs(cam_geo, fr, all_ws, radius)

    model = predictor()
    if model is None:
        put_json("predictions/latest.json", {"generated_at": now.isoformat(), "count": 0,
                 "cameras": [], "advisory": "Model not deployed yet. Upload a trained model to S3.",
                 "status": "no_model"})
        return {"predicted": 0, "status": "no_model"}
    out = []
    for cam, preset, kind in jobs:
        if context and context.get_remaining_time_in_millis() < 20000:
            break  # stop safely before the Lambda timeout
        lon, lat = cam["geometry"]["coordinates"][:2]
        try:
            img = C._get(f"{C.IMG}/{preset}.jpg", timeout=20)
        except Exception as e:
            print("WARN", preset, e)
            continue
        near = nearest(lat, lon, all_ws, radius)
        sensors = all_ws[near[0]]["sensors"] if near else {}
        f = model.predict(img, sensors)
        gt = nearest(lat, lon, fr, C.MAX_PAIR_KM)
        out.append({
            "preset": preset, "camera_station": cam["id"],
            "name": cam["properties"].get("name"), "lat": lat, "lon": lon,
            "image_url": f"{C.IMG}/{preset}.jpg",
            "friction_pred": round(f, 3), "level": level(f),
            "friction_sensor": round(fr[gt[0]]["friction_factor"], 3) if gt else None,
            "sensor_station": fr[gt[0]]["name"] if gt else None,
            "kind": kind,  # "validated" = friction sensor nearby, "blind_spot" = camera only
            "air_temp": (sensors.get("ILMA") or {}).get("value"),
            "road_temp": (sensors.get("TIE_1") or {}).get("value"),
        })

    live = live_metrics(out, now)
    advisory, source = bedrock_advisory(out)
    alerted = maybe_alert(out, advisory)
    doc = {"generated_at": now.isoformat(), "count": len(out), "cameras": out,
           "advisory": advisory, "advisory_source": source, "status": "ok",
           "counts": {lv: sum(c["level"] == lv for c in out) for lv in ("icy", "slippery", "good")},
           "kinds": {k: sum(c["kind"] == k for c in out) for k in ("validated", "blind_spot")},
           "live_accuracy": live}
    put_json("predictions/latest.json", doc)
    put_json(f"predictions/history/{now:%Y%m%dT%H%M%SZ}.json", doc)
    summary = {"predicted": len(out), "seconds": round(time.time() - t0, 1), "advisory": source, "alerted": alerted}
    print(json.dumps(summary))
    return summary

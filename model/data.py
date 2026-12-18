"""Turn collector output (raw/labels/*.jsonl + raw/images) into PyTorch datasets."""
import glob
import json
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# Digitraffic sensor names used as weather inputs. Missing values -> 0 after
# normalisation, plus a 0/1 "present" flag per sensor.
# Confirm the names against the collector output and edit if needed.
DEFAULT_WEATHER_KEYS = ["ILMA", "TIE_1", "ILMAN_KOSTEUS", "KASTEPISTE", "SADE_INTENSITEETTI"]


def load_records(data_dir, max_distance_km=1.5):
    recs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "raw", "labels", "**", "*.jsonl"), recursive=True)):
        with open(path) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                img = os.path.join(data_dir, r["image_key"])
                if r.get("distance_km", 0) <= max_distance_km and os.path.exists(img):
                    r["image_path"] = img
                    recs.append(r)
    return recs


def split_by_station(recs, val=0.15, test=0.20, seed=0):
    """Whole weather stations go to one split (like the paper) so test cameras are unseen."""
    stations = sorted({r["weather_station"] for r in recs})
    random.Random(seed).shuffle(stations)
    n = len(stations)
    n_test, n_val = max(1, round(n * test)), max(1, round(n * val))
    test_s, val_s = set(stations[:n_test]), set(stations[n_test:n_test + n_val])
    out = {"train": [], "val": [], "test": []}
    for r in recs:
        s = r["weather_station"]
        out["test" if s in test_s else "val" if s in val_s else "train"].append(r)
    return out


def weather_raw(rec, keys):
    vals, present = [], []
    sensors = rec.get("sensors", {})
    for k in keys:
        v = (sensors.get(k) or {}).get("value")
        ok = isinstance(v, (int, float))
        vals.append(float(v) if ok else 0.0)
        present.append(1.0 if ok else 0.0)
    return np.array(vals, np.float32), np.array(present, np.float32)


def weather_stats(recs, keys):
    rows = [weather_raw(r, keys) for r in recs]
    v = np.stack([a for a, _ in rows]); p = np.stack([b for _, b in rows])
    mean = (v * p).sum(0) / np.maximum(p.sum(0), 1)
    var = (((v - mean) ** 2) * p).sum(0) / np.maximum(p.sum(0), 1)
    return {"keys": keys, "mean": mean.tolist(), "std": np.sqrt(var + 1e-6).tolist()}


def weather_vector(sensors_or_rec, stats):
    rec = sensors_or_rec if "sensors" in sensors_or_rec else {"sensors": sensors_or_rec}
    v, p = weather_raw(rec, stats["keys"])
    v = (v - np.array(stats["mean"], np.float32)) / np.array(stats["std"], np.float32) * p
    return np.concatenate([v, p]).astype(np.float32)


class FrictionDataset(Dataset):
    def __init__(self, recs, transform, wstats=None):
        self.recs, self.transform, self.wstats = recs, transform, wstats

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        img = self.transform(Image.open(r["image_path"]).convert("RGB"))
        w = torch.from_numpy(weather_vector(r, self.wstats)) if self.wstats else torch.zeros(0)
        return img, w, torch.tensor([r["friction_factor"]], dtype=torch.float32)


def balanced_weights(recs, bins=10):
    """Sample weights that flatten the friction distribution (paper used weighted sampling)."""
    f = np.array([r["friction_factor"] for r in recs])
    idx = np.minimum((f * bins).astype(int), bins - 1)
    counts = np.bincount(idx, minlength=bins).astype(float)
    return (1.0 / np.maximum(counts[idx], 1)).tolist()

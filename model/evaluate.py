"""Score a saved checkpoint on the held-out test stations (same split as train.py).

  python evaluate.py --data <folder with raw/> --ckpt runs/wcamnet_w.pth --out runs/wcamnet_w_metrics.json
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import FrictionDataset, load_records, split_by_station
from train import evaluate, transforms
from wcamnet import WCamNet


def level(f):
    return "icy" if f < 0.30 else "slippery" if f < 0.55 else "good"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(a.ckpt, map_location=device, weights_only=False)
    use_w = bool(ck.get("n_weather"))
    net = WCamNet(n_weather=ck.get("n_weather", 0)).to(device)
    net.load_state_dict(ck["state_dict"], strict=False)

    recs = load_records(a.data)
    split = split_by_station(recs)
    _, te_tf = transforms(ck["img_size"])
    out = {"ckpt": a.ckpt, "img_size": ck["img_size"], "weather": use_w,
           "records": {k: len(v) for k, v in split.items()},
           "stations": len({r["weather_station"] for r in recs})}
    mean_f = float(np.mean([r["friction_factor"] for r in split["train"]]))
    for name in ("val", "test"):
        dl = DataLoader(FrictionDataset(split[name], te_tf, ck.get("weather_stats")), 16, num_workers=a.workers)
        m = evaluate(net, dl, device, use_w)
        # level agreement needs per-sample predictions
        net.eval(); preds = []
        with torch.no_grad():
            for img, w, _ in dl:
                preds.append(net(img.to(device), w.to(device) if use_w else None).float().cpu())
        p = torch.cat(preds).numpy().ravel()
        y = np.array([r["friction_factor"] for r in split[name]])
        m["level_agreement"] = float(np.mean([level(a_) == level(b_) for a_, b_ in zip(p, y)]))
        m["baseline_predict_mean_mae"] = float(np.mean(np.abs(y - mean_f)))
        m["baseline_predict_mean_level_agreement"] = float(np.mean([level(mean_f) == level(t) for t in y]))
        out[name] = m
    print(json.dumps(out, indent=2))
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()

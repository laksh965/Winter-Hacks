"""Train WCamNet / WCamNet-W on collector data. Made for a free Kaggle or Colab GPU.

Example (Kaggle):
  python train.py --data /kaggle/input/slipsense-data --out /kaggle/working \
      --epochs 15 --img 448            # image only
  python train.py ... --weather        # + weather fusion

Writes <out>/<name>.pth (best val MAE) and <out>/<name>_metrics.json.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, WeightedRandomSampler

from data import (DEFAULT_WEATHER_KEYS, FrictionDataset, balanced_weights,
                  load_records, split_by_station, weather_stats)
from wcamnet import IMG_MEAN, IMG_STD, WCamNet


def transforms(size):
    train = T.Compose([
        T.RandomHorizontalFlip(),
        T.ColorJitter(0.05, 0.05, 0.05, 0.05),
        T.RandomRotation((-45, 45)),
        T.Resize((size, size)),
        T.RandomCrop((size, size), padding=64 * size // 602),
        T.ToTensor(), T.Normalize(IMG_MEAN, IMG_STD)])
    test = T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(IMG_MEAN, IMG_STD)])
    return train, test


@torch.no_grad()
def evaluate(net, loader, device, use_w):
    net.eval()
    preds, labels = [], []
    for img, w, y in loader:
        img, w = img.to(device), w.to(device)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            p = net(img, w if use_w else None)
        preds.append(p.float().cpu()); labels.append(y)
    if not preds:
        return {"mae": None, "rmse": None, "n": 0}
    p, y = torch.cat(preds).numpy().ravel(), torch.cat(labels).numpy().ravel()
    err = np.abs(p - y)
    return {"mae": float(err.mean()), "rmse": float(np.sqrt((err ** 2).mean())), "n": int(len(y))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing raw/labels and raw/images")
    ap.add_argument("--out", default=".")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--img", type=int, default=448, help="multiple of 14; paper used 602")
    ap.add_argument("--weather", action="store_true", help="enable weather fusion")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    assert a.img % 14 == 0, "--img must be a multiple of 14"
    torch.manual_seed(1)
    name = a.name or ("wcamnet_w" if a.weather else "wcamnet") + f"_{int(time.time())}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    recs = load_records(a.data)
    split = split_by_station(recs)
    print({k: len(v) for k, v in split.items()}, "records;",
          len({r["weather_station"] for r in recs}), "stations")

    wstats = weather_stats(split["train"], DEFAULT_WEATHER_KEYS) if a.weather else None
    n_w = 2 * len(DEFAULT_WEATHER_KEYS) if a.weather else 0

    tr_tf, te_tf = transforms(a.img)
    tr = FrictionDataset(split["train"], tr_tf, wstats)
    sampler = WeightedRandomSampler(balanced_weights(split["train"]), len(tr), replacement=True)
    tr_dl = DataLoader(tr, a.bs, sampler=sampler, num_workers=a.workers, pin_memory=True)
    va_dl = DataLoader(FrictionDataset(split["val"], te_tf, wstats), a.bs, num_workers=a.workers)
    te_dl = DataLoader(FrictionDataset(split["test"], te_tf, wstats), a.bs, num_workers=a.workers)

    net = WCamNet(n_weather=n_w).to(device)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=5)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.MSELoss()

    ckpt_path = os.path.join(a.out, name + ".pth")
    best = float("inf")
    for ep in range(1, a.epochs + 1):
        net.train(); t0, tot, n = time.time(), 0.0, 0
        for i, (img, w, y) in enumerate(tr_dl):
            img, w, y = img.to(device), w.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                p = net(img, w if a.weather else None)
            loss = loss_fn(p.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            sched.step(ep - 1 + i / len(tr_dl))
            tot += loss.item() * len(y); n += len(y)
        val = evaluate(net, va_dl, device, a.weather)
        print(f"epoch {ep}: train_mse={tot / max(n, 1):.4f} val_mae={val['mae']} "
              f"val_rmse={val['rmse']} ({time.time() - t0:.0f}s)")
        if val["mae"] is not None and val["mae"] < best:
            best = val["mae"]
            torch.save({
                "state_dict": {k: v for k, v in net.state_dict().items() if not k.startswith("dinov2.")},
                "n_weather": n_w, "weather_stats": wstats, "img_size": a.img,
            }, ckpt_path)
            print("  saved", ckpt_path)

    # Test the best checkpoint.
    ck = torch.load(ckpt_path, map_location=device)
    net.load_state_dict(ck["state_dict"], strict=False)
    test = evaluate(net, te_dl, device, a.weather)
    mean_f = float(np.mean([r["friction_factor"] for r in split["train"]]))
    naive = float(np.mean([abs(r["friction_factor"] - mean_f) for r in split["test"]])) if split["test"] else None
    metrics = {"name": name, "best_val_mae": best, "test": test,
               "baseline_predict_mean_test_mae": naive, "args": vars(a)}
    print(json.dumps(metrics, indent=2))
    with open(os.path.join(a.out, name + "_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

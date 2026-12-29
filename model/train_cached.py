"""CPU-friendly WCamNet training: run the frozen DINOv2 backbone once per image, then train.

train.py runs the frozen ViT-B/14 on every image in every epoch, which is fine on a GPU
but takes hours on a laptop CPU. This script caches the backbone's patch tokens for each
image (and its mirror image), then trains the trainable parts (HD CNN branch, SE blocks,
weather MLP, head) on top. The result is the same WCamNet model and the same checkpoint
format as train.py, so inference/predictor.py loads it unchanged.

  python train_cached.py --data <folder with raw/> --out runs --img 224 --epochs 15 --weather
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image

from data import DEFAULT_WEATHER_KEYS, balanced_weights, load_records, split_by_station, weather_stats, weather_vector
from wcamnet import IMG_MEAN, IMG_STD, WCamNet


def load_images(recs, size):
    tf = T.Compose([T.Resize((size, size)), T.PILToTensor()])
    out = torch.empty((len(recs), 3, size, size), dtype=torch.uint8)
    keep = []
    for i, r in enumerate(recs):
        try:
            out[len(keep)] = tf(Image.open(r["image_path"]).convert("RGB"))
            keep.append(r)
        except Exception as e:  # truncated download etc.
            print("skip", r["image_path"], e)
    return out[:len(keep)], keep


def normalize(u8):
    x = u8.float() / 255.0
    m = torch.tensor(IMG_MEAN).view(1, 3, 1, 1); s = torch.tensor(IMG_STD).view(1, 3, 1, 1)
    return (x - m) / s


@torch.no_grad()
def cache_tokens(net, imgs, bs=16):
    toks = []
    for i in range(0, len(imgs), bs):
        x = normalize(imgs[i:i + bs])
        toks.append(net.dinov2.forward_features(x)["x_norm_patchtokens"].half())
        if (i // bs) % 10 == 0:
            print(f"  backbone {i + len(x)}/{len(imgs)}", flush=True)
    return torch.cat(toks)


def head_forward(net, x, tok, w):
    """WCamNet.forward with precomputed DINOv2 tokens."""
    hd = net.hd_branch(x)
    bs, side = x.size(0), x.size(-1) // 14
    tok = tok.float().transpose(1, 2).reshape(bs, net.embed_dim, side, side)
    feats = net.se2(net.se1(torch.cat((hd, tok), 1)))
    feats = torch.flatten(net.avgpool(feats), 1)
    if net.n_weather:
        feats = torch.cat((feats, net.weather_mlp(w)), 1)
    return torch.sigmoid(net.linear(feats))


class Split:
    def __init__(self, net, recs, size, wstats):
        imgs, self.recs = load_images(recs, size)
        print(f"  caching {len(self.recs)} images (+ mirrored)", flush=True)
        self.imgs = imgs
        self.tok = cache_tokens(net, imgs)
        self.tok_flip = cache_tokens(net, imgs.flip(-1))
        self.y = torch.tensor([[r["friction_factor"]] for r in self.recs], dtype=torch.float32)
        self.w = (torch.from_numpy(np.stack([weather_vector(r, wstats) for r in self.recs]))
                  if wstats else torch.zeros(len(self.recs), 0))

    def batch(self, idx, flip=None):
        x, tok = self.imgs[idx], self.tok[idx]
        if flip is not None and flip.any():
            x = x.clone(); tok = tok.clone()
            x[flip] = x[flip].flip(-1); tok[flip] = self.tok_flip[idx][flip]
        return normalize(x), tok, self.w[idx], self.y[idx]


@torch.no_grad()
def evaluate(net, sp, use_w, bs=32):
    net.eval()
    if not len(sp.recs):
        return {"mae": None, "rmse": None, "n": 0}, []
    preds = []
    for i in range(0, len(sp.recs), bs):
        idx = torch.arange(i, min(i + bs, len(sp.recs)))
        x, tok, w, _ = sp.batch(idx)
        preds.append(head_forward(net, x, tok, w if use_w else None))
    p = torch.cat(preds).numpy().ravel(); y = sp.y.numpy().ravel()
    err = np.abs(p - y)
    return {"mae": float(err.mean()), "rmse": float(np.sqrt((err ** 2).mean())), "n": int(len(y))}, p.tolist()


def level(f):
    return "icy" if f < 0.30 else "slippery" if f < 0.55 else "good"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--name", default=None)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--img", type=int, default=224)
    ap.add_argument("--weather", action="store_true")
    a = ap.parse_args()
    assert a.img % 14 == 0
    torch.manual_seed(1); np.random.seed(1)
    torch.set_num_threads(os.cpu_count() or 4)
    name = a.name or ("wcamnet_w" if a.weather else "wcamnet")
    os.makedirs(a.out, exist_ok=True)

    recs = load_records(a.data)
    split = split_by_station(recs)
    print({k: len(v) for k, v in split.items()}, "records;", len({r["weather_station"] for r in recs}), "stations", flush=True)
    wstats = weather_stats(split["train"], DEFAULT_WEATHER_KEYS) if a.weather else None
    n_w = 2 * len(DEFAULT_WEATHER_KEYS) if a.weather else 0

    net = WCamNet(n_weather=n_w)
    t0 = time.time()
    sp = {k: Split(net, v, a.img, wstats) for k, v in split.items()}
    print(f"cached backbone features in {time.time() - t0:.0f}s", flush=True)

    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.MSELoss()
    tr = sp["train"]
    weights = torch.tensor(balanced_weights(tr.recs), dtype=torch.double)
    ckpt_path = os.path.join(a.out, name + ".pth")
    best, history = float("inf"), []
    for ep in range(1, a.epochs + 1):
        net.train(); t1, tot = time.time(), 0.0
        order = torch.multinomial(weights, len(tr.recs), replacement=True)
        for i in range(0, len(order), a.bs):
            idx = order[i:i + a.bs]
            x, tok, w, y = tr.batch(idx, flip=torch.rand(len(idx)) < 0.5)
            x = x + 0.05 * torch.randn(len(idx), 3, 1, 1)  # light colour jitter
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(head_forward(net, x, tok, w if a.weather else None), y)
            loss.backward(); opt.step()
            tot += loss.item() * len(idx)
        sched.step()
        val, _ = evaluate(net, sp["val"], a.weather)
        history.append({"epoch": ep, "train_mse": tot / len(order), **{"val_" + k: v for k, v in val.items()}})
        print(f"epoch {ep}: train_mse={tot / len(order):.4f} val_mae={val['mae']:.4f} ({time.time() - t1:.0f}s)", flush=True)
        if val["mae"] is not None and val["mae"] < best:
            best = val["mae"]
            torch.save({"state_dict": {k: v for k, v in net.state_dict().items() if not k.startswith("dinov2.")},
                        "n_weather": n_w, "weather_stats": wstats, "img_size": a.img}, ckpt_path)
            print("  saved", ckpt_path, flush=True)

    ck = torch.load(ckpt_path, weights_only=False)
    net.load_state_dict(ck["state_dict"], strict=False)
    test, preds = evaluate(net, sp["test"], a.weather)
    y = sp["test"].y.numpy().ravel()
    mean_f = float(np.mean([r["friction_factor"] for r in split["train"]]))
    naive = float(np.mean(np.abs(y - mean_f))) if len(y) else None
    agree = float(np.mean([level(p) == level(t) for p, t in zip(preds, y)])) if len(y) else None
    naive_agree = float(np.mean([level(mean_f) == level(t) for t in y])) if len(y) else None
    metrics = {"name": name, "best_val_mae": best, "test": test, "test_level_agreement": agree,
               "baseline_predict_mean_test_mae": naive, "baseline_predict_mean_level_agreement": naive_agree,
               "train_mean_friction": mean_f,
               "records": {k: len(v.recs) for k, v in sp.items()},
               "stations": len({r["weather_station"] for r in recs}),
               "history": history, "args": vars(a)}
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=2))
    with open(os.path.join(a.out, name + "_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()

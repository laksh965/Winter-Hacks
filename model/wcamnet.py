"""WCamNet (Ojala & Alamikkotervo, 2024), adapted for SlipSense.

Changes from github.com/ojalar/wcamnet (MIT):
  * optional weather fusion head (n_weather > 0), the paper's stated future work
  * works for any square input size that is a multiple of 14 (602 in the paper,
    448 is ~2x cheaper on CPU)
  * device-agnostic (no hard-coded cuda)
"""
import os

import torch
import torch.nn as nn
from torchvision.ops import SqueezeExcitation

# Image normalisation used by the original repo (training-set statistics).
IMG_MEAN = (0.40560082, 0.41092141, 0.38840549)
IMG_STD = (0.22153167, 0.22203481, 0.22527725)


class SEBlock(nn.Module):
    """Standard residual squeeze-and-excitation block."""

    def __init__(self, in_features, out_features, squeeze, downsample=True):
        super().__init__()
        stride = 2 if downsample else 1
        if in_features != out_features or downsample:
            self.ds = nn.Sequential(
                nn.Conv2d(in_features, out_features, 1, stride=stride),
                nn.BatchNorm2d(out_features))
        else:
            self.ds = None
        self.rb = nn.Sequential(
            nn.Conv2d(in_features, out_features, 3, stride=stride, padding=1),
            nn.BatchNorm2d(out_features),
            nn.ReLU(),
            nn.Conv2d(out_features, out_features, 3, padding=1),
            nn.BatchNorm2d(out_features))
        # NB: the original applies SE with in_features channels to an
        # out_features tensor; that only works when they are equal (1024 here).
        self.se = SqueezeExcitation(out_features, out_features // squeeze)
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x if self.ds is None else self.ds(x)
        x = self.se(self.rb(x))
        return self.relu(x + identity)


class WCamNet(nn.Module):
    def __init__(self, n_weather=0, squeeze=8, fc2=1024, fc3=1024,
                 backbone="dinov2_vitb14", load_backbone=True):
        super().__init__()
        self.n_weather = n_weather
        # DINOV2_REPO: path to a local copy of the dinov2 hub repo (used in the
        # Lambda container, where there is no internet access to GitHub at runtime).
        local = os.environ.get("DINOV2_REPO")
        kw = {"source": "local"} if local else {}
        self.dinov2 = torch.hub.load(local or "facebookresearch/dinov2", backbone,
                                     pretrained=load_backbone, **kw)
        for p in self.dinov2.parameters():
            p.requires_grad = False
        self.embed_dim = self.dinov2.embed_dim  # 768 for ViT-B

        f1, f2, f3 = 64, 128, 256
        self.hd_branch = nn.Sequential(
            nn.Conv2d(3, f1, 7, padding=3, stride=2), nn.BatchNorm2d(f1), nn.ReLU(),
            nn.Conv2d(f1, f2, 3, padding=1), nn.BatchNorm2d(f2), nn.ReLU(),
            nn.Conv2d(f2, f3, 3, padding=1), nn.BatchNorm2d(f3), nn.ReLU(),
            nn.MaxPool2d(7, stride=7))
        self.se1 = SEBlock(f3 + self.embed_dim, fc2, squeeze)
        self.se2 = SEBlock(fc2, fc3, squeeze)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        head_in = fc3
        if n_weather:
            self.weather_mlp = nn.Sequential(
                nn.Linear(n_weather, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
            head_in += 64
        self.linear = nn.Linear(head_in, 1)

    def train(self, mode=True):
        super().train(mode)
        self.dinov2.eval()  # frozen backbone always in eval mode
        return self

    def forward(self, x, weather=None):
        hd = self.hd_branch(x)
        bs, side = x.size(0), x.size(-1) // 14
        with torch.no_grad():
            tok = self.dinov2.forward_features(x)["x_norm_patchtokens"]
        tok = tok.transpose(1, 2).reshape(bs, self.embed_dim, side, side)
        feats = torch.cat((hd, tok.to(hd.dtype)), 1)
        feats = self.se2(self.se1(feats))
        feats = torch.flatten(self.avgpool(feats), 1)
        if self.n_weather:
            feats = torch.cat((feats, self.weather_mlp(weather)), 1)
        return torch.sigmoid(self.linear(feats))

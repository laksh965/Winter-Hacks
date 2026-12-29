"""Load a trained SlipSense checkpoint and predict friction for one image."""
import io

import torch
import torchvision.transforms as T
from PIL import Image

from data import weather_vector
from wcamnet import IMG_MEAN, IMG_STD, WCamNet


class Predictor:
    def __init__(self, ckpt_path, device="cpu"):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        self.wstats = ck.get("weather_stats")
        self.size = ck.get("img_size", 602)
        self.net = WCamNet(n_weather=ck.get("n_weather", 0))
        self.net.load_state_dict(ck["state_dict"], strict=False)
        self.net.eval().to(device)
        self.device = device
        self.tf = T.Compose([T.Resize((self.size, self.size)), T.ToTensor(),
                             T.Normalize(IMG_MEAN, IMG_STD)])

    @torch.no_grad()
    def predict(self, image_bytes, sensors=None):
        img = self.tf(Image.open(io.BytesIO(image_bytes)).convert("RGB")).unsqueeze(0)
        w = None
        if self.wstats:
            w = torch.from_numpy(weather_vector(sensors or {}, self.wstats)).unsqueeze(0).to(self.device)
        return float(self.net(img.to(self.device), w)[0, 0])


def level(f):
    """Simple driver-facing category from friction factor (0 = ice, 1 = dry)."""
    if f < 0.30:
        return "icy"
    if f < 0.55:
        return "slippery"
    return "good"

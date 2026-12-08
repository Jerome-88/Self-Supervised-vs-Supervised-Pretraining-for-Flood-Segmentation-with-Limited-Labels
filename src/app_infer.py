import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .config import ROOT, THRESHOLD
from .data import letterbox, normalize, resize_long
from .models import DinoSeg

WARNING_NIGHT = "Kondisi gelap terdeteksi, akurasi model diperkirakan lebih rendah"


class FloodPredictor:
    def __init__(self, spec_path, device=None):
        self.spec = json.loads(Path(spec_path).read_text())
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(ROOT / self.spec["checkpoint"], map_location="cpu", weights_only=False)
        if self.spec["model"] == "dinov2-s":
            self.net = DinoSeg(ck["hp"].get("decoder", "sedang"))
        else:
            import segmentation_models_pytorch as smp
            self.net = smp.Unet("resnet18", encoder_weights=None, in_channels=3, classes=1)
        self.net.load_state_dict(ck["model"])
        self.net.to(self.device).eval()
        self.attn_model = None

    @torch.no_grad()
    def predict(self, img_rgb):
        H, W = img_rgb.shape[:2]
        small = resize_long(img_rgb)
        lb, valid, (y0, x0, h, w) = letterbox(small)
        x = normalize(lb)[None].to(self.device)
        p = torch.sigmoid(self.net(x).float())[0, 0].cpu().numpy()
        p = p[y0:y0 + h, x0:x0 + w]
        mask = p >= THRESHOLD
        eps = 1e-7
        q = np.clip(p, eps, 1 - eps)
        brightness = float(cv2.cvtColor(small, cv2.COLOR_RGB2HSV)[..., 2].mean())
        dark = brightness < self.spec["dark_threshold"]
        out = {
            "mask": cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool),
            "probability": cv2.resize(p, (W, H), interpolation=cv2.INTER_LINEAR),
            "flood_percent": float(mask.mean() * 100),
            "confidence": float(np.maximum(p, 1 - p).mean()),
            "uncertainty_map": cv2.resize(-(q * np.log(q) + (1 - q) * np.log(1 - q)), (W, H), interpolation=cv2.INTER_LINEAR),
            "brightness": brightness,
            "is_dark": dark,
            "warning": f"{WARNING_NIGHT} (IoU uji malam {self.spec['iou_night']:.2f} vs siang {self.spec['iou_day']:.2f})" if dark else "",
        }
        if self.spec["model"] == "dinov2-s":
            out["attention_map"] = self.attention(x, (y0, x0, h, w), (W, H))
        return out

    @torch.no_grad()
    def attention(self, x, box, size):
        from transformers import Dinov2Model
        if self.attn_model is None:
            self.attn_model = Dinov2Model.from_pretrained("facebook/dinov2-small", attn_implementation="eager").to(self.device).eval()
        g = 322 // 14
        xi = torch.nn.functional.interpolate(x, size=(322, 322), mode="bilinear", align_corners=False)
        att = self.attn_model(pixel_values=xi, output_attentions=True).attentions[-1][0, :, 0, 1:]
        a = att.mean(0).reshape(g, g).cpu().numpy()
        a = cv2.resize(a, (320, 320), interpolation=cv2.INTER_LINEAR)
        y0, x0, h, w = box
        a = a[y0:y0 + h, x0:x0 + w]
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        return cv2.resize(a, size, interpolation=cv2.INTER_LINEAR)

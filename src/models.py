from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CKPT, DINO_SIZE, IMG_SIZE


def byol_encoder_path(fold):
    return CKPT / f"byol-r18_f{fold}.pt"


class DinoSeg(nn.Module):
    def __init__(self, decoder="sedang"):
        super().__init__()
        from transformers import Dinov2Model
        self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-small")
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        if decoder == "kecil":
            self.decoder = nn.Conv2d(384, 1, 1)
        else:
            self.decoder = nn.Sequential(
                nn.Conv2d(384, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True), nn.Conv2d(256, 1, 1)
            )

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, x):
        x = F.interpolate(x, size=(DINO_SIZE, DINO_SIZE), mode="bilinear", align_corners=False)
        with torch.no_grad():
            tokens = self.backbone(pixel_values=x).last_hidden_state[:, 1:]
        g = DINO_SIZE // 14
        return tokens.transpose(1, 2).reshape(x.shape[0], 384, g, g)

    def forward(self, x):
        y = self.decoder(self.features(x))
        y = F.interpolate(y, size=(DINO_SIZE, DINO_SIZE), mode="bilinear", align_corners=False)
        return F.interpolate(y, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False)


def load_byol_encoder(unet, fold):
    sd = torch.load(byol_encoder_path(fold), map_location="cpu")
    enc_keys = set(unet.encoder.state_dict())
    missing = sorted(enc_keys - set(sd))
    unexpected = sorted(set(sd) - enc_keys)
    bad = [k for k in unexpected if not k.startswith("fc.")]
    if missing or bad:
        raise RuntimeError(f"Encoder BYOL tidak termuat penuh. missing={missing} unexpected={bad}")
    nn.Module.load_state_dict(unet.encoder, {k: sd[k] for k in enc_keys}, strict=True)
    return SimpleNamespace(missing_keys=missing, unexpected_keys=unexpected)


def build_model(model, init, fold=0, hp=None):
    hp = hp or {}
    if model == "unet-r18":
        import segmentation_models_pytorch as smp
        net = smp.Unet("resnet18", encoder_weights="imagenet" if init == "imagenet" else None, in_channels=3, classes=1)
        if init == "byol":
            load_byol_encoder(net, fold)
        return net
    if model == "dinov2-s":
        return DinoSeg(hp.get("decoder", "sedang"))
    raise ValueError(model)


def param_groups(net, hp):
    if isinstance(net, DinoSeg):
        return [{"params": net.decoder.parameters(), "lr": hp["lr"]}]
    enc = list(net.encoder.parameters())
    ids = {id(p) for p in enc}
    rest = [p for p in net.parameters() if id(p) not in ids]
    return [{"params": enc, "lr": hp["lr"] * hp["enc_ratio"]}, {"params": rest, "lr": hp["lr"]}]


def count_params(net):
    total = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    return total, trainable

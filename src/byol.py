import copy

import torch
import torch.nn as nn
import torchvision
from PIL import Image
from torch.utils.data import Dataset

from .config import ROOT


class FrameDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(ROOT / self.paths[i]).convert("RGB")
        return self.transform(img)


def resnet18_backbone():
    net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Identity()
    return net


class BYOL(nn.Module):
    def __init__(self):
        super().__init__()
        from lightly.models.modules import BYOLPredictionHead, BYOLProjectionHead
        from lightly.models.utils import deactivate_requires_grad
        self.backbone = resnet18_backbone()
        self.projection_head = BYOLProjectionHead(512, 4096, 256)
        self.prediction_head = BYOLPredictionHead(256, 4096, 256)
        self.backbone_momentum = copy.deepcopy(self.backbone)
        self.projection_head_momentum = copy.deepcopy(self.projection_head)
        deactivate_requires_grad(self.backbone_momentum)
        deactivate_requires_grad(self.projection_head_momentum)

    def forward(self, x):
        y = self.backbone(x).flatten(1)
        return self.prediction_head(self.projection_head(y)), y

    def forward_momentum(self, x):
        y = self.backbone_momentum(x).flatten(1)
        return self.projection_head_momentum(y).detach()

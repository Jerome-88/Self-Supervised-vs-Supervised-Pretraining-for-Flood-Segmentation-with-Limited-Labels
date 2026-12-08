import random
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import IMG_SIZE, MEAN, STD, METADATA, ROOT, SEED


def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


IMG_EXT = {".jpg", ".jpeg", ".png"}
FRAME_PAT = re.compile(r"_(\d+)$")


def index_frames(root):
    """{frame_id: (video_id, frame_idx, path)}; video_id = nama folder, frame_idx = angka di akhir nama file."""
    out = {}
    for f in sorted(Path(root).rglob("*")):
        m = FRAME_PAT.search(f.stem)
        if f.suffix.lower() in IMG_EXT and m:
            vid, idx = f.relative_to(root).parts[0], int(m.group(1))
            fid = f"{vid}_{idx:03d}"
            if fid in out:
                raise RuntimeError(f"frame ganda: {fid} ({out[fid][2]} dan {f})")
            out[fid] = (vid, idx, f)
    return out


def seed_worker(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def load_metadata():
    return pd.read_csv(METADATA, dtype={"video_id": str, "frame_id": str})


def read_rgb(path):
    img = cv2.imread(str(ROOT / path), cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path):
    return (cv2.imread(str(ROOT / path), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8)


def resize_long(img, size=IMG_SIZE, nearest=False):
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = round(h * s), round(w * s)
    interp = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    return cv2.resize(img, (nw, nh), interpolation=interp)


def letterbox(img, size=IMG_SIZE):
    h, w = img.shape[:2]
    y0, x0 = (size - h) // 2, (size - w) // 2
    out = np.zeros((size, size) + img.shape[2:], dtype=img.dtype)
    out[y0:y0 + h, x0:x0 + w] = img
    valid = np.zeros((size, size), dtype=np.uint8)
    valid[y0:y0 + h, x0:x0 + w] = 1
    return out, valid, (y0, x0, h, w)


def normalize(img):
    x = img.astype(np.float32) / 255.0
    x = (x - np.array(MEAN, dtype=np.float32)) / np.array(STD, dtype=np.float32)
    return torch.from_numpy(x.transpose(2, 0, 1))


def selected_frames(meta, fold, split, frac=1.0):
    m = meta[(meta.source == "parepare") & meta.has_label & ~meta.is_duplicate & (meta[f"split_f{fold}"] == split)]
    if split == "train" and frac < 1.0:
        m = m[m[f"in_10pct_f{fold}"]]
    return m.sort_values(["video_id", "frame_idx"]).reset_index(drop=True)


def kaggle_frames(meta):
    return meta[meta.source == "kaggle290"].reset_index(drop=True)


def augment(img, mask, valid, rng):
    if rng.random() < 0.5:
        img, mask, valid = img[:, ::-1], mask[:, ::-1], valid[:, ::-1]
    if rng.random() < 0.5:
        alpha = 1.0 + rng.uniform(-0.2, 0.2)
        beta = rng.uniform(-0.2, 0.2) * 255
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        angle = rng.uniform(-10, 10)
        scale = 1.0 + rng.uniform(-0.1, 0.1)
        tx, ty = rng.uniform(-0.05, 0.05) * IMG_SIZE, rng.uniform(-0.05, 0.05) * IMG_SIZE
        M = cv2.getRotationMatrix2D((IMG_SIZE / 2, IMG_SIZE / 2), angle, scale)
        M[:, 2] += (tx, ty)
        warp = lambda a, f: cv2.warpAffine(np.ascontiguousarray(a), M, (IMG_SIZE, IMG_SIZE), flags=f,
                                           borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        img = warp(img, cv2.INTER_LINEAR)
        mask = warp(mask, cv2.INTER_NEAREST)
        valid = warp(valid, cv2.INTER_NEAREST)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask), np.ascontiguousarray(valid)


class FloodDataset(Dataset):
    """Frame 320 (sisi panjang) dimuat sekali ke RAM, letterbox saat diambil."""

    def __init__(self, frames, train=False, seed=SEED):
        self.frames = frames.reset_index(drop=True)
        self.train = train
        self.rng = random.Random(seed)
        self.images = [read_rgb(p) for p in self.frames.path_image]
        self.masks = [read_mask(p) for p in self.frames.path_mask]

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, i):
        img, valid, _ = letterbox(self.images[i])
        mask, _, _ = letterbox(self.masks[i])
        if self.train:
            img, mask, valid = augment(img, mask, valid, self.rng)
        return normalize(img), torch.from_numpy(mask).float()[None], torch.from_numpy(valid).float()[None]

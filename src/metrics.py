import json
import time

import numpy as np
import torch

from .config import THRESHOLD, SEED
from .data import letterbox, read_rgb, read_mask

ECE_BINS = 15
ECE_PIXELS = 1_000_000


def video_scores(tp, fp, fn):
    iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else np.nan
    dice = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else np.nan
    prec = tp / (tp + fp) if tp + fp > 0 else np.nan
    rec = tp / (tp + fn) if tp + fn > 0 else np.nan
    return iou, dice, prec, rec


def ece_score(probs, labels, n_bins=ECE_BINS):
    conf = np.maximum(probs, 1 - probs)
    correct = ((probs >= THRESHOLD) == labels.astype(bool)).astype(np.float64)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        sel = idx == b
        if sel.any():
            ece += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(ece)


def sampled_ece(probs, labels, seed=SEED):
    if len(probs) == 0:
        return np.nan
    rng = np.random.default_rng(seed)
    if len(probs) > ECE_PIXELS:
        sel = rng.choice(len(probs), ECE_PIXELS, replace=False)
        probs, labels = probs[sel], labels[sel]
    return ece_score(probs.astype(np.float64), labels)


def load_lb(row):
    img, valid, _ = letterbox(read_rgb(row.path_image))
    mask, _, _ = letterbox(read_mask(row.path_mask))
    return img, mask, valid


def evaluate(predictor, frames, with_ece=True, batch=16, keep_frame_iou=False):
    """predictor(list_of_images_uint8_320, list_of_valid) -> np.ndarray (N,320,320) probabilitas.

    TP/FP/FN dijumlah per video (piksel valid saja), lalu metrik dirata-rata antar video.
    """
    counts = {}
    day = {}
    probs_all, labels_all, isday_all = [], [], []
    frame_iou = []
    rows = list(frames.itertuples())
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        data = [load_lb(r) for r in chunk]
        probs = predictor([d[0] for d in data], [d[2] for d in data])
        for r, (img, mask, valid), p in zip(chunk, data, probs):
            v = valid.astype(bool)
            pred = p[v] >= THRESHOLD
            gt = mask[v].astype(bool)
            tp = int(np.sum(pred & gt)); fp = int(np.sum(pred & ~gt)); fn = int(np.sum(~pred & gt))
            c = counts.setdefault(r.video_id, [0, 0, 0])
            c[0] += tp; c[1] += fp; c[2] += fn
            day[r.video_id] = r.day_night
            if keep_frame_iou:
                frame_iou.append((r.frame_id, r.video_id, tp / (tp + fp + fn) if tp + fp + fn else np.nan))
            if with_ece:
                probs_all.append(p[v].astype(np.float16))
                labels_all.append(gt)
                isday_all.append(np.full(v.sum(), r.day_night == "day"))

    per_video = {vid: video_scores(*c) for vid, c in counts.items()}
    excluded = [vid for vid, s in per_video.items() if np.isnan(s[0])]
    arr = np.array([s for s in per_video.values()], dtype=np.float64)
    out = {
        "iou": np.nanmean(arr[:, 0]),
        "dice": np.nanmean(arr[:, 1]),
        "precision": np.nanmean(arr[:, 2]),
        "recall": np.nanmean(arr[:, 3]),
        "iou_per_video": json.dumps({vid: (None if np.isnan(s[0]) else round(float(s[0]), 5)) for vid, s in per_video.items()}),
        "excluded_videos": json.dumps(excluded),
    }
    d_iou = [s[0] for vid, s in per_video.items() if day[vid] == "day" and not np.isnan(s[0])]
    n_iou = [s[0] for vid, s in per_video.items() if day[vid] == "night" and not np.isnan(s[0])]
    out["iou_day"] = np.mean(d_iou) if d_iou else np.nan
    out["iou_night"] = np.mean(n_iou) if n_iou else np.nan
    if with_ece:
        P = np.concatenate(probs_all); L = np.concatenate(labels_all); D = np.concatenate(isday_all)
        out["ece"] = sampled_ece(P, L)
        out["ece_day"] = sampled_ece(P[D], L[D])
        out["ece_night"] = sampled_ece(P[~D], L[~D])
    if keep_frame_iou:
        out["frame_iou"] = frame_iou
    return out


def torch_predictor(model, device="cuda"):
    from .data import normalize

    @torch.no_grad()
    def predict(images, valids):
        model.eval()
        x = torch.stack([normalize(im) for im in images]).to(device)
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        return torch.sigmoid(logits.float())[:, 0].cpu().numpy()

    return predict


@torch.no_grad()
def infer_ms(model, frames, device="cuda", n=100, warmup=10):
    from .data import normalize
    model.eval()
    rows = list(frames.itertuples())[:n]
    xs = [normalize(load_lb(r)[0])[None].to(device) for r in rows]
    for i in range(warmup):
        with torch.autocast("cuda", dtype=torch.float16):
            model(xs[i % len(xs)])
    torch.cuda.synchronize()
    times = []
    for x in xs:
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.float16):
            model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.mean(times))

import time

import cv2
import numpy as np
from joblib import Parallel, delayed
from skimage.feature import local_binary_pattern
from skimage.segmentation import slic

from .config import PROCESSED
from .data import letterbox, read_mask, read_rgb

RF_CACHE = PROCESSED / "rf_features"
N_FEAT = 23


def superpixels(img, valid, n_segments):
    return slic(img, n_segments=n_segments, compactness=10, mask=valid.astype(bool), start_label=1, channel_axis=-1)


def sp_features(img, valid, seg):
    lab_ids = seg.ravel()
    n = lab_ids.max() + 1
    cnt = np.bincount(lab_ids, minlength=n).astype(np.float64)
    cnt_safe = np.maximum(cnt, 1)

    def mean_std(ch):
        ch = ch.ravel().astype(np.float64)
        m = np.bincount(lab_ids, ch, n) / cnt_safe
        m2 = np.bincount(lab_ids, ch ** 2, n) / cnt_safe
        return m, np.sqrt(np.maximum(m2 - m ** 2, 0))

    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    cols = []
    for space in (hsv, lab):
        for c in range(3):
            m, s = mean_std(space[..., c])
            cols += [m, s]
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lbp = local_binary_pattern(gray, 8, 1, "uniform").astype(np.int64).ravel()
    hist = np.bincount(lab_ids * 10 + lbp, minlength=n * 10).reshape(n, 10) / cnt_safe[:, None]

    rows = np.nonzero(valid.any(axis=1))[0]
    yy = np.repeat(np.arange(seg.shape[0]), seg.shape[1]).astype(np.float64)
    ynorm = (yy - rows.min()) / max(1, rows.max() - rows.min())
    ypos = np.bincount(lab_ids, ynorm, n) / cnt_safe

    X = np.column_stack(cols + [hist, ypos]).astype(np.float32)
    ids = np.nonzero(cnt > 0)[0]
    ids = ids[ids > 0]
    return X[ids], ids


def frame_features(path_image, path_mask, n_segments):
    img, valid, _ = letterbox(read_rgb(path_image))
    mask, _, _ = letterbox(read_mask(path_mask))
    seg = superpixels(img, valid, n_segments)
    X, ids = sp_features(img, valid, seg)
    flood = np.bincount(seg.ravel(), mask.ravel().astype(np.float64), seg.max() + 1)
    cnt = np.bincount(seg.ravel(), minlength=seg.max() + 1)
    y = (flood[ids] / cnt[ids] > 0.5).astype(np.uint8)
    return X, y


def build_features(frames, n_segments, cache_name=None, n_jobs=6):
    path = RF_CACHE / f"{cache_name}_n{n_segments}.npz" if cache_name else None
    if path is not None and path.exists():
        d = np.load(path, allow_pickle=True)
        return d["X"], d["y"], d["frame_id"]
    out = Parallel(n_jobs=n_jobs)(delayed(frame_features)(r.path_image, r.path_mask, n_segments)
                                  for r in frames.itertuples())
    X = np.concatenate([o[0] for o in out])
    y = np.concatenate([o[1] for o in out])
    fid = np.concatenate([np.full(len(o[1]), f, dtype=object) for o, f in zip(out, frames.frame_id)])
    if path is not None:
        RF_CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(path, X=X, y=y, frame_id=fid)
    return X, y, fid


def rf_predict_one(clf, img, valid, n_segments):
    seg = superpixels(img, valid, n_segments)
    X, ids = sp_features(img, valid, seg)
    pos = list(clf.classes_).index(1)
    p_sp = np.zeros(seg.max() + 1, dtype=np.float32)
    p_sp[ids] = clf.predict_proba(X)[:, pos]
    p = p_sp[seg]
    p[valid == 0] = 0
    return p


def rf_predictor(clf, n_segments):
    def predict(images, valids):
        return np.stack([rf_predict_one(clf, im, v, n_segments) for im, v in zip(images, valids)])
    return predict


def rf_infer_ms(clf, n_segments, frames, n=100):
    rows = list(frames.itertuples())[:n]
    data = [letterbox(read_rgb(r.path_image))[:2] for r in rows]
    times = []
    for img, valid in data:
        t = time.perf_counter()
        rf_predict_one(clf, img, valid, n_segments)
        times.append((time.perf_counter() - t) * 1000)
    return float(np.mean(times))


def make_rf(p):
    from sklearn.ensemble import RandomForestClassifier
    from .config import SEED
    return RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                  min_samples_leaf=p["min_samples_leaf"], class_weight="balanced",
                                  random_state=SEED, n_jobs=-1)

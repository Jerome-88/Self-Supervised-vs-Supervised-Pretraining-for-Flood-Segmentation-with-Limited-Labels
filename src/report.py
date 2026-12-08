import json
from datetime import datetime

import numpy as np
import pandas as pd

from .config import RESULTS_CSV, SEED

COLUMNS = [
    "run_id", "model", "init", "fold", "label_frac", "seed", "test_set",
    "iou", "dice", "precision", "recall", "iou_day", "iou_night", "ece", "ece_day", "ece_night",
    "iou_per_video", "excluded_videos", "best_step", "best_val_iou", "train_minutes",
    "params_total", "params_trainable", "infer_ms", "checkpoint_path", "config_path", "date", "notes",
]


def load_results(path=RESULTS_CSV):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame(columns=COLUMNS)


def has_result(run_id, test_set, path=RESULTS_CSV):
    r = load_results(path)
    return bool(((r.run_id == run_id) & (r.test_set == test_set) & r.iou.notna()).any())


def append_result(row, path=RESULTS_CSV):
    row = {k: row.get(k, np.nan) for k in COLUMNS}
    row["date"] = row["date"] if isinstance(row["date"], str) else datetime.now().strftime("%Y-%m-%d %H:%M")
    r = load_results(path)
    r = pd.concat([r, pd.DataFrame([row])], ignore_index=True)
    r.to_csv(path, index=False)


def latest(results, test_set, seed=SEED):
    """Baris terakhir per run (run yang diulang karena bug tetap tercatat, yang dipakai yang terbaru)."""
    r = results[(results.test_set == test_set) & results.iou.notna()]
    if seed is not None:
        r = r[r.seed == seed]
    return r.groupby("run_id", as_index=False).tail(1).copy()


def mean_std(df, cols, by):
    g = df.groupby(by)[cols]
    m, s = g.mean(), g.std(ddof=1)
    out = m.copy().astype(object)
    for c in cols:
        out[c] = [f"{a:.3f} ± {b:.3f}" for a, b in zip(m[c], s[c])]
    return out


def per_video(df):
    rows = []
    for r in df.itertuples():
        for vid, v in json.loads(r.iou_per_video).items():
            rows.append({"model": r.model, "init": r.init, "label_frac": r.label_frac, "fold": r.fold,
                         "video_id": vid, "iou": v})
    return pd.DataFrame(rows)


def wins(df, a, b, frac):
    """Jumlah video test (dari 21) di mana model a lebih tinggi dari model b."""
    pv = per_video(df)
    pv = pv[pv.label_frac == frac]
    pv["key"] = pv.model + "_" + pv["init"]
    t = pv.pivot_table(index="video_id", columns="key", values="iou")
    t = t[[a, b]].dropna()
    return int((t[a] > t[b]).sum()), len(t)

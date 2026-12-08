"""S1: E1 tanpa early stopping, checkpoint terakhir (langkah 8000) yang dievaluasi."""
import json
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from .config import CKPT, CONFIGS, CURVES, FOLDS, MAX_STEPS, MODELS, RESULTS, ROOT, SEED, run_id
from .data import kaggle_frames, load_metadata, selected_frames
from .metrics import evaluate, torch_predictor
from .models import build_model
from .report import COLUMNS
from .train import train_run

S1_CKPT = CKPT / "s1"
S1_CURVES = CURVES / "s1"
S1_CSV = RESULTS / "results_s1.csv"
S1_COLUMNS = COLUMNS + ["e1_run_id", "eval_step", "val_iou_eval", "n_train_frames"]
for d in [S1_CKPT, S1_CURVES]:
    d.mkdir(parents=True, exist_ok=True)


def s1_id(model, init, fold, frac, seed=SEED):
    return run_id(model, init, fold, frac, seed) + "_s1"


def load_s1():
    return pd.read_csv(S1_CSV) if S1_CSV.exists() else pd.DataFrame(columns=S1_COLUMNS)


def has_s1(rid, test_set):
    r = load_s1()
    return bool(((r.run_id == rid) & (r.test_set == test_set) & r.iou.notna()).any())


def append_s1(row):
    row = {k: row.get(k, np.nan) for k in S1_COLUMNS}
    row["date"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    pd.concat([load_s1(), pd.DataFrame([row])], ignore_index=True).to_csv(S1_CSV, index=False)


def load_last(model, init, fold, rid, device="cuda"):
    ck = torch.load(S1_CKPT / f"{rid}_last.pt", map_location="cpu", weights_only=False)
    net = build_model(model, init, fold, ck["hp"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval(), ck


def run_s1(mid, fold, frac, hp, seed=SEED, notes="", rerun_reason=""):
    model, init = MODELS[mid]
    rid = s1_id(model, init, fold, frac, seed)
    if rerun_reason:
        for f in [S1_CKPT / f"{rid}_last.pt", S1_CKPT / f"{rid}_best.pt"]:
            f.unlink(missing_ok=True)
        notes = f"diulang: {rerun_reason}" + (f"; {notes}" if notes else "")
    elif has_s1(rid, "parepare"):
        print(rid, "sudah ada di results_s1.csv")
        return None
    meta = load_metadata()
    n_train = len(selected_frames(meta, fold, "train", frac))
    cfg_path = CONFIGS / f"{rid}.json"
    cfg_path.write_text(json.dumps({"run_id": rid, "e1_run_id": run_id(model, init, fold, frac, seed), "model": model,
                                    "init": init, "fold": fold, "label_frac": frac, "seed": seed, "max_steps": MAX_STEPS,
                                    "early_stop": False, "eval_checkpoint": "last", "n_train_frames": n_train,
                                    "hparams": hp}, indent=1))
    print(f"=== {rid} ({n_train} frame train) ===")
    base = {"run_id": rid, "e1_run_id": run_id(model, init, fold, frac, seed), "model": model, "init": init,
            "fold": fold, "label_frac": frac, "seed": seed, "n_train_frames": n_train,
            "config_path": cfg_path.relative_to(ROOT).as_posix()}
    try:
        r = train_run(model, init, fold, frac, hp, MAX_STEPS, name=rid, seed=seed, early_stop=False,
                      ckpt_dir=S1_CKPT, curve_dir=S1_CURVES)
    except Exception as e:
        append_s1({**base, "test_set": "parepare", "notes": f"gagal: {type(e).__name__}: {e}"[:300]})
        raise
    assert r["last_step"] == MAX_STEPS, r["last_step"]

    net, ck = load_last(model, init, fold, rid)
    res = evaluate(torch_predictor(net), selected_frames(meta, fold, "test"))
    note = ["checkpoint terakhir; infer_ms tidak diukur ulang (arsitektur sama dengan E1)"] + ([notes] if notes else [])
    res.update({**base, "test_set": "parepare", "eval_step": ck["state"]["step"],
                "val_iou_eval": float(r["curve"].val_iou.iloc[-1]),
                "best_step": r["best_step"], "best_val_iou": r["best_val_iou"], "train_minutes": r["train_minutes"],
                "params_total": r["params_total"], "params_trainable": r["params_trainable"],
                "checkpoint_path": (S1_CKPT / f"{rid}_last.pt").relative_to(ROOT).as_posix(), "notes": "; ".join(note)})
    append_s1(res)
    print(f"{rid}: test IoU {res['iou']:.4f}  val IoU langkah {MAX_STEPS} {res['val_iou_eval']:.4f}  ({r['train_minutes']:.1f} mnt)")
    return res


def kaggle_s1(mid, fold):
    model, init = MODELS[mid]
    rid = s1_id(model, init, fold, 1.0)
    if has_s1(rid, "kaggle290"):
        print(rid, "kaggle290 sudah ada"); return None
    src = load_s1()
    src = src[(src.run_id == rid) & (src.test_set == "parepare") & src.iou.notna()].iloc[-1]
    net, _ = load_last(model, init, fold, rid)
    res = evaluate(torch_predictor(net), kaggle_frames(load_metadata()))
    keep = ["run_id", "e1_run_id", "model", "init", "fold", "label_frac", "seed", "n_train_frames", "eval_step",
            "val_iou_eval", "best_step", "best_val_iou", "train_minutes", "params_total", "params_trainable",
            "checkpoint_path", "config_path"]
    res.update({k: src[k] for k in keep})
    res.update({"test_set": "kaggle290", "iou_day": np.nan, "iou_night": np.nan, "ece_day": np.nan, "ece_night": np.nan,
                "notes": "checkpoint terakhir"})
    append_s1(res)
    print(f"{rid}: Kaggle IoU {res['iou']:.4f}")
    return res


def classify(d):
    """Aturan interpretasi S1 (dikunci sebelum run pertama). d = selisih per fold, std ddof=1."""
    d = np.asarray(d, dtype=float)
    m, s = d.mean(), d.std(ddof=1)
    if (d > 0).all() and m > s:
        return "lebih baik"
    if (d < 0).all() and abs(m) > s:
        return "lebih buruk"
    return "tidak konklusif"

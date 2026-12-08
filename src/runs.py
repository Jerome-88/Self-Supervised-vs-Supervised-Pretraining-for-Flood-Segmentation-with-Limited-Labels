import json

from .config import CKPT, CONFIGS, MAX_STEPS, MODELS, ROOT, SEED, run_id
from .data import load_metadata, selected_frames
from .metrics import evaluate, infer_ms, torch_predictor
from .report import append_result, has_result
from .train import load_best, train_run

CONVERGE_LIMIT = 7200


def run_final(mid, fold, frac, hp, seed=SEED, max_steps=MAX_STEPS, notes="", rerun_reason=""):
    """rerun_reason diisi hanya kalau run diulang karena bug (PRD 12.2); baris lama tetap ada di results.csv."""
    model, init = MODELS[mid]
    rid = run_id(model, init, fold, frac, seed)
    if rerun_reason:
        for f in [CKPT / f"{rid}_last.pt", CKPT / f"{rid}_best.pt"]:
            f.unlink(missing_ok=True)
        notes = f"diulang: {rerun_reason}" + (f"; {notes}" if notes else "")
    elif has_result(rid, "parepare"):
        print(rid, "sudah ada di results.csv")
        return None
    cfg_path = CONFIGS / f"{rid}.json"
    cfg_path.write_text(json.dumps({"run_id": rid, "model": model, "init": init, "fold": fold, "label_frac": frac,
                                    "seed": seed, "max_steps": max_steps, "hparams": hp}, indent=1))
    print(f"=== {rid} ===")
    try:
        r = train_run(model, init, fold, frac, hp, max_steps, name=rid, seed=seed)
    except Exception as e:
        append_result({"run_id": rid, "model": model, "init": init, "fold": fold, "label_frac": frac, "seed": seed,
                       "test_set": "parepare", "config_path": cfg_path.relative_to(ROOT).as_posix(),
                       "notes": f"gagal: {type(e).__name__}: {e}"[:300]})
        raise

    meta = load_metadata()
    te = selected_frames(meta, fold, "test")
    net, _ = load_best(model, init, fold, rid)
    res = evaluate(torch_predictor(net), te)
    note = [notes] if notes else []
    if r["best_step"] > CONVERGE_LIMIT:
        note.append(f"belum konvergen: best_step {r['best_step']} > {CONVERGE_LIMIT}")
    res.update({"run_id": rid, "model": model, "init": init, "fold": fold, "label_frac": frac, "seed": seed,
                "test_set": "parepare", "best_step": r["best_step"], "best_val_iou": r["best_val_iou"],
                "train_minutes": r["train_minutes"], "params_total": r["params_total"],
                "params_trainable": r["params_trainable"], "infer_ms": infer_ms(net, te),
                "checkpoint_path": (CKPT / f"{rid}_best.pt").relative_to(ROOT).as_posix(),
                "config_path": cfg_path.relative_to(ROOT).as_posix(), "notes": "; ".join(note)})
    append_result(res)
    print(f"{rid}: test IoU {res['iou']:.4f}  best_step {r['best_step']}  ({r['train_minutes']:.1f} mnt)")
    return res

import json
from datetime import datetime

import optuna
import pandas as pd

from .config import DEFAULT_HP, HPARAMS_FINAL, MODELS, SEED, TUNING, TUNING_CSV

N_TRIALS = 15
STORAGE = f"sqlite:///{(TUNING / 'optuna.db').as_posix()}"


def get_study(model_id, pruner=True):
    return optuna.create_study(
        study_name=model_id, storage=STORAGE, direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1000) if pruner else optuna.pruners.NopPruner(),
    )


def remaining(study):
    done = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    return max(0, N_TRIALS - len(done))


def export_tuning():
    rows = []
    for model_id in MODELS:
        try:
            study = optuna.load_study(study_name=model_id, storage=STORAGE)
        except KeyError:
            continue
        best = study.best_trial.number if any(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials) else None
        for t in study.trials:
            if t.state not in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED):
                continue
            val = t.value if t.value is not None else max(t.intermediate_values.values(), default=None)
            rows.append({"model": model_id, "trial": t.number, "params": json.dumps(t.params), "best_val_iou": val,
                         "best_step": t.user_attrs.get("best_step"), "state": t.state.name.lower(),
                         "duration_min": round((t.datetime_complete - t.datetime_start).total_seconds() / 60, 2),
                         "is_final": int(t.number == best)})
    df = pd.DataFrame(rows)
    df.to_csv(TUNING_CSV, index=False)
    return df


def final_params(model_id, params):
    if model_id == "ML1":
        p = dict(params)
        p["max_depth"] = None if p.pop("max_depth_none", False) else p.get("max_depth")
        return p
    hp = dict(DEFAULT_HP)
    hp.update(params)
    if model_id == "M4":
        hp["enc_ratio"] = 1.0
    return hp


def lock_final(force=False):
    if HPARAMS_FINAL.exists() and not force:
        raise RuntimeError("Hyperparameter sudah dikunci; tidak boleh diubah setelah 8 Des 09.00 (PRD 12.2).")
    df = export_tuning()
    final = {r.model: final_params(r.model, json.loads(r.params)) for r in df[df.is_final == 1].itertuples()}
    missing = [m for m in MODELS if m not in final]
    if missing:
        raise RuntimeError(f"Belum ada percobaan final untuk {missing}")
    final["locked_at"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    HPARAMS_FINAL.write_text(json.dumps(final, indent=1))
    return final


def load_final():
    return json.loads(HPARAMS_FINAL.read_text())

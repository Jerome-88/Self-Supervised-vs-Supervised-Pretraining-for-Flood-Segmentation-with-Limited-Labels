import math
import random
import time

import numpy as np

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import BATCH, CKPT, CURVES, PATIENCE, SEED, VAL_EVERY, WARMUP
from .data import FloodDataset, load_metadata, seed_everything, selected_frames
from .metrics import evaluate, torch_predictor
from .models import build_model, count_params, param_groups


def dice_bce(logits, target, valid, w):
    logits = logits.float()
    p = torch.sigmoid(logits)
    inter = (p * target * valid).sum()
    denom = (p * valid).sum() + (target * valid).sum()
    dice = 1 - (2 * inter + 1) / (denom + 1)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum().clamp_min(1)
    return w * dice + (1 - w) * bce


def lr_lambda(max_steps, warmup=WARMUP):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(1, max_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    return f


def infinite(loader):
    while True:
        for b in loader:
            yield b


def train_run(model, init, fold, frac, hp, max_steps, name=None, trial=None, save=True,
              early_stop=True, device="cuda", verbose=True, seed=SEED, ckpt_dir=CKPT, curve_dir=CURVES):
    seed_everything(seed)
    meta = load_metadata()
    tr = selected_frames(meta, fold, "train", frac)
    va = selected_frames(meta, fold, "val")

    g = torch.Generator()
    g.manual_seed(seed)
    loader = DataLoader(FloodDataset(tr, train=True, seed=seed), batch_size=BATCH, shuffle=True, drop_last=True,
                        num_workers=0, generator=g)
    net = build_model(model, init, fold, hp).to(device)
    opt = torch.optim.AdamW(param_groups(net, hp), weight_decay=hp["wd"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(max_steps))
    scaler = torch.amp.GradScaler("cuda")

    state = {"step": 0, "best_iou": -1.0, "best_step": 0, "bad": 0, "elapsed": 0.0, "curve": [], "done": False}
    last_path = ckpt_dir / f"{name}_last.pt" if name else None
    best_path = ckpt_dir / f"{name}_best.pt" if name else None
    curve_path = curve_dir / f"{name}.csv" if name else None

    if save and last_path.exists():
        ck = torch.load(last_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        state = ck["state"]
        torch.set_rng_state(ck["rng_torch"])
        random.setstate(ck["rng_py"]); np.random.set_state(ck["rng_np"])
        loader.dataset.rng.setstate(ck["rng_aug"])
        g.set_state(ck["rng_loader"])
        if verbose:
            print(f"lanjut dari langkah {state['step']}" + (" (sudah selesai)" if state["done"] else ""))

    def save_last():
        torch.save({"model": net.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": state, "rng_torch": torch.get_rng_state(),
                    "rng_py": random.getstate(), "rng_np": np.random.get_state(),
                    "rng_aug": loader.dataset.rng.getstate(), "rng_loader": g.get_state(),
                    "hp": hp}, last_path)
        pd.DataFrame(state["curve"]).to_csv(curve_path, index=False)

    it = infinite(loader)
    t0 = time.time() - state["elapsed"]
    run_loss, n_loss = 0.0, 0
    while not state["done"] and state["step"] < max_steps:
        net.train()
        x, y, v = (t.to(device, non_blocking=True) for t in next(it))
        with torch.autocast("cuda", dtype=torch.float16):
            logits = net(x)
        loss = dice_bce(logits, y, v, hp["dice_w"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        state["step"] += 1
        run_loss += loss.item(); n_loss += 1

        if state["step"] % VAL_EVERY == 0:
            val_iou = evaluate(torch_predictor(net, device), va, with_ece=False)["iou"]
            lr_now = opt.param_groups[-1]["lr"]
            state["curve"].append({"step": state["step"], "train_loss": run_loss / n_loss, "val_iou": val_iou, "lr": lr_now})
            run_loss, n_loss = 0.0, 0
            if val_iou > state["best_iou"]:
                state["best_iou"], state["best_step"], state["bad"] = val_iou, state["step"], 0
                if save:
                    torch.save({"model": net.state_dict(), "hp": hp, "step": state["step"], "val_iou": val_iou}, best_path)
            else:
                state["bad"] += 1
            state["elapsed"] = time.time() - t0
            if verbose:
                print(f"step {state['step']:5d}  loss {state['curve'][-1]['train_loss']:.4f}  val_iou {val_iou:.4f}  "
                      f"best {state['best_iou']:.4f}@{state['best_step']}")
            if early_stop and state["bad"] >= PATIENCE:
                state["done"] = True
            if save:
                save_last()
            if trial is not None:
                import optuna
                trial.set_user_attr("best_step", state["best_step"])
                trial.set_user_attr("duration_min", state["elapsed"] / 60)
                trial.report(state["best_iou"], state["step"])
                if trial.should_prune():
                    raise optuna.TrialPruned()

    state["done"] = True
    state["elapsed"] = time.time() - t0
    if save:
        save_last()
    total, trainable = count_params(net)
    return {
        "best_val_iou": state["best_iou"], "best_step": state["best_step"], "last_step": state["step"],
        "train_minutes": state["elapsed"] / 60, "curve": pd.DataFrame(state["curve"]),
        "params_total": total, "params_trainable": trainable,
        "best_ckpt": best_path, "curve_path": curve_path,
    }


def load_best(model, init, fold, name, device="cuda"):
    ck = torch.load(CKPT / f"{name}_best.pt", map_location="cpu", weights_only=False)
    net = build_model(model, init, fold, ck["hp"])
    net.load_state_dict(ck["model"])
    return net.to(device).eval(), ck

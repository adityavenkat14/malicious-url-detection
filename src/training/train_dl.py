"""Training loop for URLNet-family models (Model A baseline, Model B proposed)."""
from __future__ import annotations

import csv
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.urlnet import build_urlnet, count_parameters
from src.preprocessing.tokenization import URLNetVocab
from src.training.torch_data import (Collate, EncodedURLDataset, SortishBatchSampler, length_sorted_order,
                                     to_device)
from src.utils.common import get_device, get_logger, save_json, set_seed
from src.utils.progress import fmt_duration, logging_with_bars, progress


def class_weights(labels: np.ndarray, mode: str | None) -> torch.Tensor | None:
    if not mode or mode == "none":
        return None
    counts = np.bincount(labels, minlength=2).astype(float)
    w = len(labels) / (2.0 * np.maximum(counts, 1))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def predict_loader(model, loader, device, loss_fn=None) -> tuple[np.ndarray, float]:
    model.eval()
    probs, total_loss, n = [], 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        logits = model(batch)
        if loss_fn is not None and (batch["labels"] >= 0).all():
            total_loss += float(loss_fn(logits, batch["labels"])) * len(logits)
            n += len(logits)
        probs.append(torch.softmax(logits, 1)[:, 1].float().cpu().numpy())
    return (np.concatenate(probs) if probs else np.array([])), (total_loss / n if n else float("nan"))


def _collate(cfg: dict) -> Collate:
    tok = cfg["tokenizer"]
    return Collate(tok["max_len_chars"], tok["max_len_words"], tok["max_len_subwords"],
                   fixed_length=not cfg["model"].get("masked_pooling", True))


def make_train_loader(enc, labels, cfg: dict, seed: int) -> DataLoader:
    tr = cfg["train"]
    ds = EncodedURLDataset(enc, labels)
    if tr.get("length_bucketing", True) and cfg["model"].get("masked_pooling", True):
        sampler = SortishBatchSampler([len(e[0]) for e in enc], tr["batch_size"], seed)
        return DataLoader(ds, batch_sampler=sampler, collate_fn=_collate(cfg), num_workers=0)
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=tr["batch_size"], shuffle=True, collate_fn=_collate(cfg), generator=g, num_workers=0)


def predict_encodings(model, enc, labels, cfg: dict, device, loss_fn=None) -> tuple[np.ndarray, float]:
    """Predict in length-sorted order (fast), return probabilities in the ORIGINAL order."""
    order = length_sorted_order(enc)
    lab = None if labels is None else np.asarray(labels)[order]
    loader = DataLoader(EncodedURLDataset([enc[i] for i in order], lab), batch_size=cfg["train"].get("eval_batch_size", 512),
                        shuffle=False, collate_fn=_collate(cfg), num_workers=0)
    p_sorted, loss = predict_loader(model, loader, device, loss_fn)
    probs = np.empty_like(p_sorted)
    probs[order] = p_sorted
    return probs, loss


def train_urlnet(cfg: dict, splits: dict[str, pd.DataFrame], run_dir: Path, ckpt_dir: Path, seed: int,
                 run_id: str) -> dict:
    """Train on splits['train'], early-stop on splits['val']; return run info and predictions."""
    log = get_logger(f"train.{run_id}", run_dir / "train.log")
    set_seed(seed, deterministic=True)
    torch.set_num_threads(cfg["train"].get("num_threads") or torch.get_num_threads())
    device = get_device(cfg["train"].get("device", "auto"))
    log.info("run=%s device=%s threads=%d model=%s", run_id, device, torch.get_num_threads(), cfg["model"])

    t0 = time.time()
    vocab = URLNetVocab(**cfg["tokenizer"]).fit(splits["train"]["url"])
    enc = {k: vocab.encode_many(v["url"]) for k, v in splits.items()}
    log.info("vocab: %d chars, %d words (min_word_freq=%d) | encoding took %.1fs", vocab.n_chars, vocab.n_words,
             vocab.min_word_freq, time.time() - t0)

    model = build_urlnet(cfg["model"], vocab.n_chars, vocab.n_words).to(device)
    params = count_parameters(model)
    log.info("parameters: %s", params)
    y_tr = splits["train"]["label"].to_numpy()
    w = class_weights(y_tr, cfg["train"].get("class_weight"))
    loss_fn = nn.CrossEntropyLoss(weight=None if w is None else w.to(device))
    eval_loss_fn = nn.CrossEntropyLoss()  # unweighted loss for model selection / curves
    tr = cfg["train"]
    opt = torch.optim.Adam(model.parameters(), lr=tr["lr"], weight_decay=tr.get("weight_decay", 0.0))
    sched_cfg = tr.get("lr_scheduler") or {}
    sched = (torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=sched_cfg.get("factor", 0.5),
                                                        patience=sched_cfg.get("patience", 0))
             if sched_cfg.get("type") == "plateau" else None)

    train_loader = make_train_loader(enc["train"], y_tr, cfg, seed=seed)
    y_val = splits["val"]["label"].to_numpy()
    steps_per_epoch = math.ceil(len(y_tr) / tr["batch_size"])
    max_steps = tr.get("max_steps_per_epoch") or steps_per_epoch

    hist_path = run_dir / "history.csv"
    step_path = run_dir / "train_steps.csv"
    with open(hist_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_seconds"])
    with open(step_path, "w", newline="") as f:
        csv.writer(f).writerow(["global_step", "epoch", "loss", "acc"])

    best_val, best_epoch, bad_epochs, gstep = float("inf"), -1, 0, 0
    ckpt_path = ckpt_dir / "model.pt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    show_bars = tr.get("progress_bar", "auto")  # auto = bars only on an interactive terminal
    n_steps = min(steps_per_epoch, max_steps)
    patience = tr.get("early_stopping_patience", 2)
    log.info("training: up to %d epochs x %d steps (batch %d), early-stopping patience %d", tr["epochs"], n_steps,
             tr["batch_size"], patience)
    epoch = 0
    with logging_with_bars([log], show_bars):
        for epoch in range(1, tr["epochs"] + 1):
            model.train()
            te = time.time()
            tot_loss, tot_correct, tot_n = 0.0, 0, 0
            bar = progress(total=n_steps, desc=f"epoch {epoch}/{tr['epochs']}", enabled=show_bars, unit="batch")
            for i, batch in enumerate(train_loader):
                if i >= max_steps:
                    break
                batch = to_device(batch, device)
                logits = model(batch)
                loss = loss_fn(logits, batch["labels"])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if tr.get("max_grad_norm"):
                    nn.utils.clip_grad_norm_(model.parameters(), tr["max_grad_norm"])
                opt.step()
                gstep += 1
                n = len(logits)
                loss_v = loss.item()
                acc = float((logits.argmax(1) == batch["labels"]).float().mean())
                tot_loss += loss_v * n
                tot_correct += acc * n
                tot_n += n
                bar.update(1)
                if gstep % 10 == 0:
                    bar.set_postfix(loss=f"{tot_loss / tot_n:.4f}", acc=f"{tot_correct / tot_n:.4f}", refresh=False)
                if gstep % tr.get("log_every", 50) == 0:
                    with open(step_path, "a", newline="") as f:
                        csv.writer(f).writerow([gstep, epoch, round(loss_v, 6), round(acc, 4)])
                    el = time.time() - te
                    log.info("epoch %d/%d step %d/%d loss %.4f acc %.4f (%.0f samples/s, epoch ETA %s)", epoch,
                             tr["epochs"], i + 1, n_steps, loss_v, acc, tot_n / max(el, 1e-6),
                             fmt_duration(el / (i + 1) * (n_steps - i - 1)))
            bar.close()
            log.info("epoch %d/%d: training pass done, running validation on %d URLs ...", epoch, tr["epochs"], len(y_val))
            p_val, val_loss = predict_encodings(model, enc["val"], y_val, cfg, device, eval_loss_fn)
            val_acc = float(((p_val >= 0.5).astype(int) == y_val).mean())
            lr_now = opt.param_groups[0]["lr"]
            ep_sec = time.time() - te
            with open(hist_path, "a", newline="") as f:
                csv.writer(f).writerow([epoch, tot_loss / tot_n, tot_correct / tot_n, val_loss, val_acc, lr_now, round(ep_sec, 1)])
            left = tr["epochs"] - epoch
            log.info("epoch %d/%d done in %s | train_loss %.4f | val_loss %.4f val_acc %.4f | lr %.2e | "
                     "<= %d epoch(s) left (~%s at this pace; early stopping may end sooner)", epoch, tr["epochs"],
                     fmt_duration(ep_sec), tot_loss / tot_n, val_loss, val_acc, lr_now, left, fmt_duration(left * ep_sec))
            if val_loss < best_val - tr.get("early_stopping_min_delta", 0.0):
                best_val, best_epoch, bad_epochs = val_loss, epoch, 0
                torch.save({"model_type": "urlnet", "model_cfg": cfg["model"], "tokenizer_cfg": cfg["tokenizer"],
                            "vocab": vocab.to_dict(), "state_dict": model.state_dict(),
                            "meta": {"run_id": run_id, "epoch": epoch, "val_loss": val_loss, "seed": seed}}, ckpt_path)
                log.info("  new best val_loss -> checkpoint saved (%s)", ckpt_path)
            else:
                bad_epochs += 1
                log.info("  no val_loss improvement (best %.4f at epoch %d) - early-stopping counter %d/%d", best_val,
                         best_epoch, bad_epochs, patience)
            if sched is not None:
                sched.step(val_loss)
            if bad_epochs >= patience:
                log.info("early stopping at epoch %d (best epoch %d)", epoch, best_epoch)
                break
    train_seconds = time.time() - t0
    log.info("training finished in %s; reloading best checkpoint (epoch %d) to predict val/test", fmt_duration(train_seconds),
             best_epoch)

    # reload best checkpoint and predict val/test
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state["state_dict"])
    preds = {}
    for name in ("val", "test"):
        if name in splits and len(splits[name]):
            preds[name], _ = predict_encodings(model, enc[name], splits[name]["label"].to_numpy(), cfg, device)
    info = {"run_id": run_id, "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val,
            "epochs_run": epoch, "train_seconds": round(train_seconds, 1), "parameters": params,
            "vocab_sizes": {"chars": vocab.n_chars, "words": vocab.n_words}, "device": str(device),
            "checkpoint": str(ckpt_path), "checkpoint_mb": round(ckpt_path.stat().st_size / 2**20, 3)}
    save_json(info, run_dir / "train_info.json")
    return {"info": info, "preds": preds}

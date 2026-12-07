"""Evaluate one trained run identically for every model type.

Inputs are validation/test predictions produced by the best checkpoint. Thresholds are
selected on VALIDATION only; the internal test split is used only for reporting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import plots
from src.evaluation.metrics import (evaluate_operating_points, roc_tpr_at_fpr, select_operating_points,
                                    threshold_free_metrics, threshold_sweep)
from src.utils.common import get_logger, load_json, save_json, utc_now_iso

MODEL_DISPLAY = {
    "urlnet_baseline": "A: URLNet (original, re-implemented)",
    "urlnet_pwcnn": "B: URLNet + per-word char-CNN (proposed)",
    "random_forest": "C: Random Forest (lexical features)",
}


def save_predictions(run_dir: Path, name: str, df: pd.DataFrame, probs: np.ndarray) -> None:
    out = pd.DataFrame({"id": df["id"].values, "url": df["url"].values, "label": df["label"].values,
                        "prob_malicious": probs})
    out.to_csv(run_dir / f"predictions_{name}.csv.gz", index=False, compression="gzip")


def load_predictions(run_dir: Path, name: str) -> pd.DataFrame | None:
    p = run_dir / f"predictions_{name}.csv.gz"
    return pd.read_csv(p, dtype={"id": str}) if p.exists() else None


def evaluate_run(run_dir: Path, ckpt_dir: Path, meta: dict, eval_cfg: dict, timing: bool = True) -> dict:
    """Compute all metrics/figures for a run whose predictions_{val,test}.csv.gz exist in run_dir."""
    log = get_logger(f"eval.{meta['run_id']}", run_dir / "evaluate.log")
    pv, pt = load_predictions(run_dir, "val"), load_predictions(run_dir, "test")
    yv, sv = pv["label"].to_numpy(), pv["prob_malicious"].to_numpy()
    yt, st = (pt["label"].to_numpy(), pt["prob_malicious"].to_numpy()) if pt is not None else (None, None)

    ops = select_operating_points(yv, sv, eval_cfg)
    op_results = evaluate_operating_points(ops, yv, sv, yt, st, eval_cfg)
    save_json({k: {kk: vv for kk, vv in v.items() if kk in ("threshold", "rule", "target_fpr", "reliable", "warning")}
               | {"selected_on": "validation", "validation_fpr": v["validation"]["fpr"], "validation_tpr": v["validation"]["tpr"]}
               for k, v in op_results.items()}, ckpt_dir / "thresholds.json")

    res = {
        "run_id": meta["run_id"], "model": meta["model"], "model_display": MODEL_DISPLAY.get(meta["model"], meta["model"]),
        "split_name": meta["split_name"], "split_type": meta["split_type"], "seed": meta["seed"],
        "evaluated_at_utc": utc_now_iso(),
        "n": {"val": int(len(yv)), "val_malicious": int(yv.sum()), "val_benign": int((yv == 0).sum()),
              "test": int(len(yt)) if yt is not None else 0,
              "test_malicious": int(yt.sum()) if yt is not None else 0,
              "test_benign": int((yt == 0).sum()) if yt is not None else 0},
        "threshold_free": {"validation": threshold_free_metrics(yv, sv),
                           "test": threshold_free_metrics(yt, st) if yt is not None else {}},
        "test_roc_tpr_at_fpr": {"note": "threshold-free ROC summary as in the URLNet paper; NOT a deployable operating "
                                        "point because it reads thresholds off the test ROC",
                                "values": roc_tpr_at_fpr(yt, st, eval_cfg.get("roc_fpr_levels", [1e-4, 1e-3, 1e-2, 1e-1]))
                                if yt is not None else {}},
        "operating_points": op_results,
    }
    train_info = run_dir / "train_info.json"
    if train_info.exists():
        res["train_info"] = load_json(train_info)

    # inference cost --------------------------------------------------------------------
    if timing and pt is not None:
        from src.inference.predictor import Predictor

        pred = Predictor(ckpt_dir)
        n = min(eval_cfg.get("timing_n_urls", 1000), len(pt))
        sample = pt["url"].sample(n=n, random_state=0).tolist()
        pred.predict_proba_normalized(sample[:50])  # warm-up
        res["inference"] = {**pred.timing(sample, repeats=2, single_n=min(200, n)), "device": "cpu",
                            "parameters": pred.parameter_count(), "checkpoint_mb": pred.size_mb()}

    # figures -----------------------------------------------------------------------------
    fig = run_dir / "figures"
    title = f"{meta['model']} | {meta['split_name']}"
    curves = {"validation": (yv, sv)}
    if yt is not None:
        curves["test"] = (yt, st)
    plots.plot_roc(curves, fig / "roc.png", f"ROC - {title}")
    plots.plot_roc(curves, fig / "roc_linear.png", f"ROC - {title}", log_x=False)
    plots.plot_pr(curves, fig / "pr.png", f"PR - {title}")
    sweeps = {"validation": threshold_sweep(yv, sv)}
    if yt is not None:
        sweeps["test"] = threshold_sweep(yt, st)
        sweeps["test"].to_csv(run_dir / "threshold_sweep_test.csv", index=False)
    sweeps["validation"].to_csv(run_dir / "threshold_sweep_val.csv", index=False)
    plots.plot_threshold_curves(sweeps, {k: v for k, v in ops.items() if k != "default_0.5"}, fig / "threshold_fpr_tpr.png",
                                f"Threshold vs FPR/TPR - {title}")
    for op_name in ("default_0.5", "val_fpr_0.01", "val_fpr_0.001"):
        if op_name in op_results and "test" in op_results[op_name]:
            r = op_results[op_name]
            plots.plot_confusion(r["test"], f"{title}\ntest @ {op_name} (thr={r['threshold']:.4f})",
                                 fig / f"confusion_test_{op_name}.png")
    hist = run_dir / "history.csv"
    if hist.exists():
        plots.plot_loss_curves(hist, fig / "loss_curves.png", f"Loss - {title}")

    save_json(res, run_dir / "metrics.json")
    t = res["threshold_free"]["test"]
    op1 = op_results.get("val_fpr_0.01", {}).get("test", {})
    log.info("%s | test ROC-AUC %.5f PR-AUC %.5f | @val-FPR1%%: test TPR %.4f FPR %.5f", meta["run_id"],
             t.get("roc_auc", float("nan")), t.get("pr_auc", float("nan")), op1.get("tpr", float("nan")),
             op1.get("fpr", float("nan")))
    return res

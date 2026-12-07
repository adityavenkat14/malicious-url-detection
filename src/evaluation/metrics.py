"""Metrics, confidence intervals and validation-based threshold selection.

Convention: score = P(malicious); a URL is predicted malicious when ``score >= threshold``.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def confusion_counts(y_true, scores, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    return {"tp": int(((pred == 1) & (y == 1)).sum()), "fp": int(((pred == 1) & (y == 0)).sum()),
            "tn": int(((pred == 0) & (y == 0)).sum()), "fn": int(((pred == 0) & (y == 1)).sum())}


def _div(a: float, b: float) -> float:
    return float(a) / float(b) if b else float("nan")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, centre - half), min(1.0, centre + half))


def metrics_from_counts(c: dict) -> dict:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    n = tp + fp + tn + fn
    prec = _div(tp, tp + fp)
    rec = _div(tp, tp + fn)
    f1 = _div(2 * prec * rec, prec + rec) if not (math.isnan(prec) or math.isnan(rec)) else float("nan")
    fpr = _div(fp, fp + tn)
    mcc_den = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    out = {**c, "n": n, "accuracy": _div(tp + tn, n), "precision": prec, "recall": rec, "tpr": rec, "f1": f1,
           "fpr": fpr, "tnr": _div(tn, tn + fp), "fnr": _div(fn, fn + tp),
           "balanced_accuracy": (rec + (1 - fpr)) / 2 if not (math.isnan(rec) or math.isnan(fpr)) else float("nan"),
           "mcc": _div(tp * tn - fp * fn, mcc_den)}
    out["fpr_ci95"] = wilson_ci(fp, fp + tn)
    out["tpr_ci95"] = wilson_ci(tp, tp + fn)
    return out


def threshold_free_metrics(y_true, scores) -> dict:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "pr_auc": float("nan"), "note": "only one class present"}
    return {"roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s))}


def threshold_for_target_fpr(y_val, s_val, target_fpr: float) -> float:
    """Lowest threshold whose validation FPR is <= target (i.e. maximum TPR under the FPR budget).

    With N benign validation scores sorted descending, at most k = floor(target * N) benign URLs may score
    >= threshold. The threshold is placed just above the (k+1)-th highest benign score, so ties never
    push the validation FPR over the target.
    """
    y = np.asarray(y_val).astype(int)
    s = np.asarray(s_val, dtype=float)
    neg = np.sort(s[y == 0])[::-1]
    if len(neg) == 0:
        raise ValueError("validation set has no benign samples")
    k = int(math.floor(target_fpr * len(neg) + 1e-9))
    if k >= len(neg):
        return float(np.min(s))
    return float(np.nextafter(neg[k], np.inf))


def threshold_max_f1(y_val, s_val) -> float:
    y = np.asarray(y_val).astype(int)
    s = np.asarray(s_val, dtype=float)
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted = s[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    P = y.sum()
    # only evaluate at positions where the score changes (distinct thresholds)
    last = np.r_[s_sorted[1:] != s_sorted[:-1], True]
    prec = tp / np.maximum(tp + fp, 1)
    rec = tp / max(P, 1)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)
    f1 = np.where(last, f1, -1)
    return float(s_sorted[int(np.argmax(f1))])


def threshold_sweep(y_true, scores, thresholds=None) -> pd.DataFrame:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    if thresholds is None:
        thresholds = np.unique(np.r_[np.linspace(0, 1, 201), np.quantile(s, np.linspace(0, 1, 201))])
    rows = []
    for t in thresholds:
        m = metrics_from_counts(confusion_counts(y, s, t))
        rows.append({"threshold": float(t), **{k: m[k] for k in ("tp", "fp", "tn", "fn", "tpr", "fpr", "precision",
                                                                  "recall", "f1", "accuracy")}})
    return pd.DataFrame(rows)


def roc_tpr_at_fpr(y_true, scores, fpr_levels) -> dict:
    """Threshold-free ROC summary (as reported in the URLNet paper). NOT a deployable operating point."""
    y = np.asarray(y_true).astype(int)
    if len(np.unique(y)) < 2:
        return {}
    fpr, tpr, _ = roc_curve(y, np.asarray(scores, dtype=float))
    return {str(l): float(tpr[np.searchsorted(fpr, l, side="right") - 1]) for l in fpr_levels}


def select_operating_points(y_val, s_val, eval_cfg: dict) -> dict:
    """Thresholds chosen ONLY from validation data."""
    n_neg = int((np.asarray(y_val) == 0).sum())
    min_fp = eval_cfg.get("min_expected_false_positives", 10)
    ops = {"default_0.5": {"threshold": 0.5, "rule": "fixed 0.5 (softmax/argmax default)", "reliable": True}}
    ops["val_max_f1"] = {"threshold": threshold_max_f1(y_val, s_val), "rule": "maximise F1 on validation", "reliable": True}
    for target in eval_cfg.get("target_fprs", [0.01, 0.001]):
        expected_fp = n_neg * target
        reliable = expected_fp >= min_fp
        name = f"val_fpr_{target:g}"
        ops[name] = {"threshold": threshold_for_target_fpr(y_val, s_val, target), "target_fpr": target,
                     "rule": f"max validation TPR subject to validation FPR <= {target:g}",
                     "reliable": bool(reliable), "validation_benign": n_neg, "expected_fp_at_target": expected_fp}
        if not reliable:
            ops[name]["warning"] = (f"Only {n_neg} benign validation URLs: FPR={target:g} corresponds to "
                                    f"{expected_fp:.1f} false positives (< {min_fp}); estimate too noisy.")
    return ops


def evaluate_operating_points(ops: dict, y_val, s_val, y_test, s_test, eval_cfg: dict) -> dict:
    min_tpr = eval_cfg.get("low_detection_warning_tpr", 0.5)
    out = {}
    for name, op in ops.items():
        t = op["threshold"]
        val_m = metrics_from_counts(confusion_counts(y_val, s_val, t))
        entry = {**op, "validation": val_m}
        if y_test is not None and len(y_test):
            test_m = metrics_from_counts(confusion_counts(y_test, s_test, t))
            entry["test"] = test_m
            if not math.isnan(test_m["tpr"]) and test_m["tpr"] < min_tpr:
                entry["low_detection_warning"] = (f"test TPR {test_m['tpr']:.3f} < {min_tpr}: low FPR is achieved by "
                                                  "flagging few URLs; not a useful operating point.")
        out[name] = entry
    return out

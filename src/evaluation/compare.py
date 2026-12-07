"""Aggregate every evaluated run into comparison tables, figures and paired significance tests."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.evaluation import plots
from src.evaluation.evaluate_run import MODEL_DISPLAY, load_predictions
from src.utils.common import get_logger, load_json, project_path, save_json, utc_now_iso

log = get_logger("compare", "reports/logs/train.log")
OPS = ["default_0.5", "val_max_f1", "val_fpr_0.01", "val_fpr_0.001"]
OP_FIELDS = ["threshold", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "tpr", "f1", "fpr"]


def collect_runs(runs_root: Path) -> list[dict]:
    out = []
    for p in sorted(runs_root.glob("*/metrics.json")):
        out.append(load_json(p))
    return out


def flat_row(r: dict) -> dict:
    row = {"run_id": r["run_id"], "model": r["model"], "split_type": r["split_type"], "seed": r["seed"],
           "val_roc_auc": r["threshold_free"]["validation"].get("roc_auc"),
           "test_roc_auc": r["threshold_free"]["test"].get("roc_auc"),
           "test_pr_auc": r["threshold_free"]["test"].get("pr_auc"),
           "n_test": r["n"]["test"], "n_test_benign": r["n"]["test_benign"], "n_val_benign": r["n"]["val_benign"]}
    for op in OPS:
        o = r["operating_points"].get(op)
        if not o:
            continue
        row[f"{op}__threshold"] = o["threshold"]
        row[f"{op}__reliable"] = o.get("reliable", True)
        row[f"{op}__val_fpr"] = o["validation"]["fpr"]
        row[f"{op}__val_tpr"] = o["validation"]["tpr"]
        for f in OP_FIELDS[1:]:
            row[f"{op}__test_{f}"] = o.get("test", {}).get(f)
        row[f"{op}__low_detection_warning"] = bool(o.get("low_detection_warning"))
    for lvl, v in r.get("test_roc_tpr_at_fpr", {}).get("values", {}).items():
        row[f"roc_tpr@fpr={lvl}"] = v
    inf = r.get("inference", {})
    ti = r.get("train_info", {})
    row.update({"parameters": inf.get("parameters", {}).get("total", ti.get("parameters", {}).get("total")),
                "checkpoint_mb": inf.get("checkpoint_mb"), "batch_ms_per_url": inf.get("batch_ms_per_url"),
                "single_url_ms": inf.get("single_url_ms"), "train_seconds": ti.get("train_seconds"),
                "best_epoch": ti.get("best_epoch")})
    return row


def _fast_auc(y: np.ndarray, s: np.ndarray) -> float:
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def paired_bootstrap(runs_root: Path, model_a: str, model_b: str, split_type: str, seed: int, n_boot: int,
                     op: str = "val_fpr_0.01") -> dict | None:
    ra, rb = runs_root / f"{model_a}__{split_type}__seed{seed}", runs_root / f"{model_b}__{split_type}__seed{seed}"
    if not ((ra / "metrics.json").exists() and (rb / "metrics.json").exists()):
        return None
    pa, pb = load_predictions(ra, "test"), load_predictions(rb, "test")
    m = pa.merge(pb, on="id", suffixes=("_a", "_b"))
    if len(m) != len(pa) or len(m) != len(pb):
        log.warning("test sets differ for %s vs %s (%s seed %s)", model_a, model_b, split_type, seed)
    y = m["label_a"].to_numpy()
    sa, sb = m["prob_malicious_a"].to_numpy(), m["prob_malicious_b"].to_numpy()
    ta = load_json(ra / "metrics.json")["operating_points"][op]["threshold"]
    tb = load_json(rb / "metrics.json")["operating_points"][op]["threshold"]
    rng = np.random.default_rng(seed)

    def stats(idx):
        yy, a, b = y[idx], sa[idx], sb[idx]
        pos, neg = yy == 1, yy == 0
        return np.array([
            _fast_auc(yy, b) - _fast_auc(yy, a),
            average_precision_score(yy, b) - average_precision_score(yy, a),
            ((b >= tb) & pos).sum() / max(pos.sum(), 1) - ((a >= ta) & pos).sum() / max(pos.sum(), 1),
            ((b >= tb) & neg).sum() / max(neg.sum(), 1) - ((a >= ta) & neg).sum() / max(neg.sum(), 1),
        ])

    point = stats(np.arange(len(y)))
    boots = np.array([stats(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    names = ["roc_auc", "pr_auc", f"tpr@{op}", f"fpr@{op}"]
    out = {"model_a": model_a, "model_b": model_b, "split_type": split_type, "seed": seed, "n_test": int(len(y))}
    for i, nm in enumerate(names):
        lo, hi = np.percentile(boots[:, i], [2.5, 97.5])
        out[f"delta_{nm}"] = float(point[i])
        out[f"delta_{nm}_ci_low"] = float(lo)
        out[f"delta_{nm}_ci_high"] = float(hi)
        out[f"delta_{nm}_ci_excludes_0"] = bool(lo > 0 or hi < 0)
    return out


def _fmt(m, s, digits=4):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "n/a"
    return f"{m:.{digits}f} ± {s:.{digits}f}" if s is not None and not math.isnan(s) else f"{m:.{digits}f}"


def build_comparison(exp: dict) -> pd.DataFrame | None:
    out_root = exp.get("output_root", "")
    runs_root = project_path(f"{out_root}reports/runs")
    tables = project_path(f"{out_root}reports/tables")
    figs = project_path(f"{out_root}reports/figures")
    tables.mkdir(parents=True, exist_ok=True)
    runs = collect_runs(runs_root)
    if not runs:
        log.warning("no evaluated runs found in %s", runs_root)
        return None
    df = pd.DataFrame([flat_row(r) for r in runs])
    df.to_csv(tables / "all_runs.csv", index=False)

    metrics = ["test_roc_auc", "test_pr_auc", "val_fpr_0.01__test_tpr", "val_fpr_0.01__test_fpr",
               "val_fpr_0.01__test_precision", "val_fpr_0.01__test_f1", "val_fpr_0.001__test_tpr", "val_fpr_0.001__test_fpr",
               "default_0.5__test_accuracy", "default_0.5__test_precision", "default_0.5__test_recall", "default_0.5__test_f1",
               "default_0.5__test_fpr", "val_max_f1__test_f1", "val_max_f1__test_fpr", "val_max_f1__test_tpr",
               "parameters", "checkpoint_mb", "batch_ms_per_url", "single_url_ms", "train_seconds"]
    metrics = [m for m in metrics if m in df.columns]
    g = df.groupby(["model", "split_type"])
    summ = g[metrics].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ["n_seeds"] = g.size()
    summ = summ.reset_index()
    summ.to_csv(tables / "comparison_summary.csv", index=False)

    # paired bootstrap tests ---------------------------------------------------------------
    pairs = [("urlnet_baseline", "urlnet_pwcnn"), ("random_forest", "urlnet_baseline"), ("random_forest", "urlnet_pwcnn")]
    boot_rows = []
    for a, b in pairs:
        for st in df["split_type"].unique():
            for seed in sorted(df.loc[(df["split_type"] == st), "seed"].unique()):
                r = paired_bootstrap(runs_root, a, b, st, int(seed), exp["evaluation"].get("bootstrap_resamples", 1000))
                if r:
                    boot_rows.append(r)
    boot = pd.DataFrame(boot_rows)
    if len(boot):
        boot.to_csv(tables / "paired_bootstrap_tests.csv", index=False)

    # figures ----------------------------------------------------------------------------------
    for st in df["split_type"].unique():
        seed = sorted(df.loc[df["split_type"] == st, "seed"].unique())[0]
        curves = {}
        for model in dict.fromkeys(df["model"]):
            p = load_predictions(runs_root / f"{model}__{st}__seed{seed}", "test")
            if p is not None:
                curves[MODEL_DISPLAY.get(model, model)] = (p["label"].to_numpy(), p["prob_malicious"].to_numpy())
        if curves:
            plots.plot_roc(curves, figs / f"roc_{st}_seed{seed}.png", f"Test ROC ({st} split, seed {seed})")
            plots.plot_pr(curves, figs / f"pr_{st}_seed{seed}.png", f"Test precision-recall ({st} split, seed {seed})")
    bar = summ.copy()
    for metric in ("test_roc_auc", "val_fpr_0.01__test_tpr", "test_pr_auc"):
        if f"{metric}_mean" in bar.columns:
            plots.plot_bar_comparison(bar, metric, figs / f"bar_{metric}.png", f"{metric} (mean ± std over seeds)")

    write_markdown(df, summ, boot, tables / "comparison_summary.md")
    save_json({"generated_at_utc": utc_now_iso(), "n_runs": int(len(df))}, tables / "comparison_meta.json")
    log.info("comparison over %d runs written to %s", len(df), tables)
    return summ


def write_markdown(df: pd.DataFrame, summ: pd.DataFrame, boot: pd.DataFrame, path: Path) -> None:
    L = ["# Model comparison (auto-generated from reports/runs/*/metrics.json)", "",
         "All numbers are on the INTERNAL test split of each split type; thresholds were selected on the validation split.",
         "Values are mean ± std over seeds (n_seeds column). Nothing in this file is hand-edited.", ""]
    for st in summ["split_type"].unique():
        s = summ[summ["split_type"] == st]
        L += [f"## Split: {st}", "",
              "| Model | seeds | ROC-AUC | PR-AUC | TPR @ val-FPR 1% | test FPR @ val-FPR 1% | Precision @ val-FPR 1% | F1 @ 0.5 | FPR @ 0.5 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for _, r in s.iterrows():
            L.append(f"| {MODEL_DISPLAY.get(r['model'], r['model'])} | {int(r['n_seeds'])} | "
                     f"{_fmt(r.get('test_roc_auc_mean'), r.get('test_roc_auc_std'))} | "
                     f"{_fmt(r.get('test_pr_auc_mean'), r.get('test_pr_auc_std'))} | "
                     f"{_fmt(r.get('val_fpr_0.01__test_tpr_mean'), r.get('val_fpr_0.01__test_tpr_std'))} | "
                     f"{_fmt(r.get('val_fpr_0.01__test_fpr_mean'), r.get('val_fpr_0.01__test_fpr_std'), 5)} | "
                     f"{_fmt(r.get('val_fpr_0.01__test_precision_mean'), r.get('val_fpr_0.01__test_precision_std'))} | "
                     f"{_fmt(r.get('default_0.5__test_f1_mean'), r.get('default_0.5__test_f1_std'))} | "
                     f"{_fmt(r.get('default_0.5__test_fpr_mean'), r.get('default_0.5__test_fpr_std'), 5)} |")
        L.append("")
        if "val_fpr_0.001__test_tpr_mean" in s.columns:
            rel = df[(df["split_type"] == st)].get("val_fpr_0.001__reliable")
            ok = bool(rel.all()) if rel is not None else False
            L += [f"FPR = 0.1% operating point ({'reliable' if ok else 'NOT reliable - too few benign validation URLs'}):", "",
                  "| Model | TPR @ val-FPR 0.1% | test FPR @ val-FPR 0.1% |", "|---|---|---|"]
            for _, r in s.iterrows():
                L.append(f"| {MODEL_DISPLAY.get(r['model'], r['model'])} | "
                         f"{_fmt(r.get('val_fpr_0.001__test_tpr_mean'), r.get('val_fpr_0.001__test_tpr_std'))} | "
                         f"{_fmt(r.get('val_fpr_0.001__test_fpr_mean'), r.get('val_fpr_0.001__test_fpr_std'), 5)} |")
            L.append("")
    L += ["## Cost", "", "| Model | parameters (trees: nodes) | checkpoint MB | batch ms/URL (CPU) | single-URL ms (CPU) | train s |",
          "|---|---|---|---|---|---|"]
    for m, s in summ.groupby("model"):
        r = s.iloc[0]
        L.append(f"| {MODEL_DISPLAY.get(m, m)} | {r.get('parameters_mean', float('nan')):,.0f} | {_fmt(r.get('checkpoint_mb_mean'), None, 2)} | "
                 f"{_fmt(s['batch_ms_per_url_mean'].mean(), None, 3)} | {_fmt(s['single_url_ms_mean'].mean(), None, 2)} | "
                 f"{_fmt(s['train_seconds_mean'].mean(), None, 0)} |")
    L.append("")
    if len(boot):
        L += ["## Paired bootstrap tests on identical test sets (B − A etc.; 95% percentile CI)", "",
              "| A | B | split | seed | ΔROC-AUC [CI] | ΔPR-AUC [CI] | ΔTPR@val-FPR1% [CI] | ΔFPR@val-FPR1% [CI] |",
              "|---|---|---|---|---|---|---|---|"]
        for _, r in boot.iterrows():
            def c(n, d=4):
                return f"{r[f'delta_{n}']:+.{d}f} [{r[f'delta_{n}_ci_low']:+.{d}f}, {r[f'delta_{n}_ci_high']:+.{d}f}]"
            L.append(f"| {r['model_a']} | {r['model_b']} | {r['split_type']} | {r['seed']} | {c('roc_auc')} | {c('pr_auc')} | "
                     f"{c('tpr@val_fpr_0.01')} | {c('fpr@val_fpr_0.01', 5)} |")
        L.append("")
    path.write_text("\n".join(L), encoding="utf-8")

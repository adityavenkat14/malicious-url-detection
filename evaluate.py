"""Evaluation CLI.

    python evaluate.py runs                 # re-evaluate every run from its saved val/test predictions
    python evaluate.py compare              # rebuild comparison tables/figures only
    python evaluate.py inspect --csv data/external_test/prof.csv          # show columns / label values
    python evaluate.py external --csv data/external_test/prof.csv --url-column url \
           [--label-column label --label-map "1=malicious,0=benign"] [--models urlnet_pwcnn ...]

The external command never trains, tunes or re-selects thresholds: it applies the thresholds stored
in each checkpoint (selected on the internal validation split).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.utils.common import get_logger, load_config, load_json, project_path

log = get_logger("evaluate", "reports/logs/evaluate.log")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["runs", "compare", "inspect", "external"])
    ap.add_argument("--experiment", default="configs/experiment.yaml")
    ap.add_argument("--csv")
    ap.add_argument("--url-column")
    ap.add_argument("--label-column")
    ap.add_argument("--label-map", help='explicit mapping, e.g. "1=malicious,0=benign" or "phishing=malicious,legit=benign"')
    ap.add_argument("--models", nargs="*", help="run_ids, checkpoint dirs, model names (deployed seeds) or 'all'")
    ap.add_argument("--operating-points", nargs="*", default=["val_fpr_0.01", "val_max_f1", "default_0.5", "val_fpr_0.001"])
    ap.add_argument("--out", help="output directory for external evaluation")
    args = ap.parse_args()
    exp = load_config(args.experiment)

    if args.command == "runs":
        from src.evaluation.evaluate_run import evaluate_run

        root = project_path(f"{exp.get('output_root', '')}reports/runs")
        for run_dir in sorted(p for p in root.iterdir() if (p / "run_meta.json").exists()):
            meta = load_json(run_dir / "run_meta.json")
            evaluate_run(run_dir, project_path(f"{exp.get('output_root', '')}models/checkpoints") / meta["run_id"], meta,
                         exp["evaluation"])
        args.command = "compare"
    if args.command == "compare":
        from src.evaluation.compare import build_comparison

        build_comparison(exp)
        return
    if args.command == "inspect":
        from src.inference.external import inspect_csv

        print(json.dumps(inspect_csv(args.csv), indent=2, default=str))
        return

    # external -----------------------------------------------------------------------------
    from src.data.build_dataset import load_processed
    from src.inference.external import AmbiguousLabelsError, inspect_csv, parse_label_map, run_external
    from src.inference.registry import resolve_checkpoints

    if not args.csv:
        ap.error("--csv is required")
    info = inspect_csv(args.csv)
    url_col = args.url_column
    if not url_col:
        if len(info["url_candidates"]) == 1:
            url_col = info["url_candidates"][0]
            log.info("URL column detected: %s", url_col)
        else:
            ap.error(f"Cannot identify the URL column unambiguously (candidates: {info['url_candidates']}, "
                     f"columns: {info['columns']}). Pass --url-column.")
    if not args.label_column and info["label_candidates"]:
        log.warning("Possible label column(s) %s found but --label-column not given: running prediction-only. "
                    "Re-run with --label-column to compute metrics.", info["label_candidates"])
    ckpts = resolve_checkpoints(args.models, exp)
    if not ckpts:
        ap.error("No trained checkpoints found. Train models first (python train.py).")
    data_cfg = load_config(exp["data_config"])
    try:
        ds = load_processed(data_cfg)
    except FileNotFoundError:
        ds = None
    out = args.out or f"reports/external/{Path(args.csv).stem}"
    try:
        summary = run_external(args.csv, url_col, args.label_column, parse_label_map(args.label_map), ckpts,
                               args.operating_points, out, ds)
    except AmbiguousLabelsError as e:
        ap.error(str(e))
    print(json.dumps({k: v for k, v in summary.items() if k != "models"}, indent=2, default=str))
    for rid, m in summary["models"].items():
        op = m["operating_points"].get(args.operating_points[0], {})
        met = op.get("metrics")
        if met:
            print(f"{rid:45s} @{args.operating_points[0]}: TP={met['tp']} FP={met['fp']} TN={met['tn']} FN={met['fn']} "
                  f"acc={met['accuracy']:.4f} prec={met['precision']:.4f} rec={met['recall']:.4f} f1={met['f1']:.4f} "
                  f"fpr={met['fpr']:.5f} | ROC-AUC={m['threshold_free'].get('roc_auc', float('nan')):.4f}")
        else:
            print(f"{rid:45s} predicted malicious: {op.get('predicted_malicious')} (no labels -> no metrics)")
    print(f"\nOutputs: {project_path(out)}")


if __name__ == "__main__":
    main()

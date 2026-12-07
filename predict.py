"""Predict benign/malicious for URLs with trained checkpoints.

    python predict.py --url "http://paypa1-secure-login.example.com/verify"
    python predict.py --csv my_urls.csv --url-column url --out predictions.csv
    python predict.py --url example.com --models urlnet_pwcnn__domain__seed42 --operating-point val_max_f1

DISCLAIMER: a "benign" prediction is NOT a guarantee that a URL is safe. Models make mistakes,
can be evaded, and were trained on limited, partly noisy data (see docs/DATASETS.md).
"""
from __future__ import annotations

import argparse

import pandas as pd

from src.data.sources.csv_import import read_any_csv
from src.inference.predictor import Predictor
from src.inference.registry import resolve_checkpoints
from src.utils.common import load_config, project_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", nargs="*")
    ap.add_argument("--csv")
    ap.add_argument("--url-column", default="url")
    ap.add_argument("--models", nargs="*", help="run_ids / model names / 'all' (default: deployed models)")
    ap.add_argument("--operating-point", default="val_fpr_0.01",
                    help="threshold from validation: val_fpr_0.01 | val_fpr_0.001 | val_max_f1 | default_0.5")
    ap.add_argument("--experiment", default="configs/experiment.yaml")
    ap.add_argument("--out")
    args = ap.parse_args()
    if not args.url and not args.csv:
        ap.error("give --url or --csv")
    exp = load_config(args.experiment)
    if args.csv:
        df = read_any_csv(project_path(args.csv))
        if args.url_column not in df.columns:
            ap.error(f"column {args.url_column!r} not in {list(df.columns)}")
    else:
        df = pd.DataFrame({args.url_column: args.url})
    ckpts = resolve_checkpoints(args.models, exp)
    if not ckpts:
        ap.error("no trained checkpoints found - run train.py first")
    for ck in ckpts:
        p = Predictor(ck)
        r = p.predict(df[args.url_column].tolist(), args.operating_point)
        if "url_valid" not in df.columns:  # invalid strings are scored but flagged, never dropped
            df["url_valid"] = [f["url_valid"] for f in r["flags"]]
            df["invalid_reason"] = [f["invalid_reason"] for f in r["flags"]]
        df[f"{p.run_id}__prob_malicious"] = r["prob_malicious"].round(6)
        df[f"{p.run_id}__prediction"] = ["malicious" if v else "benign" for v in r["pred_label"]]
        df[f"{p.run_id}__threshold"] = round(r["threshold"], 6)
    if args.out:
        df.to_csv(args.out, index=False)
        print(f"saved {len(df)} rows -> {args.out}")
    else:
        with pd.option_context("display.max_colwidth", 80, "display.width", 200):
            print(df.T.to_string(header=False) if len(df) == 1 else df.to_string(index=False))
    print("\nNOTE: predictions are probabilistic; 'benign' does not guarantee that a URL is safe.")


if __name__ == "__main__":
    main()

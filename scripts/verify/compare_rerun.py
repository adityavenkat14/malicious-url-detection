"""Compare a re-trained run (written under another output_root) with the saved original run.

    python scripts/verify/compare_rerun.py <rerun_output_root> <run_id> [<run_id> ...]

Reports, per run: same test rows in the same order, max/mean absolute difference of P(malicious), test ROC-AUC/PR-AUC,
validation-selected thresholds, confusion matrix at val-FPR 1%, and (deep models) the per-epoch loss history.
Read-only: nothing is written.
"""
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
os.chdir(ROOT)


def _load(root: str, rid: str):
    rd, cd = os.path.join(root, "reports", "runs", rid), os.path.join(root, "models", "checkpoints", rid)
    pred = pd.read_csv(os.path.join(rd, "predictions_test.csv.gz"), dtype={"id": str})
    met = json.load(open(os.path.join(rd, "metrics.json")))
    thr = json.load(open(os.path.join(cd, "thresholds.json")))
    hist_p = os.path.join(rd, "history.csv")
    hist = pd.read_csv(hist_p) if os.path.exists(hist_p) else None
    return pred, met, thr, hist


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    rerun_root = sys.argv[1]
    for rid in sys.argv[2:]:
        po, mo, to, ho = _load(".", rid)
        pr, mr, tr, hr = _load(rerun_root, rid)
        same_rows = po.drop(columns=["prob_malicious"]).equals(pr.drop(columns=["prob_malicious"]))
        d = np.abs(po.prob_malicious.to_numpy() - pr.prob_malicious.to_numpy())
        print(f"\n=== {rid}")
        print(f"  test rows {len(po)} vs {len(pr)} | same ids/labels/order: {same_rows}")
        print(f"  |P(malicious) original - rerun|: max {d.max():.3g}  mean {d.mean():.3g}  "
              f"share > 0.01: {(d > 0.01).mean():.4f}  bit-identical: {bool((d == 0).all())}")
        for k in ("roc_auc", "pr_auc"):
            print(f"  test {k}: original {mo['threshold_free']['test'][k]:.6f}  rerun {mr['threshold_free']['test'][k]:.6f}")
        for op in to:
            print(f"  threshold {op:14s}: original {to[op]['threshold']:.6f}  rerun {tr[op]['threshold']:.6f}")
        for name, m in (("original", mo), ("rerun", mr)):
            t = m["operating_points"]["val_fpr_0.01"]["test"]
            print(f"  {name:8s} @val_fpr_0.01: TP={t['tp']} FP={t['fp']} TN={t['tn']} FN={t['fn']} "
                  f"TPR={t['recall']:.4f} FPR={t['fpr']:.5f}")
        if ho is not None and hr is not None:
            cols = ["epoch", "train_loss", "val_loss"]
            print("  loss history (original | rerun):")
            for (_, a), (_, b) in zip(ho[cols].iterrows(), hr[cols].iterrows()):
                print(f"    epoch {int(a.epoch)}: train {a.train_loss:.5f} | {b.train_loss:.5f}   "
                      f"val {a.val_loss:.5f} | {b.val_loss:.5f}")
            if len(ho) != len(hr):
                print(f"    epochs run: original {len(ho)}, rerun {len(hr)}")


if __name__ == "__main__":
    main()

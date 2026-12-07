"""Print a one-line summary per evaluated run (reads reports/runs/*/metrics.json).

    python scripts/summarize_runs.py [pattern]      e.g. python scripts/summarize_runs.py "urlnet_*"
"""
import glob
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
pattern = sys.argv[1] if len(sys.argv) > 1 else "*"
for p in sorted(glob.glob(str(root / "reports" / "runs" / pattern / "metrics.json"))):
    m = json.load(open(p))
    t = m["threshold_free"]["test"]
    o = m["operating_points"]

    def op(k):
        e = o.get(k, {})
        te = e.get("test", {})
        return te.get("tpr", float("nan")), te.get("fpr", float("nan")), e.get("reliable", "")

    a, b = op("val_fpr_0.01"), op("val_fpr_0.001")
    ti = m.get("train_info", {})
    print(f"{m['run_id']:38s} AUC {t['roc_auc']:.4f} PR-AUC {t['pr_auc']:.4f} | @FPR1%: TPR {a[0]:.4f} FPR {a[1]:.4f} "
          f"| @FPR0.1%: TPR {b[0]:.4f} FPR {b[1]:.5f} (reliable={b[2]}) | best_epoch {ti.get('best_epoch', '-')} "
          f"train {ti.get('train_seconds', '-')}s")

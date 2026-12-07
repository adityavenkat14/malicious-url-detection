"""Fresh-process reload of every checkpoint: predictions must equal the saved evaluation predictions."""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from src.inference.predictor import Predictor, list_checkpoints  # noqa: E402
from src.inference.registry import deployed_checkpoints  # noqa: E402
from src.utils.common import load_config  # noqa: E402

FULL = {"urlnet_baseline__domain__seed42", "urlnet_pwcnn__domain__seed42", "random_forest__domain__seed42"}
ds = pd.read_csv("data/processed/dataset.csv.gz", dtype={"id": str}, usecols=["id", "url_original"]).set_index("id")
cks = list_checkpoints()
print("ready checkpoints:", len(cks))
print("deployed (app/external default):", [p.name for p in deployed_checkpoints(load_config("configs/experiment.yaml"))])
rows = []
for ck in cks:
    rid = ck.name
    t0 = time.time()
    p = Predictor(ck)
    saved = pd.read_csv(f"reports/runs/{rid}/predictions_test.csv.gz", dtype={"id": str})
    sub = saved if rid in FULL else saved.sample(n=2000, random_state=0)
    probs = p.predict_proba_normalized(sub.url.tolist())
    d = np.abs(probs - sub.prob_malicious.to_numpy())
    thr_file = json.load(open(ck / "thresholds.json"))
    thr = p.threshold("val_fpr_0.01")
    lab_same = ((probs >= thr) == (sub.prob_malicious.to_numpy() >= thr)).mean()
    # raw (un-normalised) original URLs through the full public predict() path
    raw = ds.loc[sub.id.head(300), "url_original"].tolist()
    r = p.predict(raw, "val_fpr_0.01")
    d_raw = np.abs(r["prob_malicious"] - sub.prob_malicious.head(300).to_numpy())
    rows.append({"run": rid, "type": p.model_type, "n_checked": len(sub), "max_abs_diff": d.max(),
                 "pred_label_agreement": lab_same, "threshold_matches_file": thr == thr_file["val_fpr_0.01"]["threshold"],
                 "raw_url_path_max_diff": d_raw.max(), "has_vocab": getattr(p, "vocab", None) is not None or p.model_type == "random_forest",
                 "seconds": round(time.time() - t0, 1)})
t = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(t.to_string(index=False))
print("\nmax abs prob diff overall:", t.max_abs_diff.max(), "| min label agreement:", t.pred_label_agreement.min(),
      "| raw-path max diff:", t.raw_url_path_max_diff.max())


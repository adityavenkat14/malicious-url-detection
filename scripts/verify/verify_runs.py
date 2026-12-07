"""Read-only verification of all saved runs: artifacts, losses/checkpoints, predictions vs splits/labels,
independent recomputation of every metric and confusion matrix, thresholds from validation only."""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from src.evaluation.metrics import threshold_for_target_fpr  # noqa: E402

man = json.load(open("data/processed/manifest.json"))
h = hashlib.sha256(open("data/processed/dataset.csv.gz", "rb").read()).hexdigest()
print("dataset sha256 matches manifest:", h == man["dataset_sha256"])
df = pd.read_csv("data/processed/dataset.csv.gz", dtype={"id": str}, usecols=["id", "label"]).set_index("id")
print("dataset rows:", len(df), "labels:", df.label.value_counts().to_dict())
for f in sorted(os.listdir("data/splits")):
    if f.endswith(".csv"):
        p = os.path.join("data", "splits", f)
        print(f"  split file {f:22s} modified {pd.Timestamp(os.path.getmtime(p), unit='s', tz='UTC').tz_convert('Asia/Kolkata')}")

REQ_RUN = ["metrics.json", "predictions_test.csv.gz", "predictions_val.csv.gz", "run_meta.json",
           "train_info.json", "train.log", "figures/roc.png", "figures/pr.png", "figures/confusion_test_val_fpr_0.01.png"]
rows, problems = [], []
runs = sorted(d for d in os.listdir("reports/runs") if os.path.isdir(os.path.join("reports", "runs", d)))
for rid in runs:
    rd, cd = os.path.join("reports", "runs", rid), os.path.join("models", "checkpoints", rid)
    meta = json.load(open(os.path.join(rd, "run_meta.json")))
    m = json.load(open(os.path.join(rd, "metrics.json")))
    is_dl = meta["model"].startswith("urlnet")
    need = REQ_RUN + (["history.csv", "train_steps.csv"] if is_dl else ["grid_search_val.csv", "feature_importance.csv"])
    missing = [x for x in need if not os.path.exists(os.path.join(rd, x))]
    ck = os.path.join(cd, "model.pt" if is_dl else "model.joblib")
    missing += [x for x in [ck, os.path.join(cd, "thresholds.json"), os.path.join("models", "configurations", rid + ".yaml")]
                if not os.path.exists(x)]
    r = {"run": rid, "missing": ";".join(missing)}
    # ---- losses / best checkpoint
    if is_dl:
        hist = pd.read_csv(os.path.join(rd, "history.csv"))
        ti = json.load(open(os.path.join(rd, "train_info.json")))
        st = torch.load(ck, map_location="cpu", weights_only=False)
        r["epochs"] = len(hist)
        r["losses_finite"] = bool(np.isfinite(hist[["train_loss", "val_loss"]].to_numpy()).all())
        r["best_epoch_is_min_val_loss"] = int(hist.val_loss.idxmin() + 1) == ti["best_epoch"] == st["meta"]["epoch"]
        r["ckpt_has_vocab_and_cfg"] = all(k in st for k in ("vocab", "model_cfg", "tokenizer_cfg", "state_dict")) and \
            len(st["vocab"]["word2id"]) > 2 and len(st["vocab"]["char2id"]) > 2
    else:
        r["epochs"] = "n/a (RF)"
    # ---- predictions vs split and labels
    sp = pd.read_csv(os.path.join("data", "splits", meta["split_name"] + ".csv"), dtype={"id": str})
    thr = json.load(open(os.path.join(cd, "thresholds.json")))
    for part in ("val", "test"):
        p = pd.read_csv(os.path.join(rd, f"predictions_{part}.csv.gz"), dtype={"id": str})
        ids = set(sp.loc[sp.split == part, "id"])
        r[f"{part}_ids_match_split"] = len(p) == len(ids) and set(p.id) == ids
        r[f"{part}_labels_match_dataset"] = bool((p.label.to_numpy() == df.loc[p.id, "label"].to_numpy()).all())
        if part == "val":
            pv = p
        else:
            pt = p
    y, s = pt.label.to_numpy(), pt.prob_malicious.to_numpy()
    tf = m["threshold_free"]["test"]
    r["roc_auc_ok"] = np.isclose(roc_auc_score(y, s), tf["roc_auc"], atol=1e-9)
    r["pr_auc_ok"] = np.isclose(average_precision_score(y, s), tf["pr_auc"], atol=1e-9)
    # ---- every operating point: threshold from val, confusion matrix + metrics recomputed with sklearn
    ok_ops, ok_thr = True, True
    for op, o in m["operating_points"].items():
        t = thr[op]["threshold"]
        if thr[op].get("selected_on") != "validation":
            ok_thr = False
        if op.startswith("val_fpr_"):
            tv = threshold_for_target_fpr(pv.label.to_numpy(), pv.prob_malicious.to_numpy(), float(op.split("_")[-1]))
            tv = tv[0] if isinstance(tv, tuple) else tv
            ok_thr &= bool(np.isclose(tv, t, atol=1e-7))
        pred = (s >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        e = o["test"]
        calc = {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": accuracy_score(y, pred),
                "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
                "f1": f1_score(y, pred, zero_division=0), "fpr": fp / (fp + tn)}
        for k, v in calc.items():
            if not np.isclose(v, e[k], atol=1e-9):
                ok_ops = False
                problems.append((rid, op, k, v, e[k]))
    r["all_ops_metrics_and_cm_match"] = ok_ops
    r["thresholds_from_val_only"] = ok_thr
    rows.append(r)

t = pd.DataFrame(rows)
pd.set_option("display.width", 300)
pd.set_option("display.max_columns", 30)
print(t.to_string(index=False))
bool_cols = [c for c in t.columns if t[c].dtype == bool]
print("\nall boolean checks true for all runs:", {c: bool(t[c].all()) for c in bool_cols})
dl = t[t.run.str.startswith("urlnet")]
dl_cols = ["losses_finite", "best_epoch_is_min_val_loss", "ckpt_has_vocab_and_cfg"]
print(f"deep-learning checks true for all {len(dl)} URLNet runs:", {c: bool(dl[c].astype(bool).all()) for c in dl_cols})
print("epochs run per URLNet run:", dict(zip(dl.run, dl.epochs)))
print("runs with missing artifacts:", t[t.missing != ""].run.tolist())
print("metric mismatches:", problems[:10])


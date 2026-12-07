"""Independent external test set (e.g. the professor's CSV).

Rules enforced here:
* the file is never used for training, validation, tuning or threshold selection - thresholds
  are read from each checkpoint's ``thresholds.json`` (selected on our validation split);
* every input row is kept, in the original order (``row_index``), including invalid URLs;
* labels are only mapped automatically when their meaning is unambiguous text
  (e.g. "phishing"/"benign"); numeric codes such as 0/1 or -1/+1 require an explicit mapping.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.sources.csv_import import read_any_csv, suggest_columns
from src.evaluation import plots
from src.evaluation.metrics import confusion_counts, metrics_from_counts, threshold_free_metrics
from src.inference.predictor import Predictor
from src.preprocessing.url_normalize import registered_domain
from src.utils.common import get_logger, project_path, save_json, utc_now_iso

log = get_logger("external", "reports/logs/external.log")

MALICIOUS_WORDS = {"malicious", "phishing", "phish", "malware", "defacement", "spam", "bad", "unsafe", "harmful",
                   "fraud", "scam", "suspicious", "attack"}
BENIGN_WORDS = {"benign", "legitimate", "legit", "good", "safe", "clean", "normal", "whitelist", "valid"}


class AmbiguousLabelsError(ValueError):
    pass


def inspect_csv(path: str | Path) -> dict:
    df = read_any_csv(path)
    sug = suggest_columns(df)
    info = {"path": str(path), "rows": int(len(df)), "columns": list(df.columns), **sug, "label_values": {}}
    for c in sug["label_candidates"]:
        info["label_values"][c] = df[c].astype(str).str.strip().value_counts().head(20).to_dict()
    return info


def auto_label_map(values) -> dict:
    """Map label values only if every distinct value is unambiguous text. Raises otherwise."""
    distinct = sorted({str(v).strip().lower() for v in values if str(v).strip() != ""})
    mapping = {}
    for v in distinct:
        if v in MALICIOUS_WORDS:
            mapping[v] = 1
        elif v in BENIGN_WORDS:
            mapping[v] = 0
        else:
            raise AmbiguousLabelsError(
                f"Label value {v!r} has no unambiguous meaning (distinct values: {distinct[:20]}). "
                "Please state the mapping explicitly, e.g. --label-map \"1=malicious,0=benign\".")
    if set(mapping.values()) != {0, 1}:
        log.warning("Only one class present after label mapping: %s", mapping)
    return mapping


def parse_label_map(s: str | None) -> dict | None:
    """'1=malicious,0=benign' or 'phishing=1,legit=0' -> {value: 0/1}."""
    if not s:
        return None
    out = {}
    for part in s.split(","):
        k, v = [x.strip() for x in part.split("=", 1)]
        if v.lower() in ("malicious", "1"):
            out[k.lower()] = 1
        elif v.lower() in ("benign", "0"):
            out[k.lower()] = 0
        else:
            raise ValueError(f"cannot interpret mapping {part!r}; use value=malicious|benign")
    return out


def run_external(csv_path: str | Path, url_column: str, label_column: str | None, label_map: dict | None,
                 ckpt_dirs: list[Path], operating_points: list[str], out_dir: str | Path,
                 training_dataset: pd.DataFrame | None = None) -> dict:
    out_dir = project_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = read_any_csv(csv_path)
    if url_column not in df.columns:
        raise ValueError(f"URL column {url_column!r} not in {list(df.columns)}")
    df.insert(0, "row_index", np.arange(len(df)))
    summary: dict = {"input_file": str(csv_path), "rows": int(len(df)), "url_column": url_column,
                     "label_column": label_column, "generated_at_utc": utc_now_iso(),
                     "threshold_policy": "thresholds read from each checkpoint's thresholds.json (chosen on our "
                                         "validation split); this file was NOT used to choose or adjust anything",
                     "models": {}}

    y = None
    if label_column:
        raw = df[label_column].astype(str).str.strip().str.lower()
        label_map = {str(k).lower(): int(v) for k, v in (label_map or auto_label_map(raw)).items()}
        y = raw.map(label_map)
        summary["label_map"] = label_map
        summary["rows_with_unmapped_or_missing_label"] = int(y.isna().sum())
        df["label_mapped"] = y.astype("Int64")
    else:
        summary["note"] = ("No ground-truth labels were provided: only predictions are reported. Model correctness, "
                           "accuracy and false-positive rate CANNOT be measured on this file.")

    if training_dataset is not None:  # how much of the external file overlaps our own data?
        urls_norm = None
        from src.inference.predictor import prepare_urls

        urls_norm, _ = prepare_urls(df[url_column].tolist())
        rd = [registered_domain(u) for u in urls_norm]
        summary["overlap_with_project_dataset"] = {
            "exact_url_in_project_dataset": int(pd.Series(urls_norm).isin(set(training_dataset["url"])).sum()),
            "registered_domain_in_project_dataset": int(pd.Series(rd).isin(set(training_dataset["registered_domain"])).sum()),
            "note": "overlap with ANY split of the project dataset (train/val/test); high overlap inflates scores",
        }

    curves, rows = {}, []
    for ck in ckpt_dirs:
        pred = Predictor(ck)
        res = pred.predict(df[url_column].tolist(), operating_points[0])
        rid = pred.run_id
        df[f"{rid}__prob_malicious"] = np.round(res["prob_malicious"], 6)
        if "url_valid" not in df.columns:
            df["url_normalized"] = res["normalized_url"]
            df["url_valid"] = [f["url_valid"] for f in res["flags"]]
            df["invalid_reason"] = [f["invalid_reason"] for f in res["flags"]]
            df["scheme_added"] = [f["scheme_added"] for f in res["flags"]]
        msum = {"checkpoint": str(ck), "model_type": pred.model_type, "operating_points": {}}
        for op in operating_points:
            thr = pred.threshold(op)
            df[f"{rid}__pred@{op}"] = np.where(res["prob_malicious"] >= thr, "malicious", "benign")
            entry = {"threshold": thr, "predicted_malicious": int((res["prob_malicious"] >= thr).sum())}
            if y is not None:
                mask = y.notna().to_numpy()
                c = confusion_counts(y[mask].astype(int), res["prob_malicious"][mask], thr)
                entry["metrics"] = metrics_from_counts(c)
                plots.plot_confusion(c, f"external | {rid}\n@ {op} (thr={thr:.4f})", out_dir / "figures" / f"confusion_{rid}_{op}.png")
                rows.append({"run_id": rid, "operating_point": op, "threshold": thr, **{k: entry["metrics"][k] for k in
                             ("tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "f1", "fpr")}})
            msum["operating_points"][op] = entry
        if y is not None:
            mask = y.notna().to_numpy()
            msum["threshold_free"] = threshold_free_metrics(y[mask].astype(int), res["prob_malicious"][mask])
            curves[rid] = (y[mask].astype(int).to_numpy(), res["prob_malicious"][mask])
            for r in rows:
                if r["run_id"] == rid:
                    r.update(msum["threshold_free"])
        summary["models"][rid] = msum

    df.to_csv(out_dir / "predictions.csv", index=False)
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "metrics_table.csv", index=False)
    if curves and all(len(np.unique(c[0])) == 2 for c in curves.values()):
        plots.plot_roc(curves, out_dir / "figures" / "roc.png", "External test ROC")
        plots.plot_pr(curves, out_dir / "figures" / "pr.png", "External test precision-recall")
    save_json(summary, out_dir / "summary.json")
    log.info("external evaluation written to %s", out_dir)
    return summary

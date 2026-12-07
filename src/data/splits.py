"""Reproducible train/val/test splits + leakage checks.

* random   : stratified split; rows sharing a near-duplicate key stay in the same split
* domain   : stratified *group* split by registered domain (no domain shared across splits)
* temporal : earliest 70% / next 15% / latest 15% by timestamp, only if timestamps are
             reliable for both classes and every window still contains both classes.

Each split is saved as ``data/splits/<type>_seed<seed>.csv`` (columns: id, split) together with
``<type>_seed<seed>.report.json`` (class counts and cross-split leakage statistics).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.common import get_logger, project_path, save_json

log = get_logger(__name__, "reports/logs/prepare_data.log")
SPLITS = ("train", "val", "test")


def stratified_group_split(groups: pd.Series, labels: pd.Series, fractions: dict, seed: int) -> pd.Series:
    """Assign whole groups to splits so that each split gets ~fractions of each (majority) class."""
    df = pd.DataFrame({"g": groups.values, "y": labels.values}, index=groups.index)
    gstats = df.groupby("g")["y"].agg(["size", "mean"])
    gstats["stratum"] = (gstats["mean"] >= 0.5).astype(int)
    rng = np.random.default_rng(seed)
    f_tr, f_va = fractions["train"], fractions["val"]
    assign = {}
    for _, sub in gstats.groupby("stratum"):
        sub = sub.iloc[rng.permutation(len(sub))]
        cum = sub["size"].cumsum().to_numpy() / sub["size"].sum()
        start = cum - sub["size"].to_numpy() / sub["size"].sum()  # position where the group starts
        lab = np.where(start < f_tr, "train", np.where(start < f_tr + f_va, "val", "test"))
        assign.update(dict(zip(sub.index, lab)))
    return df["g"].map(assign)


def temporal_split(df: pd.DataFrame, fractions: dict, tcfg: dict) -> tuple[pd.Series | None, dict]:
    info: dict = {"type": "temporal"}
    cov = df.groupby("label")["timestamp"].apply(lambda s: float(s.notna().mean())).to_dict()
    info["timestamp_coverage"] = {("malicious" if k == 1 else "benign"): round(v, 4) for k, v in cov.items()}
    if min(cov.values()) < tcfg.get("min_timestamp_coverage", 0.95):
        info["usable"] = False
        info["reason"] = "insufficient timestamp coverage"
        return None, info
    d = df[df["timestamp"].notna()].sort_values(["timestamp", "id"])
    n = len(d)
    t1 = d["timestamp"].iloc[int(n * fractions["train"]) - 1]
    t2 = d["timestamp"].iloc[int(n * (fractions["train"] + fractions["val"])) - 1]
    split = pd.Series(np.where(d["timestamp"] <= t1, "train", np.where(d["timestamp"] <= t2, "val", "test")), index=d.index)
    info["boundaries_utc"] = {"train_end": str(t1), "val_end": str(t2)}
    overall = df["label"].mean()
    problems = []
    for s in SPLITS:
        yy = d.loc[split == s, "label"]
        if len(yy) == 0:
            problems.append(f"{s}: empty")
            continue
        for lab, share in ((1, overall), (0, 1 - overall)):
            frac = float((yy == lab).mean())
            if frac < tcfg.get("min_class_fraction_per_window", 0.25) * share:
                problems.append(f"{s}: class {lab} share {frac:.3f} vs overall {share:.3f}")
    info["usable"] = not problems
    if problems:
        info["reason"] = "class composition changes too much across time windows: " + "; ".join(problems)
    info["note"] = ("Malicious timestamps are PhishTank submission times; benign timestamps are Common Crawl "
                    "fetch times (one value per crawl). They measure different events, so temporal results are "
                    "indicative only.")
    return split.reindex(df.index), info


def leakage_report(df: pd.DataFrame, split: pd.Series) -> dict:
    rep: dict = {"class_counts": {}, "leakage": {}}
    for s in SPLITS:
        y = df.loc[split == s, "label"]
        rep["class_counts"][s] = {"total": int(len(y)), "malicious": int((y == 1).sum()), "benign": int((y == 0).sum())}
    for key in ("url", "near_dup_key", "hostname", "registered_domain"):
        train_keys = set(df.loc[split == "train", key])
        for s in ("val", "test"):
            sub = df.loc[split == s, key]
            overlap = sub.isin(train_keys)
            rep["leakage"][f"{s}_rows_with_{key}_in_train"] = int(overlap.sum())
            rep["leakage"][f"{s}_frac_with_{key}_in_train"] = round(float(overlap.mean()) if len(sub) else 0.0, 4)
    val_keys = set(df.loc[split == "val", "registered_domain"])
    rep["leakage"]["test_rows_with_registered_domain_in_val"] = int(df.loc[split == "test", "registered_domain"].isin(val_keys).sum())
    return rep


def make_all_splits(cfg: dict) -> pd.DataFrame:
    from src.data.build_dataset import load_processed

    df = load_processed(cfg)
    scfg = cfg["splits"]
    out_dir = project_path(cfg["paths"]["splits_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    fr = scfg["fractions"]
    summary = []

    def save(name: str, split: pd.Series, extra: dict):
        rep = {**extra, **leakage_report(df, split)}
        pd.DataFrame({"id": df["id"], "split": split}).dropna().to_csv(out_dir / f"{name}.csv", index=False)
        save_json(rep, out_dir / f"{name}.report.json")
        row = {"split_file": name, **{f"{s}_{k}": v for s, c in rep["class_counts"].items() for k, v in c.items()},
               **{k: v for k, v in rep["leakage"].items() if k.startswith(("val_frac", "test_frac"))}}
        summary.append(row)
        log.info("split %-22s %s | leakage(test regdomain in train)=%s", name, rep["class_counts"],
                 rep["leakage"]["test_frac_with_registered_domain_in_train"])

    for seed in scfg["seeds"]:
        grouped = bool(scfg["random"].get("group_near_duplicates", True))
        groups = df["near_dup_key"] if grouped else df["id"]
        save(f"random_seed{seed}", stratified_group_split(groups, df["label"], fr, seed),
             {"type": "random", "seed": seed, "grouped_by": "near_dup_key" if grouped else "none"})
        gb = scfg["domain"].get("group_by", "registered_domain")
        save(f"domain_seed{seed}", stratified_group_split(df[gb], df["label"], fr, seed),
             {"type": "domain", "seed": seed, "grouped_by": gb})
    if scfg.get("temporal", {}).get("enabled", True):
        split, info = temporal_split(df, fr, scfg["temporal"])
        if split is not None and info["usable"]:
            save("temporal", split, info)
        else:
            save_json(info, out_dir / "temporal.report.json")
            # remove a stale temporal split from an earlier run, if any
            (out_dir / "temporal.csv").unlink(missing_ok=True)
            log.warning("Temporal split NOT created: %s", info.get("reason"))
    sm = pd.DataFrame(summary)
    tables = project_path("reports/tables")
    tables.mkdir(parents=True, exist_ok=True)
    if "smoke" not in str(out_dir):
        sm.to_csv(tables / "split_summary.csv", index=False)
    return sm


def load_split(cfg: dict, name: str) -> pd.DataFrame:
    """Return the processed dataset joined with the split assignment ``name`` (e.g. 'domain_seed42')."""
    from src.data.build_dataset import load_processed

    df = load_processed(cfg)
    sp = pd.read_csv(project_path(cfg["paths"]["splits_dir"]) / f"{name}.csv", dtype=str)
    return df.merge(sp, on="id", how="inner")

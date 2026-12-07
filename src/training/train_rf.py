"""Random Forest baseline (Model C) on lexical URL features."""
from __future__ import annotations

import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

from src.features.lexical import FEATURE_NAMES, extract_feature_frame
from src.utils.common import get_logger, project_path, save_json, set_seed, sha256_file


def lexical_feature_cache(data_cfg: dict, df_all: pd.DataFrame) -> pd.DataFrame:
    """Compute (or load) lexical features for every row of the processed dataset, indexed by id."""
    ds = project_path(data_cfg["paths"]["dataset_file"])
    cache = ds.with_name("lexical_features.csv.gz")
    tag = sha256_file(ds)[:16]
    if cache.exists():
        c = pd.read_csv(cache, dtype={"id": str})
        if "dataset_tag" in c.columns and (c["dataset_tag"] == tag).all() and set(FEATURE_NAMES) <= set(c.columns):
            return c.set_index("id")[FEATURE_NAMES]
    feats = extract_feature_frame(df_all["url"])
    feats.insert(0, "id", df_all["id"].values)
    feats["dataset_tag"] = tag
    feats.to_csv(cache, index=False, compression="gzip")
    return feats.set_index("id")[FEATURE_NAMES]


def train_random_forest(cfg: dict, splits: dict[str, pd.DataFrame], run_dir: Path, ckpt_dir: Path, seed: int,
                        run_id: str, feature_table: pd.DataFrame | None = None) -> dict:
    log = get_logger(f"train.{run_id}", run_dir / "train.log")
    set_seed(seed)
    t0 = time.time()
    X = {}
    for k, v in splits.items():
        X[k] = feature_table.loc[v["id"]].to_numpy() if feature_table is not None else extract_feature_frame(v["url"]).to_numpy()
    y = {k: v["label"].to_numpy() for k, v in splits.items()}
    log.info("features: %d (%s...) | extraction %.1fs", X["train"].shape[1], FEATURE_NAMES[:5], time.time() - t0)

    base = dict(cfg["model"]["params"])
    grid = cfg["model"].get("grid") or {}
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*[grid[k] for k in keys])] or [{}]
    results, best = [], None
    for combo in combos:
        params = {**base, **combo, "random_state": seed}
        rf = RandomForestClassifier(**params)
        ts = time.time()
        rf.fit(X["train"], y["train"])
        ap = average_precision_score(y["val"], rf.predict_proba(X["val"])[:, 1])
        results.append({**combo, "val_pr_auc": ap, "fit_seconds": round(time.time() - ts, 1)})
        log.info("grid %s -> val PR-AUC %.5f (%.1fs)", combo, ap, time.time() - ts)
        if best is None or ap > best[0]:
            best = (ap, combo, rf)
    pd.DataFrame(results).to_csv(run_dir / "grid_search_val.csv", index=False)
    _, best_combo, rf = best
    log.info("selected (by validation PR-AUC): %s", best_combo)

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "model.joblib"
    joblib.dump({"model_type": "random_forest", "model": rf, "feature_names": FEATURE_NAMES,
                 "model_cfg": {**base, **best_combo}, "meta": {"run_id": run_id, "seed": seed}}, ckpt_path, compress=3)
    imp = pd.DataFrame({"feature": FEATURE_NAMES, "importance": rf.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(run_dir / "feature_importance.csv", index=False)
    preds = {k: rf.predict_proba(X[k])[:, 1] for k in ("val", "test") if k in X and len(X[k])}
    n_nodes = int(sum(est.tree_.node_count for est in rf.estimators_))
    info = {"run_id": run_id, "seed": seed, "selected_params": {**base, **best_combo}, "train_seconds": round(time.time() - t0, 1),
            "parameters": {"total": n_nodes, "note": "total number of tree nodes (RF has no weights)"},
            "checkpoint": str(ckpt_path), "checkpoint_mb": round(ckpt_path.stat().st_size / 2**20, 3)}
    save_json(info, run_dir / "train_info.json")
    return {"info": info, "preds": preds}

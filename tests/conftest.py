import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.smoke_sample import generate  # noqa: E402


@pytest.fixture(scope="session")
def synthetic_df():
    """Small SYNTHETIC labelled frame (test fixture only)."""
    df = generate(n_benign=160, n_malicious=80, seed=3)
    df["label"] = (df["label"] == "malicious").astype(int)
    df["id"] = [f"r{i}" for i in range(len(df))]
    return df


@pytest.fixture(scope="session")
def tiny_urlnet_cfg():
    return {
        "type": "urlnet",
        "tokenizer": {"max_len_chars": 200, "max_len_words": 200, "max_len_subwords": 20, "min_word_freq": 1,
                      "delimit_mode": 1},
        "model": {"emb_mode": 5, "emb_dim": 16, "num_filters": 8, "filter_sizes": [3, 4, 5, 6], "dropout": 0.5,
                  "branch_dim": 32, "hidden_sizes": [32, 16], "aggregator": "cnn", "agg_cnn_filters": 4,
                  "agg_cnn_kernel_sizes": [2, 3], "word_combine": "add", "masked_pooling": True},
        "train": {"epochs": 2, "batch_size": 32, "eval_batch_size": 64, "lr": 0.003, "class_weight": "balanced",
                  "lr_scheduler": {"type": "plateau", "factor": 0.5, "patience": 0}, "early_stopping_patience": 2,
                  "log_every": 1000, "device": "cpu"},
    }


@pytest.fixture(scope="session")
def trained_ckpts(tmp_path_factory, synthetic_df, tiny_urlnet_cfg):
    """Train one tiny URLNet and one tiny RF on synthetic data; return their checkpoint dirs."""
    from src.evaluation.evaluate_run import evaluate_run, save_predictions
    from src.training.train_dl import train_urlnet
    from src.training.train_rf import train_random_forest

    base = tmp_path_factory.mktemp("runs")
    rng = np.random.default_rng(0)
    split = rng.choice(["train", "val", "test"], size=len(synthetic_df), p=[0.6, 0.2, 0.2])
    splits = {k: synthetic_df[split == k].reset_index(drop=True) for k in ("train", "val", "test")}
    out = {}
    for name, fn, cfg in (("urlnet", train_urlnet, tiny_urlnet_cfg),
                          ("rf", train_random_forest, {"type": "random_forest", "model": {
                              "params": {"n_estimators": 20, "n_jobs": 1, "class_weight": "balanced"}, "grid": {}}})):
        run_dir, ckpt_dir = base / f"run_{name}", base / f"ckpt_{name}"
        run_dir.mkdir()
        res = fn(cfg, splits, run_dir, ckpt_dir, 1, f"{name}__random__seed1")
        save_predictions(run_dir, "val", splits["val"], res["preds"]["val"])
        save_predictions(run_dir, "test", splits["test"], res["preds"]["test"])
        meta = {"run_id": f"{name}__random__seed1", "model": name, "split_name": "random_seed1", "split_type": "random",
                "seed": 1}
        evaluate_run(run_dir, ckpt_dir, meta, {"target_fprs": [0.01, 0.001], "timing_n_urls": 20}, timing=True)
        out[name] = {"run_dir": run_dir, "ckpt_dir": ckpt_dir, "splits": splits}
    return out


@pytest.fixture
def labelled_csv(tmp_path, synthetic_df):
    p = tmp_path / "external.csv"
    d = synthetic_df[["url", "label"]].head(60).copy()
    d["label"] = d["label"].map({1: "phishing", 0: "legitimate"})
    d.insert(0, "note", "SYNTHETIC")
    d.to_csv(p, index=False)
    return p

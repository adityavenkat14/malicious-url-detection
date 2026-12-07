"""Training, checkpoint loading, prediction pipeline and external-dataset handling (synthetic data)."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

from src.inference.external import AmbiguousLabelsError, auto_label_map, parse_label_map, run_external
from src.inference.predictor import Predictor


def test_training_produces_checkpoint_history_and_thresholds(trained_ckpts):
    u = trained_ckpts["urlnet"]
    assert (u["ckpt_dir"] / "model.pt").exists()
    h = pd.read_csv(u["run_dir"] / "history.csv")
    assert len(h) >= 1 and {"train_loss", "val_loss"} <= set(h.columns)
    thr = json.loads((u["ckpt_dir"] / "thresholds.json").read_text())
    assert {"default_0.5", "val_max_f1", "val_fpr_0.01", "val_fpr_0.001"} <= set(thr)
    assert all(v["selected_on"] == "validation" for v in thr.values())
    m = json.loads((u["run_dir"] / "metrics.json").read_text())
    op = m["operating_points"]["val_fpr_0.01"]
    t = op["test"]
    assert t["tp"] + t["fp"] + t["tn"] + t["fn"] == m["n"]["test"]
    assert (u["run_dir"] / "figures" / "roc.png").exists() and (u["run_dir"] / "figures" / "loss_curves.png").exists()


def test_checkpoint_reload_reproduces_predictions(trained_ckpts):
    u = trained_ckpts["urlnet"]
    p = Predictor(u["ckpt_dir"])
    test = u["splits"]["test"]
    probs = p.predict_proba_normalized(test["url"].tolist())
    saved = pd.read_csv(u["run_dir"] / "predictions_test.csv.gz")
    assert np.allclose(probs, saved["prob_malicious"].to_numpy(), atol=1e-5)
    # batch size must not change results (masked pooling makes padding irrelevant)
    probs1 = p.predict_proba_normalized(test["url"].tolist()[:10], batch_size=1)
    assert np.allclose(probs1, probs[:10], atol=1e-5)


@pytest.mark.parametrize("kind", ["urlnet", "rf"])
def test_predict_pipeline_handles_odd_inputs(trained_ckpts, kind):
    p = Predictor(trained_ckpts[kind]["ckpt_dir"])
    raw = ["http://secure-login-1.test/verify.php?id=1", "www.news-blog3.example/sports/", "", None, "not a url at all"]
    r = p.predict(raw)
    assert len(r["prob_malicious"]) == len(raw)
    assert np.isfinite(r["prob_malicious"]).all()
    assert r["flags"][1]["scheme_added"] and not r["flags"][2]["url_valid"]
    assert set(np.unique(r["pred_label"])) <= {0, 1}
    assert p.threshold("val_fpr_0.01") == r["threshold"]


def test_unevaluated_checkpoint_is_not_listed_and_has_no_silent_threshold(trained_ckpts, tmp_path):
    import shutil

    from src.inference.predictor import is_ready_checkpoint, list_checkpoints

    d = tmp_path / "ckpts" / "rf__random__seed9"
    shutil.copytree(trained_ckpts["rf"]["ckpt_dir"], d)
    (d / "thresholds.json").unlink()
    assert not is_ready_checkpoint(d) and list_checkpoints(tmp_path / "ckpts") == []
    p = Predictor(d)
    assert p.threshold("default_0.5") == 0.5
    with pytest.raises(KeyError):
        p.threshold("val_fpr_0.01")


def test_label_mapping_rules():
    assert auto_label_map(["Phishing", "legitimate", "phishing"]) == {"phishing": 1, "legitimate": 0}
    with pytest.raises(AmbiguousLabelsError):
        auto_label_map(["0", "1"])  # numeric codes are ambiguous -> must ask
    with pytest.raises(AmbiguousLabelsError):
        auto_label_map(["-1", "+1"])
    assert parse_label_map("1=malicious,0=benign") == {"1": 1, "0": 0}
    assert parse_label_map("bad=malicious, good=benign") == {"bad": 1, "good": 0}


def test_external_with_labels_preserves_rows_and_order(trained_ckpts, labelled_csv, tmp_path):
    ck = [trained_ckpts["urlnet"]["ckpt_dir"], trained_ckpts["rf"]["ckpt_dir"]]
    s = run_external(labelled_csv, "url", "label", None, ck, ["val_fpr_0.01", "default_0.5"], tmp_path / "out")
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    orig = pd.read_csv(labelled_csv)
    assert len(pred) == len(orig) and (pred["url"] == orig["url"]).all() and (pred["row_index"] == range(len(orig))).all()
    assert (pred["note"] == "SYNTHETIC").all()  # original columns kept
    for rid, m in s["models"].items():
        met = m["operating_points"]["val_fpr_0.01"]["metrics"]
        assert met["tp"] + met["fp"] + met["tn"] + met["fn"] == len(orig)
        # threshold must come from the checkpoint (validation), not from this file
        assert m["operating_points"]["val_fpr_0.01"]["threshold"] == Predictor(m["checkpoint"]).threshold("val_fpr_0.01")
    assert (tmp_path / "out" / "metrics_table.csv").exists()


def test_external_without_labels_reports_predictions_only(trained_ckpts, labelled_csv, tmp_path):
    s = run_external(labelled_csv, "url", None, None, [trained_ckpts["rf"]["ckpt_dir"]], ["val_fpr_0.01"], tmp_path / "o")
    assert "CANNOT be measured" in s["note"]
    m = next(iter(s["models"].values()))
    assert "metrics" not in m["operating_points"]["val_fpr_0.01"]
    assert not (tmp_path / "o" / "metrics_table.csv").exists()


def test_external_ambiguous_numeric_labels_raise(trained_ckpts, tmp_path):
    p = tmp_path / "num.csv"
    pd.DataFrame({"link": ["http://a.example/x", "http://b.test/login"], "y": [0, 1]}).to_csv(p, index=False)
    with pytest.raises(AmbiguousLabelsError):
        run_external(p, "link", "y", None, [trained_ckpts["rf"]["ckpt_dir"]], ["default_0.5"], tmp_path / "o")
    s = run_external(p, "link", "y", parse_label_map("1=malicious,0=benign"), [trained_ckpts["rf"]["ckpt_dir"]],
                     ["default_0.5"], tmp_path / "o")
    assert s["label_map"] == {"1": 1, "0": 0}


def test_deterministic_training_with_same_seed(synthetic_df, tiny_urlnet_cfg, tmp_path):
    from src.training.train_dl import train_urlnet

    rng = np.random.default_rng(0)
    split = rng.choice(["train", "val", "test"], size=len(synthetic_df), p=[0.6, 0.2, 0.2])
    splits = {k: synthetic_df[split == k].reset_index(drop=True) for k in ("train", "val", "test")}
    cfg = {**tiny_urlnet_cfg, "train": {**tiny_urlnet_cfg["train"], "epochs": 1}}
    outs = []
    for i in range(2):
        d = tmp_path / f"r{i}"
        d.mkdir()
        outs.append(train_urlnet(cfg, splits, d, d / "ck", 5, "det")["preds"]["test"])
    assert np.allclose(outs[0], outs[1], atol=1e-6)

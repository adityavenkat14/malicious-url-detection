import numpy as np
import pandas as pd

from src.data.splits import leakage_report, stratified_group_split, temporal_split


def _df(n=600, seed=0):
    rng = np.random.default_rng(seed)
    doms = [f"d{i}.example" for i in range(120)]
    d = pd.DataFrame({"id": [f"i{i}" for i in range(n)], "registered_domain": rng.choice(doms, n)})
    d["label"] = (d["registered_domain"].str.extract(r"d(\d+)")[0].astype(int) % 3 == 0).astype(int)
    d["url"] = "http://" + d["registered_domain"] + "/p" + d.index.astype(str)
    d["hostname"] = d["registered_domain"]
    d["near_dup_key"] = d["url"]
    d["timestamp"] = pd.Timestamp("2024-01-01", tz="UTC") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")
    return d


def test_domain_split_is_disjoint_and_stratified():
    d = _df()
    s = stratified_group_split(d["registered_domain"], d["label"], {"train": 0.7, "val": 0.15, "test": 0.15}, 42)
    sets = {k: set(d.loc[s == k, "registered_domain"]) for k in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])
    assert s.notna().all()
    for k in ("train", "val", "test"):
        assert 0 < d.loc[s == k, "label"].mean() < 1
    rep = leakage_report(d, s)
    assert rep["leakage"]["test_rows_with_registered_domain_in_train"] == 0


def test_split_reproducible_and_seed_dependent():
    d = _df()
    f = {"train": 0.7, "val": 0.15, "test": 0.15}
    a = stratified_group_split(d["registered_domain"], d["label"], f, 1)
    b = stratified_group_split(d["registered_domain"], d["label"], f, 1)
    c = stratified_group_split(d["registered_domain"], d["label"], f, 2)
    assert (a == b).all() and not (a == c).all()


def test_near_duplicate_groups_stay_together():
    d = _df()
    d["near_dup_key"] = d["registered_domain"]  # pretend all URLs of a domain are near-duplicates
    s = stratified_group_split(d["near_dup_key"], d["label"], {"train": 0.7, "val": 0.15, "test": 0.15}, 7)
    assert (d.assign(s=s).groupby("near_dup_key")["s"].nunique() == 1).all()


def test_temporal_split_order_and_reliability():
    d = _df()
    s, info = temporal_split(d, {"train": 0.7, "val": 0.15, "test": 0.15},
                             {"min_class_fraction_per_window": 0.25, "min_timestamp_coverage": 0.95})
    assert info["usable"]
    assert d.loc[s == "train", "timestamp"].max() <= d.loc[s == "val", "timestamp"].min()
    assert d.loc[s == "val", "timestamp"].max() <= d.loc[s == "test", "timestamp"].min()
    # benign only in the past -> unusable
    d2 = d.copy()
    d2.loc[d2["label"] == 0, "timestamp"] = pd.Timestamp("2020-01-01", tz="UTC")
    _, info2 = temporal_split(d2, {"train": 0.7, "val": 0.15, "test": 0.15},
                              {"min_class_fraction_per_window": 0.25, "min_timestamp_coverage": 0.95})
    assert not info2["usable"]

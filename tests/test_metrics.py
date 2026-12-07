import math

import numpy as np
import pytest

from src.evaluation.metrics import (confusion_counts, metrics_from_counts, select_operating_points,
                                    threshold_for_target_fpr, threshold_max_f1, wilson_ci)


def test_confusion_counts_hand_computed():
    y = [1, 1, 1, 0, 0, 0, 0]
    s = [0.9, 0.6, 0.2, 0.7, 0.1, 0.4, 0.6]
    c = confusion_counts(y, s, 0.5)
    assert c == {"tp": 2, "fp": 2, "tn": 2, "fn": 1}
    m = metrics_from_counts(c)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["fpr"] == pytest.approx(0.5)
    assert m["accuracy"] == pytest.approx(4 / 7)
    assert m["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))


def test_threshold_is_inclusive():
    assert confusion_counts([1, 0], [0.5, 0.49], 0.5) == {"tp": 1, "fp": 0, "tn": 1, "fn": 0}


def test_no_positive_predictions_gives_nan_precision():
    m = metrics_from_counts(confusion_counts([1, 0], [0.1, 0.2], 0.9))
    assert math.isnan(m["precision"]) and m["fpr"] == 0 and m["recall"] == 0


@pytest.mark.parametrize("target", [0.0, 0.01, 0.05, 0.1, 0.3])
def test_target_fpr_threshold_respects_budget_and_maximises_tpr(target):
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(500), np.zeros(2000)].astype(int)
    s = np.r_[rng.beta(5, 2, 500), rng.beta(2, 5, 2000)]
    s[:10] = s[600]  # ties between classes
    t = threshold_for_target_fpr(y, s, target)
    m = metrics_from_counts(confusion_counts(y, s, t))
    assert m["fpr"] <= target + 1e-12
    # any lower threshold (next distinct score below t) must break the budget
    lower = s[s < t]
    if len(lower):
        m2 = metrics_from_counts(confusion_counts(y, s, lower.max()))
        assert m2["fpr"] > target or m2["tpr"] == m["tpr"]


def test_target_fpr_with_ties_on_benign_scores():
    y = np.array([1, 1, 0, 0, 0, 0])
    s = np.array([0.9, 0.8, 0.8, 0.8, 0.1, 0.1])
    t = threshold_for_target_fpr(y, s, 0.25)  # 1 FP allowed, but two benign tie at 0.8
    c = confusion_counts(y, s, t)
    assert c["fp"] == 0 and c["tp"] == 1


def test_max_f1_threshold():
    y = np.array([1, 1, 0, 1, 0, 0])
    s = np.array([0.95, 0.9, 0.8, 0.7, 0.3, 0.1])
    t = threshold_max_f1(y, s)
    assert t == pytest.approx(0.7)


def test_operating_point_reliability_flag():
    y = np.r_[np.ones(100), np.zeros(5000)].astype(int)
    s = np.random.default_rng(0).random(5100)
    ops = select_operating_points(y, s, {"target_fprs": [0.01, 0.001], "min_expected_false_positives": 10})
    assert ops["val_fpr_0.01"]["reliable"] is True      # 50 expected FPs
    assert ops["val_fpr_0.001"]["reliable"] is False    # 5 expected FPs
    assert "warning" in ops["val_fpr_0.001"]


def test_wilson_ci():
    lo, hi = wilson_ci(0, 1000)
    assert lo == 0 and 0 < hi < 0.005
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi

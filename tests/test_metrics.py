"""Metrics tests with hand-computed expected values."""

import pytest

from disease_diagnosis_ml.metrics import (
    brier_score,
    calibration_bins,
    confusion_at_threshold,
    expected_calibration_error,
    fairness_gaps,
    roc_auc,
    subgroup_metrics,
    threshold_metrics,
    threshold_table,
)


def test_roc_auc_perfect_reversed_and_ties():
    assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    # All tied -> 0.5. One tie pair out of 4 pos/neg pairs -> 0.875.
    assert roc_auc([0, 1], [0.5, 0.5]) == 0.5
    assert roc_auc([1, 1, 0, 0], [0.9, 0.6, 0.6, 0.1]) == pytest.approx(0.875)


def test_confusion_and_threshold_metrics_hand_checked():
    y = [1, 1, 1, 0, 0, 0]
    p = [0.9, 0.6, 0.4, 0.7, 0.3, 0.1]
    # At 0.5: TP=2 (0.9,0.6), FN=1 (0.4), FP=1 (0.7), TN=2 (0.3,0.1).
    assert confusion_at_threshold(y, p, 0.5) == {
        "tp": 2, "fp": 1, "tn": 2, "fn": 1,
    }
    m = threshold_metrics(y, p, 0.5)
    assert m["sensitivity"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(2 / 3)
    assert m["ppv"] == pytest.approx(2 / 3)
    assert m["npv"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(4 / 6)
    assert m["f1"] == pytest.approx(4 / 6)
    assert m["youden_j"] == pytest.approx(1 / 3)
    assert m["selection_rate"] == pytest.approx(0.5)


def test_threshold_boundary_is_inclusive():
    # prob == threshold counts as predicted positive.
    m = threshold_metrics([1, 0], [0.5, 0.5], 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 0, 0)


def test_undefined_ratios_are_none_not_zero():
    # Nobody predicted positive -> PPV undefined.
    m = threshold_metrics([1, 0], [0.2, 0.1], 0.5)
    assert m["ppv"] is None
    assert m["sensitivity"] == 0.0
    assert m["specificity"] == 1.0


def test_brier_hand_checked():
    # ((0.9-1)^2 + (0.1-0)^2 + (0.6-1)^2 + (0.4-0)^2)/4
    # = (0.01 + 0.01 + 0.16 + 0.16)/4 = 0.085
    assert brier_score([1, 0, 1, 0], [0.9, 0.1, 0.6, 0.4]) == pytest.approx(0.085)
    assert brier_score([1, 0], [1.0, 0.0]) == 0.0


def test_calibration_bins_and_ece_hand_checked():
    y = [1, 0, 1, 0]
    p = [0.9, 0.1, 0.6, 0.4]
    bins = calibration_bins(y, p, n_bins=2)
    # Bin [0, 0.5): p = 0.1, 0.4 -> mean 0.25, observed 0/2 = 0.
    assert bins[0]["count"] == 2
    assert bins[0]["mean_predicted"] == pytest.approx(0.25)
    assert bins[0]["observed_rate"] == 0.0
    # Bin [0.5, 1]: p = 0.9, 0.6 -> mean 0.75, observed 2/2 = 1.
    assert bins[1]["count"] == 2
    assert bins[1]["mean_predicted"] == pytest.approx(0.75)
    assert bins[1]["observed_rate"] == 1.0
    # ECE = 0.5*|0.25-0| + 0.5*|0.75-1| = 0.25.
    assert expected_calibration_error(y, p, n_bins=2) == pytest.approx(0.25)


def test_calibration_empty_bins_and_probability_one():
    bins = calibration_bins([1], [1.0], n_bins=10)
    assert bins[-1]["count"] == 1  # 1.0 lands in the last bin
    assert bins[0]["count"] == 0
    assert bins[0]["mean_predicted"] is None
    assert bins[0]["observed_rate"] is None


def test_threshold_table_tradeoff_is_monotone():
    y = [1, 1, 1, 0, 0, 0]
    p = [0.9, 0.6, 0.4, 0.7, 0.3, 0.1]
    table = threshold_table(y, p)
    assert [r["threshold"] for r in table] == [round(0.1 * i, 2) for i in range(1, 10)]
    sens = [r["sensitivity"] for r in table]
    spec = [r["specificity"] for r in table]
    assert sens == sorted(sens, reverse=True)  # non-increasing
    assert spec == sorted(spec)  # non-decreasing
    # At 0.10 everyone is predicted positive; at 0.90 only the 0.9 case is.
    assert table[0]["sensitivity"] == 1.0 and table[0]["specificity"] == 0.0
    assert table[-1]["tp"] == 1 and table[-1]["fp"] == 0


def test_subgroup_metrics_hand_checked():
    y = [1, 0, 1, 0, 1, 0]
    p = [0.9, 0.1, 0.4, 0.6, 0.8, 0.2]
    groups = ["a", "a", "a", "a", "b", "b"]
    result = subgroup_metrics(y, p, groups, threshold=0.5)
    assert list(result) == ["a", "b"]  # sorted, deterministic
    a = result["a"]  # TP=1, FN=1, FP=1, TN=1
    assert a["n"] == 4 and a["prevalence"] == 0.5
    assert a["sensitivity"] == 0.5 and a["specificity"] == 0.5
    assert a["ppv"] == 0.5 and a["npv"] == 0.5
    assert a["selection_rate"] == 0.5
    b = result["b"]  # perfect separation
    assert b["roc_auc"] == 1.0
    assert b["sensitivity"] == 1.0 and b["specificity"] == 1.0


def test_subgroup_single_class_auc_is_none():
    result = subgroup_metrics([1, 1, 0], [0.9, 0.8, 0.1], ["x", "x", "y"])
    assert result["x"]["roc_auc"] is None
    assert result["x"]["specificity"] is None  # no negatives in group x
    assert result["y"]["sensitivity"] is None


def test_fairness_gaps_hand_checked():
    subgroups = {
        "a": {"sensitivity": 0.9, "specificity": 0.8, "ppv": None,
              "selection_rate": 0.3},
        "b": {"sensitivity": 0.6, "specificity": 0.85, "ppv": 0.7,
              "selection_rate": 0.5},
    }
    gaps = fairness_gaps(subgroups)
    assert gaps["sensitivity"] == pytest.approx(0.3)
    assert gaps["specificity"] == pytest.approx(0.05)
    assert gaps["ppv"] is None  # only one defined value
    assert gaps["selection_rate"] == pytest.approx(0.2)


def test_metrics_validation_errors():
    with pytest.raises(ValueError):
        roc_auc([1, 1], [0.9, 0.8])  # single class
    with pytest.raises(ValueError):
        threshold_metrics([1, 0], [1.2, 0.1])  # not a probability
    with pytest.raises(ValueError):
        threshold_metrics([1, 0], [0.9, 0.1], threshold=1.5)
    with pytest.raises(ValueError):
        subgroup_metrics([1, 0], [0.9, 0.1], ["only-one"])

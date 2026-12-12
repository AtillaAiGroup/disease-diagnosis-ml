"""Evaluation metrics: discrimination, calibration, thresholds, subgroups.

Conventions: ``y_true`` ∈ {0, 1}, ``y_prob`` ∈ [0, 1] is the predicted
probability of class 1, and a case is predicted positive at threshold ``t``
iff ``y_prob >= t``.  Ratios with a zero denominator are reported as
``None`` (undefined), never silently as 0 — the same convention as the
sibling ``medical-ai-stats-fa`` sample.

⚠️ Demo code on synthetic data.  Not a medical device; not for diagnosis.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

__all__ = [
    "roc_auc",
    "confusion_at_threshold",
    "threshold_metrics",
    "threshold_table",
    "brier_score",
    "calibration_bins",
    "expected_calibration_error",
    "subgroup_metrics",
    "fairness_gaps",
]


def _validate(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    *,
    require_both_classes: bool = False,
) -> tuple[list[int], list[float]]:
    y = list(y_true)
    p = [float(v) for v in y_prob]
    if len(y) != len(p) or not y:
        raise ValueError("y_true and y_prob must be non-empty and equal length")
    if any(v not in (0, 1) for v in y):
        raise ValueError("y_true must contain only 0/1")
    if any(not math.isfinite(v) or not 0.0 <= v <= 1.0 for v in p):
        raise ValueError("y_prob must be probabilities in [0, 1]")
    if require_both_classes and (sum(y) == 0 or sum(y) == len(y)):
        raise ValueError("both classes (0 and 1) are required for this metric")
    return y, p


def _ratio(num: float, den: float) -> Optional[float]:
    return num / den if den else None


def roc_auc(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """ROC AUC, rank-based (Mann–Whitney), average ranks for ties:

        AUC = (Σ ranks of positives − n_pos(n_pos+1)/2) / (n_pos · n_neg)
    """
    y, p = _validate(y_true, y_prob, require_both_classes=True)
    order = sorted(range(len(p)), key=lambda i: p[i])
    ranks = [0.0] * len(p)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and p[order[j + 1]] == p[order[i]]:
            j += 1
        avg = (i + 1 + j + 1) / 2.0  # mean of 1-based ranks i+1..j+1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    n_pos = sum(y)
    n_neg = len(y) - n_pos
    rank_sum_pos = sum(r for r, label in zip(ranks, y) if label == 1)
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def confusion_at_threshold(
    y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5
) -> dict[str, int]:
    """TP/FP/TN/FN counts at ``threshold`` (positive iff prob >= threshold)."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    y, p = _validate(y_true, y_prob)
    tp = fp = tn = fn = 0
    for label, prob in zip(y, p):
        predicted = 1 if prob >= threshold else 0
        if predicted == 1 and label == 1:
            tp += 1
        elif predicted == 1:
            fp += 1
        elif label == 1:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def threshold_metrics(
    y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5
) -> dict:
    """Sensitivity, specificity, PPV, NPV and friends at one threshold.

        Sensitivity = TP/(TP+FN)    Specificity = TN/(TN+FP)
        PPV         = TP/(TP+FP)    NPV         = TN/(TN+FN)
    """
    y, p = _validate(y_true, y_prob)
    c = confusion_at_threshold(y, p, threshold)
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    sens = _ratio(tp, tp + fn)
    spec = _ratio(tn, tn + fp)
    return {
        "threshold": threshold,
        "n": len(y),
        "prevalence": sum(y) / len(y),
        **c,
        "sensitivity": sens,  # = true-positive rate
        "specificity": spec,  # = true-negative rate
        "false_positive_rate": _ratio(fp, fp + tn),
        "ppv": _ratio(tp, tp + fp),  # precision / positive predictive value
        "npv": _ratio(tn, tn + fn),
        "accuracy": (tp + tn) / len(y),
        "balanced_accuracy": (
            (sens + spec) / 2.0 if sens is not None and spec is not None else None
        ),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "youden_j": (
            sens + spec - 1.0 if sens is not None and spec is not None else None
        ),
        "selection_rate": (tp + fp) / len(y),  # fraction predicted positive
    }


def threshold_table(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    thresholds: Optional[Sequence[float]] = None,
) -> list[dict]:
    """Threshold-analysis table: metrics across a grid of thresholds.

    Default grid is 0.10, 0.20, …, 0.90.  Reading down the table shows the
    sensitivity/specificity trade-off explicitly instead of hiding it
    behind a single 0.5 cut-off.  (Choosing the "best" row on the test set
    itself would be optimistic — pre-specify thresholds on validation data.)
    """
    grid = (
        [round(0.1 * i, 2) for i in range(1, 10)]
        if thresholds is None
        else list(thresholds)
    )
    return [threshold_metrics(y_true, y_prob, t) for t in grid]


def brier_score(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Brier score ``mean((p − y)²)`` — lower is better, 0 is perfect."""
    y, p = _validate(y_true, y_prob)
    return sum((prob - label) ** 2 for label, prob in zip(y, p)) / len(y)


def calibration_bins(
    y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10
) -> list[dict]:
    """Equal-width calibration bins over [0, 1] (last bin includes 1.0).

    Each bin reports its count, mean predicted probability and observed
    event rate; a well-calibrated model has mean-predicted ≈ observed in
    every bin.  Empty bins report ``None`` for both means.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be at least 1")
    y, p = _validate(y_true, y_prob)
    bins: list[dict] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        members = [
            (label, prob)
            for label, prob in zip(y, p)
            if lo <= prob < hi or (b == n_bins - 1 and prob == 1.0)
        ]
        count = len(members)
        bins.append(
            {
                "bin_lower": lo,
                "bin_upper": hi,
                "count": count,
                "mean_predicted": (
                    sum(prob for _, prob in members) / count if count else None
                ),
                "observed_rate": (
                    sum(label for label, _ in members) / count if count else None
                ),
            }
        )
    return bins


def expected_calibration_error(
    y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10
) -> float:
    """ECE = Σ_b (n_b/N) · |mean predicted_b − observed rate_b|."""
    y, p = _validate(y_true, y_prob)
    total = 0.0
    for b in calibration_bins(y, p, n_bins):
        if b["count"]:
            total += (b["count"] / len(y)) * abs(
                b["mean_predicted"] - b["observed_rate"]
            )
    return total


def subgroup_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    groups: Sequence[str],
    threshold: float = 0.5,
) -> dict[str, dict]:
    """Per-subgroup metrics at ``threshold`` (fairness audit table).

    For each group: N, prevalence, AUC (``None`` for a single-class group),
    sensitivity / specificity / PPV / NPV, selection rate and Brier score.
    Groups are returned in sorted-name order for deterministic output.
    """
    y, p = _validate(y_true, y_prob)
    g = list(groups)
    if len(g) != len(y):
        raise ValueError("groups must have the same length as y_true")
    result: dict[str, dict] = {}
    for name in sorted(set(g)):
        idx = [i for i, v in enumerate(g) if v == name]
        gy = [y[i] for i in idx]
        gp = [p[i] for i in idx]
        m = threshold_metrics(gy, gp, threshold)
        result[name] = {
            "n": len(idx),
            "prevalence": sum(gy) / len(gy),
            "roc_auc": (
                roc_auc(gy, gp) if 0 < sum(gy) < len(gy) else None
            ),
            "sensitivity": m["sensitivity"],
            "specificity": m["specificity"],
            "ppv": m["ppv"],
            "npv": m["npv"],
            "selection_rate": m["selection_rate"],
            "brier": brier_score(gy, gp),
        }
    return result


def fairness_gaps(subgroups: dict[str, dict]) -> dict[str, Optional[float]]:
    """Max−min gap across subgroups for key rates (``None`` if <2 defined).

    A large sensitivity gap means the model misses the outcome much more
    often in one group than another at the chosen threshold — exactly what
    a subgroup audit is meant to surface.  These are descriptive gaps on
    (here synthetic) data, not a fairness certification.
    """
    gaps: dict[str, Optional[float]] = {}
    for key in ("sensitivity", "specificity", "ppv", "selection_rate"):
        values = [g[key] for g in subgroups.values() if g.get(key) is not None]
        gaps[key] = (max(values) - min(values)) if len(values) >= 2 else None
    return gaps

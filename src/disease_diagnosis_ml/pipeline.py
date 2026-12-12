"""End-to-end pipeline: stratified split → standardise → fit → evaluate.

The split is stratified (each class contributes the same fraction to the
test set, up to rounding) and seeded, standardisation statistics come from
the training split only, and every reported number is computed on the
held-out test split.  Same seed ⇒ identical split, weights and metrics.

⚠️ Synthetic demo data only.  Not a medical device; not for diagnosis.
"""

from __future__ import annotations

import math
import random
from typing import Optional, Sequence

from .data import (
    FEATURE_NAMES,
    SYNTHETIC_LABEL,
    SyntheticPatient,
    age_group,
    generate_synthetic,
)
from .metrics import (
    brier_score,
    calibration_bins,
    expected_calibration_error,
    fairness_gaps,
    roc_auc,
    subgroup_metrics,
    threshold_metrics,
    threshold_table,
)
from .model import LogisticRegressionGD, Standardizer, log_loss

__all__ = ["stratified_split", "run_pipeline", "DISCLAIMER"]

DISCLAIMER = (
    "NOT A MEDICAL DEVICE. This is a synthetic-data teaching demo by "
    "AtillAI (https://atillai.ir). It must not be used for diagnosis, "
    "screening, triage, or treatment decisions, and its numbers are not "
    "clinical evidence."
)


def stratified_split(
    patients: Sequence[SyntheticPatient],
    test_fraction: float = 0.25,
    seed: int = 42,
) -> tuple[list[SyntheticPatient], list[SyntheticPatient]]:
    """Seeded stratified train/test split (class ratio preserved).

    Each class is shuffled separately with ``random.Random(seed)`` and the
    first ``round(test_fraction * n_class)`` members (at least 1, at most
    ``n_class - 1``) go to the test set.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = random.Random(seed)
    train: list[SyntheticPatient] = []
    test: list[SyntheticPatient] = []
    for label in (0, 1):
        members = [p for p in patients if p.label == label]
        if len(members) < 2:
            raise ValueError(
                f"need at least 2 records of class {label} to split, "
                f"got {len(members)}"
            )
        rng.shuffle(members)
        n_test = min(len(members) - 1, max(1, round(test_fraction * len(members))))
        test.extend(members[:n_test])
        train.extend(members[n_test:])
    return train, test


def run_pipeline(
    n: int = 800,
    seed: int = 42,
    test_fraction: float = 0.25,
    threshold: float = 0.5,
    learning_rate: float = 0.5,
    epochs: int = 300,
    l2: float = 0.01,
    patients: Optional[Sequence[SyntheticPatient]] = None,
) -> dict:
    """Generate (or accept) synthetic data, train, and evaluate on test.

    Returns a JSON-serialisable dict with the data summary, fitted
    coefficients (standardised scale, plus odds ratios per 1 SD), headline
    test metrics, calibration bins, the threshold table, and subgroup /
    fairness tables by sex and by age group.  ``synthetic`` is always
    ``True`` and the disclaimer travels inside the result.
    """
    data = list(patients) if patients is not None else generate_synthetic(n, seed)
    train, test = stratified_split(data, test_fraction=test_fraction, seed=seed)

    scaler = Standardizer()
    X_train = scaler.fit_transform([p.features for p in train])
    X_test = scaler.transform([p.features for p in test])
    y_train = [p.label for p in train]
    y_test = [p.label for p in test]

    model = LogisticRegressionGD(
        learning_rate=learning_rate, epochs=epochs, l2=l2
    ).fit(X_train, y_train)
    test_prob = model.predict_proba(X_test)
    train_prob = model.predict_proba(X_train)

    by_sex = subgroup_metrics(y_test, test_prob, [p.sex for p in test], threshold)
    by_age_raw = subgroup_metrics(
        y_test, test_prob, [age_group(p.age_years) for p in test], threshold
    )
    # Present age bands in age order, not lexicographic order.
    by_age = {band: by_age_raw[band] for band in ("<40", "40-59", "60+")
              if band in by_age_raw}
    return {
        "synthetic": True,
        "synthetic_label": SYNTHETIC_LABEL,
        "disclaimer": DISCLAIMER,
        "seed": seed,
        "threshold": threshold,
        "data": {
            "n_total": len(data),
            "n_train": len(train),
            "n_test": len(test),
            "prevalence_total": sum(p.label for p in data) / len(data),
            "prevalence_train": sum(y_train) / len(y_train),
            "prevalence_test": sum(y_test) / len(y_test),
            "features": list(FEATURE_NAMES),
        },
        "training": {
            "learning_rate": learning_rate,
            "epochs": epochs,
            "l2": l2,
            "first_epoch_objective": model.loss_history_[0],
            "final_objective": model.loss_history_[-1],
            "train_log_loss": log_loss(y_train, train_prob),
            "train_roc_auc": roc_auc(y_train, train_prob),
        },
        "coefficients": [
            {
                "feature": name,
                "coefficient_standardised": w,
                "odds_ratio_per_sd": math.exp(w),
                "train_mean": mean,
                "train_sd": sd,
            }
            for name, w, mean, sd in zip(
                FEATURE_NAMES, model.weights_, scaler.means, scaler.sds
            )
        ],
        "intercept_standardised": model.intercept_,
        "test_metrics": {
            "roc_auc": roc_auc(y_test, test_prob),
            "brier_score": brier_score(y_test, test_prob),
            "ece": expected_calibration_error(y_test, test_prob),
            "log_loss": log_loss(y_test, test_prob),
            **threshold_metrics(y_test, test_prob, threshold),
        },
        "calibration_bins": calibration_bins(y_test, test_prob),
        "threshold_table": threshold_table(y_test, test_prob),
        "subgroups": {
            "by_sex": by_sex,
            "by_age_group": by_age,
            "fairness_gaps_by_sex": fairness_gaps(by_sex),
            "fairness_gaps_by_age_group": fairness_gaps(by_age),
        },
    }

"""disease-diagnosis-ml: disease-risk model pipeline on SYNTHETIC data.

Pure standard-library Python (>= 3.10), zero dependencies.  Logistic
regression from scratch (gradient descent + L2), stratified train/test
split, leakage-free standardisation, AUC / sensitivity / specificity /
PPV / NPV, calibration bins + Brier score, threshold analysis, subgroup
fairness metrics, and a generated model card.

Honest scope: this is a teaching demo by AtillAI (https://atillai.ir) on
clearly labelled synthetic data.  It is NOT a medical device and must not
be used for diagnosis, screening, or treatment decisions.
"""

__version__ = "0.1.0"

from .data import (
    FEATURE_NAMES,
    SYNTHETIC_LABEL,
    SyntheticPatient,
    age_group,
    generate_synthetic,
    synthetic_csv_text,
)
from .metrics import (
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
from .model import LogisticRegressionGD, Standardizer, log_loss, sigmoid
from .model_card import render_model_card
from .pipeline import DISCLAIMER, run_pipeline, stratified_split
from .report import render_markdown

__all__ = [
    "__version__",
    "DISCLAIMER",
    "FEATURE_NAMES",
    "SYNTHETIC_LABEL",
    "LogisticRegressionGD",
    "Standardizer",
    "SyntheticPatient",
    "age_group",
    "brier_score",
    "calibration_bins",
    "confusion_at_threshold",
    "expected_calibration_error",
    "fairness_gaps",
    "generate_synthetic",
    "log_loss",
    "render_markdown",
    "render_model_card",
    "roc_auc",
    "run_pipeline",
    "sigmoid",
    "stratified_split",
    "subgroup_metrics",
    "synthetic_csv_text",
    "threshold_metrics",
    "threshold_table",
]

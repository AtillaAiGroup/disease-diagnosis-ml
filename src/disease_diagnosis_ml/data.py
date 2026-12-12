"""Synthetic data generation — clearly labelled, never real patients.

The data-generating process is written down here in full so the demo is
auditable: covariates are drawn from simple distributions, a *known* true
logit is computed from them, and the label is a Bernoulli draw from
``sigmoid(true_logit)``.  Because the true model is logistic, a correctly
implemented logistic regression should recover coefficients close to the
true ones (up to standardisation and sampling noise) — a useful sanity
check, and the reason synthetic data is used for this teaching sample.

⚠️ SYNTHETIC DEMO DATA ONLY.  No real person is represented.  Nothing in
this module is a medical device, a diagnostic, or clinical evidence.
"""

from __future__ import annotations

import csv
import io
import math
import random
from dataclasses import dataclass
from typing import Sequence

__all__ = [
    "FEATURE_NAMES",
    "TRUE_COEFFICIENTS",
    "SyntheticPatient",
    "age_group",
    "generate_synthetic",
    "synthetic_csv_text",
    "SYNTHETIC_LABEL",
]

SYNTHETIC_LABEL = "SYNTHETIC DEMO DATA — not real patients, not clinical evidence"

#: Model input features, in order. ``sex`` is 1 = female, 0 = male in the
#: synthetic coding (an arbitrary demo coding, documented here and in the
#: model card); it is also used, with age group, for subgroup reporting.
FEATURE_NAMES: tuple[str, ...] = (
    "age_years",
    "sex_female",
    "bmi",
    "systolic_bp",
    "fasting_glucose",
    "total_cholesterol",
    "smoker",
    "family_history",
)

#: True coefficients on the *raw* feature scale used to generate labels,
#: plus the intercept.  These are invented teaching values, chosen so the
#: synthetic prevalence is moderate; they are not estimates from any study.
TRUE_INTERCEPT = -10.4
TRUE_COEFFICIENTS: dict[str, float] = {
    "age_years": 0.055,
    "sex_female": -0.30,
    "bmi": 0.075,
    "systolic_bp": 0.015,
    "fasting_glucose": 0.018,
    "total_cholesterol": 0.005,
    "smoker": 0.70,
    "family_history": 0.80,
}


@dataclass(frozen=True)
class SyntheticPatient:
    """One synthetic record. ``synthetic`` is always True by construction."""

    features: tuple[float, ...]
    label: int  # 1 = synthetic "disease" outcome, 0 = no outcome
    sex: str  # "female" | "male" (synthetic attribute, for subgroup audit)
    age_years: float
    synthetic: bool = True

    def feature_dict(self) -> dict[str, float]:
        return dict(zip(FEATURE_NAMES, self.features))


def age_group(age_years: float) -> str:
    """Age band used for subgroup / fairness reporting."""
    if age_years < 40:
        return "<40"
    if age_years < 60:
        return "40-59"
    return "60+"


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def generate_synthetic(n: int = 800, seed: int = 42) -> list[SyntheticPatient]:
    """Generate ``n`` labelled-synthetic records deterministically.

    Same ``(n, seed)`` always yields the same records, in the same order
    (``random.Random(seed)``; no global RNG state is touched).
    """
    if n < 20:
        raise ValueError(f"n must be at least 20 for a train/test split, got {n}")
    rng = random.Random(seed)
    patients: list[SyntheticPatient] = []
    for _ in range(n):
        age = _clip(rng.gauss(52.0, 14.0), 18.0, 90.0)
        sex_female = 1.0 if rng.random() < 0.52 else 0.0
        bmi = _clip(rng.gauss(27.5, 4.5), 16.0, 45.0)
        systolic = _clip(rng.gauss(122.0 + 0.35 * (age - 52.0), 15.0), 85.0, 200.0)
        glucose = _clip(rng.gauss(98.0 + 0.6 * (bmi - 27.5), 18.0), 60.0, 220.0)
        cholesterol = _clip(rng.gauss(195.0, 38.0), 110.0, 330.0)
        smoker = 1.0 if rng.random() < 0.22 else 0.0
        family = 1.0 if rng.random() < 0.30 else 0.0
        values = {
            "age_years": age,
            "sex_female": sex_female,
            "bmi": bmi,
            "systolic_bp": systolic,
            "fasting_glucose": glucose,
            "total_cholesterol": cholesterol,
            "smoker": smoker,
            "family_history": family,
        }
        logit = TRUE_INTERCEPT + sum(
            TRUE_COEFFICIENTS[name] * values[name] for name in FEATURE_NAMES
        )
        label = 1 if rng.random() < _sigmoid(logit) else 0
        patients.append(
            SyntheticPatient(
                features=tuple(values[name] for name in FEATURE_NAMES),
                label=label,
                sex="female" if sex_female else "male",
                age_years=age,
            )
        )
    return patients


def synthetic_csv_text(patients: Sequence[SyntheticPatient]) -> str:
    """Serialise synthetic records to CSV text with a SYNTHETIC header.

    The first lines are ``#`` comments carrying the synthetic-data label and
    the not-a-medical-device disclaimer, so the labelling travels with the
    file wherever it is copied.
    """
    buf = io.StringIO()
    buf.write(f"# {SYNTHETIC_LABEL}\n")
    buf.write(
        "# NOT a medical device. Not for diagnosis, screening, or treatment.\n"
    )
    buf.write("# Generated in-code by disease_diagnosis_ml.data.generate_synthetic\n")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow([*FEATURE_NAMES, "label", "sex", "age_group", "synthetic"])
    for p in patients:
        writer.writerow(
            [f"{v:.4f}" for v in p.features]
            + [p.label, p.sex, age_group(p.age_years), "SYNTHETIC"]
        )
    return buf.getvalue()

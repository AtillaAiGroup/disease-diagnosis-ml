"""Logistic regression from scratch (full-batch gradient descent + L2).

Pure standard library: no NumPy, no scikit-learn.  The model is

    p(y = 1 | x) = sigmoid(b + w · z),   z = (x - mean) / sd

where ``mean``/``sd`` are the *training-set* feature means and standard
deviations (see :class:`Standardizer`), so no information leaks from the
test set into preprocessing.  Training minimises the mean log-loss plus an
L2 penalty ``(l2 / 2) * ||w||^2`` (the intercept is not penalised) by
full-batch gradient descent with a fixed learning rate.  Everything is
deterministic: weights start at zero and there is no shuffling, so the same
training data and hyper-parameters always give bit-identical weights.

⚠️ Demo code on synthetic data.  Not a medical device; not for diagnosis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

__all__ = ["Standardizer", "LogisticRegressionGD", "sigmoid", "log_loss"]


def sigmoid(z: float) -> float:
    """Numerically stable logistic function ``1 / (1 + exp(-z))``."""
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def log_loss(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    """Mean binary log-loss (cross-entropy), probabilities clipped to
    ``[1e-15, 1 - 1e-15]`` so a confident wrong prediction is heavily but
    finitely penalised."""
    if len(y_true) != len(y_prob) or not y_true:
        raise ValueError("y_true and y_prob must be non-empty and equal length")
    total = 0.0
    for y, p in zip(y_true, y_prob):
        p = min(1.0 - 1e-15, max(1e-15, float(p)))
        total += -(y * math.log(p) + (1 - y) * math.log(1.0 - p))
    return total / len(y_true)


@dataclass
class Standardizer:
    """Z-score standardisation fitted on training data only.

    Uses the population standard deviation (dividing by ``n``); a constant
    feature gets ``sd = 1.0`` so it standardises to all zeros instead of
    dividing by zero.
    """

    means: list[float] = field(default_factory=list)
    sds: list[float] = field(default_factory=list)

    def fit(self, X: Sequence[Sequence[float]]) -> "Standardizer":
        rows = [list(map(float, row)) for row in X]
        if not rows:
            raise ValueError("cannot fit Standardizer on empty data")
        width = len(rows[0])
        if width == 0 or any(len(r) != width for r in rows):
            raise ValueError("all rows must have the same non-zero width")
        n = len(rows)
        self.means = [sum(r[j] for r in rows) / n for j in range(width)]
        self.sds = []
        for j in range(width):
            var = sum((r[j] - self.means[j]) ** 2 for r in rows) / n
            sd = math.sqrt(var)
            self.sds.append(sd if sd > 0 else 1.0)
        return self

    def transform_row(self, row: Sequence[float]) -> list[float]:
        if not self.means:
            raise ValueError("Standardizer is not fitted yet")
        if len(row) != len(self.means):
            raise ValueError(
                f"expected {len(self.means)} features, got {len(row)}"
            )
        return [(float(v) - m) / s for v, m, s in zip(row, self.means, self.sds)]

    def transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [self.transform_row(row) for row in X]

    def fit_transform(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.fit(X).transform(X)


@dataclass
class LogisticRegressionGD:
    """L2-regularised logistic regression trained by gradient descent.

    Parameters
    ----------
    learning_rate:
        Fixed step size for full-batch gradient descent (on standardised
        features, 0.1–0.5 is a sane range for this demo).
    epochs:
        Number of full passes over the training set.
    l2:
        L2 penalty strength λ in ``mean log-loss + (λ/2)·||w||²``.
        ``l2=0`` disables regularisation.  The intercept is never penalised.

    Attributes after :meth:`fit`: ``weights_``, ``intercept_`` and
    ``loss_history_`` (penalised training objective after each epoch).
    """

    learning_rate: float = 0.5
    epochs: int = 300
    l2: float = 0.01
    weights_: list[float] = field(default_factory=list)
    intercept_: float = 0.0
    loss_history_: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if self.epochs < 1:
            raise ValueError("epochs must be at least 1")
        if self.l2 < 0:
            raise ValueError("l2 must be non-negative")

    def fit(
        self, X: Sequence[Sequence[float]], y: Sequence[int]
    ) -> "LogisticRegressionGD":
        """Fit on already-standardised features ``X`` with 0/1 labels ``y``."""
        rows = [list(map(float, row)) for row in X]
        labels = list(y)
        if not rows or len(rows) != len(labels):
            raise ValueError("X and y must be non-empty and equal length")
        if any(v not in (0, 1) for v in labels):
            raise ValueError("y must contain only 0/1")
        if sum(labels) == 0 or sum(labels) == len(labels):
            raise ValueError("both classes (0 and 1) are required to fit")
        width = len(rows[0])
        if width == 0 or any(len(r) != width for r in rows):
            raise ValueError("all rows must have the same non-zero width")

        n = len(rows)
        w = [0.0] * width
        b = 0.0
        self.loss_history_ = []
        for _ in range(self.epochs):
            grad_w = [0.0] * width
            grad_b = 0.0
            for row, label in zip(rows, labels):
                p = sigmoid(b + sum(wj * xj for wj, xj in zip(w, row)))
                err = p - label  # d(log-loss)/d(logit)
                grad_b += err
                for j in range(width):
                    grad_w[j] += err * row[j]
            # Mean gradient + L2 gradient (intercept unpenalised).
            b -= self.learning_rate * (grad_b / n)
            for j in range(width):
                w[j] -= self.learning_rate * (grad_w[j] / n + self.l2 * w[j])
            probs = [sigmoid(b + sum(wj * xj for wj, xj in zip(w, row)))
                     for row in rows]
            penalty = 0.5 * self.l2 * sum(wj * wj for wj in w)
            self.loss_history_.append(log_loss(labels, probs) + penalty)
        self.weights_ = w
        self.intercept_ = b
        return self

    def predict_proba_row(self, row: Sequence[float]) -> float:
        if not self.weights_:
            raise ValueError("model is not fitted yet")
        if len(row) != len(self.weights_):
            raise ValueError(
                f"expected {len(self.weights_)} features, got {len(row)}"
            )
        return sigmoid(
            self.intercept_
            + sum(wj * float(xj) for wj, xj in zip(self.weights_, row))
        )

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [self.predict_proba_row(row) for row in X]

    def predict(
        self, X: Sequence[Sequence[float]], threshold: float = 0.5
    ) -> list[int]:
        """Predicted class: 1 iff predicted probability >= ``threshold``."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        return [1 if p >= threshold else 0 for p in self.predict_proba(X)]

"""Logistic regression + standardiser tests (hand-checkable cases)."""

import math

import pytest

from disease_diagnosis_ml.model import (
    LogisticRegressionGD,
    Standardizer,
    log_loss,
    sigmoid,
)


def test_sigmoid_known_values():
    assert sigmoid(0.0) == 0.5
    assert sigmoid(2.0) == pytest.approx(0.8807970779778823)
    assert sigmoid(-2.0) == pytest.approx(1.0 - 0.8807970779778823)
    # Extreme logits must not overflow.
    assert sigmoid(1000.0) == 1.0
    assert sigmoid(-1000.0) == 0.0


def test_log_loss_hand_checked():
    # -(ln 0.9 + ln 0.9) / 2 = -ln 0.9
    assert log_loss([1, 0], [0.9, 0.1]) == pytest.approx(-math.log(0.9))
    assert log_loss([1, 0], [0.5, 0.5]) == pytest.approx(math.log(2))


def test_standardizer_hand_checked():
    scaler = Standardizer().fit([[1.0, 10.0], [3.0, 10.0], [5.0, 10.0]])
    assert scaler.means == [3.0, 10.0]
    # Population SD of [1,3,5] = sqrt(8/3); constant feature -> sd 1.0.
    assert scaler.sds[0] == pytest.approx(math.sqrt(8.0 / 3.0))
    assert scaler.sds[1] == 1.0
    row = scaler.transform_row([5.0, 10.0])
    assert row[0] == pytest.approx(2.0 / math.sqrt(8.0 / 3.0))
    assert row[1] == 0.0


def test_standardizer_unfitted_and_width_errors():
    with pytest.raises(ValueError):
        Standardizer().transform_row([1.0])
    scaler = Standardizer().fit([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError):
        scaler.transform_row([1.0])
    with pytest.raises(ValueError):
        Standardizer().fit([])


def test_logistic_regression_learns_separable_data():
    # Perfectly separable: label = 1 iff x1 + x2 > 0.
    X = [[-2.0, -1.0], [-1.0, -2.0], [-1.5, 0.0], [0.0, -1.5],
         [2.0, 1.0], [1.0, 2.0], [1.5, 0.0], [0.0, 1.5]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    model = LogisticRegressionGD(learning_rate=0.5, epochs=300, l2=0.001).fit(X, y)
    assert model.predict(X) == y  # 100% training accuracy
    probs = model.predict_proba(X)
    assert all(p < 0.5 for p in probs[:4])
    assert all(p > 0.5 for p in probs[4:])
    assert model.weights_[0] > 0 and model.weights_[1] > 0
    # Objective decreases (first vs last, and broadly monotonically here).
    assert model.loss_history_[-1] < model.loss_history_[0]
    assert model.loss_history_[-1] < 0.2


def test_logistic_regression_recovers_direction_and_intercept():
    # Single feature, positives centred at +1, negatives at -1, balanced.
    X = [[-2.0], [-1.0], [-0.5], [0.5], [1.0], [2.0]]
    y = [0, 0, 0, 1, 1, 1]
    model = LogisticRegressionGD(learning_rate=0.5, epochs=400, l2=0.0).fit(X, y)
    assert model.weights_[0] > 0
    assert model.intercept_ == pytest.approx(0.0, abs=0.05)  # symmetric data
    assert model.predict_proba_row([0.0]) == pytest.approx(0.5, abs=0.03)


def test_l2_shrinks_weights():
    X = [[-2.0], [-1.0], [1.0], [2.0]] * 5
    y = [0, 0, 1, 1] * 5
    weak = LogisticRegressionGD(learning_rate=0.5, epochs=300, l2=0.0).fit(X, y)
    strong = LogisticRegressionGD(learning_rate=0.5, epochs=300, l2=1.0).fit(X, y)
    assert 0 < strong.weights_[0] < weak.weights_[0]


def test_training_is_deterministic():
    X = [[-1.0, 0.5], [0.2, -0.3], [1.0, 1.0], [-0.5, -1.0], [0.8, 0.1]]
    y = [0, 0, 1, 0, 1]
    a = LogisticRegressionGD(epochs=50).fit(X, y)
    b = LogisticRegressionGD(epochs=50).fit(X, y)
    assert a.weights_ == b.weights_
    assert a.intercept_ == b.intercept_
    assert a.loss_history_ == b.loss_history_


def test_model_validation_errors():
    with pytest.raises(ValueError):
        LogisticRegressionGD(learning_rate=0)
    with pytest.raises(ValueError):
        LogisticRegressionGD(l2=-0.1)
    with pytest.raises(ValueError):
        LogisticRegressionGD().fit([[1.0], [2.0]], [1, 1])  # single class
    with pytest.raises(ValueError):
        LogisticRegressionGD().fit([[1.0]], [0, 1])  # length mismatch
    with pytest.raises(ValueError):
        LogisticRegressionGD().predict_proba_row([1.0])  # not fitted

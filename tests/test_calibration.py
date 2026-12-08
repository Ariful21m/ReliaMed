import numpy as np
import pytest

from reliamed import (TemperatureScaler, brier_score, classwise_ece, expected_calibration_error,
                      maximum_calibration_error, negative_log_likelihood, reliability_curve)
from reliamed._utils import softmax
from reliamed.datasets import synthetic_overconfident_predictions


def calibrated_sample(n=20000, k=3, seed=0):
    rng = np.random.default_rng(seed)
    p = softmax(rng.normal(0, 2, (n, k)), axis=1)
    y = np.array([rng.choice(k, p=row) for row in p])
    return y, p


def test_perfectly_calibrated_has_small_ece():
    y, p = calibrated_sample()
    assert expected_calibration_error(y, p) < 0.02


def test_ece_hand_computed():
    # two bins of 0.9 confidence: one correct one wrong -> acc 0.5, gap 0.4
    p = np.array([[0.9, 0.1], [0.9, 0.1]])
    y = np.array([0, 1])
    assert expected_calibration_error(y, p, n_bins=10) == pytest.approx(0.4)
    assert maximum_calibration_error(y, p, n_bins=10) == pytest.approx(0.4)


def test_overconfident_model_detected_and_fixed_by_temperature():
    y, p, _ = synthetic_overconfident_predictions(n=4000)
    before = expected_calibration_error(y, p)
    assert before > 0.05
    ts = TemperatureScaler().fit(p, y, from_probs=True)
    assert ts.temperature > 1.5  # softens an over-confident model
    after_p = ts.transform(p, from_probs=True)
    assert expected_calibration_error(y, after_p) < before / 2
    assert negative_log_likelihood(y, after_p) < negative_log_likelihood(y, p)
    np.testing.assert_array_equal(after_p.argmax(1), p.argmax(1))  # accuracy unchanged


def test_temperature_recovers_known_value():
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 2, (20000, 4))
    y = np.array([rng.choice(4, p=row) for row in softmax(logits, 1)])
    ts = TemperatureScaler().fit(logits * 3.0, y)
    assert ts.temperature == pytest.approx(3.0, rel=0.08)


def test_binary_vector_input():
    p = np.array([0.1, 0.8, 0.6, 0.3])
    y = np.array([0, 1, 1, 0])
    curve = reliability_curve(y, p, n_bins=5)
    assert curve["count"].sum() == 4
    assert 0 <= expected_calibration_error(y, p) <= 1


def test_brier_bounds():
    y = np.array([0, 1])
    assert brier_score(y, np.array([[1.0, 0.0], [0.0, 1.0]])) == 0
    assert brier_score(y, np.array([[0.0, 1.0], [1.0, 0.0]])) == pytest.approx(2.0)


def test_classwise_ece_runs():
    y, p = calibrated_sample(5000)
    assert 0 <= classwise_ece(y, p) < 0.05


def test_quantile_strategy():
    y, p, _ = synthetic_overconfident_predictions(n=1000)
    assert expected_calibration_error(y, p, strategy="quantile") > 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1], np.array([[0.5, 0.6], [0.5, 0.5]]))  # rows not summing to 1
    with pytest.raises(ValueError):
        expected_calibration_error([0, 1, 2], np.array([[0.5, 0.5], [0.5, 0.5]]))  # length mismatch
    with pytest.raises(ValueError):
        expected_calibration_error([0, 5], np.array([[0.5, 0.5], [0.5, 0.5]]))  # label out of range

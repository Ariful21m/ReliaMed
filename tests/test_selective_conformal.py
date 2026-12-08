import numpy as np
import pytest

from reliamed import (SplitConformalClassifier, accuracy_at_coverage, aurc, average_set_size,
                      empirical_coverage, excess_aurc, risk_coverage_curve)
from reliamed.datasets import synthetic_overconfident_predictions


def test_risk_coverage_monotone_example():
    # confident cases correct, unconfident case wrong -> ideal ranking
    p = np.array([[0.95, 0.05], [0.9, 0.1], [0.55, 0.45]])
    y = np.array([0, 0, 1])
    curve = risk_coverage_curve(y, p)
    np.testing.assert_allclose(curve["risk"], [0, 0, 1 / 3])
    assert excess_aurc(y, p) == pytest.approx(0.0)
    assert aurc(y, p) == pytest.approx(1 / 9)


def test_bad_ranking_has_positive_eaurc():
    p = np.array([[0.95, 0.05], [0.6, 0.4], [0.55, 0.45]])
    y = np.array([1, 0, 0])  # most confident case is wrong
    assert excess_aurc(y, p) > 0


def test_accuracy_at_coverage_improves():
    y, p, _ = synthetic_overconfident_predictions(n=3000)
    full = accuracy_at_coverage(y, p, 1.0)
    assert accuracy_at_coverage(y, p, 0.5) > full


@pytest.mark.parametrize("method", ["lac", "aps"])
@pytest.mark.parametrize("alpha", [0.05, 0.1, 0.2])
def test_conformal_coverage_guarantee(method, alpha):
    y, p, _ = synthetic_overconfident_predictions(n=6000, seed=3)
    cal, test = slice(0, 3000), slice(3000, None)
    cp = SplitConformalClassifier(alpha=alpha, method=method).fit(p[cal], y[cal])
    sets = cp.predict_sets(p[test])
    cov = empirical_coverage(sets, y[test])
    assert cov >= 1 - alpha - 0.025  # finite-sample guarantee, small slack for randomness
    assert 1 <= average_set_size(sets) <= p.shape[1]
    assert sets.any(axis=1).all()


def test_smaller_alpha_gives_larger_sets():
    y, p, _ = synthetic_overconfident_predictions(n=4000, seed=5)
    sizes = []
    for alpha in (0.3, 0.1, 0.02):
        cp = SplitConformalClassifier(alpha=alpha).fit(p[:2000], y[:2000])
        sizes.append(average_set_size(cp.predict_sets(p[2000:])))
    assert sizes[0] <= sizes[1] <= sizes[2]


def test_conformal_errors():
    with pytest.raises(RuntimeError):
        SplitConformalClassifier().predict_sets(np.array([[0.5, 0.5]]))
    with pytest.raises(ValueError):
        SplitConformalClassifier(method="nope").fit(np.array([[0.5, 0.5]] * 30), np.zeros(30, int))

import numpy as np
import pytest

from outage.evaluation.metrics import point_metrics


def test_perfect_forecast_scores_zero():
    y = np.linspace(0, 0.5, 50)
    m = point_metrics(y, y)
    assert m["mae"] == m["rmse"] == m["mae_top_decile"] == m["bias"] == 0


def test_known_values():
    m = point_metrics([0.0, 0.0, 0.0, 1.0], [0.1, 0.1, 0.1, 0.5])
    assert m["mae"] == pytest.approx((0.3 + 0.5) / 4)
    assert m["rmse"] == pytest.approx(np.sqrt((3 * 0.01 + 0.25) / 4))
    assert m["bias"] == pytest.approx((0.3 - 0.5) / 4)
    assert m["n_top_decile"] == 1 and m["mae_top_decile"] == pytest.approx(0.5)


def test_top_decile_is_chosen_by_the_true_value_not_the_prediction():
    y = np.arange(100) / 100
    p = y[::-1].copy()  # the largest predictions sit on the smallest true values
    m = point_metrics(y, p)
    assert m["n_top_decile"] == 10
    assert m["mae_top_decile"] == pytest.approx(np.abs(p[90:] - y[90:]).mean())


def test_predicting_small_everywhere_is_exposed_by_the_top_decile():
    rng = np.random.default_rng(0)
    y = rng.lognormal(-5, 1.5, 2000).clip(0, 1)  # skewed like peak_frac
    m = point_metrics(y, np.full_like(y, np.median(y)))
    assert m["mae_top_decile"] > 5 * m["mae"]


@pytest.mark.parametrize(
    "y, p",
    [([0.1, np.nan], [0.1, 0.2]), ([0.1, 0.2], [0.1, np.nan]), ([0.1], [0.1, 0.2]), ([], [])],
)
def test_bad_input_is_rejected(y, p):
    with pytest.raises(ValueError):
        point_metrics(y, p)

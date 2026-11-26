"""Tests for spacelab.py. Run with: python -m pytest -v"""
import numpy as np
import pandas as pd
import pytest

from spacelab import (
    cv_r2, fit_least_squares, is_calculated, kfold_indices, poly_columns, predict,
    r2_score, ridge_fit, rmse,
)


def test_is_calculated_reads_the_nasa_source_link():
    links = pd.Series([
        '<a refstr=CALCULATED_VALUE href=/docs/pscp_calc.html>Calculated Value</a>',
        '<a refstr=ROWE_ET_AL__2014 href=https://ui.adsabs.harvard.edu>Rowe et al. 2014</a>',
        np.nan,
    ])
    assert is_calculated(links).tolist() == [True, False, False]


def test_least_squares_rediscovers_a_power_law():
    # Fake planets that follow Kepler's third law exactly: P = 365.25 * a^1.5 * M^-0.5 (days).
    rng = np.random.default_rng(0)
    a = rng.uniform(0.01, 5, 200)          # distance from the star (AU)
    m = rng.uniform(0.2, 2, 200)           # star mass (Sun = 1)
    period = 365.25 * a ** 1.5 * m ** -0.5
    x = np.column_stack([np.log10(a), np.log10(m)])
    w = fit_least_squares(x, np.log10(period))
    assert w == pytest.approx([np.log10(365.25), 1.5, -0.5])


def test_metrics():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2_score(y, y) == pytest.approx(1.0)
    assert r2_score(y, np.full(4, 2.5)) == pytest.approx(0.0)
    assert rmse(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == pytest.approx(np.sqrt(12.5))


def test_predict():
    assert predict(np.array([[2.0, 3.0]]), np.array([1.0, 10.0, 100.0]))[0] == pytest.approx(321.0)


def test_ridge_with_zero_penalty_is_least_squares():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 3))
    y = x @ np.array([1.0, -2.0, 0.5]) + 4 + rng.normal(0, 0.1, 50)
    assert ridge_fit(x, y, lam=0.0) == pytest.approx(fit_least_squares(x, y))


def test_ridge_shrinks_weights_but_not_b():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(80, 2))
    y = x @ np.array([3.0, -3.0]) + 100 + rng.normal(0, 0.1, 80)
    big = ridge_fit(x, y, lam=1e6)
    assert np.all(np.abs(big[1:]) < 0.01)          # weights pushed to ~0
    assert big[0] == pytest.approx(y.mean(), rel=1e-3)   # b stays at the average


def test_poly_columns():
    cols = poly_columns(np.array([2.0]), degree=3)
    assert cols.tolist() == [[2.0, 4.0, 8.0]]


def test_kfold_and_cv():
    folds = kfold_indices(10, k=5, seed=0)
    assert sorted(np.concatenate([t for _, t in folds]).tolist()) == list(range(10))
    x = np.arange(20.0).reshape(-1, 1)
    scores = cv_r2(x, 2 * x[:, 0] + 1, k=5, seed=0)
    assert scores == pytest.approx([1.0] * 5)

"""Tests for the benchmark protocol itself.

A forecasting benchmark can be wrong in ways that produce beautiful numbers.
These tests target exactly those ways.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import metrics as M                                  # noqa: E402
from arms import classical, gbm                      # noqa: E402
from data import rolling_origin_folds               # noqa: E402
from reconcile import build_hierarchy, coherence_error, reconcile  # noqa: E402


# --------------------------------------------------------------- the protocol
def test_folds_never_train_on_the_future():
    folds = rolling_origin_folds(1200, horizon=28, n_folds=3, stride=28)
    for train_end, test_end in folds:
        assert train_end < test_end
        assert test_end - train_end == 28
    # folds must move forward in time and not overlap in their test windows
    ends = [t for _, t in folds]
    assert ends == sorted(ends)
    assert len(set(ends)) == len(ends)


def test_last_fold_uses_all_data():
    folds = rolling_origin_folds(1200, horizon=28, n_folds=3, stride=28)
    assert folds[-1][1] == 1200


def test_folds_reject_impossible_configurations():
    with pytest.raises(ValueError):
        rolling_origin_folds(100, horizon=28, n_folds=5, stride=28)


# ------------------------------------------------------------------- metrics
def test_rmsse_of_the_naive_forecast_is_about_one():
    """RMSSE is scaled BY the naive forecast, so the naive forecast must score
    ~1. If this drifts, the scaling denominator is wrong and every reported
    number is meaningless."""
    rng = np.random.default_rng(0)
    train = rng.poisson(3, size=(50, 400)).astype(float)
    actual = rng.poisson(3, size=(50, 28)).astype(float)
    naive = np.repeat(train[:, -1:], 28, axis=1)
    r = np.nanmean(M.rmsse(actual, naive, train))
    assert 0.8 < r < 1.3


def test_perfect_forecast_scores_zero():
    rng = np.random.default_rng(1)
    train = rng.poisson(2, size=(20, 300)).astype(float)
    actual = rng.poisson(2, size=(20, 28)).astype(float)
    assert np.nanmean(M.rmsse(actual, actual, train)) == pytest.approx(0.0)
    assert np.nanmean(M.mase(actual, actual, train)) == pytest.approx(0.0)


def test_rmsse_is_nan_for_constant_series_not_infinite():
    """A series that never moves has zero naive error; dividing by it must not
    produce inf and silently destroy the weighted average."""
    train = np.zeros((3, 100))
    actual = np.ones((3, 28))
    r = M.rmsse(actual, actual * 0, train)
    assert np.isnan(r).all()


def test_wrmsse_weights_sum_and_ignore_dead_series():
    rng = np.random.default_rng(2)
    train = rng.poisson(2, size=(10, 200)).astype(float)
    train[0] = 0.0                                    # a dead series
    price = np.full_like(train, 5.0)
    w = M.dollar_weights(train, price)
    assert w.sum() == pytest.approx(1.0)
    actual = rng.poisson(2, size=(10, 28)).astype(float)
    v = M.wrmsse(actual, actual, train, w)
    assert np.isfinite(v) and v == pytest.approx(0.0)


def test_mape_actually_breaks_on_zeros():
    """The claim in the README is testable, so it is tested."""
    actual = np.array([0.0, 0.0, 3.0, 5.0])
    pred = np.array([1.0, 0.5, 2.0, 6.0])
    r = M.mape_is_broken(actual, pred)
    assert not np.isfinite(r["mape_raw"])
    assert r["fraction_of_data_discarded"] == pytest.approx(0.5)


def test_pinball_is_minimised_at_the_true_quantile():
    rng = np.random.default_rng(3)
    y = rng.normal(0, 1, 200_000)
    q = 0.9
    true_q = np.quantile(y, q)
    best = M.pinball_loss(y, {q: np.full_like(y, true_q)})[q]
    for off in (-0.3, 0.3):
        worse = M.pinball_loss(y, {q: np.full_like(y, true_q + off)})[q]
        assert worse > best


# ---------------------------------------------------------------- leakage ---
def test_gbm_features_contain_no_lag_shorter_than_the_horizon():
    """The whole reason the GBM arm is a *direct* forecast. A lag < 28 would
    require the unknown future to score day 28."""
    assert min(gbm.LAGS) >= 28


def test_rolling_features_do_not_see_the_forecast_origin():
    """Construct a series where everything after `origin` is a huge spike. If a
    feature at t < origin has been contaminated, it will show it."""
    n_days = 500
    df = pd.DataFrame({
        "series": 0, "t": np.arange(n_days),
        "sales": np.r_[np.ones(400), np.full(100, 1000.0)],
        "price": 1.0, "wday": (np.arange(n_days) % 7) + 1,
        "month": 1, "year": 2020, "snap": 0, "is_event": 0,
        "dept_id": "D", "store_id": "S", "cat_id": "C", "state_id": "X",
    })
    f = gbm.build_features(df, horizon=28)
    before = f[f["t"] < 400]
    for col in ["rmean_7", "rmean_28", "lag_28", "rmax_28"]:
        v = before[col].dropna()
        assert (v <= 1.0 + 1e-9).all(), f"{col} leaked the post-origin spike"


# ---------------------------------------------------- classical arms sanity --
def test_seasonal_naive_repeats_the_last_week():
    train = np.arange(70, dtype=float).reshape(1, 70)
    p = classical.seasonal_naive(train, horizon=14, season=7)
    assert np.array_equal(p[0, :7], train[0, -7:])
    assert np.array_equal(p[0, 7:], train[0, -7:])


def test_tsb_decays_for_a_dying_item_and_croston_does_not():
    """The textbook difference between the two methods, as an executable
    assertion rather than a claim in a comment."""
    y = np.zeros((1, 300))
    y[0, :100:10] = 5.0            # demand only in the first 100 days
    c = classical.croston(y, 1)[0, 0]
    t = classical.tsb(y, 1)[0, 0]
    assert t < c


# ------------------------------------------------------------ reconciliation -
def test_reconciliation_produces_coherent_forecasts():
    ids = pd.DataFrame({
        "id": [f"i{i}" for i in range(12)],
        "item_id": [f"it{i}" for i in range(12)],
        "dept_id": ["D1"] * 6 + ["D2"] * 6,
        "cat_id": ["C1"] * 12,
        "store_id": (["S1"] * 3 + ["S2"] * 3) * 2,
        "state_id": ["ST"] * 12,
    })
    S, names, levels = build_hierarchy(ids)
    rng = np.random.default_rng(0)
    base = rng.gamma(2, 3, size=(S.shape[0], 7))
    assert coherence_error(base, S) > 0.1              # base is incoherent
    for method in ["bottom_up", "ols", "wls_struct"]:
        rec = reconcile(base, S, method)
        assert coherence_error(rec, S) < 1e-8, method


def test_summing_matrix_bottom_block_is_identity():
    ids = pd.DataFrame({"id": ["a", "b"], "item_id": ["a", "b"],
                        "dept_id": ["D", "D"], "cat_id": ["C", "C"],
                        "store_id": ["S", "S"], "state_id": ["X", "X"]})
    S, _, levels = build_hierarchy(ids)
    n = len(ids)
    assert np.array_equal(S[-n:], np.eye(n))
    assert levels[-1] == "bottom"

"""Arm 1 — classical baselines.

Every one of these is cheap, and at least one of them is genuinely hard to
beat. That is the point: a benchmark whose baseline is "predict 0" tells you
nothing, and a candidate who cannot say what their seasonal-naive score was
has not really measured anything.

  * seasonal_naive  — repeat the last observed week. Free, and the standard
                      reference point for daily retail.
  * naive_mean      — the last-28-day mean, held flat.
  * ets             — Holt-Winters exponential smoothing (additive, weekly).
  * croston / tsb   — the two classical *intermittent-demand* methods. Croston
                      splits the series into demand sizes and inter-arrival
                      intervals and smooths each separately. TSB replaces
                      Croston's interval smoothing with a demand *probability*,
                      which fixes Croston's well-known bias on series whose
                      demand is dying out — exactly the discontinued items in
                      this dataset.
"""
from __future__ import annotations

import numpy as np

from config import SEASON


def seasonal_naive(train: np.ndarray, horizon: int, season: int = SEASON) -> np.ndarray:
    """ŷ_{T+h} = y_{T+h-season}. Tiles the last `season` days across the horizon."""
    last = train[:, -season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last, (1, reps))[:, :horizon]


def naive_mean(train: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    m = train[:, -window:].mean(axis=1, keepdims=True)
    return np.repeat(m, horizon, axis=1)


def ets(train: np.ndarray, horizon: int, season: int = SEASON) -> np.ndarray:
    """Holt-Winters with additive weekly seasonality, fitted per series.

    Fitted on log1p(sales) and inverted, because the raw series is
    non-negative, over-dispersed and heteroskedastic — additive Holt-Winters
    on the raw scale happily forecasts negative demand. Falls back to
    seasonal-naive on series too short or too flat for the optimiser.
    """
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    out = np.zeros((train.shape[0], horizon))
    for i in range(train.shape[0]):
        y = train[i]
        nz = np.flatnonzero(y)
        y = y[nz[0]:] if len(nz) else y            # drop the leading dead zone
        if len(y) < 3 * season or y.std() == 0:
            out[i] = seasonal_naive(train[i:i + 1], horizon, season)[0]
            continue
        try:
            m = ExponentialSmoothing(np.log1p(y), trend=None, seasonal="add",
                                     seasonal_periods=season,
                                     initialization_method="estimated").fit()
            out[i] = np.clip(np.expm1(m.forecast(horizon)), 0, None)
        except Exception:
            out[i] = seasonal_naive(train[i:i + 1], horizon, season)[0]
    return out


def _croston_core(y: np.ndarray, alpha: float, variant: str) -> float:
    """Shared implementation. Returns the flat per-period forecast rate."""
    nz_idx = np.flatnonzero(y)
    if len(nz_idx) == 0:
        return 0.0
    if variant == "croston":
        sizes = y[nz_idx]
        intervals = np.diff(np.concatenate([[nz_idx[0]], nz_idx]))
        intervals = np.where(intervals == 0, 1, intervals)
        z = sizes[0]
        p = intervals[0] if len(intervals) else 1.0
        for s, itv in zip(sizes[1:], intervals[1:]):
            z += alpha * (s - z)          # smooth the demand size
            p += alpha * (itv - p)        # smooth the interval between demands
        return float(z / max(p, 1e-9))
    # TSB: smooth the demand size on demand periods, and the demand
    # *probability* on every period. The probability decays during a run of
    # zeros, so a dying item's forecast decays too — Croston's does not.
    z = float(y[nz_idx[0]])
    prob = 1.0 / max(nz_idx[0] + 1, 1)
    beta = alpha / 2
    for t in range(nz_idx[0], len(y)):
        if y[t] > 0:
            z += alpha * (y[t] - z)
            prob += beta * (1 - prob)
        else:
            prob += beta * (0 - prob)
    return float(z * prob)


def croston(train: np.ndarray, horizon: int, alpha: float = 0.1) -> np.ndarray:
    r = np.array([_croston_core(train[i], alpha, "croston") for i in range(len(train))])
    return np.repeat(r[:, None], horizon, axis=1)


def tsb(train: np.ndarray, horizon: int, alpha: float = 0.1) -> np.ndarray:
    r = np.array([_croston_core(train[i], alpha, "tsb") for i in range(len(train))])
    return np.repeat(r[:, None], horizon, axis=1)


ARMS = {
    "seasonal_naive": seasonal_naive,
    "naive_mean": naive_mean,
    "ets": ets,
    "croston": croston,
    "tsb": tsb,
}

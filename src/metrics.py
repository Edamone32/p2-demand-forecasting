"""Forecast accuracy metrics — and an explicit demonstration of why the
obvious ones are wrong for this problem.

THE METRIC ARGUMENT, IN ONE PLACE
---------------------------------
61% of the observations in this dataset are exactly zero.

  * **MAPE** = mean(|y-ŷ|/|y|) divides by y. On a zero-sales day that is a
    division by zero: undefined, or +inf if you let it through. The usual
    workarounds (drop the zeros, add epsilon) change the question being
    answered — dropping zeros evaluates only the days the item sold, which is
    precisely the easy subset. `mape_is_broken()` below computes it anyway so
    the failure is visible rather than asserted.

  * **RMSE** is defined, but it is not comparable across series. An item
    selling 200/day and one selling 0.3/day cannot be averaged on the same
    scale, and the aggregate would be entirely determined by the big sellers.

  * **RMSSE / MASE** fix that by dividing by the in-sample error of a naive
    forecast on *that same series*. The result is unitless and comparable, and
    it has a free interpretation: **< 1 means you beat the naive forecast**.

  * **WRMSSE** is what M5 actually scored: RMSSE per series, weighted by the
    series' share of dollar sales in the last 28 days of training. It answers
    "how much money does this error cost?" instead of "how many units?".

  * **Pinball loss** scores quantile forecasts. Inventory decisions need the
    90th percentile, not the mean, because the cost of a stockout and the cost
    of holding stock are not symmetric.
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
def _naive_scale(train: np.ndarray, season: int = 1) -> np.ndarray:
    """Denominator for the scaled errors: in-sample MSE of a seasonal-naive
    forecast, per series.

    M5 uses season=1 (a plain lag-1 random walk). Passing season=7 gives the
    Hyndman-Koehler seasonal MASE. Rows are series, columns are time.
    """
    diff = train[:, season:] - train[:, :-season]
    with np.errstate(invalid="ignore"):
        scale = np.nanmean(diff ** 2, axis=1)
    # A series that never changes (all-zero history) has scale 0 and would give
    # RMSSE = inf. M5's own rule: such series are excluded from scoring.
    return scale


def rmsse(actual: np.ndarray, pred: np.ndarray, train: np.ndarray,
          season: int = 1) -> np.ndarray:
    """Root Mean Squared Scaled Error, per series. Shape (n_series,)."""
    actual, pred, train = np.atleast_2d(actual), np.atleast_2d(pred), np.atleast_2d(train)
    num = np.mean((actual - pred) ** 2, axis=1)
    den = _naive_scale(train, season)
    out = np.full(len(num), np.nan)
    ok = den > 0
    out[ok] = np.sqrt(num[ok] / den[ok])
    return out


def mase(actual: np.ndarray, pred: np.ndarray, train: np.ndarray,
         season: int = 1) -> np.ndarray:
    """Mean Absolute Scaled Error, per series.

    Scaled by the in-sample MAE of the seasonal-naive forecast — which is the
    answer to "what is MASE scaled by?", a standard interview question.
    """
    actual, pred, train = np.atleast_2d(actual), np.atleast_2d(pred), np.atleast_2d(train)
    num = np.mean(np.abs(actual - pred), axis=1)
    den = np.nanmean(np.abs(train[:, season:] - train[:, :-season]), axis=1)
    out = np.full(len(num), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def wrmsse(actual: np.ndarray, pred: np.ndarray, train: np.ndarray,
           weights: np.ndarray, season: int = 1) -> float:
    """Weighted RMSSE — the M5 competition metric (single aggregation level).

    `weights` should already be normalised to sum to 1. Series whose scale is
    zero are dropped and the remaining weights renormalised, matching the
    competition's handling.
    """
    r = rmsse(actual, pred, train, season)
    ok = np.isfinite(r)
    w = weights[ok]
    if w.sum() == 0:
        return float("nan")
    return float(np.sum(w * r[ok]) / w.sum())


def dollar_weights(train: np.ndarray, price: np.ndarray, window: int = 28) -> np.ndarray:
    """M5's weighting: each series' share of total revenue over the last
    `window` days of the training period.

    Why revenue and not units: a forecast error on a ₹2000 item costs 1000x
    more than the same unit error on a ₹2 item. Weighting by units would let
    high-volume/low-value series dominate the score.
    """
    rev = (train[:, -window:] * price[:, -window:]).sum(axis=1)
    total = rev.sum()
    return rev / total if total > 0 else np.full(len(rev), 1 / len(rev))


# --------------------------------------------------------------------------- #
def pinball_loss(actual: np.ndarray, quantile_pred: dict[float, np.ndarray]) -> dict:
    """Quantile (pinball) loss.

        L_q(y, f) = q*(y-f)      if y >= f      (under-forecast: penalised by q)
                    (1-q)*(f-y)  if y <  f      (over-forecast: penalised by 1-q)

    At q=0.9 an under-forecast costs 9x an over-forecast of the same size,
    which is what makes the loss-minimising forecast the 90th percentile —
    exactly the safety-stock quantity an inventory planner wants.
    """
    out = {}
    for q, f in quantile_pred.items():
        d = actual - f
        out[q] = float(np.mean(np.maximum(q * d, (q - 1) * d)))
    out["mean"] = float(np.mean([v for k, v in out.items() if isinstance(k, float)]))
    return out


def coverage(actual: np.ndarray, quantile_pred: dict[float, np.ndarray]) -> dict:
    """Empirical coverage: what fraction of actuals fall below each predicted
    quantile. A well-calibrated q=0.9 forecast should cover ~90%. Reporting
    this alongside pinball loss is what separates a real interval from a
    plotted band."""
    return {q: float(np.mean(actual <= f)) for q, f in quantile_pred.items()}


# --------------------------------------------------------------------------- #
def mape_is_broken(actual: np.ndarray, pred: np.ndarray) -> dict:
    """Compute MAPE three ways so the problem is visible, not asserted.

    Returned:
      raw         — with the zeros in. Should be inf or nan.
      zeros_dropped — the workaround most people reach for. Note how much of
                      the data it silently discards.
      smape       — symmetric MAPE, defined at zero but saturating at 200%,
                    so it stops discriminating between models exactly where
                    the data is hardest.
    """
    actual, pred = np.asarray(actual, float).ravel(), np.asarray(pred, float).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.mean(np.abs((actual - pred) / actual)) * 100
    nz = actual != 0
    dropped = np.mean(np.abs((actual[nz] - pred[nz]) / actual[nz])) * 100 if nz.any() else np.nan
    den = (np.abs(actual) + np.abs(pred))
    sm = np.mean(np.where(den == 0, 0.0, 2 * np.abs(actual - pred) / np.where(den == 0, 1, den))) * 100
    return {"mape_raw": float(raw),
            "mape_zeros_dropped": float(dropped),
            "fraction_of_data_discarded": float(1 - nz.mean()),
            "smape": float(sm)}

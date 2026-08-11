"""Arm 2 — a single *global* LightGBM over all series.

Two design decisions here are the ones worth defending in an interview.

**1. Global, not per-series.** One model is trained on every series at once,
with the series' identity supplied as categorical features (dept, store, cat,
state). 300 series x 1200 days is 360k rows for one model instead of 300 tiny
models of 1200 rows each. The global model can borrow the weekly shape learned
from a fast seller and apply it to an item that only sells twice a month —
which per-series models structurally cannot do. This is the same argument that
makes time-series foundation models work, just at a smaller scale.

**2. Every lag is >= the horizon, so nothing is recursive.** To forecast day
T+28 the model may only use information available at T. If a lag-1 feature were
included, forecasting T+28 would require the (unknown) value at T+27, forcing
recursive prediction where errors compound. Restricting to lag >= 28 makes all
28 days a *direct* forecast from known data. It costs some accuracy at short
horizons and buys correctness — and 'how did you avoid look-ahead leakage in
your rolling means?' is a standard probe.

**Tweedie objective.** 61% zeros with a continuous positive part is exactly the
Tweedie family (compound Poisson-Gamma) with 1 < p < 2. L2 regression on this
data is biased towards the conditional mean of a spike-and-slab distribution
and systematically over-forecasts the zeros.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import HORIZON, SEED

LAGS = [28, 29, 30, 35, 42, 56, 364]
ROLL_WINDOWS = [7, 14, 28, 56]
CATS = ["dept_id", "store_id", "cat_id", "state_id", "wday", "month"]


def build_features(long: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Lag / rolling / price features. All shifted by >= `horizon`."""
    df = long.sort_values(["series", "t"]).copy()
    g = df.groupby("series", observed=True)["sales"]

    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)

    # Rolling statistics are computed on the ALREADY-SHIFTED series. Computing
    # them first and shifting after would let the window straddle the forecast
    # origin — the classic look-ahead bug.
    base = g.shift(horizon)
    for w in ROLL_WINDOWS:
        df[f"rmean_{w}"] = base.rolling(w).mean().reset_index(level=0, drop=True)
        df[f"rstd_{w}"] = base.rolling(w).std().reset_index(level=0, drop=True)
        # share of zero-sales days: the direct measure of intermittency
        df[f"rzero_{w}"] = (base == 0).rolling(w).mean().reset_index(level=0, drop=True)
    df["rmax_28"] = base.rolling(28).max().reset_index(level=0, drop=True)

    # price is known in advance (it is set by the retailer), so unlike sales it
    # may be used contemporaneously — a genuinely exogenous regressor
    gp = df.groupby("series", observed=True)["price"]
    df["price_rel_median"] = df["price"] / gp.transform(lambda s: s.rolling(180, min_periods=7).median())
    df["price_chg_7"] = df["price"] / gp.shift(7) - 1
    df["price_is_promo"] = (df["price_rel_median"] < 0.9).astype(float)

    df["days_since_start"] = df["t"]
    return df


FEATURES = ([f"lag_{l}" for l in LAGS]
            + [f"rmean_{w}" for w in ROLL_WINDOWS]
            + [f"rstd_{w}" for w in ROLL_WINDOWS]
            + [f"rzero_{w}" for w in ROLL_WINDOWS]
            + ["rmax_28", "price", "price_rel_median", "price_chg_7",
               "price_is_promo", "snap", "is_event", "days_since_start"]
            + CATS)


def fit_predict(feat: pd.DataFrame, train_end: int, horizon: int = HORIZON,
                objective: str = "tweedie",
                return_model: bool = False):
    """Train on t < train_end, predict the next `horizon` days."""
    import lightgbm as lgb

    d = feat.copy()
    for c in CATS:
        d[c] = d[c].astype("category")

    tr = d[d["t"] < train_end]
    te = d[(d["t"] >= train_end) & (d["t"] < train_end + horizon)]
    tr = tr.dropna(subset=[f"lag_{max(LAGS)}"])   # drop the warm-up period

    params = dict(objective=objective, metric="rmse", learning_rate=0.05,
                  num_leaves=63, min_child_samples=50, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, n_estimators=600,
                  verbose=-1, n_jobs=-1, seed=SEED)
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.1

    model = lgb.LGBMRegressor(**params)
    model.fit(tr[FEATURES], tr["sales"], categorical_feature=CATS)
    pred = np.clip(model.predict(te[FEATURES]), 0, None)

    out = (te.assign(pred=pred)
             .pivot(index="series", columns="t", values="pred")
             .sort_index().to_numpy())
    return (out, model) if return_model else out


def fit_predict_quantiles(feat: pd.DataFrame, train_end: int, quantiles: list[float],
                          horizon: int = HORIZON) -> dict[float, np.ndarray]:
    """One model per quantile, trained with the pinball objective.

    Expensive (len(quantiles) x the training cost) but it is the honest way to
    get intervals from a GBM: there is no distributional assumption to invert.
    """
    import lightgbm as lgb

    d = feat.copy()
    for c in CATS:
        d[c] = d[c].astype("category")
    tr = d[d["t"] < train_end].dropna(subset=[f"lag_{max(LAGS)}"])
    te = d[(d["t"] >= train_end) & (d["t"] < train_end + horizon)]

    out = {}
    for q in quantiles:
        m = lgb.LGBMRegressor(objective="quantile", alpha=q, learning_rate=0.05,
                              num_leaves=31, n_estimators=300, verbose=-1,
                              n_jobs=-1, seed=SEED)
        m.fit(tr[FEATURES], tr["sales"], categorical_feature=CATS)
        p = np.clip(m.predict(te[FEATURES]), 0, None)
        out[q] = (te.assign(pred=p).pivot(index="series", columns="t", values="pred")
                  .sort_index().to_numpy())
    return out

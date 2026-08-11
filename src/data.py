"""Loading + the rolling-origin backtest splitter.

ROLLING-ORIGIN BACKTESTING, AND WHY ORDINARY K-FOLD IS WRONG
------------------------------------------------------------
Shuffled k-fold puts future observations in the training set and past ones in
validation. For a model with lag features that is direct label leakage: the
lag-1 feature for a validation day is the sales figure of a day the model was
trained on. Scores come out spectacular and mean nothing.

Rolling origin instead moves a cut point forward:

    fold 1   |=========== train ===========|--- test 28d ---|
    fold 2   |============= train ============|--- test 28d ---|
    fold 3   |=============== train ==============|--- test 28d ---|

Every fold trains only on data strictly before its test window. Three folds is
the practical minimum: a single split is one draw from a very noisy
distribution, and forecast accuracy varies enormously with which four weeks you
happened to pick.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import DATA_DIR, FOLD_STRIDE, HORIZON, N_FOLDS


@dataclass
class Dataset:
    sales: np.ndarray          # (n_series, n_days) int
    price: np.ndarray          # (n_series, n_days) float, aligned to sales
    ids: pd.DataFrame          # id, item_id, dept_id, cat_id, store_id, state_id
    calendar: pd.DataFrame     # one row per day

    @property
    def n_series(self) -> int:
        return self.sales.shape[0]

    @property
    def n_days(self) -> int:
        return self.sales.shape[1]


def load() -> Dataset:
    cal = pd.read_csv(DATA_DIR / "calendar.csv", parse_dates=["date"])
    wide = pd.read_csv(DATA_DIR / "sales_train_evaluation.csv")
    prices = pd.read_csv(DATA_DIR / "sell_prices.csv")

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    d_cols = [c for c in wide.columns if c.startswith("d_")]
    ids = wide[id_cols].reset_index(drop=True)
    sales = wide[d_cols].to_numpy(dtype=np.float64)

    # prices are weekly; broadcast to daily via wm_yr_wk
    pl = prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]
    wk = cal["wm_yr_wk"].to_numpy()
    price = np.zeros_like(sales)
    for r, (item, store) in enumerate(zip(ids["item_id"], ids["store_id"])):
        try:
            s = pl.loc[(store, item)]
            price[r] = s.reindex(wk).ffill().bfill().to_numpy()
        except KeyError:
            price[r] = np.nan
    # An item with no price row in a week was not on sale. Forward-filling is
    # the standard treatment; the residual NaNs become 0 revenue in the weights.
    price = np.nan_to_num(price, nan=0.0)
    return Dataset(sales=sales, price=price, ids=ids, calendar=cal)


def rolling_origin_folds(n_days: int, horizon: int = HORIZON,
                         n_folds: int = N_FOLDS,
                         stride: int = FOLD_STRIDE) -> list[tuple[int, int]]:
    """Return (train_end, test_end) index pairs, oldest fold first.

    The last fold's test window ends at the final observed day, so no data is
    wasted; earlier folds step back by `stride`.
    """
    folds = []
    for k in range(n_folds - 1, -1, -1):
        test_end = n_days - k * stride
        train_end = test_end - horizon
        if train_end <= horizon * 4:
            raise ValueError("not enough history for the requested folds")
        folds.append((train_end, test_end))
    return folds


def to_long(ds: Dataset) -> pd.DataFrame:
    """Wide -> long (one row per series-day). This is the shape the global
    LightGBM arm needs. 360k rows here; on the full M5 it is 58M, which is why
    the real version uses categorical dtypes and float32 throughout."""
    d_cols = [f"d_{i + 1}" for i in range(ds.n_days)]
    long = pd.DataFrame({
        "series": np.repeat(np.arange(ds.n_series), ds.n_days),
        "t": np.tile(np.arange(ds.n_days), ds.n_series),
        "sales": ds.sales.ravel(),
        "price": ds.price.ravel(),
    })
    cal = ds.calendar
    long["wday"] = cal["wday"].to_numpy()[long["t"]]
    long["month"] = cal["month"].to_numpy()[long["t"]]
    long["year"] = cal["year"].to_numpy()[long["t"]]
    long["snap"] = cal.filter(like="snap_").to_numpy().max(axis=1)[long["t"]]
    long["is_event"] = cal["event_name_1"].notna().to_numpy().astype(int)[long["t"]]
    for c in ["dept_id", "store_id", "cat_id", "state_id"]:
        long[c] = ds.ids[c].to_numpy()[long["series"]]
    return long

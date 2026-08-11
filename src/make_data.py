"""Generate M5-shaped retail data: sales, calendar and prices.

The Kaggle M5 files are ~450 MB behind a login. This produces the same three
files with the same schema and — importantly — the same *statistical
pathologies*, because those are what the benchmark is actually testing:

  * **Intermittency.** ~55% of daily item-store observations are zero. This is
    the single most important property: it is why MAPE is undefined here, why
    RMSE rewards forecasting zero, and why Croston-family methods exist.
  * **A hierarchy that must add up.** item x store rolls into dept, store,
    state and total. Forecasts made independently at each level will not be
    coherent, which is what src/reconcile.py fixes.
  * **Exogenous drivers.** price (with promotions), day-of-week, month,
    SNAP-benefit days, and events. Their presence is the main reason tree
    ensembles beat sequence models on this problem.
  * **Regime changes.** new-item ramp-ups and discontinued items, so the
    backtest folds are not i.i.d. samples of one stationary process.

Run:  python src/make_data.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import (DATA_DIR, N_DAYS, N_DEPTS, N_ITEMS_PER_DEPT, N_STORES,
                    SEED)

STATES = {"CA": ["CA_1", "CA_2"], "TX": ["TX_1"]}
CATS = {"HOBBIES": ["HOBBIES_1", "HOBBIES_2"],
        "HOUSEHOLD": ["HOUSEHOLD_1", "HOUSEHOLD_2"],
        "FOODS": ["FOODS_1"]}


def main(seed: int = SEED) -> None:
    rng = np.random.default_rng(seed)
    stores = [s for v in STATES.values() for s in v][:N_STORES]
    store_state = {s: st for st, ss in STATES.items() for s in ss}
    depts = [d for v in CATS.values() for d in v][:N_DEPTS]
    dept_cat = {d: c for c, dd in CATS.items() for d in dd}

    # ---------------- calendar ---------------------------------------------
    dates = pd.date_range("2013-01-01", periods=N_DAYS, freq="D")
    cal = pd.DataFrame({
        "d": [f"d_{i + 1}" for i in range(N_DAYS)],
        "date": dates,
        "wm_yr_wk": (dates.isocalendar().year * 100 + dates.isocalendar().week).to_numpy(),
        "weekday": dates.day_name(),
        "wday": dates.dayofweek.to_numpy() + 1,
        "month": dates.month.to_numpy(),
        "year": dates.year.to_numpy(),
    })
    # SNAP: US food-benefit disbursement days, a real M5 feature. Sales of
    # FOODS items jump on these days in specific states.
    for st in STATES:
        cal[f"snap_{st}"] = (dates.day <= 10).astype(int)
    # sparse special events
    ev = pd.Series([None] * N_DAYS, dtype=object)
    for name, (mm, dd) in {"Christmas": (12, 25), "Thanksgiving": (11, 28),
                           "SuperBowl": (2, 5), "LaborDay": (9, 3)}.items():
        ev[(dates.month == mm) & (dates.day == dd)] = name
    cal["event_name_1"] = ev.to_numpy()

    # ---------------- items / prices ---------------------------------------
    rows, price_rows = [], []
    ids = []
    for d_i, dept in enumerate(depts):
        for k in range(N_ITEMS_PER_DEPT):
            item_id = f"{dept}_{k + 1:03d}"
            base_price = float(np.round(rng.gamma(2.2, 3.0) + 0.5, 2))
            for store in stores:
                ids.append((item_id, dept, dept_cat[dept], store, store_state[store]))
                # weekly price series with occasional promotions
                weeks = cal["wm_yr_wk"].unique()
                p = base_price * (1 + rng.normal(0, 0.02, len(weeks)).cumsum() * 0.3)
                promo = rng.random(len(weeks)) < 0.06
                p = np.where(promo, p * rng.uniform(0.6, 0.85, len(weeks)), p)
                price_rows.append(pd.DataFrame({
                    "store_id": store, "item_id": item_id,
                    "wm_yr_wk": weeks, "sell_price": np.round(np.clip(p, 0.3, None), 2)}))

    prices = pd.concat(price_rows, ignore_index=True)
    price_lookup = prices.set_index(["store_id", "item_id", "wm_yr_wk"])["sell_price"]

    # ---------------- sales -------------------------------------------------
    dow = cal["wday"].to_numpy()
    month = cal["month"].to_numpy()
    t = np.arange(N_DAYS)
    dow_shape = np.array([0.92, 0.88, 0.90, 0.95, 1.10, 1.35, 1.30])   # Mon..Sun
    sales = np.zeros((len(ids), N_DAYS), dtype=np.int32)

    for r, (item_id, dept, cat, store, state) in enumerate(ids):
        # popularity spans three orders of magnitude, like the real data
        base = np.exp(rng.normal(-0.4, 1.15))
        # slow trend + annual seasonality
        trend = 1 + rng.normal(0, 0.00035) * t
        yearly = 1 + 0.18 * np.sin(2 * np.pi * (t / 365.25) + rng.uniform(0, 6.28))
        weekly = dow_shape[dow - 1]

        pr = price_lookup.loc[(store, item_id)].reindex(cal["wm_yr_wk"]).to_numpy()
        # constant price elasticity: a 10% discount lifts units ~ 1.1^|e|
        elasticity = -rng.uniform(1.0, 2.4)
        rel_price = pr / np.median(pr)
        price_eff = rel_price ** elasticity

        snap_eff = 1.0
        if cat == "FOODS":
            snap_eff = 1 + 0.22 * cal[f"snap_{state}"].to_numpy()

        lam = base * trend * yearly * weekly * price_eff * snap_eff
        lam = lam * (1 + 0.10 * (month == 12))            # December lift
        lam[cal["event_name_1"].to_numpy() == "Christmas"] = 0.0   # stores shut

        # ---- lifecycle: some items start late, some are discontinued -------
        if rng.random() < 0.25:
            start = int(rng.integers(0, N_DAYS // 2))
            lam[:start] = 0.0
        if rng.random() < 0.12:
            end = int(rng.integers(N_DAYS // 2, N_DAYS))
            lam[end:] = 0.0

        # ---- the intermittency mechanism ----------------------------------
        # Negative binomial, not Poisson: retail demand is over-dispersed
        # (variance > mean), and NB with a small dispersion parameter puts a
        # large mass on exact zeros. Poisson would produce far too few.
        disp = rng.uniform(0.35, 1.6)
        p_nb = disp / (disp + np.maximum(lam, 1e-9))
        sales[r] = rng.negative_binomial(disp, p_nb).astype(np.int32)

    idx = pd.DataFrame(ids, columns=["item_id", "dept_id", "cat_id", "store_id", "state_id"])
    idx.insert(0, "id", idx["item_id"] + "_" + idx["store_id"] + "_evaluation")
    wide = pd.concat([idx, pd.DataFrame(sales, columns=cal["d"])], axis=1)

    cal.to_csv(DATA_DIR / "calendar.csv", index=False)
    prices.to_csv(DATA_DIR / "sell_prices.csv", index=False)
    wide.to_csv(DATA_DIR / "sales_train_evaluation.csv", index=False)

    zero_frac = (sales == 0).mean()
    print(f"series           {len(ids):,}  ({N_STORES} stores x {N_DEPTS} depts "
          f"x {N_ITEMS_PER_DEPT} items)")
    print(f"days             {N_DAYS:,}  ({dates[0].date()} .. {dates[-1].date()})")
    print(f"observations     {sales.size:,}")
    print(f"zero-sales share {zero_frac:.1%}   <- this is why MAPE is unusable")
    print(f"mean daily units {sales.mean():.2f}   median {np.median(sales):.0f}")
    print(f"\nwrote calendar.csv, sell_prices.csv, sales_train_evaluation.csv "
          f"to {DATA_DIR}")


if __name__ == "__main__":
    main()

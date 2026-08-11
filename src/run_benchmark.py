"""The benchmark. One protocol, every arm, three rolling-origin folds.

    python src/run_benchmark.py               # everything
    python src/run_benchmark.py --skip-lstm   # ~10x faster
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import metrics as M
from arms import classical, gbm
from config import HORIZON, QUANTILES, REPORTS, SEASON
from data import load, rolling_origin_folds, to_long
from reconcile import build_hierarchy, coherence_error, reconcile


def evaluate(actual, pred, train, weights, label, fold) -> dict:
    r = M.rmsse(actual, pred, train)
    m = M.mase(actual, pred, train, season=SEASON)
    return {
        "arm": label,
        "fold": fold,
        "wrmsse": M.wrmsse(actual, pred, train, weights),
        "rmsse_mean": float(np.nanmean(r)),
        "mase_mean": float(np.nanmean(m)),
        "rmse": float(np.sqrt(np.mean((actual - pred) ** 2))),
        "bias": float(np.mean(pred - actual)),
        "pct_series_beating_naive": float(np.nanmean(r < 1.0)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()

    ds = load()
    folds = rolling_origin_folds(ds.n_days)
    print(f"{ds.n_series} series x {ds.n_days} days, horizon {HORIZON}, "
          f"{len(folds)} rolling-origin folds")
    for i, (tr_end, te_end) in enumerate(folds, 1):
        d = ds.calendar["date"]
        print(f"  fold {i}: train d_1..d_{tr_end}  test d_{tr_end + 1}..d_{te_end}"
              f"   ({d.iloc[tr_end].date()} .. {d.iloc[te_end - 1].date()})")

    print("\nbuilding lag/rolling/price features for the GBM arm ...")
    t0 = time.time()
    long = to_long(ds)
    feat = gbm.build_features(long)
    print(f"  {feat.shape[0]:,} rows x {len(gbm.FEATURES)} features "
          f"({time.time() - t0:.1f}s)")

    rows, preds_by_fold = [], {}

    for fi, (tr_end, te_end) in enumerate(folds, 1):
        print(f"\n{'=' * 70}\nFOLD {fi}\n{'=' * 70}")
        train = ds.sales[:, :tr_end]
        actual = ds.sales[:, tr_end:te_end]
        w = M.dollar_weights(train, ds.price[:, :tr_end])
        fold_preds = {}

        # ---- arm 1: classical -------------------------------------------
        for name, fn in classical.ARMS.items():
            t0 = time.time()
            p = fn(train, HORIZON)
            fold_preds[name] = p
            r = evaluate(actual, p, train, w, name, fi)
            r["fit_seconds"] = time.time() - t0
            rows.append(r)
            print(f"  {name:16s} WRMSSE {r['wrmsse']:.4f}  MASE {r['mase_mean']:.4f}  "
                  f"({r['fit_seconds']:5.1f}s)")

        # ---- arm 2: LightGBM ---------------------------------------------
        t0 = time.time()
        p = gbm.fit_predict(feat, tr_end)
        fold_preds["lightgbm"] = p
        r = evaluate(actual, p, train, w, "lightgbm", fi)
        r["fit_seconds"] = time.time() - t0
        rows.append(r)
        print(f"  {'lightgbm':16s} WRMSSE {r['wrmsse']:.4f}  MASE {r['mase_mean']:.4f}  "
              f"({r['fit_seconds']:5.1f}s)")

        # objective ablation, first fold only
        if fi == 1:
            t0 = time.time()
            p2 = gbm.fit_predict(feat, tr_end, objective="regression")
            r2 = evaluate(actual, p2, train, w, "lightgbm_l2", fi)
            r2["fit_seconds"] = time.time() - t0
            rows.append(r2)
            print(f"  {'lightgbm_l2':16s} WRMSSE {r2['wrmsse']:.4f}  "
                  f"MASE {r2['mase_mean']:.4f}   <- objective ablation "
                  f"(L2 vs Tweedie)")

        # ---- arm 3: seq2seq LSTM ------------------------------------------
        if not args.skip_lstm:
            from arms import lstm
            print("  lstm            training ...")
            t0 = time.time()
            p = lstm.fit_predict(ds, tr_end, HORIZON, epochs=args.epochs)
            fold_preds["lstm"] = p
            r = evaluate(actual, p, train, w, "lstm", fi)
            r["fit_seconds"] = time.time() - t0
            rows.append(r)
            print(f"  {'lstm':16s} WRMSSE {r['wrmsse']:.4f}  MASE {r['mase_mean']:.4f}  "
                  f"({r['fit_seconds']:5.1f}s)")

        # ---- arm 4 (optional): a pretrained foundation model ---------------
        try:
            from arms import foundation
            t0 = time.time()
            p = foundation.fit_predict(ds, tr_end, HORIZON)
            if p is not None:
                fold_preds["chronos_zeroshot"] = p
                r = evaluate(actual, p, train, w, "chronos_zeroshot", fi)
                r["fit_seconds"] = time.time() - t0
                rows.append(r)
                print(f"  {'chronos':16s} WRMSSE {r['wrmsse']:.4f}  "
                      f"MASE {r['mase_mean']:.4f}  ({r['fit_seconds']:5.1f}s)")
        except Exception as e:                                   # noqa: BLE001
            print(f"  chronos          skipped ({type(e).__name__}: "
                  f"{str(e)[:60]}) — see src/arms/foundation.py")

        preds_by_fold[fi] = (fold_preds, actual, train, w)

    res = pd.DataFrame(rows)
    res.to_csv(REPORTS / "benchmark_by_fold.csv", index=False)

    summary = (res.groupby("arm")
               .agg(wrmsse=("wrmsse", "mean"), wrmsse_sd=("wrmsse", "std"),
                    mase=("mase_mean", "mean"), rmse=("rmse", "mean"),
                    bias=("bias", "mean"),
                    pct_beating_naive=("pct_series_beating_naive", "mean"),
                    seconds=("fit_seconds", "mean"))
               .sort_values("wrmsse"))
    summary.to_csv(REPORTS / "benchmark.csv")
    print(f"\n{'=' * 70}\nBENCHMARK — mean over {len(folds)} rolling-origin folds\n{'=' * 70}")
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

    best = summary.index[0]
    print(f"\nwinner: {best} (WRMSSE {summary.loc[best, 'wrmsse']:.4f})")
    if "lstm" in summary.index and "lightgbm" in summary.index:
        gap = (summary.loc["lstm", "wrmsse"] / summary.loc["lightgbm", "wrmsse"] - 1)
        cost = summary.loc["lstm", "seconds"] / summary.loc["lightgbm", "seconds"]
        print(f"LSTM vs LightGBM: {gap:+.1%} WRMSSE at {cost:.1f}x the training cost")

    # ---------------------------------------------------------------- MAPE --
    print(f"\n{'=' * 70}\nWHY NOT MAPE\n{'=' * 70}")
    fold_preds, actual, train, w = preds_by_fold[len(folds)]
    mp = M.mape_is_broken(actual, fold_preds["lightgbm"])
    print(f"  MAPE with the zeros in            {mp['mape_raw']}")
    print(f"  MAPE after dropping zero-actuals  {mp['mape_zeros_dropped']:.1f}%  "
          f"— but that silently discards {mp['fraction_of_data_discarded']:.1%} "
          f"of the test set,")
    print("    and the discarded part is exactly the hard part.")
    print(f"  sMAPE                             {mp['smape']:.1f}%  "
          f"(defined, but saturates at 200%)")
    (REPORTS / "mape_demo.json").write_text(json.dumps(mp, indent=2))

    # ------------------------------------------------------- reconciliation --
    print(f"\n{'=' * 70}\nHIERARCHICAL RECONCILIATION (last fold)\n{'=' * 70}")
    S, names, levels = build_hierarchy(ds.ids)
    tr_end, te_end = folds[-1]
    print(f"  {S.shape[0]} nodes ({S.shape[1]} bottom + {S.shape[0] - S.shape[1]} aggregate)")

    # Base forecasts must exist at EVERY node, produced independently — that is
    # what makes them incoherent and gives reconciliation something to do.
    #
    # NOTE: the base method has to be NON-LINEAR for this to be interesting.
    # A first version used seasonal-naive, and every reconciliation method
    # returned the input unchanged with coherence error already 0 — because
    # seasonal-naive is linear, so sum(lag-7 of children) IS lag-7 of the sum.
    # ETS is fitted per node on log1p, which is not linear, so the base
    # forecasts genuinely disagree across levels.
    agg_train = S @ ds.sales[:, :tr_end]
    agg_actual = S @ ds.sales[:, tr_end:te_end]
    print("  fitting per-node ETS base forecasts ...")
    base = classical.ets(agg_train, HORIZON)

    # in-sample one-step residuals for MinT's covariance
    ins_pred = np.roll(agg_train, SEASON, axis=1)[:, SEASON:]
    resid = agg_train[:, SEASON:] - ins_pred

    rec_rows = []
    for method in ["base (unreconciled)", "bottom_up", "ols", "wls_struct", "mint_shrink"]:
        f = base if method.startswith("base") else reconcile(
            base, S, method, resid=resid if method == "mint_shrink" else None)
        f = np.clip(f, 0, None)
        row = {"method": method, "coherence_error": coherence_error(f, S)}
        for lvl in ["total", "store", "dept", "bottom"]:
            m = np.array([l == lvl for l in levels])
            row[f"rmsse_{lvl}"] = float(np.nanmean(
                M.rmsse(agg_actual[m], f[m], agg_train[m])))
        rec_rows.append(row)
    rec = pd.DataFrame(rec_rows)
    rec.to_csv(REPORTS / "reconciliation.csv", index=False)
    print(rec.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n  coherence_error is the mean gap between an aggregate forecast and")
    print("  the sum of its children. Every reconciliation method drives it to 0;")
    print("  the unreconciled row shows how large the inconsistency was.")

    # -------------------------------------------------- prediction intervals --
    print(f"\n{'=' * 70}\nQUANTILE FORECASTS (last fold, LightGBM pinball objective)\n{'=' * 70}")
    qp = gbm.fit_predict_quantiles(feat, tr_end, QUANTILES)
    actual_last = ds.sales[:, tr_end:te_end]
    pin = M.pinball_loss(actual_last, qp)
    cov = M.coverage(actual_last, qp)
    qt = pd.DataFrame({"quantile": QUANTILES,
                       "pinball_loss": [pin[q] for q in QUANTILES],
                       "empirical_coverage": [cov[q] for q in QUANTILES]})
    qt["coverage_gap"] = qt["empirical_coverage"] - qt["quantile"]
    qt.to_csv(REPORTS / "quantiles.csv", index=False)
    print(qt.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n  A positive coverage_gap means the interval is too wide (over-stocking);")
    print("  negative means too narrow (stockouts). On intermittent data the low")
    print("  quantiles over-cover badly because the true quantile is exactly 0.")

    print(f"\nall outputs written to {REPORTS}")


if __name__ == "__main__":
    main()

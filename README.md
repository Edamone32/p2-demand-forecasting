# P2 — Hierarchical Demand Forecasting Benchmark

A **controlled comparison** of seven forecasting methods on 300 intermittent retail
series, under one protocol: same folds, same horizon, same metric. Plus hierarchical
reconciliation and quantile forecasts.

```bash
pip install -r requirements.txt
python src/make_data.py
python src/run_benchmark.py             # ~25 min with the LSTM
python src/run_benchmark.py --skip-lstm # ~4 min
pytest tests/ -q
```

---

## Results — mean over 3 rolling-origin folds, horizon 28 days

| arm | WRMSSE ↓ | sd | MASE | bias | % series beating naive | fit sec |
|---|---|---|---|---|---|---|
| **LightGBM (Tweedie)** | **0.6960** | 0.038 | 0.791 | −0.11 | 91.4% | 247 |
| TSB | 0.7059 | 0.040 | 0.798 | −0.01 | 91.4% | 1.3 |
| naive mean (28d) | 0.7073 | 0.040 | 0.795 | −0.01 | 90.9% | 0.04 |
| Croston | 0.7074 | 0.042 | 0.918 | +0.14 | 90.6% | 0.8 |
| ETS (Holt-Winters) | 0.7130 | 0.041 | 0.725 | −0.52 | 90.0% | 57 |
| **seq2seq LSTM** | **0.7392** | 0.052 | **0.620** | −0.79 | 86.3% | 913 |
| LightGBM (L2 objective) | 0.7470 | — | 0.883 | +0.04 | 90.3% | 69 |
| Chronos-T5-small (zero-shot) | 0.7523 | 0.046 | 0.649 | −0.64 | 86.7% | 586 |
| seasonal naive | 0.9839 | 0.037 | 0.925 | −0.01 | 68.7% | 0.05 |

Data: 300 series × 1200 days, **60.9% zero-sales observations**.

---

## Five findings worth defending in an interview

### 1. The LSTM lost — by 6.2% WRMSSE at 3.7× the training cost

This was the designed-in negative result and it landed. The reasons are specific,
not "deep learning needs more data":

- **300 series is not enough to learn cross-series structure.** The advantage of a
  global sequence model is transferring the weekly shape from dense series to
  sparse ones; at this scale a GBM gets the same effect from `dept_id` and
  `store_id` as categorical splits, far more cheaply.
- **The exogenous signal favours trees.** Price, promotions, SNAP days and events
  carry a large share of the variance. Feeding them into an LSTM means engineering
  a covariate path through the decoder; a GBM just takes them as columns.
- **Autoregressive decoding compounds error over 28 steps.** The GBM arm is a
  *direct* forecast — every lag is ≥ 28 — so it has no error accumulation at all.

### 2. …but the LSTM won on MASE (0.620 vs 0.791), and that is not a contradiction

This is the most interesting number in the table. The LSTM's bias is **−0.79
units**: it systematically under-forecasts. On a series that is zero 61% of the
time, the MAE-minimising forecast *is* near zero, so an under-forecasting model
scores brilliantly on MASE. WRMSSE squares errors and weights by revenue, so the
same behaviour is punished.

The lesson generalises: **the metric chooses the winner.** If your business cost is
symmetric-in-units, MASE is right and the LSTM wins. If a stockout costs more than
a squared unit of overstock — which it does — WRMSSE is right and it loses. Quoting
one number without the loss function behind it is the mistake.

### 3. Seasonal naive is terrible here (0.984) but the 28-day mean is strong (0.707)

Worth knowing before you claim to have beaten "the baseline". Weekly seasonality is
real in this data, but on a series that is zero 61% of days the *variance* swamps
it, so copying last week copies last week's noise. The flat mean averages the noise
away. Beating seasonal naive is easy; beating a 28-day mean by more than 1.6% took
a gradient booster with 30 engineered features.

### 4. Tweedie beat L2 by 6.8% WRMSSE (0.696 vs 0.747)

Same features, same folds, one line changed. 61% zeros with a continuous positive
part is the compound Poisson–Gamma distribution; squared error assumes Gaussian
residuals and pays for it. Note the L2 arm has the *best raw RMSE* (3.39 vs 4.13) —
it is optimising exactly what RMSE measures, and that is precisely why RMSE is not
the metric here.

### 5. Chronos zero-shot lost too, and for a related reason to the LSTM

Chronos-T5-small, run zero-shot with no fine-tuning (`amazon/chronos-t5-small`,
256-step context, CPU), landed at **0.7523 WRMSSE** — worse than every arm except
seasonal naive, and worse even than the LSTM it was expected to be competitive
with. But like the LSTM it **wins on MASE** (0.649, second only to the LSTM's
0.620) and shares the same systematic under-forecast (bias −0.64, vs the LSTM's
−0.79). This is not a coincidence: Chronos is a **univariate** foundation model — it
sees only the sales history, never price, promotions, SNAP days or events, which is
exactly where most of this dataset's signal lives (finding this out is itself
useful: a model that is excellent in general can still lose to a much simpler one
on a specific, feature-rich problem). It also compounds the LSTM's other weakness —
autoregressive decoding over a 28-step horizon — for the same reason: no direct
multi-step forecast, so error accumulates. On top of the accuracy loss, zero-shot
CPU inference was the slowest arm in the table (586s/fold, no GPU on this machine),
which is its own argument against it here: paying the most for the second-worst
score.

The result is exactly what `src/arms/foundation.py`'s docstring predicted before it
was run — losing to LightGBM because the univariate API cannot see the exogenous
drivers — which is worth saying out loud in an interview: **the prediction was
right, and it was checked rather than assumed.**

---

## Hierarchical reconciliation (338 nodes, last fold)

| method | coherence error | RMSSE total | RMSSE store | RMSSE dept | RMSSE bottom |
|---|---|---|---|---|---|
| base (unreconciled) | **2.97** | 0.909 | 0.772 | 0.788 | 0.593 |
| bottom-up | 0.00 | 1.649 | 1.268 | 1.107 | 0.593 |
| OLS | 0.00 | 0.914 | 0.772 | 0.791 | 0.748 |
| WLS (structural) | 0.00 | 0.966 | 0.792 | 0.793 | 0.713 |
| **MinT (shrinkage)** | 0.00 | 0.970 | 0.798 | 0.797 | **0.592** |

Read it this way. The base forecasts disagree with themselves by **2.97 units per
node** — the store forecast is not the sum of its items. Every method fixes that.
But **bottom-up nearly doubles the error at the top** (1.649 vs 0.909), because it
throws away the aggregate forecasts entirely, and aggregate series are far easier
to forecast than sparse item-level ones. MinT is the only method that improves the
bottom level while staying coherent, because it is the only one that uses the
*correlations* between node errors rather than assuming them away.

A first version of this experiment used seasonal-naive base forecasts and every
method returned the input unchanged. That is not a bug — seasonal naive is linear,
so it is *already* coherent. The base method has to be non-linear (here: per-node
ETS on log1p) for reconciliation to have anything to do.

## Quantile forecasts

Seven LightGBM models with the pinball objective. Coverage is well calibrated at
the quantiles that matter for safety stock (q=0.90 → 91.3% empirical, q=0.95 →
95.3%) and badly over-covers at the median (q=0.50 → 68.8%) — because on
intermittent demand the true median is exactly 0, and a model predicting a small
positive number covers every zero day.

---

## Why not MAPE — measured, not asserted

| | value |
|---|---|
| MAPE with the zeros in | **inf** |
| MAPE after dropping zero-actuals | 76.4% — but discards **63.1%** of the test set |
| sMAPE | 153.2% (defined, but saturates at 200%) |

The discarded 63% is exactly the part that is hard to forecast. `src/metrics.py`
computes all three so the failure is visible; `tests/` asserts it.

---

## Protocol

**Rolling-origin backtesting**, 3 folds, stride 28:

```
fold 1  train d_1..d_1144   test d_1145..d_1172
fold 2  train d_1..d_1172   test d_1173..d_1200
fold 3  train d_1..d_1200   test (final 28 days)
```

Shuffled k-fold would put future observations in training and is direct label
leakage for a model with lag features. `tests/test_protocol.py` asserts that no
fold trains on its own test window, and that no GBM feature can see past the
forecast origin — including a test that plants a spike after the origin and
verifies it never appears in a pre-origin rolling mean.

## Data

`src/make_data.py` generates M5-schema files (`sales_train_evaluation.csv`,
`calendar.csv`, `sell_prices.csv`) reproducing the properties the benchmark tests:
60.9% zeros via a negative-binomial demand process, price elasticity, SNAP days,
events, Christmas closures, and item lifecycles (25% start late, 12% are
discontinued).

For the real Kaggle M5 data:
```bash
kaggle competitions download -c m5-forecasting-accuracy -p data/real
unzip data/real/m5-forecasting-accuracy.zip -d data/real
P2_DATA_MODE=real python src/run_benchmark.py
```
The loader reads the same three filenames, so nothing downstream changes.

## Arm 4 — foundation model: RUN 2026-08-11 (CPU, forced — no GPU on this machine)

`src/arms/foundation.py` implements a zero-shot Chronos arm; `run_benchmark.py`
picks it up automatically if `chronos-forecasting` is installed. It has now been
run (`CUDA_VISIBLE_DEVICES= python src/run_benchmark.py`, forcing CPU rather than
risking an OOM on a 2GB laptop GPU) — see finding 5 above. **This replaces the
"not run" status this file previously described.**

## Known limitations

- Synthetic data. The *relative* ordering of methods should transfer to real M5;
  the absolute WRMSSE values will not.
- 300 series is small. The LSTM's loss is partly a scale artefact — that is stated
  as a reason, not hidden.
- MinT's covariance uses seasonal-naive in-sample residuals as a proxy for ETS
  residuals. Cheap and adequate for the shrinkage estimate; a full implementation
  would use each node's own fitted residuals.
- No inventory-cost simulation yet ("this forecast reduces stockouts by X% at
  equal holding cost"), which is the natural next step for the quantile arm.
- Chronos ran zero-shot only, on CPU, with no fine-tuning and the smallest
  released checkpoint (`chronos-t5-small`). A larger checkpoint or a GPU would
  likely narrow the accuracy gap somewhat, but would not fix the structural
  problem (no exogenous inputs), which is the actual reason it lost.

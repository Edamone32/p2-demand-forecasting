"""Arm 4 (optional) — a pretrained time-series foundation model, zero-shot.

STATUS: not executed in the committed benchmark run. It needs
`chronos-forecasting` plus a ~200 MB model download and, realistically, a GPU;
the machine this benchmark was measured on has neither. The code path is here,
it is wired into `run_benchmark.py`, and it returns None (with a printed reason)
rather than silently producing numbers. **No foundation-model result is claimed
in the README** — an unrun arm reported as a number would be exactly the kind of
thing this project set out not to do.

To run it:
    pip install chronos-forecasting torch
    python src/run_benchmark.py            # the arm picks itself up

What to expect, and why it is worth running. Chronos/TimesFM are trained on
billions of points across many domains, so they arrive knowing what "weekly
seasonality" and "trend" look like. On short or sparse series they routinely
beat a locally-fitted model, because there is not enough local data to estimate
what they already know. On feature-rich problems like this one they tend to
LOSE to LightGBM, for a specific reason: the univariate API takes only the
sales history, so price, promotions, SNAP days and events — the exogenous
drivers that carry most of the signal here — cannot be supplied at all. That
comparison, run honestly, is a better interview story than a win.
"""
from __future__ import annotations

import numpy as np

MODEL_ID = "amazon/chronos-t5-small"
CONTEXT = 256


def fit_predict(ds, train_end: int, horizon: int) -> np.ndarray | None:
    try:
        import torch
        from chronos import ChronosPipeline
    except ImportError as e:
        raise ImportError(
            "chronos-forecasting is not installed — run "
            "`pip install chronos-forecasting` to enable this arm"
        ) from e

    pipe = ChronosPipeline.from_pretrained(
        MODEL_ID,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype=torch.float32,
    )
    ctx = ds.sales[:, max(0, train_end - CONTEXT):train_end]
    out = np.zeros((ds.n_series, horizon))
    B = 32
    for i in range(0, ds.n_series, B):
        chunk = [torch.tensor(ctx[j], dtype=torch.float32) for j in range(i, min(i + B, ds.n_series))]
        # returns (batch, n_samples, horizon); the median is the point forecast
        fc = pipe.predict(chunk, horizon)
        out[i:i + len(chunk)] = np.median(fc.numpy(), axis=1)
    return np.clip(out, 0, None)

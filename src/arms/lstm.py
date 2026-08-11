"""Arm 3 — a seq2seq (encoder-decoder) LSTM, trained globally across series.

Architecture
------------
    encoder LSTM  <- last LOOKBACK days of log1p(sales) + calendar + price
    hidden state  -> decoder LSTM, unrolled HORIZON steps
    decoder input at step h = the *known-in-advance* covariates for that day
                              (day-of-week, month, SNAP, event, price)
    output        -> one scalar per step, inverted through expm1

Why encoder-decoder rather than a single LSTM predicting 28 outputs: the
decoder can consume future covariates step by step, which is how you inject
"day 12 of the horizon is a Sunday with a promotion". A flat 28-output head
would have to cram all 28 days of calendar into the encoder input.

Three details that make the difference between this working and not:

* **log1p + per-series scaling.** Series span three orders of magnitude. Without
  normalisation the loss is dominated by the handful of fast sellers and the
  network learns to predict their mean everywhere.
* **Teacher forcing is deliberately NOT used.** At inference there are no true
  previous values to feed, so training with them creates exposure bias. The
  decoder here is autoregressive on its own outputs in both phases.
* **The training windows are sampled strictly inside the fold's training
  region**, so a window can never straddle the forecast origin.

Expected result, stated up front: this arm is expected to LOSE to LightGBM.
That is the designed-in honest negative result of the project — see the README
for why, and `reports/benchmark.csv` for by how much.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from config import HORIZON, SEED

LOOKBACK = 56
HIDDEN = 96
EPOCHS = 8
BATCH = 256
LR = 3e-3
N_COVAR = 6      # wday_sin, wday_cos, month_sin, month_cos, snap, price_rel


def _covariates(ds, t_index: np.ndarray, series_price: np.ndarray) -> np.ndarray:
    """(n_series, len(t_index), N_COVAR) — all known in advance."""
    cal = ds.calendar
    wday = cal["wday"].to_numpy()[t_index]
    month = cal["month"].to_numpy()[t_index]
    snap = cal.filter(like="snap_").to_numpy().max(axis=1)[t_index]
    ev = cal["event_name_1"].notna().to_numpy().astype(float)[t_index]
    base = np.stack([
        np.sin(2 * np.pi * wday / 7), np.cos(2 * np.pi * wday / 7),
        np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
        snap, ev,
    ], axis=1)                                            # (T, 6)
    return np.broadcast_to(base, (series_price.shape[0], len(t_index), N_COVAR)).copy()


class Seq2Seq(nn.Module):
    def __init__(self, n_covar: int = N_COVAR, hidden: int = HIDDEN):
        super().__init__()
        self.enc = nn.LSTM(1 + n_covar, hidden, batch_first=True)
        self.dec = nn.LSTM(1 + n_covar, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, y_hist: torch.Tensor, x_hist: torch.Tensor,
                x_fut: torch.Tensor) -> torch.Tensor:
        _, state = self.enc(torch.cat([y_hist.unsqueeze(-1), x_hist], dim=-1))
        last = y_hist[:, -1:].unsqueeze(-1)                # (B,1,1)
        outs = []
        for h in range(x_fut.shape[1]):
            step = torch.cat([last, x_fut[:, h:h + 1]], dim=-1)
            o, state = self.dec(step, state)
            v = self.head(o)                                # (B,1,1)
            outs.append(v.squeeze(-1))
            last = v                                        # autoregressive
        return torch.cat(outs, dim=1)                       # (B, horizon)


def fit_predict(ds, train_end: int, horizon: int = HORIZON,
                epochs: int = EPOCHS, verbose: bool = True) -> np.ndarray:
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    n_series = ds.n_series

    hist = ds.sales[:, :train_end]
    # per-series scale on the log scale; +1 so an all-zero series does not
    # divide by zero
    scale = np.log1p(hist).mean(axis=1, keepdims=True) + 1.0
    y_all = np.log1p(ds.sales) / scale

    all_t = np.arange(ds.n_days)
    cov = _covariates(ds, all_t, ds.price)                  # (S, T, C)
    # price enters as a relative value so it is comparable across items
    med = np.median(np.where(ds.price[:, :train_end] > 0, ds.price[:, :train_end], np.nan),
                    axis=1, keepdims=True)
    med = np.nan_to_num(med, nan=1.0)
    price_rel = np.nan_to_num(ds.price / np.where(med == 0, 1, med), nan=1.0)
    cov = np.concatenate([cov[:, :, :5], price_rel[:, :, None]], axis=2)

    # ---- sample training windows entirely inside the training region -------
    starts = np.arange(LOOKBACK, train_end - horizon)
    if len(starts) == 0:
        raise ValueError("training region too short for the LSTM lookback")
    pairs = [(s, o) for s in range(n_series) for o in starts]
    rng.shuffle(pairs)
    pairs = pairs[:40_000]                                   # cap CPU cost

    model = Seq2Seq()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    # L1 on the scaled log target. L1 rather than MSE because the residuals are
    # heavy-tailed: a single stockout spike under MSE drags the whole series.
    lossf = nn.L1Loss()

    for ep in range(epochs):
        tot, nb = 0.0, 0
        rng.shuffle(pairs)
        for b in range(0, len(pairs), BATCH):
            chunk = pairs[b:b + BATCH]
            si = np.array([c[0] for c in chunk])
            oi = np.array([c[1] for c in chunk])
            yh = np.stack([y_all[s, o - LOOKBACK:o] for s, o in zip(si, oi)])
            xh = np.stack([cov[s, o - LOOKBACK:o] for s, o in zip(si, oi)])
            xf = np.stack([cov[s, o:o + horizon] for s, o in zip(si, oi)])
            yf = np.stack([y_all[s, o:o + horizon] for s, o in zip(si, oi)])

            pred = model(torch.tensor(yh, dtype=torch.float32),
                         torch.tensor(xh, dtype=torch.float32),
                         torch.tensor(xf, dtype=torch.float32))
            loss = lossf(pred, torch.tensor(yf, dtype=torch.float32))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # LSTMs blow up without this
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()
        if verbose:
            print(f"      epoch {ep + 1:2d}/{epochs}  L1(scaled log) {tot / max(nb, 1):.4f}")

    # ---- forecast ----------------------------------------------------------
    model.eval()
    with torch.no_grad():
        yh = torch.tensor(y_all[:, train_end - LOOKBACK:train_end], dtype=torch.float32)
        xh = torch.tensor(cov[:, train_end - LOOKBACK:train_end], dtype=torch.float32)
        xf = torch.tensor(cov[:, train_end:train_end + horizon], dtype=torch.float32)
        out = model(yh, xh, xf).numpy()
    return np.clip(np.expm1(out * scale), 0, None)

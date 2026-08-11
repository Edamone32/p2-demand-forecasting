"""Hierarchical reconciliation.

THE PROBLEM
-----------
Forecasts made independently at each level of the hierarchy do not add up. The
sum of the 300 item-store forecasts will not equal the store-total forecast,
which will not equal the grand total. That is not a cosmetic issue: the store
manager orders against the item forecast, the regional planner budgets against
the store forecast, and if they disagree by 4% somebody is wrong and nobody
knows who. Coherence is an operational requirement, not a modelling nicety.

THE MACHINERY
-------------
Stack every node's forecast into ŷ (n_total x h) and define the summing matrix
S (n_total x n_bottom) with S[i, j] = 1 if bottom series j is part of aggregate
i. Any coherent forecast can be written S @ b for some bottom-level vector b.
Reconciliation projects ŷ onto that space:

    ỹ = S (S' W⁻¹ S)⁻¹ S' W⁻¹ ŷ  =  S P ŷ

The methods differ only in W, the assumed covariance of the base forecast
errors:

  bottom_up   — ignore the aggregate forecasts entirely, b = bottom forecasts.
                Unbiased, but throws away the (usually more accurate)
                information in the smooth aggregate series.
  ols         — W = I. Every node treated as equally reliable, which is wrong:
                the total is forecast far more accurately than a single item.
  wls_struct  — W = diag(number of bottom series under each node). A free
                proxy for error variance that needs no residual history.
  mint_shrink — W estimated from in-sample base-forecast residuals, shrunk
                towards its diagonal (Schäfer-Strimmer). This is the method
                from Wickramasuriya et al. and it is the one that usually wins,
                because it is the only one that uses the *correlations* between
                node errors.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def build_hierarchy(ids: pd.DataFrame) -> tuple[np.ndarray, list[str], list[str]]:
    """Return (S, node_names, level_of_each_node).

    S has one row per node. The last n_bottom rows are the identity block, so
    S @ b reproduces the bottom level exactly.
    """
    n = len(ids)
    groups: list[tuple[str, pd.Series | None]] = [
        ("total", None),
        ("state", ids["state_id"]),
        ("store", ids["store_id"]),
        ("cat", ids["cat_id"]),
        ("dept", ids["dept_id"]),
        ("store_cat", ids["store_id"] + "|" + ids["cat_id"]),
        ("store_dept", ids["store_id"] + "|" + ids["dept_id"]),
    ]
    rows, names, levels = [], [], []
    for level, key in groups:
        if key is None:
            rows.append(np.ones(n))
            names.append("TOTAL")
            levels.append(level)
            continue
        for v in sorted(key.unique()):
            rows.append((key == v).to_numpy(dtype=float))
            names.append(f"{level}:{v}")
            levels.append(level)
    S_agg = np.vstack(rows)
    S = np.vstack([S_agg, np.eye(n)])
    names += ids["id"].tolist()
    levels += ["bottom"] * n
    return S, names, levels


def _shrunk_cov(resid: np.ndarray) -> np.ndarray:
    """Schäfer-Strimmer shrinkage of the residual covariance towards its
    diagonal. Needed because with 338 nodes and only a few hundred residual
    days the sample covariance is singular and cannot be inverted.
    """
    n, T = resid.shape
    r = resid - resid.mean(axis=1, keepdims=True)
    S = (r @ r.T) / max(T - 1, 1)
    D = np.diag(np.diag(S))
    d = np.sqrt(np.diag(S))
    d[d == 0] = 1e-9
    R = S / np.outer(d, d)
    off = R - np.eye(n)
    # analytic shrinkage intensity
    var_r = np.var(r / d[:, None], axis=1, ddof=1)
    denom = np.sum(off ** 2)
    lam = float(np.clip(np.sum(var_r) / max(denom, 1e-12), 0, 1)) if denom > 0 else 1.0
    return (1 - lam) * S + lam * D


def reconcile(base: np.ndarray, S: np.ndarray, method: str = "mint_shrink",
              resid: np.ndarray | None = None) -> np.ndarray:
    """base: (n_nodes, h) base forecasts. Returns coherent forecasts, same shape."""
    n_nodes, n_bottom = S.shape
    if method == "bottom_up":
        return S @ base[-n_bottom:]

    if method == "ols":
        W_inv = np.eye(n_nodes)
    elif method == "wls_struct":
        W_inv = np.diag(1.0 / S.sum(axis=1))
    elif method == "mint_shrink":
        if resid is None:
            raise ValueError("mint_shrink needs in-sample residuals")
        W = _shrunk_cov(resid)
        W_inv = np.linalg.pinv(W + 1e-6 * np.eye(n_nodes))
    else:
        raise ValueError(method)

    A = S.T @ W_inv @ S
    P = np.linalg.solve(A + 1e-9 * np.eye(n_bottom), S.T @ W_inv)
    return S @ (P @ base)


def coherence_error(fc: np.ndarray, S: np.ndarray) -> float:
    """Mean absolute gap between each aggregate forecast and the sum of its
    children. Zero after reconciliation, by construction — reporting it is how
    you prove the reconciliation actually ran."""
    n_bottom = S.shape[1]
    implied = S @ fc[-n_bottom:]
    return float(np.mean(np.abs(fc - implied)))

"""Prediction intervals from VALIDATION residuals only (split-conformal style, per horizon, log-ratio scale)."""
from __future__ import annotations

import numpy as np


def fit_log_ratio_quantiles(Y_val: np.ndarray, P_val: np.ndarray, nominal: float = 0.8) -> dict[str, np.ndarray]:
    """Per-horizon (and cumulative) quantiles of log1p(y) - log1p(p) on validation data."""
    a = (1 - nominal) / 2
    r = np.log1p(Y_val) - np.log1p(np.maximum(P_val, 0))
    rc = np.log1p(Y_val.sum(1)) - np.log1p(np.maximum(P_val.sum(1), 0))
    n = len(r)
    # finite-sample conformal correction on the quantile level
    lo_q, hi_q = max(0.0, a * (1 + 1 / n)), min(1.0, 1 - a * (1 - 1 / n))
    return {"lo": np.quantile(r, lo_q, axis=0), "hi": np.quantile(r, hi_q, axis=0),
            "cum_lo": float(np.quantile(rc, lo_q)), "cum_hi": float(np.quantile(rc, hi_q))}


def apply_interval(P: np.ndarray, q: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lp = np.log1p(np.maximum(P, 0))
    return np.maximum(np.expm1(lp + q["lo"]), 0), np.expm1(lp + q["hi"])


def apply_cum_interval(P: np.ndarray, q: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    lp = np.log1p(np.maximum(P.sum(1), 0))
    return np.maximum(np.expm1(lp + q["cum_lo"]), 0), np.expm1(lp + q["cum_hi"])

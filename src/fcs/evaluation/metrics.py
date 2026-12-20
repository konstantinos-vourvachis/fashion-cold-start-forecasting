"""Forecast metrics (units are simulated unit sales per week, summed over stores)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b and np.isfinite(b) and b != 0 else float("nan")


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def wape(y: np.ndarray, p: np.ndarray) -> float:
    """Weighted absolute percentage error sum|e|/sum(y); NaN when total actuals are zero."""
    return _safe_div(np.abs(y - p).sum(), y.sum())


def bias(y: np.ndarray, p: np.ndarray) -> float:
    """Signed relative bias sum(p-y)/sum(y): >0 = over-forecast. NaN when total actuals are zero."""
    return _safe_div((p - y).sum(), y.sum())


def summary(Y: np.ndarray, P: np.ndarray) -> dict[str, float]:
    """Weekly-level and cumulative-12-week metrics for (n_products, H) arrays."""
    ct, cp = Y.sum(1), P.sum(1)
    return {"mae": mae(Y, P), "rmse": rmse(Y, P), "wape": wape(Y, P), "bias": bias(Y, P),
            "cum12_mae": mae(ct, cp), "cum12_rmse": rmse(ct, cp), "cum12_wape": wape(ct, cp), "cum12_bias": bias(ct, cp)}


def by_group(Y: np.ndarray, P: np.ndarray, groups: pd.Series, min_n: int = 1) -> pd.DataFrame:
    rows = []
    for g, idx in groups.groupby(groups).indices.items():
        if len(idx) >= min_n:
            rows.append({"group": g, "n": len(idx), **summary(Y[idx], P[idx])})
    cols = ["group", "n", "mae", "rmse", "wape", "bias", "cum12_mae", "cum12_rmse", "cum12_wape", "cum12_bias"]
    return pd.DataFrame(rows, columns=cols).sort_values("n", ascending=False)


def by_horizon(Y: np.ndarray, P: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame([{"week": h + 1, "mae": mae(Y[:, h], P[:, h]), "wape": wape(Y[:, h], P[:, h]),
                          "bias": bias(Y[:, h], P[:, h])} for h in range(Y.shape[1])])


def popularity_bins(total: np.ndarray, q: int = 4) -> pd.Series:
    """Ex-post popularity quartiles of realised 12-week sales (analysis only, never a feature)."""
    return pd.qcut(pd.Series(total), q, labels=[f"Q{i + 1}" for i in range(q)], duplicates="drop").astype(str)


def bootstrap_wape_gain(Y: np.ndarray, P_base: np.ndarray, P_model: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Bootstrap (over products) CI for the relative WAPE improvement of a model over a baseline."""
    rng = np.random.default_rng(seed)
    n = len(Y)
    eb, em, ys = np.abs(Y - P_base).sum(1), np.abs(Y - P_model).sum(1), Y.sum(1)
    gains = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        b, m = eb[i].sum() / ys[i].sum(), em[i].sum() / ys[i].sum()
        gains.append(1 - m / b)
    lo, hi = np.percentile(gains, [2.5, 97.5])
    return {"gain": float(1 - (em.sum() / ys.sum()) / (eb.sum() / ys.sum())), "ci_low": float(lo), "ci_high": float(hi)}


def interval_stats(Y: np.ndarray, lo: np.ndarray, hi: np.ndarray, cum_lo: np.ndarray | None = None,
                   cum_hi: np.ndarray | None = None) -> dict[str, float]:
    """Empirical coverage and mean width of prediction intervals (weekly and cumulative).

    The cumulative interval should come from cumulative residuals (``cum_lo``/``cum_hi``); if omitted the
    conservative sum of weekly bounds is used.
    """
    inside = (Y >= lo) & (Y <= hi)
    ct = Y.sum(1)
    cl, ch = (lo.sum(1), hi.sum(1)) if cum_lo is None else (cum_lo, cum_hi)
    return {"coverage": float(inside.mean()), "mean_width": float((hi - lo).mean()),
            "cum12_coverage": float(((ct >= cl) & (ct <= ch)).mean()), "cum12_mean_width": float((ch - cl).mean())}

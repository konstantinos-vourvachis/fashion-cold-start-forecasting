"""Models 1-2: category median curve and nearest-neighbour curve forecasting (no learned parameters)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class CategoryMedianCurve:
    """Median weekly curve per article type, falling back to master category then global median."""

    def __init__(self, min_n: int = 5):
        self.min_n = min_n

    def fit(self, products: pd.DataFrame, Y: np.ndarray) -> CategoryMedianCurve:
        self.glob = np.median(Y, axis=0)
        self.master = {k: np.median(Y[i], 0) for k, i in products.groupby("master_category").indices.items() if len(i) >= self.min_n}
        self.type = {k: np.median(Y[i], 0) for k, i in products.groupby("article_type").indices.items() if len(i) >= self.min_n}
        return self

    def predict(self, products: pd.DataFrame) -> np.ndarray:
        out = np.empty((len(products), len(self.glob)))
        for j, (t, m) in enumerate(zip(products["article_type"], products["master_category"], strict=True)):
            out[j] = self.type.get(t, self.master.get(m, self.glob))
        return out


def knn_curve_forecast(kp: dict, Y: np.ndarray, fallback: np.ndarray, weighted: bool = True) -> np.ndarray:
    """Similarity-weighted mean curve of retrieved neighbours; ``fallback`` where none were retrievable."""
    idx, sim = kp["idx"], kp["sim"]
    valid = idx >= 0
    w = np.where(valid, np.clip(np.nan_to_num(sim), 1e-6, None) ** (4 if weighted else 0), 0.0)
    nb = Y[np.where(valid, idx, 0)]
    num = (nb * w[..., None]).sum(1)
    den = w.sum(1, keepdims=True)
    out = np.where(den > 0, num / np.maximum(den, 1e-12), fallback)
    return out

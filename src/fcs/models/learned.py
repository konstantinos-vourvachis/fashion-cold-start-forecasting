"""Models 3-7: Random Forest, LightGBM (long format), and a compact PyTorch MLP."""
from __future__ import annotations

import logging
import time
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestRegressor
from torch import nn

from fcs.features.tabular import CAT_COLS

log = logging.getLogger(__name__)


def _to_cat(df: pd.DataFrame, levels: dict[str, list]) -> pd.DataFrame:
    df = df.copy()
    for c, lv in levels.items():
        if c in df:
            df[c] = pd.Categorical(df[c], categories=lv)
    return df


def category_levels(X: pd.DataFrame) -> dict[str, list]:
    return {c: sorted(X[c].dropna().unique().tolist()) for c in CAT_COLS if c in X}


def onehot(X: pd.DataFrame, levels: dict[str, list]) -> pd.DataFrame:
    """One-hot with train-fixed levels; unseen levels give all-zero rows (global fallback)."""
    parts = [pd.DataFrame({f"{c}={v}": (X[c] == v).astype(np.float32) for v in lv}) for c, lv in levels.items() if c in X]
    num = X.drop(columns=[c for c in levels if c in X]).astype(np.float32)
    return pd.concat(parts + [num], axis=1)


class LGBLong:
    """One LightGBM model on (product, horizon) rows with a Poisson objective."""

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 0, n_rounds: int = 600):
        self.params = {"objective": "poisson", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 40,
                       "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
                       "cat_smooth": 20, "min_data_per_group": 50, "verbose": -1, "seed": seed, "num_threads": 4,
                       **(params or {})}
        self.n_rounds, self.best_iter, self.fit_seconds = n_rounds, None, 0.0

    def _long(self, X: pd.DataFrame, H: int) -> pd.DataFrame:
        L = pd.concat([X] * H, ignore_index=True)
        L["horizon"] = np.repeat(np.arange(1, H + 1), len(X))
        return _to_cat(L, self.levels)

    def fit(self, X: pd.DataFrame, Y: np.ndarray, Xv: pd.DataFrame | None = None, Yv: np.ndarray | None = None,
            fixed_rounds: int | None = None) -> LGBLong:
        t0 = time.time()
        self.levels, H = category_levels(X), Y.shape[1]
        self.H, self.cols = H, X.columns.tolist()
        dtr = lgb.Dataset(self._long(X, H), Y.T.ravel(), free_raw_data=False)
        if Xv is not None and fixed_rounds is None:
            dv = lgb.Dataset(self._long(Xv, H), Yv.T.ravel(), reference=dtr)
            self.model = lgb.train(self.params, dtr, self.n_rounds, valid_sets=[dv],
                                   callbacks=[lgb.early_stopping(40, verbose=False)])
            self.best_iter = self.model.best_iteration
        else:
            self.model = lgb.train(self.params, dtr, fixed_rounds or self.n_rounds)
            self.best_iter = fixed_rounds
        self.fit_seconds = time.time() - t0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict(self._long(X, self.H)).reshape(self.H, len(X)).T


class RFMulti:
    """Random Forest (multi-output over the 12 weekly targets) on one-hot structured features."""

    def __init__(self, params: dict[str, Any] | None = None, seed: int = 0):
        self.params = {"n_estimators": 250, "min_samples_leaf": 5, "max_features": 0.4, "n_jobs": 4,
                       "random_state": seed, **(params or {})}

    def fit(self, X: pd.DataFrame, Y: np.ndarray) -> RFMulti:
        t0 = time.time()
        self.levels = category_levels(X)
        Z = onehot(X, self.levels)
        self.cols, self.fill = Z.columns, Z.median(numeric_only=True)
        self.model = RandomForestRegressor(**self.params).fit(Z.fillna(self.fill).fillna(0), Y)
        self.fit_seconds = time.time() - t0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        Z = onehot(X, self.levels).reindex(columns=self.cols, fill_value=0)
        return self.model.predict(Z.fillna(self.fill).fillna(0))


class MLPNet(nn.Module):
    def __init__(self, d_in: int, H: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden // 2, H))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return nn.functional.softplus(self.net(x)) + 1e-3


class MLPForecaster:
    """Compact MLP, Poisson NLL, trained on standardised one-hot + embedding + profile inputs."""

    def __init__(self, hidden: int = 128, dropout: float = 0.2, lr: float = 1e-3, wd: float = 1e-4, epochs: int = 60,
                 patience: int = 8, seed: int = 0):
        self.hp = dict(hidden=hidden, dropout=dropout, lr=lr, wd=wd)
        self.epochs, self.patience, self.seed = epochs, patience, seed

    def _prep(self, X: pd.DataFrame, fit: bool = False) -> torch.Tensor:
        if fit:
            self.levels = category_levels(X)
        Z = onehot(X, self.levels)
        if fit:
            self.cols = Z.columns
            self.mu, self.sd = Z.mean(), Z.std().replace(0, 1).fillna(1)
        Z = Z.reindex(columns=self.cols, fill_value=0)
        Z = ((Z - self.mu) / self.sd).fillna(0)  # missing -> mean
        return torch.tensor(Z.values, dtype=torch.float32)

    def fit(self, X: pd.DataFrame, Y: np.ndarray, Xv: pd.DataFrame | None = None, Yv: np.ndarray | None = None,
            fixed_epochs: int | None = None) -> MLPForecaster:
        t0 = time.time()
        torch.manual_seed(self.seed)
        xt, yt = self._prep(X, fit=True), torch.tensor(Y, dtype=torch.float32)
        self.net = MLPNet(xt.shape[1], Y.shape[1], self.hp["hidden"], self.hp["dropout"])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.hp["lr"], weight_decay=self.hp["wd"])
        loss_fn = nn.PoissonNLLLoss(log_input=False, full=False)
        xv = self._prep(Xv) if Xv is not None else None
        best, best_ep, bad, best_state = np.inf, 0, 0, None
        g = torch.Generator().manual_seed(self.seed)
        for ep in range(fixed_epochs or self.epochs):
            self.net.train()
            perm = torch.randperm(len(xt), generator=g)
            for i in range(0, len(xt), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                loss_fn(self.net(xt[b]), yt[b]).backward()
                opt.step()
            if xv is not None and fixed_epochs is None:
                self.net.eval()
                with torch.no_grad():
                    vl = loss_fn(self.net(xv), torch.tensor(Yv, dtype=torch.float32)).item()
                if vl < best - 1e-5:
                    best, best_ep, bad = vl, ep + 1, 0
                    best_state = {k: v.clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_epoch = best_ep or fixed_epochs
        self.fit_seconds = time.time() - t0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return self.net(self._prep(X)).numpy()

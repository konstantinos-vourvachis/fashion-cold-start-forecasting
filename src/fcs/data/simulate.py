"""SIMULATED weekly sales for newly launched products (the open catalogue has no sales).

Everything produced here is synthetic. The generator is deliberately documented so readers can judge
what the benchmark can and cannot say about real retail:

* demand = f(article type, gender, colour, usage, season-fit, brand-free noise) x lifecycle curve x calendar seasonality
* a hidden "print/pattern" signal computed from classical pixel statistics (edge density, colourfulness)
  whose effect GROWS over collections (non-stationarity -> temporal split matters)
* category popularity drift over time
* irreducible lognormal noise per product + Poisson noise per store-week
* limited initial stock -> lost sales (right-censoring): observed sales <= unconstrained demand
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
WARM = ("sandal", "flip", "short", "tshirt", "t-shirt", "top", "dress", "sunglass", "tank", "skirt", "capri", "swim", "tee")
COLD = ("jacket", "sweater", "sweatshirt", "boot", "track", "legging", "jeans", "coat", "shrug", "blazer", "stocking", "hoodie")
SEASON_SIGN = {"Spring": 0.3, "Summer": 1.0, "Fall": -0.3, "Winter": -1.0}


def _level_effects(levels: pd.Series, sigma: float, rng: np.random.Generator) -> pd.Series:
    u = sorted(levels.astype(str).unique())
    return pd.Series(rng.normal(0, sigma, len(u)), index=u)


def warmth(article_type: str) -> float:
    a = article_type.lower()
    return 1.0 if any(w in a for w in WARM) else (-1.0 if any(w in a for w in COLD) else 0.0)


def simulate_sales(cfg: dict[str, Any], products: pd.DataFrame, pixel: pd.DataFrame, seed: int) -> dict[str, pd.DataFrame]:
    """Simulate store-week sales. Returns ``{'product': wide table, 'store_week': long table}``."""
    sim, H = cfg["simulation"], cfg["horizon_weeks"]
    rng = np.random.default_rng(seed + 1000)
    n, S = len(products), sim["n_stores"]
    p = products.reset_index(drop=True)
    eff = {c: _level_effects(p[c], s, rng) for c, s in
           [("article_type", 0.7), ("gender", 0.25), ("base_colour", 0.25), ("usage", 0.3)]}
    drift = _level_effects(p["article_type"], 0.08, rng)
    logmu = np.full(n, np.log(sim.get("base_units_12w", 140.0) / H))
    for c, e in eff.items():
        logmu += p[c].astype(str).map(e).values
    warm = p["article_type"].astype(str).map(warmth).values
    sign = p["season"].map(SEASON_SIGN).values
    logmu += 0.5 * warm * sign
    years = p["year"].values.astype(float)
    logmu += p["article_type"].astype(str).map(drift).values * (years - 2011)
    z = (pixel - pixel.mean()) / (pixel.std() + 1e-9)
    visual = (0.5 * z["edge_density"] + 0.3 * z["colourfulness"] - 0.2 * z["brightness"]).values
    beta_print = 0.10 + 0.08 * (years - 2010)
    logmu += beta_print * visual
    base_noeps = logmu.copy()
    eps = rng.normal(0, sim["idiosyncratic_sigma"], n)
    logmu = logmu + eps
    # lifecycle: gamma-shaped weekly share with a product-specific peak week
    peak = np.clip(3.0 + 1.2 * rng.normal(size=n) + 0.8 * visual - 0.6 * warm * (sign > 0), 1.2, 7.5)
    h = np.arange(1, H + 1)[None, :].astype(float)
    shape = 2.2
    theta = peak[:, None] / (shape - 1)
    share = h ** (shape - 1) * np.exp(-h / theta)
    share = share / share.sum(1, keepdims=True)
    # calendar seasonality over actual weeks since launch
    doy = (p["launch_date"].dt.dayofyear.values[:, None] + 7 * (h - 1))
    cal = 1 + 0.25 * warm[:, None] * np.cos(2 * np.pi * (doy - 200) / 365)
    lam_total = np.exp(logmu)[:, None] * H * share * cal
    lam_ref = np.exp(base_noeps)[:, None] * H * share * cal  # same process WITHOUT the unobservable per-product shock
    w = rng.dirichlet(np.full(S, 4.0), size=n)  # store shares
    dem = rng.poisson(lam_total[:, None, :] * w[:, :, None]).astype(np.int64)  # (n,S,H)
    exp_total = np.exp(base_noeps) * H
    stock_total = exp_total * sim["stock_multiplier"] * np.exp(rng.normal(0, 0.4, n))
    stock_store = np.maximum(1, np.round(stock_total[:, None] * w)).astype(np.int64)
    cum = np.minimum(np.cumsum(dem, axis=2), stock_store[:, :, None])
    obs = np.diff(cum, axis=2, prepend=0)
    y_obs, y_dem = obs.sum(1), dem.sum(1)
    prod = pd.DataFrame({"product_id": p["product_id"].values})
    for k in range(H):
        prod[f"obs_w{k + 1:02d}"] = y_obs[:, k]
    for k in range(H):
        prod[f"dem_w{k + 1:02d}"] = y_dem[:, k]
    for k in range(H):  # true expected unconstrained weekly demand (oracle reference, never a feature)
        prod[f"exp_w{k + 1:02d}"] = lam_total[:, k]
    for k in range(H):  # oracle with exact attribute/visual effects but no knowledge of the per-product shock
        prod[f"ref_w{k + 1:02d}"] = lam_ref[:, k]
    prod["initial_stock"] = stock_store.sum(1)
    prod["stocked_out"] = (obs.sum((1, 2)) < dem.sum((1, 2))).astype(int)
    pid = np.repeat(p["product_id"].values, S * H)
    sw = pd.DataFrame({"product_id": pid, "store_id": np.tile(np.repeat(np.arange(S), H), n),
                       "week": np.tile(np.arange(1, H + 1), n * S), "units_observed": obs.ravel(), "units_demand": dem.ravel()})
    log.info("simulated %d products x %d stores x %d weeks; stock-out share %.1f%%", n, S, H, 100 * prod["stocked_out"].mean())
    return {"product": prod, "store_week": sw}


def weekly_cols(prefix: str, horizon: int) -> list[str]:
    return [f"{prefix}_w{k + 1:02d}" for k in range(horizon)]

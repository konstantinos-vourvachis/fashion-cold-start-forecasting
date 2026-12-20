"""Newsvendor initial-buy quantity under explicit, illustrative cost assumptions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostAssumptions:
    """Illustrative unit economics (currency units per unit). Replace with real buying data."""
    price: float = 100.0
    cost: float = 55.0
    salvage: float = 30.0

    @property
    def underage(self) -> float:  # margin lost per unit of unmet demand
        return self.price - self.cost

    @property
    def overage(self) -> float:  # loss per unsold unit after clearance
        return self.cost - self.salvage

    @property
    def critical_ratio(self) -> float:
        return self.underage / (self.underage + self.overage)


def buy_quantity(point_12w: float, cum_resid: np.ndarray, ca: CostAssumptions) -> dict[str, float]:
    """Order quantity = critical-ratio quantile of the predictive distribution of 12-week demand.

    The distribution is the point forecast shifted by validation log-ratio residuals (empirical).
    """
    samples = np.expm1(np.log1p(point_12w) + cum_resid)
    q = float(np.quantile(samples, ca.critical_ratio))
    return {"quantity": float(np.ceil(q)), "critical_ratio": ca.critical_ratio, "p10": float(np.quantile(samples, 0.1)),
            "p90": float(np.quantile(samples, 0.9)), "expected_profit": expected_profit(np.ceil(q), samples, ca)}


def expected_profit(q: float, demand_samples: np.ndarray, ca: CostAssumptions) -> float:
    sold = np.minimum(q, demand_samples)
    return float((ca.price * sold + ca.salvage * (q - sold) - ca.cost * q).mean())


def realised_profit(q: float, actual_demand: float, ca: CostAssumptions) -> float:
    sold = min(q, actual_demand)
    return float(ca.price * sold + ca.salvage * (q - sold) - ca.cost * q)

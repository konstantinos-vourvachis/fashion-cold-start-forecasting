import numpy as np

from fcs.buying import CostAssumptions, buy_quantity, expected_profit


def test_newsvendor_quantity_increases_with_underage():
    r = np.random.default_rng(0).normal(0, 0.4, 2000)
    lo = buy_quantity(100, r, CostAssumptions(100, 90, 50))["quantity"]
    hi = buy_quantity(100, r, CostAssumptions(100, 30, 20))["quantity"]
    assert hi > lo
    ca = CostAssumptions()
    s = np.expm1(np.log1p(100) + r)
    q = buy_quantity(100, r, ca)["quantity"]
    assert expected_profit(q, s, ca) >= max(expected_profit(q * 0.6, s, ca), expected_profit(q * 1.6, s, ca))

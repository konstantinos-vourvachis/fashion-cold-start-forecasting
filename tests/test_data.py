import numpy as np
import pandas as pd
import pytest

from fcs.data import catalog as cat
from fcs.data.simulate import simulate_sales


def test_validate_catalog_ok(data):
    rep = cat.validate_catalog(data["all_products"].rename(columns={}))
    assert rep["n_rows"] > 0


def test_validate_catalog_rejects_duplicates_and_missing_cols(data):
    df = data["all_products"].copy()
    with pytest.raises(ValueError, match="duplicate"):
        cat.validate_catalog(pd.concat([df, df.iloc[:1]]))
    with pytest.raises(ValueError, match="missing columns"):
        cat.validate_catalog(df.drop(columns=["gender"]))
    bad = df.copy(); bad.loc[bad.index[0], "season"] = "Monsoon"
    with pytest.raises(ValueError, match="unknown seasons"):
        cat.validate_catalog(bad)


def test_simulation_shapes_and_censoring(cfg, data):
    P, Y, Yd = data["products"], data["Y"], data["Y_dem"]
    assert Y.shape == (len(P), cfg["horizon_weeks"]) == Yd.shape
    assert (Y <= Yd).all(), "observed sales can never exceed unconstrained demand"
    assert (Y >= 0).all() and Y.sum() < Yd.sum() + 1
    assert 0 < P["stocked_out"].mean() < 1


def test_simulation_deterministic(cfg, data):
    a = data["all_products"]
    s1 = simulate_sales(cfg, a, data["pixel"].iloc[: len(a)] if len(data["pixel"]) >= len(a) else pd.DataFrame(np.ones((len(a), 3)), columns=["colourfulness", "edge_density", "brightness"]), 1)
    s2 = simulate_sales(cfg, a, data["pixel"].iloc[: len(a)] if len(data["pixel"]) >= len(a) else pd.DataFrame(np.ones((len(a), 3)), columns=["colourfulness", "edge_density", "brightness"]), 1)
    pd.testing.assert_frame_equal(s1["product"], s2["product"])

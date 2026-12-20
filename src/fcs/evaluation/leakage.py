"""Automated leakage detection. Each check raises ``AssertionError`` with a descriptive message."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

FORBIDDEN = re.compile(r"(^y_|^obs_|^dem_|demand|discount|google|trend_|stock|actual|future|target)", re.I)


def check_product_separation(df: pd.DataFrame) -> None:
    """No product id and no variant group may appear in more than one partition."""
    assert df["product_id"].is_unique, "product_id appears more than once"
    n_part = df.groupby("variant_group")["partition"].nunique()
    bad = n_part[n_part > 1]
    assert bad.empty, f"{len(bad)} variant groups span several partitions"


def check_chronology(df: pd.DataFrame) -> None:
    """Every cohort sits in one partition; train cohorts precede val which precede test."""
    per = df.groupby("cohort")["partition"].nunique()
    assert (per == 1).all(), f"cohorts spanning partitions: {per[per > 1].index.tolist()}"
    last = df.groupby("partition")["launch_date"].agg(["min", "max"])
    for a, b in (("train", "val"), ("val", "test")):
        if a in last.index and b in last.index:
            assert last.loc[a, "max"] < last.loc[b, "min"], f"{a} launches overlap {b}"


def check_label_observability(df: pd.DataFrame, horizon_weeks: int) -> None:
    """Training/validation labels must be complete before the next partition's forecast cutoff."""
    done = df["launch_date"] + pd.to_timedelta(7 * horizon_weeks, unit="D")
    for a, b in (("train", "val"), ("val", "test"), ("train", "test")):
        if (df["partition"] == a).any() and (df["partition"] == b).any():
            cutoff = df.loc[df["partition"] == b, "launch_date"].min()
            late = done[df["partition"] == a] > cutoff
            assert not late.any(), f"{int(late.sum())} {a} labels unfinished at the {b} cutoff {cutoff.date()}"


def check_feature_names(names: list[str]) -> None:
    """No feature may be named like a sales/demand/discount/trend/stock/target column."""
    bad = [n for n in names if FORBIDDEN.search(n)]
    assert not bad, f"suspicious feature names (possible leakage): {bad}"


def check_neighbour_observability(launch: np.ndarray, nbr_idx: np.ndarray, label_done: np.ndarray) -> None:
    """Every retrieved neighbour must have a finished label at the query product's launch date."""
    valid = nbr_idx >= 0
    q = np.broadcast_to(launch[:, None], nbr_idx.shape)
    done = label_done[np.where(valid, nbr_idx, 0)]
    assert not ((done > q) & valid).any(), "a neighbour's label was not observable at the query launch date"

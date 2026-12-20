"""Chronological cohort split with variant separation and label-observability enforcement."""
from __future__ import annotations

from typing import Any

import pandas as pd

RANK = {"train": 0, "val": 1, "test": 2}


def assign_partitions(products: pd.DataFrame, cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add ``partition`` in {train,val,test} (unassigned products are dropped) and return a report.

    Rules
    1. Whole launch cohorts go to exactly one partition (train < val < test chronologically).
    2. A variant group (colourways of one style) is kept only in its earliest partition.
    3. Products of an earlier partition are dropped if their 12-week label is not complete at the
       forecast cutoff (first launch date) of the next partition.
    """
    H = cfg["horizon_weeks"]
    cmap = {c: part for part in ("train", "val", "test") for c in cfg["split"][part]}
    df = products.copy()
    df["partition"] = df["cohort"].map(cmap)
    report: dict[str, Any] = {"n_before": int(len(df)), "n_unassigned_cohort": int(df["partition"].isna().sum())}
    df = df.dropna(subset=["partition"]).copy()
    rk = df["partition"].map(RANK)
    first = rk.groupby(df["variant_group"]).transform("min")
    drop_var = rk > first
    report["n_dropped_variant_in_later_partition"] = int(drop_var.sum())
    df = df[~drop_var].copy()
    df["label_complete_date"] = df["launch_date"] + pd.to_timedelta(7 * H, unit="D")
    cutoffs: dict[str, pd.Timestamp] = {}
    for part in ("val", "test"):
        sub = df[df["partition"] == part]
        if len(sub):
            cutoffs[part] = sub["launch_date"].min()
    drop_obs = pd.Series(False, index=df.index)
    for part, nxt in (("train", "val"), ("val", "test")):
        if nxt in cutoffs:
            drop_obs |= (df["partition"] == part) & (df["label_complete_date"] > cutoffs[nxt])
    drop_obs |= (df["partition"] == "train") & ("test" in cutoffs) & (df["label_complete_date"] > cutoffs.get("test", pd.Timestamp.max))
    report["n_dropped_label_not_observable"] = int(drop_obs.sum())
    df = df[~drop_obs].copy()
    report["cutoffs"] = {k: str(v.date()) for k, v in cutoffs.items()}
    report["counts"] = df["partition"].value_counts().to_dict()
    report["cohorts"] = df.groupby("partition")["cohort"].unique().apply(list).to_dict()
    return df.reset_index(drop=True), report

import numpy as np
import pandas as pd
import pytest

from fcs.evaluation import leakage as L
from fcs.features.tabular import build_feature_groups, category_profile, knn_profile


def test_partitions_pass_all_checks(cfg, data):
    P = data["products"]
    L.check_product_separation(P)
    L.check_chronology(P)
    L.check_label_observability(P, cfg["horizon_weeks"])
    assert set(P["partition"]) == {"train", "val", "test"}


def test_product_separation_detects_variant_split():
    P = pd.DataFrame({"product_id": [1, 2, 3], "variant_group": [7, 7, 8], "partition": ["train", "train", "test"]})
    L.check_product_separation(P)
    P.loc[1, "partition"] = "test"  # colourway of the same style lands in another partition
    with pytest.raises(AssertionError, match="variant"):
        L.check_product_separation(P)
    with pytest.raises(AssertionError, match="more than once"):
        L.check_product_separation(pd.DataFrame({"product_id": [1, 1], "variant_group": [1, 2], "partition": ["train", "test"]}))


def test_assign_partitions_removes_cross_partition_variants(cfg, data):
    from fcs.data.splits import assign_partitions

    P = data["all_products"].copy()
    tr = P[P["cohort"] == cfg["split"]["train"][0]].index[0]
    te = P[P["cohort"] == cfg["split"]["test"][0]].index[0]
    P.loc[te, "variant_group"] = P.loc[tr, "variant_group"]  # force a colourway in train and test
    out, rep = assign_partitions(P, cfg)
    assert rep["n_dropped_variant_in_later_partition"] >= 1
    leakage_ok = out.groupby("variant_group")["partition"].nunique().max() == 1
    assert leakage_ok


def test_label_observability_detects_late_labels(cfg, data):
    P = data["products"].copy()
    tr = P.index[P["partition"] == "train"]
    P.loc[tr, "launch_date"] = P["launch_date"].max() - pd.Timedelta(days=1)
    with pytest.raises(AssertionError):
        L.check_label_observability(P, cfg["horizon_weeks"])


def test_forbidden_feature_names():
    L.check_feature_names(["article_type", "cat_mean_log_total", "img_pc01"])
    for bad in ["future_sales", "discount_rate", "google_trends", "y_w01", "obs_w03", "demand_est", "stock_level"]:
        with pytest.raises(AssertionError):
            L.check_feature_names(["ok", bad])


def test_real_feature_names_clean(cfg, data):
    F = build_feature_groups(cfg, data["products"], data["Y"], data["emb_img"], data["emb_txt"])
    for g in ("S", "I", "T"):
        L.check_feature_names(F[g].columns.tolist())


def test_neighbours_only_from_finished_labels(cfg, data):
    P, H = data["products"], cfg["horizon_weeks"]
    labelled = P["partition"].isin(["train", "val"]).values
    kp = knn_profile(data["emb_img"], P, data["Y"], labelled, H, 5)
    L.check_neighbour_observability(P["launch_date"].values.astype("datetime64[ns]"), kp["idx"], kp["done"])
    assert (kp["idx"][~labelled][kp["idx"][~labelled] >= 0] >= 0).all()
    test_rows = np.where(P["partition"].values == "test")[0]
    pool_parts = P["partition"].values[kp["idx"][test_rows][kp["idx"][test_rows] >= 0]]
    assert not (pool_parts == "test").any(), "test products must never be retrieved as neighbours"


def test_category_profile_ignores_future_labels(cfg, data):
    """Changing labels of products that launch later must not change an earlier product's profile."""
    P, Y, H = data["products"], data["Y"].copy(), cfg["horizon_weeks"]
    pool = P["partition"].isin(["train", "val"]).values
    base = category_profile(P, Y, pool, H)
    i = int(np.argsort(P["launch_date"].values)[len(P) // 2])
    later = (P["launch_date"] + pd.Timedelta(weeks=H) > P.loc[i, "launch_date"]).values
    Y2 = Y.copy(); Y2[later] *= 7
    new = category_profile(P, Y2, pool, H)
    pd.testing.assert_series_equal(base.loc[i], new.loc[i])

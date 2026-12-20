import numpy as np
import pandas as pd
import pytest

from fcs.evaluation import intervals as iv
from fcs.evaluation import metrics as M
from fcs.features import embeddings as E
from fcs.features.tabular import build_feature_groups, build_structured
from fcs.models.baselines import CategoryMedianCurve, knn_curve_forecast
from fcs.models.learned import LGBLong, MLPForecaster, RFMulti


@pytest.fixture(scope="module")
def F(cfg, data):
    return build_feature_groups(cfg, data["products"], data["Y"], data["emb_img"], data["emb_txt"])


def test_embedding_dimensions(data, cfg):
    n = len(data["products"])
    assert data["emb_img"].shape == (n, 64) and data["emb_txt"].shape == (n, 32)
    assert np.allclose(np.linalg.norm(data["emb_img"], axis=1), 1, atol=1e-4)
    assert data["emb_meta"]["backend"] == "tiny"


def test_clip_preprocess_shape():
    from PIL import Image

    x = E.clip_preprocess(Image.new("RGB", (60, 80), (200, 10, 10)))
    assert x.shape == (3, 224, 224) and np.isfinite(x).all()


def test_pixel_stats_range(data):
    assert data["pixel"].notna().all().all() and (data["pixel"]["edge_density"] >= 0).all()


def test_structured_features_unseen_levels_become_nan(data):
    P = data["products"].copy()
    fit = np.where(P["partition"] == "train")[0]
    P.loc[P.index[-1], "article_type"] = "Space Suit"
    f = build_structured(P, fit)
    assert f["article_type"].isna().iloc[-1]
    assert {"launch_month", "launch_doy_sin", "type_season", "gender_type"} <= set(f.columns)


def test_feature_group_shapes(cfg, data, F):
    n = len(data["products"])
    for g in ("S", "I", "T"):
        assert len(F[g]) == n
    assert F["I"].filter(like="img_pc").shape[1] == cfg["embedding"]["pca_dims"]


def test_cosine_similarity_and_retrieval(data, F):
    kp = F["knn_img"]
    s = kp["sim"][~np.isnan(kp["sim"])]
    assert (s <= 1 + 1e-5).all() and (s >= -1 - 1e-5).all()
    assert (np.diff(np.nan_to_num(kp["sim"], nan=-9), axis=1) <= 1e-6).all(), "neighbours sorted by similarity"


def test_forecast_dimensions_and_inference(cfg, data, F):
    P, Y, H = data["products"], data["Y"], cfg["horizon_weeks"]
    part = P["partition"].values
    tr, va, te = (np.where(part == p)[0] for p in ("train", "val", "test"))
    X = pd.concat([F["S"], F["I"], F["T"]], axis=1)
    base = CategoryMedianCurve().fit(P.iloc[tr], Y[tr]).predict(P.iloc[te])
    lgbm = LGBLong({"num_leaves": 7}, 0, 60).fit(X.iloc[tr], Y[tr], X.iloc[va], Y[va]).predict(X.iloc[te])
    rf = RFMulti({"n_estimators": 20}, 0).fit(F["S"].iloc[tr], Y[tr]).predict(F["S"].iloc[te])
    mlp = MLPForecaster(hidden=16, epochs=2).fit(X.iloc[tr], Y[tr]).predict(X.iloc[te])
    knn = knn_curve_forecast(F["knn_img"], Y, np.zeros((len(P), H)))[te]
    for p in (base, lgbm, rf, mlp, knn):
        assert p.shape == (len(te), H) and np.isfinite(p).all()
    assert (lgbm >= 0).all() and (mlp >= 0).all()


def test_unseen_category_global_fallback(data):
    P, Y = data["products"], data["Y"]
    m = CategoryMedianCurve().fit(P.iloc[:100], Y[:100])
    probe = P.iloc[:2].copy(); probe["article_type"] = "Never Seen"; probe["master_category"] = "Nowhere"
    np.testing.assert_allclose(m.predict(probe)[0], np.median(Y[:100], axis=0))


def test_metrics_known_values_and_zero_denominators():
    y = np.array([[10.0, 10.0], [0.0, 20.0]]); p = np.array([[12.0, 8.0], [1.0, 19.0]])
    assert M.mae(y, p) == pytest.approx(1.5) and M.rmse(y, p) == pytest.approx(np.sqrt(2.5))
    assert M.wape(y, p) == pytest.approx(6 / 40) and M.bias(y, p) == pytest.approx(0 / 40)
    assert np.isnan(M.wape(np.zeros((2, 2)), p)) and np.isnan(M.bias(np.zeros((2, 2)), p))
    assert M.bias(np.array([[10.0]]), np.array([[15.0]])) == pytest.approx(0.5), "over-forecast -> positive"
    s = M.summary(y, p)
    assert s["cum12_mae"] == pytest.approx(np.mean(np.abs(y.sum(1) - p.sum(1))))


def test_interval_construction_uses_validation_only():
    rng = np.random.default_rng(0)
    yv = rng.poisson(20, (500, 12)).astype(float); pv = np.full_like(yv, 20.0)
    q = iv.fit_log_ratio_quantiles(yv, pv, 0.8)
    yt = rng.poisson(20, (500, 12)).astype(float)
    lo, hi = iv.apply_interval(np.full_like(yt, 20.0), q)
    assert (lo <= hi).all() and (lo >= 0).all()
    st = M.interval_stats(yt, lo, hi)
    assert 0.7 < st["coverage"] < 0.95

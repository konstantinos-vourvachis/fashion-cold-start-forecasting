"""Pre-launch feature engineering. Only information available before launch is used.

Feature groups: S (structured + calendar + category sales profile of earlier products),
I (CLIP image PCA + similar-image-product profile), T (text PCA + similar-text-product profile).
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

log = logging.getLogger(__name__)
MATERIALS = ["denim", "leather", "cotton", "linen", "wool", "knit", "silk", "canvas", "mesh", "satin", "fleece", "lace"]
CAT_COLS = ["article_type", "gender", "base_colour", "usage", "master_category", "season", "brand", "type_season", "gender_type"]


def build_structured(products: pd.DataFrame, fit_idx: np.ndarray, top_brands: int = 80) -> pd.DataFrame:
    """Structured attributes, calendar and interaction features. Levels are fixed from ``fit_idx`` rows.

    Unseen levels at inference become NaN (LightGBM) / all-zero one-hot (RF, MLP): the global fallback.
    """
    p = products.reset_index(drop=True)
    f = pd.DataFrame(index=p.index)
    brand = p["name"].astype(str).str.split().str[0].str.lower()
    keep = brand.iloc[fit_idx].value_counts().head(top_brands).index
    f["brand"] = brand.where(brand.isin(keep), "other")
    for c in ["article_type", "gender", "base_colour", "usage", "master_category", "season"]:
        f[c] = p[c].astype(str)
    f["type_season"] = p["article_type"].astype(str) + "|" + p["season"].astype(str)
    f["gender_type"] = p["gender"].astype(str) + "|" + p["article_type"].astype(str)
    ld = p["launch_date"]
    f["launch_month"] = ld.dt.month
    f["launch_weekofyear"] = ld.dt.isocalendar().week.astype(int).values
    f["launch_doy_sin"] = np.sin(2 * np.pi * ld.dt.dayofyear / 365.25)
    f["launch_doy_cos"] = np.cos(2 * np.pi * ld.dt.dayofyear / 365.25)
    f["season_ord"] = p["season"].map({"Spring": 1, "Summer": 2, "Fall": 3, "Winter": 4})
    nm = p["name"].astype(str).str.lower()
    for m in MATERIALS:
        f[f"mat_{m}"] = nm.str.contains(m).astype(int)
    f["name_len"] = nm.str.split().str.len()
    fit_levels = {c: set(f[c].iloc[fit_idx]) for c in CAT_COLS}
    for c in CAT_COLS:
        f[c] = f[c].where(f[c].isin(fit_levels[c]), np.nan)
    return f


def category_profile(products: pd.DataFrame, Y: np.ndarray, label_pool: np.ndarray, H: int, min_n: int = 5) -> pd.DataFrame:
    """Expanding category sales profile, leak-free.

    For each product the profile uses only pool products of the same article type whose 12-week label
    was complete at the product's launch date (falls back to master category, then global).
    """
    done = (products["launch_date"] + pd.to_timedelta(7 * H, unit="D")).values.astype("datetime64[ns]")
    launch = products["launch_date"].values.astype("datetime64[ns]")
    tot = Y.sum(1)
    n = len(products)
    out = np.full((n, 3), np.nan)
    ncount = np.zeros(n)
    levels = [("article_type", "type"), ("master_category", "master"), (None, "global")]
    filled = np.zeros(n, bool)
    for col, _ in levels:
        groups = products.groupby(col).indices if col else {"_": np.arange(n)}
        for _, idx in groups.items():
            pool = idx[label_pool[idx]]
            if len(pool) == 0:
                continue
            o = np.argsort(done[pool])
            pool, d_sorted = pool[o], done[pool][o]
            ctot = np.cumsum(tot[pool]); clog = np.cumsum(np.log1p(tot[pool]))
            peak = np.cumsum(np.argmax(Y[pool], axis=1))
            q = idx[~filled[idx]]
            pos = np.searchsorted(d_sorted, launch[q], side="right")
            ok = pos >= min_n
            qi, pi = q[ok], pos[ok] - 1
            out[qi, 0] = clog[pi] / pos[ok]
            out[qi, 1] = ctot[pi] / pos[ok]
            out[qi, 2] = peak[pi] / pos[ok]
            ncount[qi] = pos[ok]
            filled[qi] = True
    return pd.DataFrame({"cat_mean_log_total": out[:, 0], "cat_mean_total": out[:, 1], "cat_mean_peak_week": out[:, 2],
                         "cat_hist_n": ncount})


def knn_profile(emb: np.ndarray, products: pd.DataFrame, Y: np.ndarray, label_pool: np.ndarray, H: int, k: int,
                chunk: int = 2048) -> dict[str, np.ndarray]:
    """Cosine k-NN retrieval among labelled pool products observable at each query's launch date.

    Returns neighbour indices/sims (-1 / nan where fewer than k exist) and the mean neighbour curve.
    """
    n = len(products)
    launch = products["launch_date"].values.astype("datetime64[ns]")
    done = (products["launch_date"] + pd.to_timedelta(7 * H, unit="D")).values.astype("datetime64[ns]")
    pool_idx = np.where(label_pool)[0]
    E = emb.astype(np.float32)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    idx_out = np.full((n, k), -1, dtype=np.int64)
    sim_out = np.full((n, k), np.nan, dtype=np.float32)
    P = E[pool_idx]
    for s in range(0, n, chunk):
        q = np.arange(s, min(n, s + chunk))
        sims = E[q] @ P.T
        mask = done[pool_idx][None, :] > launch[q][:, None]
        sims[mask] = -np.inf
        sims[q[:, None] == pool_idx[None, :]] = -np.inf
        kk = min(k, sims.shape[1])
        top = np.argpartition(-sims, kk - 1, axis=1)[:, :kk]
        ts = np.take_along_axis(sims, top, 1)
        o = np.argsort(-ts, axis=1)
        top, ts = np.take_along_axis(top, o, 1), np.take_along_axis(ts, o, 1)
        valid = np.isfinite(ts)
        idx_out[q, :kk] = np.where(valid, pool_idx[top], -1)
        sim_out[q, :kk] = np.where(valid, ts, np.nan)
    valid = idx_out >= 0
    cnt = valid.sum(1)
    nb = Y[np.where(valid, idx_out, 0)] * valid[..., None]
    curve = np.where(cnt[:, None] > 0, nb.sum(1) / np.maximum(cnt, 1)[:, None], np.nan)
    return {"idx": idx_out, "sim": sim_out, "curve": curve, "count": cnt, "done": done}


def truncate_knn(kp: dict, k: int) -> dict:
    """Keep only the top-``k`` neighbours (lists are sorted by similarity)."""
    idx, sim = kp["idx"][:, :k], kp["sim"][:, :k]
    valid = idx >= 0
    return {**kp, "idx": idx, "sim": sim, "count": valid.sum(1)}


def profile_features(kp: dict[str, np.ndarray], Y: np.ndarray, prefix: str) -> pd.DataFrame:
    """Compact scalar summaries of the neighbour curves for tree/NN models."""
    valid = kp["idx"] >= 0
    tot = Y.sum(1)
    nt = np.where(valid, tot[np.where(valid, kp["idx"], 0)], np.nan)
    with np.errstate(all="ignore"):
        d = {f"{prefix}_nn_mean_log_total": np.nanmean(np.log1p(nt), axis=1),
             f"{prefix}_nn_std_log_total": np.nanstd(np.log1p(nt), axis=1),
             f"{prefix}_nn_mean_sim": np.nanmean(kp["sim"], axis=1),
             f"{prefix}_nn_peak_week": np.argmax(np.nan_to_num(kp["curve"]), axis=1).astype(float)}
    df = pd.DataFrame(d)
    df.loc[kp["count"] == 0, :] = np.nan
    return df


def reduce_embedding(emb: np.ndarray, fit_idx: np.ndarray, dims: int, seed: int, prefix: str) -> pd.DataFrame:
    """PCA fitted on training products only (unsupervised, no labels)."""
    d = min(dims, emb.shape[1], len(fit_idx) - 1)
    pca = PCA(n_components=d, random_state=seed).fit(emb[fit_idx])
    z = pca.transform(emb)
    return pd.DataFrame(z, columns=[f"{prefix}_pc{i + 1:02d}" for i in range(d)])


def build_feature_groups(cfg: dict[str, Any], products: pd.DataFrame, Y: np.ndarray, emb_img: np.ndarray,
                         emb_txt: np.ndarray) -> dict[str, Any]:
    """Assemble feature groups S/I/T plus kNN artefacts for all products (rows aligned with ``products``)."""
    H, k, seed = cfg["horizon_weeks"], cfg["neighbors"]["k"], cfg["seed"]
    part = products["partition"].values
    fit_idx = np.where(part == "train")[0]
    labelled = np.isin(part, ["train", "val"])
    S = build_structured(products, fit_idx)
    S = pd.concat([S, category_profile(products, Y, labelled, H)], axis=1)
    kmax = max(cfg["neighbors"].get("k_grid", [k]) + [k])
    kp_i_full = knn_profile(emb_img, products, Y, labelled, H, kmax)
    kp_t_full = knn_profile(emb_txt, products, Y, labelled, H, kmax)
    kp_i, kp_t = truncate_knn(kp_i_full, k), truncate_knn(kp_t_full, k)
    I = pd.concat([reduce_embedding(emb_img, fit_idx, cfg["embedding"]["pca_dims"], seed, "img"),
                   profile_features(kp_i, Y, "img")], axis=1)
    T = pd.concat([reduce_embedding(emb_txt, fit_idx, cfg["embedding"]["pca_dims"], seed, "txt"),
                   profile_features(kp_t, Y, "txt")], axis=1)
    return {"S": S, "I": I, "T": T, "knn_img": kp_i, "knn_txt": kp_t, "knn_img_full": kp_i_full}

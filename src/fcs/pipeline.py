"""End-to-end pipeline: data -> features -> models -> evaluation -> artefacts.

Usage: ``python -m fcs.pipeline --config configs/full.yaml``
"""
from __future__ import annotations

import argparse
import logging
import time
from typing import Any

import numpy as np
import pandas as pd

from fcs.config import load_config, set_seed, setup_logging
from fcs.data import catalog as cat
from fcs.data.simulate import simulate_sales, weekly_cols
from fcs.data.splits import assign_partitions
from fcs.evaluation import intervals as iv
from fcs.evaluation import leakage
from fcs.evaluation import metrics as M
from fcs.features.embeddings import compute_embeddings
from fcs.features.tabular import build_feature_groups, knn_profile, truncate_knn
from fcs.models.baselines import CategoryMedianCurve, knn_curve_forecast
from fcs.models.learned import LGBLong, MLPForecaster, RFMulti

log = logging.getLogger("fcs.pipeline")


# ----------------------------------------------------------------------------- data
def prepare_data(cfg: dict[str, Any]) -> dict[str, Any]:
    """Load catalogue, embed, simulate sales, split. Returns aligned arrays for modelled products."""
    seed, H = cfg["seed"], cfg["horizon_weeks"]
    if cfg["catalog"]["source"] == "procedural":
        raw, images = cat.procedural_catalog(cfg, seed)
    else:
        raw, images = cat.load_real_catalog(cfg)
    quality = cat.validate_catalog(raw)
    products = cat.build_products(cfg, raw, seed)
    emb = compute_embeddings(cfg, products, images)
    sim = simulate_sales(cfg, products, emb["pixel"], seed)
    prod = products.merge(sim["product"], on="product_id")
    keep, split_report = assign_partitions(prod, cfg)
    pos = {pid: i for i, pid in enumerate(products["product_id"])}
    ix = np.array([pos[p] for p in keep["product_id"]])
    keep = keep.reset_index(drop=True)
    leakage.check_product_separation(keep)
    leakage.check_chronology(keep)
    leakage.check_label_observability(keep, H)
    Y = keep[weekly_cols("obs", H)].values.astype(float)
    Yd = keep[weekly_cols("dem", H)].values.astype(float)
    sw = sim["store_week"]
    sw = sw[sw["product_id"].isin(set(keep["product_id"]))]
    Ye = keep[weekly_cols("exp", H)].values.astype(float)
    Yr = keep[weekly_cols("ref", H)].values.astype(float)
    return {"products": keep, "Y": Y, "Y_dem": Yd, "Y_exp": Ye, "Y_ref": Yr, "emb_img": emb["image"][ix], "emb_txt": emb["text"][ix],
            "pixel": emb["pixel"].iloc[ix].reset_index(drop=True), "emb_meta": emb["meta"], "store_week": sw,
            "split_report": split_report, "quality": quality, "all_products": products, "images": images,
            "n_raw": len(raw)}


# ----------------------------------------------------------------------------- tuning helpers
def _sample_lgb_space(n: int, rng: np.random.Generator) -> list[dict]:
    space = {"num_leaves": [15, 31, 63], "learning_rate": [0.05, 0.08], "min_data_in_leaf": [20, 40, 100],
             "feature_fraction": [0.5, 0.7, 0.9], "lambda_l2": [0.0, 1.0, 10.0]}
    trials = [{}]
    for _ in range(max(0, n - 1)):
        trials.append({k: v[rng.integers(len(v))] for k, v in space.items()})
    return trials


def _clip0(P: np.ndarray) -> np.ndarray:
    return np.maximum(P, 0.0)


def tune_lgb(X: pd.DataFrame, Y: np.ndarray, tr: np.ndarray, va: np.ndarray, n_trials: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    best: dict[str, Any] = {"wape": np.inf}
    log_rows = []
    for t in _sample_lgb_space(n_trials, rng):
        m = LGBLong(t, seed=seed).fit(X.iloc[tr], Y[tr], X.iloc[va], Y[va])
        w = M.wape(Y[va], _clip0(m.predict(X.iloc[va])))
        log_rows.append({**t, "val_wape": w, "iters": m.best_iter})
        if w < best["wape"]:
            best = {"wape": w, "params": t, "iters": m.best_iter}
    best["trials"] = log_rows
    return best


def tune_rf(X: pd.DataFrame, Y: np.ndarray, tr: np.ndarray, va: np.ndarray, n_trials: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    space = [{}] + [{"min_samples_leaf": int(rng.choice([2, 5, 10, 20])), "max_features": float(rng.choice([0.2, 0.4, 0.7]))}
                    for _ in range(max(0, min(n_trials, 6) - 1))]
    best: dict[str, Any] = {"wape": np.inf}
    for p in space:
        m = RFMulti({**p, "n_estimators": 150}, seed).fit(X.iloc[tr], Y[tr])
        w = M.wape(Y[va], _clip0(m.predict(X.iloc[va])))
        if w < best["wape"]:
            best = {"wape": w, "params": {**p, "n_estimators": 250}}
    return best


# ----------------------------------------------------------------------------- main run
def run(cfg: dict[str, Any]) -> dict[str, Any]:
    """Execute the full benchmark and return a results dict (also consumed by ``fcs.reporting``)."""
    t_start = time.time()
    seed, H = cfg["seed"], cfg["horizon_weeks"]
    set_seed(seed)
    d = prepare_data(cfg)
    P_, Y, Yd = d["products"], d["Y"], d["Y_dem"]
    part = P_["partition"].values
    tr, va, te = (np.where(part == p)[0] for p in ("train", "val", "test"))
    trva = np.concatenate([tr, va])
    log.info("partitions: train=%d val=%d test=%d", len(tr), len(va), len(te))
    F = build_feature_groups(cfg, P_, Y, d["emb_img"], d["emb_txt"])
    S, I, T = F["S"], F["I"], F["T"]
    for g in (S, I, T):
        leakage.check_feature_names(g.columns.tolist())
    leakage.check_neighbour_observability(P_["launch_date"].values.astype("datetime64[ns]"), F["knn_img"]["idx"], F["knn_img"]["done"])
    leakage.check_neighbour_observability(P_["launch_date"].values.astype("datetime64[ns]"), F["knn_txt"]["idx"], F["knn_txt"]["done"])
    nprof = lambda df: [c for c in df.columns if "_nn_" in c]  # noqa: E731
    X_S, X_SI, X_SIT = S, pd.concat([S, I], axis=1), pd.concat([S, I, T], axis=1)

    preds: dict[str, dict[str, np.ndarray]] = {}   # name -> {'val','test'}
    timing: dict[str, dict[str, float]] = {}
    tuning: dict[str, Any] = {}
    nt = cfg["tuning"]["n_trials"]

    # Model 1: category median curve
    b_val = CategoryMedianCurve().fit(P_.iloc[tr], Y[tr])
    t0 = time.time(); b_te = CategoryMedianCurve().fit(P_.iloc[trva], Y[trva]); fs = time.time() - t0
    t0 = time.time(); pt = b_te.predict(P_.iloc[te]); inf = time.time() - t0
    preds["M1 Category median curve"] = {"val": b_val.predict(P_.iloc[va]), "test": pt}
    timing["M1 Category median curve"] = {"train_s": fs, "infer_s": inf}
    base_val, base_te = preds["M1 Category median curve"]["val"], pt

    # Model 2: nearest-neighbour curves (CLIP image embedding / structured attributes)
    fb = np.zeros((len(P_), H)); fb[va] = base_val; fb[te] = base_te
    kgrid = cfg["neighbors"].get("k_grid", [cfg["neighbors"]["k"]])
    kmax = max(kgrid)
    kp_s_full = knn_profile(Zs_ := pd.get_dummies(S[["article_type", "gender", "base_colour", "usage", "season", "brand"]].astype(str)).values.astype(np.float32),
                            P_, Y, np.isin(part, ["train", "val"]), H, kmax)
    del Zs_
    knn_tuning = {}
    for tag, kp_full, weighted in (("M2a kNN curves (CLIP image)", F["knn_img_full"], True), ("M2b kNN curves (structured)", kp_s_full, False)):
        sc = {k: M.wape(Y[va], knn_curve_forecast(truncate_knn(kp_full, k), Y, fb, weighted)[va]) for k in kgrid}
        kbest = min(sc, key=sc.get)
        knn_tuning[tag] = {"val_wape_by_k": sc, "k": kbest}
        t0 = time.time()
        kn = knn_curve_forecast(truncate_knn(kp_full, kbest), Y, fb, weighted)
        inf = time.time() - t0
        preds[tag] = {"val": kn[va], "test": kn[te]}
        timing[tag] = {"train_s": 0.0, "infer_s": inf}
    tuning["M2"] = knn_tuning

    # Model 3: Random Forest (structured)
    tuning["M3"] = tune_rf(X_S, Y, tr, va, nt, seed)
    rf_v = RFMulti(tuning["M3"]["params"], seed).fit(X_S.iloc[tr], Y[tr])
    rf = RFMulti(tuning["M3"]["params"], seed).fit(X_S.iloc[trva], Y[trva])
    t0 = time.time(); p_te = _clip0(rf.predict(X_S.iloc[te])); inf = time.time() - t0
    preds["M3 Random Forest (structured)"] = {"val": _clip0(rf_v.predict(X_S.iloc[va])), "test": p_te}
    timing["M3 Random Forest (structured)"] = {"train_s": rf.fit_seconds, "infer_s": inf}

    # Models 4-6: LightGBM variants
    lgb_defs = {"M4 LightGBM (structured)": X_S, "M5 LightGBM + CLIP image": X_SI, "M6 LightGBM multimodal (S+I+T)": X_SIT}
    models_final: dict[str, LGBLong] = {}
    for name, X in lgb_defs.items():
        tuning[name[:2]] = tune_lgb(X, Y, tr, va, nt, seed)
        bp = tuning[name[:2]]
        mv = LGBLong(bp["params"], seed).fit(X.iloc[tr], Y[tr], X.iloc[va], Y[va])
        mf = LGBLong(bp["params"], seed).fit(X.iloc[trva], Y[trva], fixed_rounds=max(50, int(mv.best_iter * 1.1)))
        t0 = time.time(); p_te = _clip0(mf.predict(X.iloc[te])); inf = time.time() - t0
        preds[name] = {"val": _clip0(mv.predict(X.iloc[va])), "test": p_te}
        timing[name] = {"train_s": mf.fit_seconds, "infer_s": inf}
        models_final[name] = mf
        log.info("%s val WAPE %.4f", name, M.wape(Y[va], preds[name]["val"]))

    # Model 7: compact MLP
    best_mlp: dict[str, Any] = {"wape": np.inf}
    for hp in [dict(hidden=64, dropout=0.2), dict(hidden=128, dropout=0.3), dict(hidden=256, dropout=0.3, wd=1e-3)]:
        m = MLPForecaster(**hp, epochs=cfg["mlp"]["epochs"], patience=cfg["mlp"]["patience"], seed=seed)
        m.fit(X_SIT.iloc[tr], Y[tr], X_SIT.iloc[va], Y[va])
        w = M.wape(Y[va], _clip0(m.predict(X_SIT.iloc[va])))
        if w < best_mlp["wape"]:
            best_mlp = {"wape": w, "hp": hp, "epochs": m.best_epoch, "val_pred": _clip0(m.predict(X_SIT.iloc[va]))}
    mm = MLPForecaster(**best_mlp["hp"], epochs=cfg["mlp"]["epochs"], seed=seed).fit(X_SIT.iloc[trva], Y[trva], fixed_epochs=max(3, best_mlp["epochs"]))
    t0 = time.time(); p_te = _clip0(mm.predict(X_SIT.iloc[te])); inf = time.time() - t0
    preds["M7 PyTorch MLP (S+I+T)"] = {"val": best_mlp["val_pred"], "test": p_te}
    timing["M7 PyTorch MLP (S+I+T)"] = {"train_s": mm.fit_seconds, "infer_s": inf}
    tuning["M7"] = {"hp": best_mlp["hp"], "epochs": best_mlp["epochs"], "val_wape": best_mlp["wape"]}

    # Global fallback check for unseen categories: article types in test absent from train+val
    unseen = ~P_.iloc[te]["article_type"].isin(set(P_.iloc[trva]["article_type"]))
    fallback = {"n_test_unseen_article_type": int(unseen.sum()), "share": float(unseen.mean())}

    # Evaluation on identical test products
    Yt, Ydt = Y[te], Yd[te]
    oracle = {"oracle_wape_vs_observed": M.wape(Yt, d["Y_exp"][te]), "oracle_wape_vs_demand": M.wape(Ydt, d["Y_exp"][te]),
              "oracle_cum12_wape_vs_demand": M.wape(Ydt.sum(1), d["Y_exp"][te].sum(1)),
              "prelaunch_oracle_wape_vs_observed": M.wape(Yt, d["Y_ref"][te]), "prelaunch_oracle_wape_vs_demand": M.wape(Ydt, d["Y_ref"][te]),
              "prelaunch_oracle_cum12_wape_vs_demand": M.wape(Ydt.sum(1), d["Y_ref"][te].sum(1)),
              "prelaunch_oracle_cum12_wape_vs_observed": M.wape(Yt.sum(1), d["Y_ref"][te].sum(1))}
    nominal = cfg["interval"]["nominal"]
    rows, ivs, interval_models = [], {}, {}
    for name, pr in preds.items():
        q = iv.fit_log_ratio_quantiles(Y[va], pr["val"], nominal)
        lo, hi = iv.apply_interval(pr["test"], q)
        interval_models[name] = q
        ivs[name] = (lo, hi)
        s = M.summary(Yt, pr["test"])
        cl, ch = iv.apply_cum_interval(pr["test"], q)
        st = M.interval_stats(Yt, lo, hi, cl, ch)
        base = M.summary(Yt, base_te)
        rows.append({"model": name, **s, "wape_vs_unconstrained_demand": M.wape(Ydt, pr["test"]),
                     "wape_improvement_vs_baseline": 1 - s["wape"] / base["wape"] if name != "M1 Category median curve" else 0.0,
                     "mae_improvement_vs_baseline": 1 - s["mae"] / base["mae"] if name != "M1 Category median curve" else 0.0,
                     "cum12_wape_improvement_vs_baseline": 1 - s["cum12_wape"] / base["cum12_wape"] if name != "M1 Category median curve" else 0.0,
                     **{f"interval_{k}": v for k, v in st.items()}, "val_wape": M.wape(Y[va], pr["val"]),
                     **timing[name]})
    comp = pd.DataFrame(rows)
    best_name = comp.sort_values("wape").iloc[0]["model"]
    boots = {n: M.bootstrap_wape_gain(Yt, base_te, preds[n]["test"], 500, seed) for n in preds if n != "M1 Category median curve"}

    # Ablation (LightGBM, M6 hyper-parameters, 3 seeds, refit on train+val with val-derived rounds)
    abl_params = tuning["M6"]["params"]
    S_np = [c for c in S.columns if "_nn_" not in c and not c.startswith("cat_")]
    variants = {"S structured+category profile": X_S, "I image only": I, "T text only": T, "I+T (no structured)": pd.concat([I, T], axis=1),
                "S+I": X_SI, "S+T": pd.concat([S, T], axis=1), "S+I+T": X_SIT,
                "S+I (PCs only, no neighbour profile)": pd.concat([S, I.drop(columns=nprof(I))], axis=1),
                "S+I+T (PCs only, no neighbour profile)": pd.concat([S, I.drop(columns=nprof(I)), T.drop(columns=nprof(T))], axis=1),
                "S attributes only (no category profile)": S[S_np]}
    abl_rows = []
    for vn, X in variants.items():
        leakage.check_feature_names(X.columns.tolist())
        ws, cws, bs = [], [], []
        for sd in (0, 1, 2):
            mv = LGBLong(abl_params, seed + sd).fit(X.iloc[tr], Y[tr], X.iloc[va], Y[va])
            mf = LGBLong(abl_params, seed + sd).fit(X.iloc[trva], Y[trva], fixed_rounds=max(50, int(mv.best_iter * 1.1)))
            pt = _clip0(mf.predict(X.iloc[te]))
            ws.append(M.wape(Yt, pt)); cws.append(M.wape(Yt.sum(1), pt.sum(1))); bs.append(M.bias(Yt, pt))
        abl_rows.append({"variant": vn, "n_features": X.shape[1], "wape_mean": np.mean(ws), "wape_std": np.std(ws),
                         "cum12_wape_mean": np.mean(cws), "cum12_wape_std": np.std(cws), "bias_mean": np.mean(bs),
                         "wape_improvement_vs_baseline": 1 - np.mean(ws) / M.wape(Yt, base_te)})
        log.info("ablation %-45s WAPE %.4f +- %.4f", vn, np.mean(ws), np.std(ws))
    ablation = pd.DataFrame(abl_rows)

    # Explainability artefacts
    best_lgb = models_final["M6 LightGBM multimodal (S+I+T)"]
    importance = pd.DataFrame({"feature": best_lgb.model.feature_name(),
                               "gain": best_lgb.model.feature_importance("gain")}).sort_values("gain", ascending=False)
    importance["share"] = importance["gain"] / importance["gain"].sum()

    results = {"cfg": cfg, "data": d, "idx": {"train": tr, "val": va, "test": te}, "F": F, "preds": preds, "intervals": ivs,
               "interval_q": interval_models, "comparison": comp, "ablation": ablation, "tuning": tuning, "timing": timing,
               "oracle": oracle, "best_model": best_name, "bootstrap": boots, "fallback": fallback, "importance": importance,
               "base_test": base_te, "best_lgb": best_lgb, "X_SIT": X_SIT, "Yt": Yt, "Ydt": Ydt,
               "val_cum_resid": np.log1p(Y[va].sum(1)) - np.log1p(preds[best_name]["val"].sum(1)),
               "runtime_s": time.time() - t_start}
    return results


def main() -> None:
    from fcs.reporting import make_reports

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/full.yaml")
    a = ap.parse_args()
    setup_logging()
    cfg = load_config(a.config)
    res = run(cfg)
    make_reports(res)


if __name__ == "__main__":
    main()

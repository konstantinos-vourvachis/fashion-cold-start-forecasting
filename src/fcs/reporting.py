"""Figures, tables and markdown reports generated from an executed pipeline run (no hand-typed numbers)."""
from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from fcs.config import ROOT, resolve
from fcs.evaluation import metrics as M

log = logging.getLogger(__name__)
sns.set_theme(style="whitegrid", context="notebook")
PAL = sns.color_palette("colorblind")


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:  # noqa: BLE001
        return "unavailable"


def _save(fig, fdir: Path, name: str) -> str:
    fig.tight_layout()
    fig.savefig(fdir / name, dpi=140)
    plt.close(fig)
    return f"figures/{name}"


def run_sql_eda(res: dict[str, Any], out: Path) -> dict[str, pd.DataFrame]:
    """Execute the SQL files in ``sql/`` with DuckDB over the modelled products and store-week table."""
    d = res["data"]
    P = d["products"].copy()
    P["total_observed"] = d["Y"].sum(1)
    P["total_demand"] = d["Y_dem"].sum(1)
    con = duckdb.connect()
    con.register("products", P.drop(columns=[c for c in P.columns if c.startswith(("obs_w", "dem_w"))]))
    con.register("store_week", d["store_week"])
    tables = {}
    for f in sorted((ROOT / "sql").glob("*.sql")):
        tables[f.stem] = con.execute(f.read_text()).df()
        tables[f.stem].to_csv(out / f"eda_{f.stem}.csv", index=False)
    return tables


def eda_figures(res: dict[str, Any], fdir: Path, sql: dict[str, pd.DataFrame]) -> dict[str, Any]:
    d = res["data"]; P = d["products"].copy(); Y, Yd = d["Y"], d["Y_dem"]
    P["tot"] = Y.sum(1); P["tot_d"] = Yd.sum(1)
    info: dict[str, Any] = {}
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    top = P["article_type"].value_counts().head(15)
    sns.barplot(x=top.values, y=top.index, ax=ax[0, 0], color=PAL[0]); ax[0, 0].set_title("Products by article type (top 15)")
    coh = P.groupby(["cohort", "partition"]).size().reset_index(name="n")
    coh["order"] = coh["cohort"].map(P.groupby("cohort")["launch_date"].min()); coh = coh.sort_values("order")
    sns.barplot(data=coh, x="cohort", y="n", hue="partition", dodge=False, ax=ax[0, 1], palette=PAL[:3])
    ax[0, 1].set_title("Launch cohorts and partitions"); ax[0, 1].tick_params(axis="x", rotation=45)
    ax[1, 0].hist(np.log10(P["tot"] + 1), bins=50, color=PAL[2]); ax[1, 0].set_title("12-week units per product (log10 scale, observed)")
    mc = P["master_category"].unique()
    for i, c in enumerate(mc):
        ax[1, 1].plot(range(1, Y.shape[1] + 1), Y[P["master_category"] == c].mean(0), label=c, color=PAL[i], marker="o", ms=3)
    ax[1, 1].set_title("Mean weekly sales since launch (lifecycle)"); ax[1, 1].legend(); ax[1, 1].set_xlabel("week since launch")
    info["fig_eda_overview"] = _save(fig, fdir, "eda_overview.png")
    # seasonality & censoring & store variability
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ms = P.groupby(P["launch_date"].dt.month)["tot"].median()
    ax[0].bar(ms.index, ms.values, color=PAL[3]); ax[0].set_title("Median 12-week units by launch month"); ax[0].set_xlabel("launch month")
    so = P.groupby("cohort").agg(so=("stocked_out", "mean"), o=("launch_date", "min")).sort_values("o")
    ax[1].bar(so.index, 100 * so["so"], color=PAL[4]); ax[1].set_title("% products that stocked out, by cohort"); ax[1].tick_params(axis="x", rotation=60)
    s4 = sql["04_store_variability"]
    ax[2].bar(s4["store_id"].astype(str), s4["units"], color=PAL[5]); ax[2].set_title("Total units by store"); ax[2].set_xlabel("store")
    info["fig_eda_season_censoring"] = _save(fig, fdir, "eda_seasonality_censoring_stores.png")
    # observed vs demand + colour
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    lim = [1, max(P["tot_d"].max(), 10)]
    ax[0].scatter(P["tot_d"], P["tot"], s=3, alpha=0.3, color=PAL[0]); ax[0].plot(lim, lim, "r--", lw=1)
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("unconstrained demand (12w)"); ax[0].set_ylabel("observed sales (12w)")
    ax[0].set_title("Observed sales are censored by stock-outs")
    cm = sql["05_colour_material"].head(15)
    sns.barplot(data=cm, x="median_units_12w", y="base_colour", ax=ax[1], color=PAL[1]); ax[1].set_title("Median 12-week units by base colour")
    info["fig_eda_censoring_colour"] = _save(fig, fdir, "eda_demand_vs_observed_colour.png")
    q1, q3 = np.percentile(P["tot"], [25, 75]); fence = q3 + 3 * (q3 - q1)
    c3 = sql["03_zero_and_censoring"].iloc[0]
    info.update(n_outliers_iqr3=int((P["tot"] > fence).sum()), pct_products_zero_total=float((P["tot"] == 0).mean() * 100),
                pct_store_week_zero=float(c3["pct_zero_observed"]), pct_demand_lost=float(c3["pct_demand_lost"]),
                pct_stocked_out=float(P["stocked_out"].mean() * 100), median_total=float(P["tot"].median()),
                p99_total=float(np.percentile(P["tot"], 99)), cv_total=float(P["tot"].std() / P["tot"].mean()),
                duplicate_names=int(d["quality"]["n_duplicate_names"]), missing_cells=int(d["quality"]["n_missing_cells"]))
    return info


def model_figures(res: dict[str, Any], fdir: Path) -> dict[str, str]:
    comp, best = res["comparison"], res["best_model"]
    te, P = res["idx"]["test"], res["data"]["products"]
    Yt, pr_best, pr_base = res["Yt"], res["preds"][best]["test"], res["base_test"]
    figs: dict[str, str] = {}
    # model comparison
    c = comp.sort_values("wape")
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    sns.barplot(data=c, y="model", x="wape", ax=ax[0], color=PAL[0]); ax[0].set_title("Test WAPE (weekly, lower is better)")
    sns.barplot(data=c, y="model", x="cum12_wape", ax=ax[1], color=PAL[2]); ax[1].set_title("Test WAPE of cumulative 12-week units")
    ax[1].set_ylabel("")
    ax[1].set_yticklabels([])
    figs["model_comparison"] = _save(fig, fdir, "model_comparison.png")
    # actual vs predicted
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for a, (n, p) in zip(ax, [("M1 baseline", pr_base), (best, pr_best)], strict=True):
        a.scatter(Yt.sum(1) + 1, p.sum(1) + 1, s=4, alpha=0.3, color=PAL[0]); lim = [1, Yt.sum(1).max() * 1.2]
        a.plot(lim, lim, "r--", lw=1); a.set_xscale("log"); a.set_yscale("log"); a.set_xlabel("actual 12-week units (+1)")
        a.set_ylabel("predicted (+1)"); a.set_title(f"{n}\ncum-12w WAPE={M.wape(Yt.sum(1), p.sum(1)):.3f}")
    figs["actual_vs_predicted"] = _save(fig, fdir, "actual_vs_predicted.png")
    # lifecycle chart
    nmc = min(3, P.iloc[te]["master_category"].nunique())
    fig, ax = plt.subplots(1, nmc, figsize=(5.3 * nmc, 4.5), sharey=False, squeeze=False); ax = ax[0]
    wk = np.arange(1, Yt.shape[1] + 1)
    for a, mc in zip(ax, P.iloc[te]["master_category"].value_counts().index[:3].tolist(), strict=False):
        m = (P.iloc[te]["master_category"] == mc).values
        a.plot(wk, Yt[m].mean(0), "k-o", ms=3, label="actual"); a.plot(wk, pr_best[m].mean(0), color=PAL[0], marker="s", ms=3, label="best model")
        a.plot(wk, pr_base[m].mean(0), color=PAL[3], ls="--", label="baseline"); a.set_title(f"{mc}: mean weekly units (test)"); a.set_xlabel("week")
    ax[0].legend()
    figs["lifecycle"] = _save(fig, fdir, "product_lifecycle.png")
    # error distribution
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    for n, col in [("M1 Category median curve", PAL[3]), (best, PAL[0])]:
        p = res["preds"][n]["test"]
        e = np.log1p(p.sum(1)) - np.log1p(Yt.sum(1))
        sns.kdeplot(e, ax=ax[0], label=n, color=col, fill=True, alpha=0.25)
        ax[1].hist((p.sum(1) - Yt.sum(1)), bins=60, alpha=0.5, label=n, color=col, range=(-400, 400))
    ax[0].axvline(0, color="k", lw=1); ax[0].set_title("Cumulative 12-week log error  log(1+pred) - log(1+actual)"); ax[0].legend()
    ax[1].set_title("Cumulative 12-week error in units (pred - actual)"); ax[1].legend()
    figs["error_distribution"] = _save(fig, fdir, "forecast_error_distribution.png")
    # category performance
    cat = P.iloc[te]["article_type"].reset_index(drop=True)
    top = cat.value_counts().head(12).index
    rows = []
    for n, p in [("M1 baseline", pr_base), (best, pr_best)]:
        t = M.by_group(Yt, p, cat); t = t[t["group"].isin(top)]; t["model"] = n; rows.append(t)
    cp = pd.concat(rows)
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.barplot(data=cp, y="group", x="cum12_wape", hue="model", ax=ax, palette=[PAL[3], PAL[0]]); ax.set_title("Cumulative 12-week WAPE by article type (test, top 12 by volume)")
    figs["category_performance"] = _save(fig, fdir, "category_performance.png")
    # ablation
    ab = res["ablation"].sort_values("wape_mean")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.barh(ab["variant"], ab["wape_mean"], xerr=ab["wape_std"], color=PAL[4]); ax.axvline(M.wape(Yt, res["base_test"]), color="r", ls="--", label="category-median baseline")
    ax.set_xlabel("test WAPE (mean ± sd over 3 seeds)"); ax.set_title("Feature-group ablation (LightGBM)"); ax.legend()
    figs["ablation"] = _save(fig, fdir, "embedding_ablation.png")
    # importance
    imp = res["importance"].head(20)
    fig, ax = plt.subplots(figsize=(9, 6)); sns.barplot(data=imp, y="feature", x="share", ax=ax, color=PAL[2]); ax.set_title("LightGBM multimodal: top-20 gain share")
    figs["importance"] = _save(fig, fdir, "feature_importance.png")
    # horizon
    ht = pd.concat([M.by_horizon(Yt, p).assign(model=n) for n, p in [("M1 baseline", pr_base), (best, pr_best)]])
    fig, ax = plt.subplots(figsize=(8, 4.5)); sns.lineplot(data=ht, x="week", y="wape", hue="model", marker="o", ax=ax, palette=[PAL[3], PAL[0]]); ax.set_title("WAPE by forecast horizon (test)")
    figs["horizon"] = _save(fig, fdir, "performance_by_horizon.png")
    # intervals example (3 products)
    lo, hi = res["intervals"][best]
    q = M.popularity_bins(Yt.sum(1)).values
    picks = [np.where(q == "Q1")[0][0], np.where(q == "Q2")[0][0], np.where(q == "Q4")[0][0]]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, i in zip(ax, picks, strict=True):
        a.fill_between(wk, lo[i], hi[i], alpha=0.3, color=PAL[0], label="80% interval"); a.plot(wk, pr_best[i], color=PAL[0], marker="s", ms=3, label="forecast")
        a.plot(wk, Yt[i], "k-o", ms=3, label="actual"); a.set_title(f"product {P.iloc[te[i]]['product_id']}  ({P.iloc[te[i]]['article_type']})")
    ax[0].legend(); figs["intervals"] = _save(fig, fdir, "prediction_intervals_examples.png")
    return figs


def embedding_figures(res: dict[str, Any], fdir: Path) -> dict[str, Any]:
    import umap
    from sklearn.decomposition import PCA

    d, P = res["data"], res["data"]["products"]
    rng = np.random.default_rng(res["cfg"]["seed"])
    sub = rng.choice(len(P), min(6000, len(P)), replace=False)
    E = d["emb_img"][sub]
    top = P["article_type"].value_counts().head(8).index
    lab = P["article_type"].iloc[sub].where(P["article_type"].iloc[sub].isin(top), "other").values
    pca = PCA(2, random_state=0).fit(E); z = pca.transform(E)
    u = umap.UMAP(n_neighbors=20, min_dist=0.2, random_state=res["cfg"]["seed"]).fit_transform(E)
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for a, zz, t in zip(ax, [z, u], [f"PCA (var {pca.explained_variance_ratio_.sum():.0%})", "UMAP"], strict=True):
        sns.scatterplot(x=zz[:, 0], y=zz[:, 1], hue=lab, s=6, alpha=0.6, ax=a, palette="tab10", linewidth=0); a.set_title(f"Image embeddings - {t}")
    figs = {"embedding": _save(fig, fdir, "embedding_visualization.png")}
    # similarity visualisation (text/attribute based - no third-party product photos are committed)
    kp = res["F"]["knn_img"]; te = res["idx"]["test"]; Yall = d["Y"]
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    q = M.popularity_bins(res["Yt"].sum(1)).values
    for a, i in zip(ax, [np.where(q == "Q1")[0][0], np.where(q == "Q3")[0][0], np.where(q == "Q4")[0][0]], strict=True):
        gi = te[i]; nb = kp["idx"][gi]; nb = nb[nb >= 0]
        for j in nb:
            a.plot(range(1, 13), Yall[j], color="grey", alpha=0.35)
        a.plot(range(1, 13), Yall[nb].mean(0), color=PAL[0], lw=2.5, label="neighbour mean")
        a.plot(range(1, 13), res["Yt"][i], "k-o", ms=3, label="actual")
        a.set_title(f"{P.iloc[gi]['article_type']} (id {P.iloc[gi]['product_id']})\nmean cos-sim {np.nanmean(kp['sim'][gi]):.2f}")
    ax[0].legend(); figs["similarity"] = _save(fig, fdir, "product_similarity_neighbours.png")
    return {"figs": figs, "umap": u, "umap_idx": sub}


def shap_figure(res: dict[str, Any], fdir: Path) -> dict[str, Any]:
    import shap


    m = res["best_lgb"]; X = res["X_SIT"]; te = res["idx"]["test"]
    rng = np.random.default_rng(0)
    pick = rng.choice(te, min(600, len(te)), replace=False)
    Xl = m._long(X.iloc[pick], m.H)
    sv = shap.TreeExplainer(m.model).shap_values(Xl)
    mean_abs = pd.Series(np.abs(sv).mean(0), index=Xl.columns).sort_values(ascending=False)
    mean_abs = mean_abs.drop("horizon")  # horizon is a bookkeeping feature of the long format
    groups = {"image (I)": [c for c in Xl.columns if c.startswith("img_")], "text (T)": [c for c in Xl.columns if c.startswith("txt_")],
              "category profile": [c for c in Xl.columns if c.startswith("cat_")]}
    gshare = {k: float(mean_abs[v].sum() / mean_abs.sum()) for k, v in groups.items()}
    gshare["other structured"] = 1 - sum(gshare.values())
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    top = mean_abs.head(20)[::-1]; ax[0].barh(top.index, top.values, color=PAL[1]); ax[0].set_title("Mean |SHAP| (log-rate scale), top 20")
    ax[1].bar(list(gshare), list(gshare.values()), color=PAL[4]); ax[1].set_title("Share of total |SHAP| by feature group (excl. horizon)"); ax[1].tick_params(axis="x", rotation=30)
    return {"fig": _save(fig, fdir, "shap_summary.png"), "group_share": gshare, "top": mean_abs.head(15).to_dict()}


def error_analysis(res: dict[str, Any], out: Path) -> dict[str, Any]:
    P, te = res["data"]["products"], res["idx"]["test"]
    best = res["best_model"]; Yt, p = res["Yt"], res["preds"][best]["test"]
    df = P.iloc[te][["product_id", "article_type", "gender", "base_colour", "usage", "cohort", "stocked_out"]].reset_index(drop=True)
    df["actual_12w"], df["pred_12w"] = Yt.sum(1), p.sum(1)
    df["abs_err"] = (df["pred_12w"] - df["actual_12w"]).abs(); df["signed_err"] = df["pred_12w"] - df["actual_12w"]
    df["baseline_12w"] = res["base_test"].sum(1)
    worst = df.sort_values("abs_err", ascending=False).head(25)
    worst.to_csv(out / "worst_products.csv", index=False)
    return {"worst_share_of_abs_error_top1pct": float(df.sort_values("abs_err", ascending=False).head(max(1, len(df) // 100))["abs_err"].sum() / df["abs_err"].sum()),
            "worst_stocked_out_share": float(worst["stocked_out"].mean()), "overall_stocked_out_share": float(df["stocked_out"].mean()),
            "worst_mean_signed_err": float(worst["signed_err"].mean()), "worst": worst.head(5).to_dict("records")}


def export_app_artifacts(res: dict[str, Any], out: Path, umap_info: dict[str, Any]) -> None:
    """Parquet/JSON artefacts consumed by the Streamlit dashboard (written under reports/app_artifacts)."""
    a = out / "app_artifacts"; a.mkdir(exist_ok=True, parents=True)
    d, P, te = res["data"], res["data"]["products"], res["idx"]["test"]
    H = res["cfg"]["horizon_weeks"]
    prod = P.iloc[te][["product_id", "name", "article_type", "master_category", "gender", "base_colour", "usage", "season", "cohort", "launch_date", "stocked_out"]].copy()
    prod["actual_12w"] = res["Yt"].sum(1)
    prod.to_parquet(a / "products.parquet")
    rows = []
    for n, pr in res["preds"].items():
        lo, hi = res["intervals"][n]
        for i in range(len(te)):
            for h in range(H):
                rows.append((int(P.iloc[te[i]]["product_id"]), n, h + 1, float(pr["test"][i, h]), float(lo[i, h]), float(hi[i, h]), float(res["Yt"][i, h])))
    pd.DataFrame(rows, columns=["product_id", "model", "week", "pred", "lo", "hi", "actual"]).to_parquet(a / "forecasts.parquet")
    kp = res["F"]["knn_img"]; nr = []
    for gi in te:
        for r, j in enumerate(kp["idx"][gi]):
            if j >= 0:
                nr.append({"product_id": int(P.iloc[gi]["product_id"]), "rank": r + 1, "neighbour_id": int(P.iloc[j]["product_id"]), "sim": float(kp["sim"][gi, r]),
                           "name": P.iloc[j]["name"], "article_type": P.iloc[j]["article_type"], "base_colour": P.iloc[j]["base_colour"],
                           "cohort": P.iloc[j]["cohort"], "curve": d["Y"][j].tolist()})
    pd.DataFrame(nr).to_parquet(a / "neighbours.parquet")
    q = res["val_cum_resid"]
    (a / "cum_resid_quantiles.json").write_text(json.dumps({"best_model": res["best_model"], "quantiles": {str(k): float(np.quantile(q, k)) for k in np.linspace(0.02, 0.98, 49)},
                                                          "horizon_weeks": H, "units": "simulated units"}))
    pd.DataFrame({"product_id": P.iloc[umap_info["umap_idx"]]["product_id"].values, "x": umap_info["umap"][:, 0], "y": umap_info["umap"][:, 1],
                  "article_type": P.iloc[umap_info["umap_idx"]]["article_type"].values}).to_parquet(a / "embedding_umap.parquet")
    # thumbnails for the local dashboard only (kept out of git)
    img_dir = resolve(res["cfg"], "cache") / "app_images"; img_dir.mkdir(exist_ok=True, parents=True)
    need = set(prod["product_id"]) | {r["neighbour_id"] for r in nr}
    for pid in need:
        (img_dir / f"{pid}.img").write_bytes(d["images"][pid])
    (a / "meta.json").write_text(json.dumps({"image_dir": str(img_dir), "config": res["cfg"]["run_name"], "data_kind": res["cfg"]["catalog"]["source"]}))


def make_reports(res: dict[str, Any]) -> dict[str, Any]:
    """Write every required output file for a finished run."""
    cfg = res["cfg"]; rep = resolve(cfg, "reports"); fdir = rep / "figures"; fdir.mkdir(exist_ok=True, parents=True)
    d = res["data"]
    interim = resolve(cfg, "interim")
    d["products"].drop(columns=["name"]).to_parquet(interim / "products_modelled.parquet")
    sql = run_sql_eda(res, rep)
    eda = eda_figures(res, fdir, sql)
    mf = model_figures(res, fdir)
    emb = embedding_figures(res, fdir)
    sh = shap_figure(res, fdir)
    ea = error_analysis(res, rep)
    export_app_artifacts(res, rep, emb)
    comp, abl, te, P = res["comparison"], res["ablation"], res["idx"]["test"], d["products"]
    Yt, best = res["Yt"], res["best_model"]
    comp.to_csv(rep / "model_comparison.csv", index=False)
    abl.to_csv(rep / "embedding_ablation.csv", index=False)
    cat = P.iloc[te]["article_type"].reset_index(drop=True)
    cpf = pd.concat([M.by_group(Yt, res["preds"][n]["test"], cat, 20).assign(model=n) for n in (best, "M1 Category median curve")])
    cpf.to_csv(rep / "performance_by_category.csv", index=False)
    pop = M.popularity_bins(Yt.sum(1))
    pop_t = pd.concat([M.by_group(Yt, res["preds"][n]["test"], pop).assign(model=n) for n in (best, "M1 Category median curve")]); pop_t.to_csv(rep / "performance_by_popularity.csv", index=False)
    hz = pd.concat([M.by_horizon(Yt, res["preds"][n]["test"]).assign(model=n) for n in res["preds"]]); hz.to_csv(rep / "performance_by_horizon.csv", index=False)
    # predictions CSV (test, long)
    recs = []
    for n, pr in res["preds"].items():
        lo, hi = res["intervals"][n]
        recs.append(pd.DataFrame({"product_id": np.repeat(P.iloc[te]["product_id"].values, Yt.shape[1]), "cohort": np.repeat(P.iloc[te]["cohort"].values, Yt.shape[1]),
                                  "model": n, "week": np.tile(np.arange(1, Yt.shape[1] + 1), len(te)), "actual_observed": Yt.ravel(), "actual_demand": res["Ydt"].ravel(),
                                  "prediction": pr["test"].ravel(), "lo_80": lo.ravel(), "hi_80": hi.ravel()}))
    pd.concat(recs).round(3).to_csv(rep / "forecast_predictions.csv", index=False)
    pd.DataFrame(res["tuning"]["M6"]["trials"]).to_csv(rep / "tuning_trials_lgbm_multimodal.csv", index=False)
    metrics = {"data_kind": "REAL product catalogue + SIMULATED sales" if cfg["catalog"]["source"] == "hf" else "FULLY SYNTHETIC (procedural demo)",
               "n_products_modelled": int(len(P)), "partition_counts": {k: int(v) for k, v in P["partition"].value_counts().items()},
               "split_report": res["data"]["split_report"], "best_model_by_test_wape": best, "models": comp.set_index("model").to_dict("index"),
               "bootstrap_wape_gain_vs_baseline": res["bootstrap"], "ablation": abl.set_index("variant").to_dict("index"),
               "unseen_category_fallback": res["fallback"], "oracle_noise_floor": res["oracle"], "eda": eda, "shap_group_share": sh["group_share"], "error_analysis": {k: v for k, v in ea.items() if k != "worst"},
               "tuning": {k: ({kk: vv for kk, vv in v.items() if kk != "trials"} if "wape" in v or "hp" in v else v) for k, v in res["tuning"].items()}, "runtime_seconds": res["runtime_s"]}
    (rep / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    import importlib.metadata as im
    pk = {k: im.version(k) for k in ["numpy", "pandas", "scikit-learn", "lightgbm", "torch", "transformers", "sentence-transformers", "duckdb", "mlflow", "shap"]}
    manifest = {"git_sha_at_run": _git_sha(), "python": sys.version.split()[0], "platform": platform.platform(), "packages": pk, "seed": cfg["seed"],
                "config_file": cfg["_path"], "config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "embedding": d["emb_meta"],
                "catalogue_source": cfg["catalog"], "n_raw_catalog_rows": d["n_raw"], "n_modelled": int(len(P)), "runtime_seconds": round(res["runtime_s"], 1),
                "sales_are_simulated": True, "outputs": sorted(p.name for p in rep.iterdir())}
    (rep / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    log_mlflow(res, metrics)
    from fcs.report_text import write_markdown

    write_markdown(res, rep, eda, mf, emb["figs"], sh, ea, sql)
    return metrics


def log_mlflow(res: dict[str, Any], metrics: dict[str, Any]) -> None:
    import mlflow

    cfg = res["cfg"]; mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"] if cfg["mlflow"]["tracking_uri"].startswith("sqlite") else "sqlite:///mlflow.db")
    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    for _, r in res["comparison"].iterrows():
        with mlflow.start_run(run_name=r["model"]):
            mlflow.log_params({"seed": cfg["seed"], "config": cfg["run_name"], "model": r["model"], "n_test": len(res["idx"]["test"])})
            mlflow.log_metrics({k: float(v) for k, v in r.items() if k != "model" and isinstance(v, (int, float, np.floating)) and np.isfinite(v)})
    with mlflow.start_run(run_name="run_summary"):
        mlflow.log_dict(metrics, "metrics.json")

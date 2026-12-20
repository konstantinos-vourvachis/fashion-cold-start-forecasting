"""Markdown reports generated from executed results. Every number is read from ``res``."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fcs.buying import CostAssumptions, buy_quantity, realised_profit
from fcs.evaluation import metrics as M


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + " |")
    return "\n".join(out)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def write_markdown(res: dict[str, Any], rep: Path, eda: dict, mf: dict, ef: dict, sh: dict, ea: dict, sql: dict) -> None:
    cfg, comp, abl, best = res["cfg"], res["comparison"], res["ablation"], res["best_model"]
    P, te, Yt = res["data"]["products"], res["idx"]["test"], res["Yt"]
    synthetic_kind = ("REAL open product catalogue (images, categories, colours, seasons) with SIMULATED sales"
                      if cfg["catalog"]["source"] == "hf" else "FULLY SYNTHETIC procedural demo (not real retail data)")
    cc = comp.set_index("model")
    b = cc.loc[best]; base = cc.loc["M1 Category median curve"]
    short = comp[["model", "wape", "cum12_wape", "mae", "rmse", "bias", "wape_improvement_vs_baseline", "interval_coverage", "interval_mean_width", "train_s", "infer_s"]].copy()
    short.columns = ["model", "WAPE", "cum-12w WAPE", "MAE", "RMSE", "bias", "WAPE gain vs M1", "80% PI coverage", "PI width", "train s", "infer s"]
    ab = abl.set_index("variant")
    s_, si_, sit_ = ab.loc["S structured+category profile"], ab.loc["S+I"], ab.loc["S+I+T"]
    noise = max(s_["wape_std"], si_["wape_std"], sit_["wape_std"], 1e-9)
    def verdict(a, c, name):
        delta = a["wape_mean"] - c["wape_mean"]
        if abs(delta) < 2 * noise:
            return f"{name}: ΔWAPE = {100 * delta:+.2f} pp (positive = improvement) - within ~2x seed noise ({100 * noise:.2f} pp), i.e. **not a demonstrated gain**."
        return f"{name}: ΔWAPE = {100 * delta:+.2f} pp (positive = improvement) - larger than 2x seed noise ({100 * noise:.2f} pp), a **measurable {'gain' if delta > 0 else 'loss'}**."
    boot = res["bootstrap"][best] if best in res["bootstrap"] else None
    cat = P.iloc[te]["article_type"].reset_index(drop=True)
    cbest = M.by_group(Yt, res["preds"][best]["test"], cat, min(30, max(5, len(te) // 40))).head(10)[["group", "n", "wape", "cum12_wape", "bias"]]
    popt = M.by_group(Yt, res["preds"][best]["test"], M.popularity_bins(Yt.sum(1)))[["group", "n", "wape", "bias"]].sort_values("group")
    txt = f"""# Evaluation report

> **Data caveat (read first):** {synthetic_kind}. The VISUELLE 2.0 dataset requires a request form and could not be
> downloaded automatically. All sales figures below come from a documented simulator (`src/fcs/data/simulate.py`);
> **none of these numbers describe real retail performance.** They validate the pipeline, leakage controls and
> relative model behaviour *under the simulator's assumptions only*.

{"> **Demo note:** this run uses the offline `tiny` embedder (colour histogram + random projection), not CLIP; model names containing 'CLIP' denote the image-embedding slot only." if res['data']['emb_meta']['backend'] == 'tiny' else ''}

## 1. Setup
* Products modelled: **{len(P):,}** (train {int((P.partition == 'train').sum()):,} / validation {int((P.partition == 'val').sum()):,} / **test {len(te):,}**).
* Cohorts - train: {', '.join(cfg['split']['train'])}; validation: {', '.join(cfg['split']['val'])}; test: {', '.join(cfg['split']['test'])}.
* Forecast cutoffs (first launch in partition): {res['data']['split_report'].get('cutoffs')}.
* Dropped for rule enforcement: {res['data']['split_report']['n_dropped_variant_in_later_partition']} products whose colourway-variant group already existed in an earlier partition; {res['data']['split_report']['n_dropped_label_not_observable']} whose 12-week label was not complete at the next cutoff.
* Target: weekly units over the first {cfg['horizon_weeks']} weeks, summed over {cfg['simulation']['n_stores']} simulated stores (observed = censored by stock-outs).
* All models are evaluated on the identical {len(te):,} test products. Parametric models are tuned on validation and refit on train+validation; nearest-neighbour/median models use all labels completed before the cutoff.
* Intervals: nominal {int(100 * cfg['interval']['nominal'])}%, built from validation log-ratio residuals per horizon (never from test).

## 2. Model comparison (test)
{md_table(short)}

* **Best model by test WAPE: {best}** (WAPE {b['wape']:.3f} vs baseline {base['wape']:.3f}; relative gain {pct(b['wape_improvement_vs_baseline'])}; cumulative-12-week WAPE gain {pct(b['cum12_wape_improvement_vs_baseline'])}).
{('* Bootstrap (over products, 500 resamples) 95% CI for the WAPE gain of the best model: [' + pct(boot['ci_low']) + ', ' + pct(boot['ci_high']) + '].') if boot else ''}
* Unconstrained-demand check: best-model WAPE against *unconstrained demand* is {b['wape_vs_unconstrained_demand']:.3f} (vs {b['wape']:.3f} against censored sales); models trained on censored sales under-forecast true demand (bias {pct(b['bias'])} against observed sales).
* **Reference oracles (simulator knowledge, for context only):**
  (a) *full-information oracle* - knows each product's true demand rate including the per-product shock that nobody can see before launch: WAPE {res['oracle']['oracle_wape_vs_observed']:.3f} vs observed test sales ({res['oracle']['oracle_wape_vs_demand']:.3f} vs unconstrained demand) - this is only the Poisson + stock-out noise floor, **not attainable pre-launch**;
  (b) *pre-launch oracle* - knows the exact generating process (attribute effects, hidden visual effect, drift, calendar) but not the per-product shock: WAPE {res['oracle']['prelaunch_oracle_wape_vs_observed']:.3f} vs observed ({res['oracle']['prelaunch_oracle_wape_vs_demand']:.3f} vs demand; cumulative-12-week {res['oracle']['prelaunch_oracle_cum12_wape_vs_observed']:.3f} vs observed). This is the best a pre-launch model could do in this benchmark; the best learned model's gap to it ({b['wape'] - res['oracle']['prelaunch_oracle_wape_vs_observed']:+.3f} WAPE) is the headroom the baseline-vs-model comparison should be read against. The oracle ignores stock-out censoring, so it can be slightly optimistic against observed sales.
* kNN neighbourhood size chosen on validation: {', '.join(f"{k}: k={v['k']}" for k, v in res['tuning']['M2'].items())}.
* Unseen article types in test: {res['fallback']['n_test_unseen_article_type']} products ({pct(res['fallback']['share'])}); they fall back to master category / global statistics.

![comparison](figures/model_comparison.png)
![avp](figures/actual_vs_predicted.png)

## 3. Embedding / feature-group ablation (LightGBM, 3 seeds)
{md_table(abl[['variant', 'n_features', 'wape_mean', 'wape_std', 'cum12_wape_mean', 'bias_mean', 'wape_improvement_vs_baseline']])}

* {verdict(s_, si_, 'Adding CLIP image features (S -> S+I)')}
* {verdict(si_, sit_, 'Adding text features on top (S+I -> S+I+T)')}
* {verdict(s_, sit_, 'All embeddings vs structured only (S -> S+I+T)')}
* Caveat: in this benchmark the sales-generating process contains a hidden visual 'print' signal derived from pixel statistics with a drift over time. Whether *real* sales respond to visual content this way is unverified; the ablation therefore measures what the pipeline can extract from images under that assumption, not real-world embedding value.

![ablation](figures/embedding_ablation.png)

## 4. Where the model does well and badly
{md_table(cbest)}

By ex-post popularity quartile of realised sales (analysis only):

{md_table(popt)}

![category](figures/category_performance.png)
![horizon](figures/performance_by_horizon.png)
![errors](figures/forecast_error_distribution.png)

* The 1% of products with the largest absolute error account for {pct(ea['worst_share_of_abs_error_top1pct'])} of total cumulative absolute error.
* Among the 25 worst products, {pct(ea['worst_stocked_out_share'])} stocked out (vs {pct(ea['overall_stocked_out_share'])} overall); mean signed error of the worst 25 is {ea['worst_mean_signed_err']:+.0f} units. See `worst_products.csv`.

## 5. Prediction intervals
Empirical coverage on test of the nominal {int(100 * cfg['interval']['nominal'])}% weekly interval for the best model: **{pct(b['interval_coverage'])}** (mean width {b['interval_mean_width']:.1f} units); cumulative-12-week interval coverage **{pct(b['interval_cum12_coverage'])}**.
Weekly coverage below nominal indicates distribution shift between the validation and test collections (the simulator drifts across years, and weekly Poisson noise is only partially captured by residual quantiles from one validation period); this is reported, not tuned away. Cumulative intervals use cumulative validation residuals.

![intervals](figures/prediction_intervals_examples.png)

## 6. Explainability
Share of total mean |SHAP| for the multimodal LightGBM by feature group: {', '.join(f'{k} {pct(v)}' for k, v in sh['group_share'].items())}.

![shap](figures/shap_summary.png)
![embedding](figures/embedding_visualization.png)
![similarity](figures/product_similarity_neighbours.png)

## 7. Exploratory data analysis (summary)
* Median 12-week observed units per product: {eda['median_total']:.0f}; 99th percentile {eda['p99_total']:.0f}; coefficient of variation {eda['cv_total']:.2f}; {eda['n_outliers_iqr3']} products above Q3+3xIQR.
* Zero sales: {eda['pct_store_week_zero']:.1f}% of store-weeks; {eda['pct_products_zero_total']:.2f}% of products have zero total sales.
* Stock-out censoring: {eda['pct_stocked_out']:.1f}% of products stocked out; {eda['pct_demand_lost']:.1f}% of unconstrained demand units were lost. Models trained on observed sales therefore learn *constrained* demand.
* Catalogue quality: {eda['missing_cells']} missing cells in required columns, {eda['duplicate_names']} duplicate display names (distinct products/colourways).

![eda1](figures/eda_overview.png)
![eda2](figures/eda_seasonality_censoring_stores.png)
![eda3](figures/eda_demand_vs_observed_colour.png)

Business reading: launch-cohort and seasonal effects dominate the level of sales, the lifecycle curve peaks in the first weeks, and
stock-outs hide part of the best sellers' demand - a buyer should treat forecasts of observed sales as a *floor* for demand of top products.
"""
    (rep / "evaluation_report.md").write_text(txt)

    # ---- business recommendations with worked examples
    ca = CostAssumptions()
    q = res["val_cum_resid"]
    pop = M.popularity_bins(Yt.sum(1)).values
    pr = res["preds"][best]["test"]
    ex_idx = [np.where(pop == "Q1")[0][0], np.where(pop == "Q2")[0][0], np.where(pop == "Q4")[0][0]]
    rows = []
    for i in ex_idx:
        pt = float(pr[i].sum()); bq = buy_quantity(pt, q, ca); actual = float(Yt[i].sum()); dem = float(res["Ydt"][i].sum())
        rows.append({"product_id": int(P.iloc[te[i]]["product_id"]), "type": P.iloc[te[i]]["article_type"], "cohort": P.iloc[te[i]]["cohort"],
                     "forecast 12w": round(pt), "80% range": f"{bq['p10']:.0f}-{bq['p90']:.0f}", "buy qty": int(bq["quantity"]),
                     "actual observed": round(actual), "actual demand": round(dem), "realised profit": round(realised_profit(bq['quantity'], dem, ca)),
                     "profit if bought forecast": round(realised_profit(round(pt), dem, ca))})
    ex = pd.DataFrame(rows)
    # aggregate economics over ALL test products, evaluated on unconstrained demand (illustrative costs)
    dem_tot = res["Ydt"].sum(1)
    def econ(point: np.ndarray, quantile: bool) -> dict:
        qty = np.ceil(np.expm1(np.log1p(point) + np.quantile(q, ca.critical_ratio))) if quantile else np.round(point)
        sold = np.minimum(qty, dem_tot)
        profit = ca.price * sold + ca.salvage * (qty - sold) - ca.cost * qty
        return {"mean profit / product": profit.mean(), "units bought / product": qty.mean(), "unsold units / product": (qty - sold).mean(),
                "unmet demand units / product": (dem_tot - sold).mean(), "in-stock rate (demand met)": float((qty >= dem_tot).mean())}
    strat = pd.DataFrame([{"strategy": n, **econ(pt_, qn)} for n, pt_, qn in [
        ("baseline point forecast", res["base_test"].sum(1), False), (f"{best} point forecast", pr.sum(1), False),
        (f"{best} + newsvendor quantile", pr.sum(1), True)]])
    best_profit_row = strat.sort_values("mean profit / product", ascending=False).iloc[0]
    bus = f"""# Business recommendations

> {synthetic_kind}. Units are **simulated units**; the unit economics below are **illustrative assumptions**, not company data.
> Recommendations show *how the system would be used*; do not apply them to real buying decisions without validation on real sales.

## How to use the forecast
1. **Use the interval, not the point.** The buy should be set from the predictive distribution of 12-week demand, not the mean. The dashboard
   converts the validation-residual distribution into an order quantity with the newsvendor rule.
2. **Cost assumptions (illustrative):** price {ca.price:.0f}, unit cost {ca.cost:.0f}, clearance value {ca.salvage:.0f} -> underage cost {ca.underage:.0f}/unit,
   overage cost {ca.overage:.0f}/unit, critical ratio = {ca.critical_ratio:.3f}. Order the {pct(ca.critical_ratio)} quantile of predicted demand.
3. **Consequences of error.** Over-forecast by one unit costs {ca.overage:.0f} (markdown and carrying cost); under-forecast loses {ca.underage:.0f} of margin and a lost customer.
   With these costs, under-forecasting is {ca.underage / ca.overage:.1f}x as expensive as over-forecasting, so the optimal buy sits **above** the median forecast.
   The best model's signed bias on test is {pct(b['bias'])} (negative = under-forecast) - consistent with training on stock-out-censored sales.
4. **Early-life re-forecasting** (not built here): once 1-2 weeks of real sales exist, switch to a short-observation model; cold-start forecasts are for the first buy only.

## Worked examples (test products, best model: {best})
{md_table(ex)}

Realised profit uses the *unconstrained* simulated demand ("actual demand"); "profit if bought forecast" shows the same product ordered at the point forecast.
A single product is one random draw (the first example above may well show the point-forecast buy winning); the aggregate over all {len(te):,} test products is what matters:

{md_table(strat, "{:.2f}")}

Highest mean profit per product in this simulation: **{best_profit_row['strategy']}** (illustrative costs; the ranking depends entirely on the assumed price/cost/clearance values and on the simulator).

## Where the model is reliable
Quartile table (test): see `performance_by_popularity.csv`. The popularity-quartile biases in the evaluation report are partly a selection artefact (binning on the realised outcome produces regression to the mean: low sellers look over-forecast, top sellers under-forecast). Errors are largest in absolute terms for top-selling products; low-volume products have high percentage error
but small monetary impact. Hence: automate low-volume allocation from the forecast, keep human review for the top quartile and for article types with few historical products.

## Risks
* Simulated sales: effect sizes, noise and the visual-signal assumption are the simulator's, not a retailer's.
* Censoring: observed sales understate demand of best sellers ({eda['pct_demand_lost']:.1f}% of demand units lost in the simulation).
* Distribution shift: interval coverage on test is {pct(b['interval_coverage'])} vs {int(100 * cfg['interval']['nominal'])}% nominal.
"""
    (rep / "business_recommendations.md").write_text(bus)

    em = res["data"]["emb_meta"]
    card = f"""# Model card - Fashion cold-start 12-week demand forecaster

* **Intended use:** portfolio/demonstration of cold-start demand forecasting for new fashion products (first-buy support). **Not** validated for production buying.
* **Data:** {synthetic_kind}. Catalogue: `{cfg['catalog'].get('repo_id', 'procedural generator')}` @ `{cfg['catalog'].get('revision', 'n/a')}` (third-party mirror of a Kaggle dataset; no license declared on the mirror - used locally, not redistributed).
* **Pretrained models:** image `{em.get('image_model', 'tiny offline stand-in')}` @ `{em.get('image_revision', '-')}`; text `{em.get('text_model', '-')}` @ `{em.get('text_revision', '-')}`. Embeddings cached; dims image {em['image_dim']}, text {em['text_dim']}.
* **Targets:** weekly units for weeks 1-{cfg['horizon_weeks']} after launch (observed, stock-out censored).
* **Inputs (pre-launch only):** article type, gender, colour, usage, brand token, name-derived material flags, launch calendar, category sales profile of products whose labels were complete at launch, CLIP image embedding (PCA {cfg['embedding']['pca_dims']}) and similar-image-product profile, MiniLM name embedding and profile.
* **Excluded by design:** future sales, realised discounts, future Google-Trends-like signals, stock levels, any post-launch information. Automated tests assert this.
* **Best model:** {best}; test WAPE {b['wape']:.3f} (baseline {base['wape']:.3f}); {len(te):,} test products.
* **Limitations:** simulated sales; fabric/material is only extracted from product names; single launch date per product is simulated within the season window (the catalogue has only year+season); no price/promotion modelling; stock-out censoring not corrected; intervals are marginal (not conditional) and under-cover under distribution shift; embeddings of 60x80 px thumbnails are low resolution.
* **Ethical/legal:** product images are not redistributed in this repository. Respect the upstream dataset terms before any commercial use.
"""
    (rep / "model_card.md").write_text(card)

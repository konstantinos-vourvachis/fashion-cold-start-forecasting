# Evaluation report

> **Data caveat (read first):** REAL open product catalogue (images, categories, colours, seasons) with SIMULATED sales. The VISUELLE 2.0 dataset requires a request form and could not be
> downloaded automatically. All sales figures below come from a documented simulator (`src/fcs/data/simulate.py`);
> **none of these numbers describe real retail performance.** They validate the pipeline, leakage controls and
> relative model behaviour *under the simulator's assumptions only*.

## 1. Setup
* Products modelled: **27,164** (train 22,940 / validation 1,503 / **test 2,721**).
* Cohorts - train: 2010-Fall, 2011-Summer, 2011-Fall, 2012-Summer; validation: 2012-Fall, 2012-Winter; test: 2015-Winter, 2016-Summer, 2017-Summer, 2018-Winter.
* Forecast cutoffs (first launch in partition): {'val': '2012-09-15', 'test': '2015-12-01'}.
* Dropped for rule enforcement: 1456 products whose colourway-variant group already existed in an earlier partition; 0 whose 12-week label was not complete at the next cutoff.
* Target: weekly units over the first 12 weeks, summed over 6 simulated stores (observed = censored by stock-outs).
* All models are evaluated on the identical 2,721 test products. Parametric models are tuned on validation and refit on train+validation; nearest-neighbour/median models use all labels completed before the cutoff.
* Intervals: nominal 80%, built from validation log-ratio residuals per horizon (never from test).

## 2. Model comparison (test)
| model | WAPE | cum-12w WAPE | MAE | RMSE | bias | WAPE gain vs M1 | 80% PI coverage | PI width | train s | infer s |
|---|---|---|---|---|---|---|---|---|---|---|
| M1 Category median curve | 0.703 | 0.543 | 8.450 | 17.481 | -0.235 | 0.000 | 0.743 | 20.771 | 0.024 | 0.006 |
| M2a kNN curves (CLIP image) | 0.929 | 0.758 | 11.171 | 19.901 | 0.101 | -0.322 | 0.714 | 21.892 | 0.000 | 0.037 |
| M2b kNN curves (structured) | 1.125 | 0.937 | 13.525 | 22.878 | 0.535 | -0.601 | 0.661 | 32.061 | 0.000 | 0.029 |
| M3 Random Forest (structured) | 0.691 | 0.492 | 8.310 | 15.626 | -0.007 | 0.017 | 0.737 | 20.173 | 7.693 | 0.196 |
| M4 LightGBM (structured) | 0.644 | 0.446 | 7.741 | 15.237 | -0.107 | 0.084 | 0.709 | 20.595 | 2.988 | 0.165 |
| M5 LightGBM + CLIP image | 0.644 | 0.445 | 7.739 | 15.230 | -0.102 | 0.084 | 0.718 | 20.214 | 6.312 | 0.221 |
| M6 LightGBM multimodal (S+I+T) | 0.644 | 0.443 | 7.743 | 15.167 | -0.091 | 0.084 | 0.714 | 20.500 | 8.356 | 0.222 |
| M7 PyTorch MLP (S+I+T) | 0.745 | 0.562 | 8.955 | 17.013 | -0.030 | -0.060 | 0.710 | 25.490 | 3.202 | 0.114 |

* **Best model by test WAPE: M5 LightGBM + CLIP image** (WAPE 0.644 vs baseline 0.703; relative gain 8.4%; cumulative-12-week WAPE gain 18.0%).
* Bootstrap (over products, 500 resamples) 95% CI for the WAPE gain of the best model: [7.3%, 9.6%].
* Unconstrained-demand check: best-model WAPE against *unconstrained demand* is 0.615 (vs 0.644 against censored sales); models trained on censored sales under-forecast true demand (bias -10.2% against observed sales).
* **Reference oracles (simulator knowledge, for context only):**
  (a) *full-information oracle* - knows each product's true demand rate including the per-product shock that nobody can see before launch: WAPE 0.303 vs observed test sales (0.178 vs unconstrained demand) - this is only the Poisson + stock-out noise floor, **not attainable pre-launch**;
  (b) *pre-launch oracle* - knows the exact generating process (attribute effects, hidden visual effect, drift, calendar) but not the per-product shock: WAPE 0.440 vs observed (0.400 vs demand; cumulative-12-week 0.307 vs observed). This is the best a pre-launch model could do in this benchmark; the best learned model's gap to it (+0.204 WAPE) is the headroom the baseline-vs-model comparison should be read against. The oracle ignores stock-out censoring, so it can be slightly optimistic against observed sales.
* kNN neighbourhood size chosen on validation: M2a kNN curves (CLIP image): k=10, M2b kNN curves (structured): k=10.
* Unseen article types in test: 171 products (6.3%); they fall back to master category / global statistics.

![comparison](figures/model_comparison.png)
![avp](figures/actual_vs_predicted.png)

## 3. Embedding / feature-group ablation (LightGBM, 3 seeds)
| variant | n_features | wape_mean | wape_std | cum12_wape_mean | bias_mean | wape_improvement_vs_baseline |
|---|---|---|---|---|---|---|
| S structured+category profile | 31 | 0.647 | 0.001 | 0.445 | -0.095 | 0.080 |
| I image only | 36 | 0.937 | 0.013 | 0.761 | 0.254 | -0.333 |
| T text only | 36 | 0.880 | 0.011 | 0.711 | 0.160 | -0.252 |
| I+T (no structured) | 72 | 0.878 | 0.000 | 0.701 | 0.188 | -0.249 |
| S+I | 67 | 0.644 | 0.001 | 0.444 | -0.099 | 0.083 |
| S+T | 67 | 0.648 | 0.002 | 0.446 | -0.081 | 0.078 |
| S+I+T | 103 | 0.646 | 0.001 | 0.444 | -0.087 | 0.081 |
| S+I (PCs only, no neighbour profile) | 63 | 0.646 | 0.004 | 0.442 | -0.078 | 0.081 |
| S+I+T (PCs only, no neighbour profile) | 95 | 0.647 | 0.001 | 0.443 | -0.068 | 0.080 |
| S attributes only (no category profile) | 27 | 0.650 | 0.001 | 0.450 | -0.102 | 0.075 |

* Adding CLIP image features (S -> S+I): ΔWAPE = +0.24 pp (positive = improvement) - within ~2x seed noise (0.14 pp), i.e. **not a demonstrated gain**.
* Adding text features on top (S+I -> S+I+T): ΔWAPE = -0.14 pp (positive = improvement) - within ~2x seed noise (0.14 pp), i.e. **not a demonstrated gain**.
* All embeddings vs structured only (S -> S+I+T): ΔWAPE = +0.09 pp (positive = improvement) - within ~2x seed noise (0.14 pp), i.e. **not a demonstrated gain**.
* Caveat: in this benchmark the sales-generating process contains a hidden visual 'print' signal derived from pixel statistics with a drift over time. Whether *real* sales respond to visual content this way is unverified; the ablation therefore measures what the pipeline can extract from images under that assumption, not real-world embedding value.

![ablation](figures/embedding_ablation.png)

## 4. Where the model does well and badly
| group | n | wape | cum12_wape | bias |
|---|---|---|---|---|
| Briefs | 673 | 0.577 | 0.376 | -0.199 |
| Bra | 314 | 0.724 | 0.512 | 0.309 |
| Casual Shoes | 276 | 0.632 | 0.445 | -0.345 |
| Heels | 256 | 0.589 | 0.350 | -0.084 |
| Innerwear Vests | 209 | 0.679 | 0.354 | 0.058 |
| Nightdress | 172 | 0.694 | 0.467 | 0.137 |
| Night suits | 133 | 1.043 | 0.822 | 0.742 |
| Trunk | 110 | 1.578 | 1.439 | 1.399 |
| Formal Shoes | 109 | 0.665 | 0.380 | -0.048 |
| Tshirts | 84 | 0.583 | 0.407 | -0.293 |

By ex-post popularity quartile of realised sales (analysis only):

| group | n | wape | bias |
|---|---|---|---|
| Q1 | 693 | 1.406 | 1.222 |
| Q2 | 676 | 0.706 | 0.356 |
| Q3 | 674 | 0.531 | -0.043 |
| Q4 | 678 | 0.589 | -0.384 |

![category](figures/category_performance.png)
![horizon](figures/performance_by_horizon.png)
![errors](figures/forecast_error_distribution.png)

* The 1% of products with the largest absolute error account for 9.9% of total cumulative absolute error.
* Among the 25 worst products, 64.0% stocked out (vs 39.3% overall); mean signed error of the worst 25 is -656 units. See `worst_products.csv`.

## 5. Prediction intervals
Empirical coverage on test of the nominal 80% weekly interval for the best model: **71.8%** (mean width 20.2 units); cumulative-12-week interval coverage **66.4%**.
Weekly coverage below nominal indicates distribution shift between the validation and test collections (the simulator drifts across years, and weekly Poisson noise is only partially captured by residual quantiles from one validation period); this is reported, not tuned away. Cumulative intervals use cumulative validation residuals.

![intervals](figures/prediction_intervals_examples.png)

## 6. Explainability
Share of total mean |SHAP| for the multimodal LightGBM by feature group: image (I) 14.9%, text (T) 5.0%, category profile 6.6%, other structured 73.5%.

![shap](figures/shap_summary.png)
![embedding](figures/embedding_visualization.png)
![similarity](figures/product_similarity_neighbours.png)

## 7. Exploratory data analysis (summary)
* Median 12-week observed units per product: 130; 99th percentile 783; coefficient of variation 0.92; 264 products above Q3+3xIQR.
* Zero sales: 43.8% of store-weeks; 0.00% of products have zero total sales.
* Stock-out censoring: 38.8% of products stocked out; 13.5% of unconstrained demand units were lost. Models trained on observed sales therefore learn *constrained* demand.
* Catalogue quality: 0 missing cells in required columns, 13271 duplicate display names (distinct products/colourways).

![eda1](figures/eda_overview.png)
![eda2](figures/eda_seasonality_censoring_stores.png)
![eda3](figures/eda_demand_vs_observed_colour.png)

Business reading: launch-cohort and seasonal effects dominate the level of sales, the lifecycle curve peaks in the first weeks, and
stock-outs hide part of the best sellers' demand - a buyer should treat forecasts of observed sales as a *floor* for demand of top products.

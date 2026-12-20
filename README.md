# Fashion Cold-Start Demand Forecasting

Predict the first 12 weeks of sales for newly launched fashion products that have **no sales history**, using structured attributes, pretrained **CLIP** image embeddings and text embeddings, and gradient boosting - with a leakage-controlled chronological evaluation, prediction intervals, a buyer dashboard and a newsvendor buying rule.

> ## Read this first: what is real and what is not
> * **The sales are simulated.** VISUELLE 2.0 (the intended dataset) is distributed through a request form, which this project does not fill in or accept terms for, so it could not be used. No open dataset with both real product images and real new-product sales was reachable.
> * **What is real:** an open product catalogue (images, article type, colour, gender, usage, season, year) of 29,077 apparel/footwear products from a third-party Hugging Face mirror of the Kaggle *Fashion Product Images (Small)* dataset. The mirror declares no license, so the data is downloaded at run time, used locally and **not redistributed** here.
> * **What is simulated:** 12 weeks of store-level sales per product, produced by a documented generator ([`src/fcs/data/simulate.py`](src/fcs/data/simulate.py)): attribute effects, a hidden "print" signal computed from pixel statistics (whose effect grows over the years), lifecycle curves, calendar seasonality, per-product noise, Poisson noise and stock-out censoring.
> * **Consequence:** every number below measures the pipeline and the relative behaviour of models *under the simulator's assumptions*. It says nothing about real retail demand or about whether images help predict *real* sales.

## Headline results (test set: 2,721 unseen products, launches 2015-2018)

| | |
|---|---|
| Best model by test WAPE | **M5 LightGBM + CLIP image features** (WAPE 0.644; cumulative-12-week WAPE 0.445) |
| Improvement over category-median-curve baseline | **8.4%** weekly WAPE (bootstrap 95% CI 7.3%-9.6%); 18.0% on cumulative 12-week WAPE |
| Do CLIP/text embeddings add value? | **No measurable value here.** Structured-only LightGBM scores 0.644 as well; the 3-seed ablation differences (<=0.3 pp) are within about 2x seed noise |
| Gap to the best conceivable pre-launch model | A "pre-launch oracle" that knows the simulator's exact attribute/visual effects (but not the per-product shock) scores WAPE 0.440; the best learned model is 0.204 above it |
| Prediction intervals | Nominal 80% weekly intervals covered **71.8%** on test (under-coverage under temporal drift); cumulative-12-week intervals covered **66.4%** |
| Models that lose to the baseline | kNN retrieval (CLIP or structured) and the PyTorch MLP are **worse** than the category-median baseline |
| Tests | **24 passed, 0 failed** (includes leakage tests and an end-to-end smoke test) |

## Business problem
A buyer must commit to initial quantities for a new product before any sales are seen. Over-buying creates markdowns; under-buying loses margin and customers. A cold-start forecaster supplies a 12-week demand curve with an uncertainty range, from which a buy quantity is derived (here with the newsvendor rule under *illustrative* cost assumptions).

## Data
| Item | Value |
|---|---|
| Catalogue rows downloaded | 44,072 (all master categories) |
| Apparel + footwear in cohorts with >= 300 products | 29,077 |
| Modelled after variant-separation rule | **27,164** (train 22,940 / validation 1,503 / **test 2,721**) |
| Dropped: colourway variants already in an earlier partition | 1,456 |
| Dropped: label not complete at next cutoff | 0 |
| Image / text embedding | CLIP ViT-B/32 (512-d, revision `3d74acf9...`), MiniLM-L6-v2 on product names (384-d, revision `1110a243...`) |
| Simulated | 6 stores x 12 weeks of weekly units; 38.8% of products stock out, 13.5% of unconstrained demand is lost; 43.8% of store-weeks are zero |

Details, sources and licensing: [`data/README.md`](data/README.md). Missing from the source: real launch dates (simulated within each season window), prices, discounts, sales, stock, and fabric (only crude keyword flags from product names).

## Architecture
```mermaid
flowchart LR
  A[HF catalogue mirror<br/>pinned revision] --> B[validate + cohorts<br/>variant groups]
  B --> C[CLIP image emb.<br/>MiniLM text emb.<br/>cached]
  B --> D[Sales simulator<br/>stock-out censoring]
  C --> E[Feature groups S / I / T<br/>leak-free profiles + kNN]
  D --> F[Chronological split<br/>train / val / test]
  F --> E
  E --> G[M1-M7 models<br/>tuning on validation]
  G --> H[Val-residual intervals<br/>metrics, ablation, SHAP]
  H --> I[reports/*  MLflow  Streamlit]
```

## Methodology
* **Split:** whole launch cohorts (year-season). Train 2010-Fall..2012-Summer; validation 2012-Fall, 2012-Winter; test 2015-Winter..2018-Winter (a >2-year gap). A colourway "variant group" is kept only in its earliest partition. Forecast cutoff = first launch in the partition; training labels must be complete (launch + 12 weeks) by then.
* **Features (pre-launch only):** article type, gender, colour, usage, brand token, name-derived material flags, calendar, type x season and gender x type interactions, an *expanding* category sales profile and k-NN similar-product profiles, both restricted to products whose 12-week label was complete at the query's launch date; CLIP image PCA (32-d) and text PCA. Unseen levels become NaN/zero one-hot (global fallback).
* **Models:** M1 category median curve (fallback ladder type -> master category -> global); M2 kNN curves (CLIP image, structured) with k tuned on validation; M3 Random Forest; M4-M6 LightGBM (Poisson objective, long format with horizon feature, random search on validation, early stopping); M7 compact PyTorch MLP (Poisson NLL). Parametric models are refit on train+validation with validation-derived rounds/epochs.
* **Intervals:** per-horizon quantiles of log-ratio residuals on validation only.
* **Leakage tests:** product/variant separation, chronology, label observability at cutoff, forbidden feature names, neighbour observability, category-profile invariance to future labels (see `tests/test_leakage.py`).

## Model comparison (test, identical 2,721 products; simulated sales)
| Model | WAPE | cum-12w WAPE | MAE | RMSE | bias | WAPE gain vs M1 | 80% PI cov. | train s | infer s |
|---|---|---|---|---|---|---|---|---|---|
| M1 Category median curve | 0.703 | 0.543 | 8.45 | 17.48 | -0.235 | - | 0.743 | 0.02 | 0.006 |
| M2a kNN curves (CLIP image) | 0.929 | 0.758 | 11.17 | 19.90 | +0.101 | -32.2% | 0.714 | 0 | 0.037 |
| M2b kNN curves (structured) | 1.125 | 0.937 | 13.53 | 22.88 | +0.535 | -60.1% | 0.661 | 0 | 0.029 |
| M3 Random Forest (structured) | 0.691 | 0.492 | 8.31 | 15.63 | -0.007 | +1.7% | 0.737 | 7.69 | 0.196 |
| M4 LightGBM (structured) | 0.644 | 0.446 | 7.74 | 15.24 | -0.107 | +8.4% | 0.709 | 2.99 | 0.165 |
| **M5 LightGBM + CLIP image** | **0.644** | 0.445 | 7.74 | 15.23 | -0.102 | **+8.4%** | 0.718 | 6.31 | 0.221 |
| M6 LightGBM multimodal (S+I+T) | 0.644 | **0.443** | 7.74 | 15.17 | -0.091 | +8.4% | 0.714 | 8.36 | 0.222 |
| M7 PyTorch MLP (S+I+T) | 0.745 | 0.562 | 8.96 | 17.01 | -0.030 | -6.0% | 0.710 | 3.20 | 0.114 |

WAPE = sum|error| / sum(actual). Bias = sum(pred-actual)/sum(actual) (negative = under-forecast, partly because models learn stock-out-censored sales). M4, M5 and M6 are statistically indistinguishable; "best" is a tie broken by the third decimal. Full tables: [`reports/model_comparison.csv`](reports/model_comparison.csv), by category/horizon/popularity CSVs, and the [evaluation report](reports/evaluation_report.md).

### Feature-group ablation (LightGBM, M6 hyper-parameters, 3 seeds, test WAPE)
| Variant | WAPE mean +- sd |
|---|---|
| Structured + category profile (S) | 0.6467 +- 0.0007 |
| Image only (I) | 0.9367 +- 0.0126 |
| Text only (T) | 0.8799 +- 0.0110 |
| S + I | 0.6444 +- 0.0007 |
| S + T | 0.6482 +- 0.0018 |
| S + I + T | 0.6458 +- 0.0014 |
| S + I (PCs only, no neighbour profile) | 0.6455 +- 0.0037 |

**Interpretation (blunt):** CLIP clearly encodes article type (see UMAP below), but article type is already a structured feature, so the embeddings are largely redundant. Image-only and text-only models are far worse than the baseline. The one place images *could* help here - the simulator's hidden pixel-statistics "print" effect - produced at most a 0.2-0.3 pp WAPE change, inside seed noise, and only because the simulator contains that effect at all. This benchmark gives **no evidence** that embeddings improve real-world cold-start forecasts.

Why do the nearest-neighbour models lose? They average ~10 noisy neighbour curves (per-product noise sigma 0.45 + Poisson), a high-variance estimator compared with a median over thousands of same-type products; validation preferred the smallest k in the grid.

## Visualisations
| | |
|---|---|
| ![comparison](reports/figures/model_comparison.png) | ![avp](reports/figures/actual_vs_predicted.png) |
| ![lifecycle](reports/figures/product_lifecycle.png) | ![errors](reports/figures/forecast_error_distribution.png) |
| ![category](reports/figures/category_performance.png) | ![ablation](reports/figures/embedding_ablation.png) |
| ![embedding](reports/figures/embedding_visualization.png) | ![similarity](reports/figures/product_similarity_neighbours.png) |
| ![shap](reports/figures/shap_summary.png) | ![intervals](reports/figures/prediction_intervals_examples.png) |

EDA figures: `reports/figures/eda_*.png`; SQL (DuckDB) EDA tables: `reports/eda_*.csv` from [`sql/`](sql/).

## Dashboard preview
Streamlit app (`make dashboard`): pick an unseen product, view attributes (and the photo if cached locally), similar historical products and their sales, 12-week forecast with 80% interval, all-model comparison, actual vs predicted, and a newsvendor buy quantity under editable cost assumptions. Screenshot of the real-catalogue run (photos hidden - not redistributed) and of the fully synthetic offline demo:

![dashboard](docs/dashboard_full_forecast.png)
![dashboard demo](docs/dashboard_demo_similar.png)

## Business implications
Under illustrative costs (price 100, cost 55, clearance 30 -> critical ratio 0.64), across all 2,721 test products evaluated against simulated unconstrained demand, mean profit per product was 3,546 (baseline point forecast), 4,290 (best model point forecast) and 4,482 (best model + newsvendor quantile) - see [`reports/business_recommendations.md`](reports/business_recommendations.md) with three worked products. These numbers depend entirely on the assumed economics and on the simulator. Practical reading: the useful gain comes from the structured/category model and from buying at a quantile above the median, not from image embeddings; keep human review for top sellers (the worst errors are disproportionately stocked-out products: 64% of the 25 worst vs 39% overall).

## Limitations
* Sales are simulated; real effect sizes, promotions, prices, store mix and noise are unknown. Image value on real sales is **unverified**.
* Launch dates are simulated inside each season window; the catalogue only gives year and season.
* Models learn stock-out-censored sales (no demand un-censoring); bias is negative.
* Intervals under-cover on test (drift between validation and test); intervals are marginal, not conditional.
* 60x80 px thumbnails limit CLIP; no fabric attribute; one test fold, one simulator seed, one catalogue.
* The Dockerfile was written but **not built** in the authoring environment (no Docker daemon available).

## Reproduction
```bash
make setup        # venv + editable install
make test         # 24 tests incl. leakage + e2e smoke
make demo         # offline end-to-end on a procedural catalogue (~1 min, no network)
make reproduce    # full benchmark: downloads catalogue + CLIP/MiniLM (HF Hub), ~35 min CPU on 4 cores the first time (~11 min once embeddings are cached)
make dashboard    # streamlit run app/streamlit_app.py  (after make reproduce; use make dashboard-demo after make demo)
```
Experiments are tracked with MLflow (`sqlite:///mlflow.db`; `mlflow ui --backend-store-uri sqlite:///mlflow.db`). Run provenance: [`reports/run_manifest.json`](reports/run_manifest.json). A pinned (CUDA-inclusive) environment snapshot is in `requirements-lock.txt`; on CPU-only machines use `pip install -e .` with a CPU torch wheel.

## Technical decisions
* **Simulated sales over a gated or unlicensed real dataset:** declared and labelled everywhere rather than quietly substituting a dataset whose terms could not be honoured.
* **Cohort split + observability masks, not random splits:** per-product masks (label complete at launch) apply to every history-derived feature, not only to the model labels.
* **Poisson objective, long format with horizon feature:** counts, one model for 12 horizons, non-negative outputs.
* **Validation-residual intervals on the log1p scale** keep widths proportional to level and avoid touching test data.
* **No test-set selection:** hyper-parameters, kNN k and MLP size are chosen on validation; the table reports all models.

## Future improvements
Obtain VISUELLE 2.0 legitimately and rerun; un-censor demand (Tobit/stock-aware likelihood); conformal calibration with temporal weighting; fine-tune the vision tower or use higher-resolution images; price/promotion features; multi-seed/multi-fold simulator robustness study.

## Three technical interview questions
**1. How do you prevent leakage in a cold-start experiment?** Split by launch cohort, not by rows; force every colourway variant into one partition; require each training label to be complete (launch + 12 weeks) before the forecast cutoff; compute category/similar-product profiles only from products whose labels were complete at the query's launch date; and test all of it (`tests/test_leakage.py` mutates future labels and checks features do not move).

**2. Embeddings gave no gain here - is that a failure?** No; it is a result. CLIP separates article types well, but that information was already a categorical feature, and the simulator's visual effect is small relative to noise. The ablation with seeds shows the difference is inside noise. It does not imply embeddings are useless on real sales; it implies this experiment cannot show it.

**3. Why did kNN and the MLP underperform the baseline?** kNN averages a handful of very noisy curves (high variance) where the baseline pools thousands; the MLP has to learn high-cardinality categoricals and heavy-tailed counts from ~23k rows and generalises worse across a 3-year drift than boosted trees with native categorical handling.

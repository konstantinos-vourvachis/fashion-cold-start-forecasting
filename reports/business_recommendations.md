# Business recommendations

> REAL open product catalogue (images, categories, colours, seasons) with SIMULATED sales. Units are **simulated units**; the unit economics below are **illustrative assumptions**, not company data.
> Recommendations show *how the system would be used*; do not apply them to real buying decisions without validation on real sales.

## How to use the forecast
1. **Use the interval, not the point.** The buy should be set from the predictive distribution of 12-week demand, not the mean. The dashboard
   converts the validation-residual distribution into an order quantity with the newsvendor rule.
2. **Cost assumptions (illustrative):** price 100, unit cost 55, clearance value 30 -> underage cost 45/unit,
   overage cost 25/unit, critical ratio = 0.643. Order the 64.3% quantile of predicted demand.
3. **Consequences of error.** Over-forecast by one unit costs 25 (markdown and carrying cost); under-forecast loses 45 of margin and a lost customer.
   With these costs, under-forecasting is 1.8x as expensive as over-forecasting, so the optimal buy sits **above** the median forecast.
   The best model's signed bias on test is -10.2% (negative = under-forecast) - consistent with training on stock-out-censored sales.
4. **Early-life re-forecasting** (not built here): once 1-2 weeks of real sales exist, switch to a short-observation model; cold-start forecasts are for the first buy only.

## Worked examples (test products, best model: M5 LightGBM + CLIP image)
| product_id | type | cohort | forecast 12w | 80% range | buy qty | actual observed | actual demand | realised profit | profit if bought forecast |
|---|---|---|---|---|---|---|---|---|---|
| 2887 | Heels | 2015-Winter | 73 | 40-128 | 88 | 41 | 41 | 670 | 1045 |
| 3549 | Casual Shoes | 2015-Winter | 91 | 50-160 | 110 | 93 | 93 | 3760 | 4095 |
| 3545 | Casual Shoes | 2015-Winter | 132 | 73-232 | 159 | 314 | 354 | 7155 | 5940 |

Realised profit uses the *unconstrained* simulated demand ("actual demand"); "profit if bought forecast" shows the same product ordered at the point forecast.
A single product is one random draw (the first example above may well show the point-forecast buy winning); the aggregate over all 2,721 test products is what matters:

| strategy | mean profit / product | units bought / product | unsold units / product | unmet demand units / product | in-stock rate (demand met) |
|---|---|---|---|---|---|
| baseline point forecast | 3545.61 | 110.50 | 20.39 | 74.04 | 0.41 |
| M5 LightGBM + CLIP image point forecast | 4289.92 | 129.56 | 22.00 | 56.60 | 0.51 |
| M5 LightGBM + CLIP image + newsvendor quantile | 4482.43 | 155.98 | 36.24 | 44.41 | 0.63 |

Highest mean profit per product in this simulation: **M5 LightGBM + CLIP image + newsvendor quantile** (illustrative costs; the ranking depends entirely on the assumed price/cost/clearance values and on the simulator).

## Where the model is reliable
Quartile table (test): see `performance_by_popularity.csv`. The popularity-quartile biases in the evaluation report are partly a selection artefact (binning on the realised outcome produces regression to the mean: low sellers look over-forecast, top sellers under-forecast). Errors are largest in absolute terms for top-selling products; low-volume products have high percentage error
but small monetary impact. Hence: automate low-volume allocation from the forecast, keep human review for the top quartile and for article types with few historical products.

## Risks
* Simulated sales: effect sizes, noise and the visual-signal assumption are the simulator's, not a retailer's.
* Censoring: observed sales understate demand of best sellers (13.5% of demand units lost in the simulation).
* Distribution shift: interval coverage on test is 71.8% vs 80% nominal.

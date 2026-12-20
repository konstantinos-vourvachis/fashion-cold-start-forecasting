-- Zero-sales observations and stock-out censoring (store-week level)
SELECT COUNT(*) AS store_weeks,
       ROUND(100 * AVG((units_observed = 0)::INT), 2) AS pct_zero_observed,
       ROUND(100 * AVG((units_demand = 0)::INT), 2) AS pct_zero_demand,
       ROUND(100 * AVG((units_observed < units_demand)::INT), 2) AS pct_store_weeks_censored,
       SUM(units_demand - units_observed) AS lost_units, SUM(units_demand) AS demand_units,
       ROUND(100.0 * SUM(units_demand - units_observed) / SUM(units_demand), 2) AS pct_demand_lost
FROM store_week;

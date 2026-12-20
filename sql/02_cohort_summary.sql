-- Launch pattern and sales level per launch cohort (observed = censored, demand = unconstrained)
SELECT cohort, partition, COUNT(*) AS products,
       ROUND(AVG(total_observed), 1) AS mean_units_12w, ROUND(MEDIAN(total_observed), 1) AS median_units_12w,
       ROUND(AVG(total_demand), 1) AS mean_demand_12w, ROUND(100 * AVG(stocked_out), 1) AS pct_stocked_out
FROM products GROUP BY cohort, partition ORDER BY MIN(launch_date);

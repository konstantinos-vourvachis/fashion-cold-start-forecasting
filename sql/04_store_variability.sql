-- Store-level sales variability
SELECT store_id, SUM(units_observed) AS units, ROUND(AVG(units_observed), 3) AS mean_units_per_product_week,
       ROUND(STDDEV(units_observed), 3) AS sd
FROM store_week GROUP BY store_id ORDER BY store_id;

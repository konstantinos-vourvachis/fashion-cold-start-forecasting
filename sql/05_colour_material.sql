-- Colour relationship with 12-week sales (median across products, min 40 products)
SELECT base_colour, COUNT(*) AS products, ROUND(MEDIAN(total_observed), 1) AS median_units_12w,
       ROUND(AVG(total_observed), 1) AS mean_units_12w
FROM products GROUP BY base_colour HAVING COUNT(*) >= 40 ORDER BY median_units_12w DESC;

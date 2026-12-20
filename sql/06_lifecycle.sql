-- Product lifecycle: mean weekly share of 12-week sales by master category
SELECT p.master_category, s.week, ROUND(SUM(s.units_observed) * 1.0 / SUM(SUM(s.units_observed)) OVER (PARTITION BY p.master_category), 4) AS share_of_12w_sales
FROM store_week s JOIN products p USING (product_id)
GROUP BY p.master_category, s.week ORDER BY p.master_category, s.week;

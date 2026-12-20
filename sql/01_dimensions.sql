-- Dataset dimensions after filtering and partitioning
SELECT partition, COUNT(*) AS products, COUNT(DISTINCT cohort) AS cohorts, COUNT(DISTINCT article_type) AS article_types,
       MIN(launch_date) AS first_launch, MAX(launch_date) AS last_launch
FROM products GROUP BY partition ORDER BY first_launch;

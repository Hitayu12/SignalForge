-- Outcome labels for released samples at each anchor year, not population default rates.
SELECT anchor_fiscal_year, source_split, count(*) AS samples,
       count(*) FILTER (WHERE source_status = 'failed') AS failed_samples,
       count(*) FILTER (WHERE source_status = 'alive') AS alive_samples
FROM historical.benchmark_labeled_samples
GROUP BY anchor_fiscal_year, source_split ORDER BY anchor_fiscal_year;

SELECT source_split, min(anchor_fiscal_year) AS first_year,
       max(anchor_fiscal_year) AS last_year, count(*) AS samples,
       count(*) FILTER (WHERE source_status = 'failed') AS failed_samples,
       round(100.0 * count(*) FILTER (WHERE source_status = 'failed') / count(*), 4) AS failed_pct
FROM historical.benchmark_labeled_samples
GROUP BY source_split ORDER BY min(anchor_fiscal_year);

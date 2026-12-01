-- Source window position 3. Ratios are NULL when the denominator is zero.
SELECT o.source_status, count(*) AS samples,
       avg(f.total_assets) AS mean_total_assets,
       avg(f.total_revenue) AS mean_total_revenue,
       avg(f.ebit / nullif(f.total_assets, 0)) AS mean_ebit_to_assets,
       avg(f.total_liabilities / nullif(f.total_assets, 0)) AS mean_liabilities_to_assets,
       avg(f.current_assets / nullif(f.total_current_liabilities, 0)) AS mean_current_ratio
FROM historical.benchmark_financial_records f
JOIN historical.benchmark_samples s USING (sample_id)
JOIN historical.bankruptcy_outcomes o USING (company_id)
WHERE f.window_position = 3
GROUP BY o.source_status ORDER BY o.source_status;

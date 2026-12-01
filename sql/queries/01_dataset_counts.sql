-- Namespace the annual CSV and released benchmark; their anonymous IDs cannot be joined.
SELECT c.source_key,
       count(*) AS companies,
       count(*) FILTER (WHERE o.source_status = 'failed') AS failed_labeled_companies,
       (SELECT count(*) FROM historical.annual_financial_records f
        JOIN historical.companies c2 USING (company_id)
        WHERE c2.source_key = c.source_key) AS annual_financial_rows,
       (SELECT count(*) FROM historical.benchmark_samples s
        JOIN historical.companies c2 USING (company_id)
        WHERE c2.source_key = c.source_key) AS benchmark_samples
FROM historical.companies c
JOIN historical.bankruptcy_outcomes o USING (company_id)
GROUP BY c.source_key ORDER BY c.source_key;

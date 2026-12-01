-- Descriptive counts of company-labeled observations, NOT annual bankruptcy filings.
SELECT fiscal_year, count(*) AS observations,
       count(*) FILTER (WHERE source_status = 'failed') AS failed_company_observations,
       count(*) FILTER (WHERE source_status = 'alive') AS alive_company_observations,
       round(100.0 * count(*) FILTER (WHERE source_status = 'failed') / count(*), 4)
           AS failed_company_observation_pct
FROM historical.annual_labeled_records
GROUP BY fiscal_year ORDER BY fiscal_year;

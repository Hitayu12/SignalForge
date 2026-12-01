-- Example anonymous company. Never interpret its source key as a ticker or SEC CIK.
WITH history AS (
    SELECT source_company_key, fiscal_year, source_status, x16 AS source_total_revenue,
           lag(fiscal_year) OVER (PARTITION BY company_id ORDER BY fiscal_year) AS previous_year,
           lag(x16) OVER (PARTITION BY company_id ORDER BY fiscal_year) AS previous_revenue
    FROM historical.annual_labeled_records WHERE source_company_key = 'C_1'
)
SELECT *, CASE WHEN fiscal_year = previous_year + 1 AND previous_revenue <> 0
               THEN (source_total_revenue - previous_revenue) / previous_revenue END AS revenue_growth
FROM history ORDER BY fiscal_year;

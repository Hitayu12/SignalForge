SELECT
    (SELECT count(*) FROM historical.annual_financial_records f
     LEFT JOIN historical.companies c USING (company_id) WHERE c.company_id IS NULL) AS orphan_financial_rows,
    (SELECT count(*) FROM historical.companies c
     LEFT JOIN historical.bankruptcy_outcomes o USING (company_id) WHERE o.company_id IS NULL) AS missing_outcomes,
    (SELECT count(*) FROM (
        SELECT company_id, fiscal_year FROM historical.annual_financial_records
        GROUP BY company_id, fiscal_year HAVING count(*) > 1
     ) d) AS duplicate_company_years,
    (SELECT count(*) FROM historical.bankruptcy_outcomes
     WHERE observed_filing_year IS NOT NULL) AS independently_verified_filing_years;

-- Additive, repeatable initial schema. Apply inside a transaction.
CREATE SCHEMA IF NOT EXISTS historical;

CREATE TABLE IF NOT EXISTS historical.data_sources (
    source_key text PRIMARY KEY,
    source_url text NOT NULL,
    revision text NOT NULL,
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    license text NOT NULL,
    label_scope text NOT NULL CHECK (label_scope IN ('company_status', 'benchmark_sample')),
    registered_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS historical.companies (
    company_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_key text NOT NULL REFERENCES historical.data_sources(source_key),
    source_company_key text NOT NULL CHECK (length(btrim(source_company_key)) > 0),
    UNIQUE (source_key, source_company_key)
);

-- Company-level labels in the annual CSV are not annual default events.
-- Benchmark labels describe one released sample at its anchor fiscal year.
-- No filing year is inferred from the last observed fiscal year.
CREATE TABLE IF NOT EXISTS historical.bankruptcy_outcomes (
    company_id bigint PRIMARY KEY REFERENCES historical.companies(company_id),
    source_status text NOT NULL CHECK (source_status IN ('alive', 'failed')),
    label_scope text NOT NULL CHECK (label_scope IN ('company_status', 'benchmark_sample')),
    reference_fiscal_year smallint CHECK (reference_fiscal_year BETWEEN 1900 AND 2100),
    observed_filing_year smallint CHECK (observed_filing_year BETWEEN 1900 AND 2100),
    CHECK (label_scope <> 'company_status' OR reference_fiscal_year IS NULL)
);

CREATE TABLE IF NOT EXISTS historical.annual_financial_records (
    company_id bigint NOT NULL REFERENCES historical.companies(company_id),
    fiscal_year smallint NOT NULL CHECK (fiscal_year BETWEEN 1900 AND 2100),
    x1 numeric, x2 numeric, x3 numeric, x4 numeric, x5 numeric, x6 numeric,
    x7 numeric, x8 numeric, x9 numeric, x10 numeric, x11 numeric, x12 numeric,
    x13 numeric, x14 numeric, x15 numeric, x16 numeric, x17 numeric, x18 numeric,
    division text,
    major_group smallint,
    source_row integer NOT NULL CHECK (source_row >= 2),
    PRIMARY KEY (company_id, fiscal_year)
);
CREATE INDEX IF NOT EXISTS annual_financial_year_idx
    ON historical.annual_financial_records (fiscal_year);

CREATE TABLE IF NOT EXISTS historical.benchmark_samples (
    sample_id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    company_id bigint NOT NULL UNIQUE REFERENCES historical.companies(company_id),
    anchor_fiscal_year smallint NOT NULL CHECK (anchor_fiscal_year BETWEEN 1900 AND 2100),
    source_split text NOT NULL CHECK (source_split IN ('train', 'validation', 'test')),
    source_row integer NOT NULL CHECK (source_row >= 2)
);
CREATE INDEX IF NOT EXISTS benchmark_split_year_idx
    ON historical.benchmark_samples (source_split, anchor_fiscal_year);

-- Preserve the source's three window positions without guessing calendar dates.
CREATE TABLE IF NOT EXISTS historical.benchmark_financial_records (
    sample_id bigint NOT NULL REFERENCES historical.benchmark_samples(sample_id),
    window_position smallint NOT NULL CHECK (window_position BETWEEN 1 AND 3),
    current_assets numeric, total_assets numeric, cost_of_goods_sold numeric,
    total_long_term_debt numeric, depreciation_and_amortization numeric,
    ebit numeric, ebitda numeric, gross_profit numeric, inventory numeric,
    total_current_liabilities numeric, net_income numeric, retained_earnings numeric,
    total_receivables numeric, total_revenue numeric, market_value numeric,
    total_liabilities numeric, net_sales numeric, total_operating_expenses numeric,
    PRIMARY KEY (sample_id, window_position)
);

CREATE TABLE IF NOT EXISTS historical.ingestion_runs (
    ingestion_id uuid PRIMARY KEY,
    source_key text NOT NULL REFERENCES historical.data_sources(source_key),
    completed_at timestamptz NOT NULL DEFAULT now(),
    quality_report jsonb NOT NULL
);
CREATE INDEX IF NOT EXISTS ingestion_source_idx ON historical.ingestion_runs (source_key);

CREATE TABLE IF NOT EXISTS historical.model_runs (
    model_run_id uuid PRIMARY KEY,
    source_key text NOT NULL REFERENCES historical.data_sources(source_key),
    trained_at timestamptz NOT NULL DEFAULT now(),
    model_name text NOT NULL,
    parameters jsonb NOT NULL,
    split_policy jsonb NOT NULL,
    metrics jsonb NOT NULL,
    source_sha256 text NOT NULL,
    pipeline_sha256 text NOT NULL
);
CREATE INDEX IF NOT EXISTS model_source_idx ON historical.model_runs (source_key);

CREATE TABLE IF NOT EXISTS historical.model_predictions (
    model_run_id uuid NOT NULL REFERENCES historical.model_runs(model_run_id),
    sample_id bigint NOT NULL REFERENCES historical.benchmark_samples(sample_id),
    split text NOT NULL CHECK (split IN ('validation', 'test')),
    probability double precision NOT NULL CHECK (probability BETWEEN 0 AND 1),
    threshold double precision NOT NULL CHECK (threshold BETWEEN 0 AND 1),
    predicted_failed boolean GENERATED ALWAYS AS (probability >= threshold) STORED,
    PRIMARY KEY (model_run_id, sample_id)
);
CREATE INDEX IF NOT EXISTS prediction_sample_idx ON historical.model_predictions (sample_id);

CREATE OR REPLACE VIEW historical.annual_labeled_records AS
SELECT c.source_key, c.source_company_key, o.source_status, o.label_scope, f.*
FROM historical.annual_financial_records f
JOIN historical.companies c USING (company_id)
JOIN historical.bankruptcy_outcomes o USING (company_id);

CREATE OR REPLACE VIEW historical.benchmark_labeled_samples AS
SELECT s.*, c.source_company_key, c.source_key, o.source_status,
       o.label_scope, o.observed_filing_year
FROM historical.benchmark_samples s
JOIN historical.companies c USING (company_id)
JOIN historical.bankruptcy_outcomes o USING (company_id);

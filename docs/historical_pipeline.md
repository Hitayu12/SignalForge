# Historical research implementation

SignalForge now has a reproducible PostgreSQL research pipeline for the interim project requirements. It loads real published financial data, records data quality and provenance, supplies executable SQL analysis, exports EDA figures, and evaluates an initial logistic-regression baseline. It operates independently of the live-company dashboard and external AI providers.

## Reproduce the complete run

Use Python 3.12 and Docker Desktop. The tested numerical/database versions are pinned in `constraints-research.txt`; runtime versions are also recorded in the baseline results. From the project root, with your virtual environment activated:

```bash
python -m pip install -r requirements-research.txt
docker compose up -d --wait db
python -m historical run
```

The default development database is `signalforge` on `127.0.0.1:55432`. Its local development username/password are `signalforge` / `signalforge_local`. The port is bound to loopback. Set `DATABASE_URL` to use another PostgreSQL database. If you change `POSTGRES_PASSWORD` or `POSTGRES_PORT` for Compose, update `DATABASE_URL` to match. Changing a password environment variable does not change an already initialized PostgreSQL volume's password.

The schema is additive under `historical`; initialization and loading do not drop tables. Existing source versions cannot be silently replaced with different hashes. The Compose volume persists between stops. `docker compose stop db` stops the service without deleting its data.

Individual steps are also available:

```bash
python -m historical fetch
python -m historical profile
python -m historical init
python -m historical load
python -m historical verify
python -m historical eda
python -m historical train
python -m historical queries
```

`--data-dir`, `--output-dir`, and `--database-url` override the defaults. `fetch` and `profile` need no running database. The research commands do not call Groq, IBM, or Tavily.

## Schema and relationships

The executable DDL is [001_schema.sql](../sql/001_schema.sql). Monetary/accounting source values use PostgreSQL `numeric`; fiscal years and flags have checks. Company identifiers are scoped to their source dataset. Keys and constraints prevent duplicate company-year records and orphan relationships. Foreign-key access paths are covered by primary, unique, or explicit indexes.

| Table | Purpose and key relationships |
|---|---|
| `data_sources` | Source URL, revision, checksum, license, and label scope; primary key `source_key` |
| `companies` | Generated primary key; unique `(source_key, source_company_key)`; source foreign key |
| `annual_financial_records` | Eighteen annual source variables, sector metadata, source row; composite primary key `(company_id, fiscal_year)` and company foreign key |
| `bankruptcy_outcomes` | One supplied outcome per namespaced company/sample; company primary/foreign key; explicit label scope; filing year left null |
| `benchmark_samples` | Anchor fiscal year, released split, source row; unique company foreign key |
| `benchmark_financial_records` | Eighteen named financial fields at each source window position; primary key `(sample_id, window_position)` |
| `ingestion_runs` | Timestamped quality report for each successful source load |
| `model_runs` | Model parameters, split policy, metrics, source hash, and pipeline hash |
| `model_predictions` | Validation/test scores and threshold; primary key `(model_run_id, sample_id)`; generated predicted class |

```mermaid
erDiagram
    DATA_SOURCES ||--o{ COMPANIES : namespaces
    COMPANIES ||--|| BANKRUPTCY_OUTCOMES : labels
    COMPANIES ||--o{ ANNUAL_FINANCIAL_RECORDS : contains
    COMPANIES ||--o| BENCHMARK_SAMPLES : represents
    BENCHMARK_SAMPLES ||--|{ BENCHMARK_FINANCIAL_RECORDS : windows
    DATA_SOURCES ||--o{ INGESTION_RUNS : audits
    DATA_SOURCES ||--o{ MODEL_RUNS : trains
    MODEL_RUNS ||--o{ MODEL_PREDICTIONS : records
    BENCHMARK_SAMPLES ||--o{ MODEL_PREDICTIONS : evaluates
```

There are 8,971 annual-source company keys and 6,190 benchmark keys. The 15,161 database company records are namespaced identities, **not** 15,161 verified distinct real-world companies. The sources are not reconciled with one another or with SEC/Yahoo identities.

## Collection and preprocessing

The [source manifest](../data/source_manifest.json) pins the authors' Git revision and artifact SHA-256 digests. Source files are downloaded unchanged and checked before parsing. The [data source notes](../data/README.md) and [dictionary](../data/data_dictionary.json) explain provenance, licensing, feature names, and the source-documentation discrepancies.

The loader validates required columns, company identifiers, labels, finite financial values, and integral fiscal years. It normalizes label casing/whitespace and fiscal-year types. Exact duplicate data rows can be removed with counts recorded; conflicting company-year duplicates fail the load. Missing financial values stay null in PostgreSQL; zero values and negative accounting values are retained. It does not fabricate financial data or bankruptcy dates.

Both sources are loaded in one transaction. A failure in either rolls back the whole load and its audit entries. Source/domain inserts use unique keys and conflict handling so reruns do not add duplicate data. Each successful load appends provenance/audit entries. The `load` and `run` commands execute two loads and compare domain counts, then reconcile annual aggregates and financial group means between SQL and Pandas.

Observed quality at the pinned revision:

- Annual source: 78,682 rows, 8,971 company keys, no missing values or duplicate company-year rows; 73,462 alive-labeled and 5,220 failed-labeled observations.
- Annual labels are constant within all companies; the company-level distribution is 8,362 alive and 609 failed. `X14` and `X17` are identical source columns.
- Released benchmark: 6,190 samples, no missing values, no duplicate sample keys, and no companies shared across splits.

These statistics describe the downloaded artifacts. They should not be substituted for independently verified bankruptcy-event counts.

## Working SQL analysis

Each file in [sql/queries](../sql/queries) is a standalone read-only PostgreSQL query. `python -m historical queries` executes all of them and exports their results to CSV.

| Query | Analysis |
|---|---|
| `01_dataset_counts.sql` | Company, outcome, annual-row, and benchmark sample counts by source |
| `02_annual_outcome_counts.sql` | Annual counts and percentages of company-labeled observations |
| `03_benchmark_outcomes_by_year.sql` | Released failed/alive sample counts by anchor year and partition |
| `04_financial_outcome_comparison.sql` | Means and financial ratios by outcome, with zero-denominator handling |
| `05_company_history.sql` | One anonymous company's financial history and consecutive-year growth using `lag` |
| `06_benchmark_splits.sql` | Chronological partition sizes, years, and class imbalance |
| `07_model_confusion_counts.sql` | SQL confusion counts for persisted predictions from each model run |
| `08_integrity_checks.sql` | Orphans, missing outcomes, duplicate keys, and verified filing-year availability |
| `09_false_negatives.sql` | Failed-label test samples missed at the validation-selected threshold |

**Annual bankruptcy filing counts cannot be established from these anonymous source labels.** Queries 02 and 03 provide the supported annual outcome-label counts and are named accordingly. `observed_filing_year` remains null.

## EDA and baseline

[historical/eda.py](../historical/eda.py) exports annual coverage, partition class balance, outcome-group financial distributions, descriptive statistics, and training-only feature correlations. All financial plots retain source scaling or explicitly use a signed-log transformation.

[historical/baseline.py](../historical/baseline.py) trains on the benchmark records read back from PostgreSQL. Its 54 predictors are the 18 named accounting fields at each of the three released window positions. Company IDs, sample IDs, fiscal year, split names, and outcome labels are excluded from predictors.

| Released partition | Observed anchor years | Samples | Failed labels |
|---|---|---:|---:|
| Train | 2001–2014 | 3,142 | 403 |
| Validation | 2015 | 233 | 27 |
| Test | 2016–2018 | 2,815 | 72 |

Chronological ordering and company disjointness are enforced. These observed partitions differ from the dates described in the 2022 paper; this implementation does not claim to reproduce that paper's experiment.

Preprocessing is fitted exclusively on training data: median imputation, signed `log1p`, and standard scaling. Logistic regression uses `class_weight="balanced"`, `C=1`, and a fixed random seed. No oversampling, test-driven feature selection, or hyperparameter search is performed. A training-prior dummy classifier provides the naive benchmark.

Results are reported at threshold 0.5 and at a threshold chosen solely by maximum validation F1. Test labels are used only for final evaluation. Metrics include precision, recall, F1, ROC-AUC, confusion counts, Brier score, and PR-AUC measured by **average precision**, not trapezoidal interpolation. The source sample prevalence is highly imbalanced, so accuracy alone is not an appropriate success measure.

The class-weighted scores are not calibrated bankruptcy probabilities. Only 27 validation positives and 72 test positives are available, and individual filing dates and accounting-fact publication times cannot be independently checked from these artifacts. The source windows are retained as positions; no exact year assignment is invented. Selection of the released samples can also affect generalization. Decision Trees, Random Forests, probability calibration, and additional validation remain future work.

## Evidence files and tests

`reports/historical/` contains the quality audit, repeat-load verification, SQL/Pandas reconciliation, query-result CSVs, EDA statistics, model metrics, coefficient table, and six figures. Full sample predictions and the serialized model are generated locally but ignored by Git; the model is under `artifacts/`. Repeated training creates a new tracked database model run. Source and pipeline hashes accompany the outputs.

Run the standard-library test suite:

```bash
python -m unittest discover -s tests -v
```

To also exercise real PostgreSQL constraints, atomic loading, repeat loading, SQL/Pandas parity, training, and stored prediction evaluation, create a separate test database once:

```bash
docker compose exec -T db createdb -U signalforge signalforge_test
TEST_DATABASE_URL=postgresql://signalforge:signalforge_local@127.0.0.1:55432/signalforge_test \
  python -m unittest discover -s tests -v
```

Integration tests require a database name ending in `_test`; they do not use or clear the research database. Download the pinned artifacts first with `python -m historical fetch`.

The existing live-company dashboard, its synthetic local classifier, provider failures, and its previously identified analytical limitations are separate from this historical implementation. The new historical baseline is not automatically used to score live companies.

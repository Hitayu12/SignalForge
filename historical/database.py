"""Transactional PostgreSQL loading, query exports, and Python/SQL reconciliation."""

import io
import os
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .dataset import BENCHMARK_FIELDS, RAW_FEATURES, WINDOW_FEATURES
from .sources import ANNUAL_SOURCE, BENCHMARK_SOURCE, MANIFEST, ROOT, artifact_url, write_json


LOCAL_DSN = "postgresql://signalforge:signalforge_local@127.0.0.1:55432/signalforge"


def connect(database_url=None):
    load_dotenv(ROOT / ".env")
    return psycopg.connect(database_url or os.getenv("DATABASE_URL") or LOCAL_DSN, row_factory=dict_row, connect_timeout=10, autocommit=True)


def initialize(conn):
    with conn.transaction():
        conn.execute((ROOT / "sql" / "001_schema.sql").read_text())


def _register_source(conn, key, filename, scope):
    spec = MANIFEST["artifacts"][filename]
    conn.execute(
        """INSERT INTO historical.data_sources
           (source_key, source_url, revision, sha256, license, label_scope)
           VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (source_key) DO NOTHING""",
        (key, artifact_url(filename), MANIFEST["revision"], spec["sha256"], MANIFEST["license"], scope),
    )
    existing = conn.execute("SELECT revision, sha256, label_scope FROM historical.data_sources WHERE source_key = %s", (key,)).fetchone()
    if existing != {"revision": MANIFEST["revision"], "sha256": spec["sha256"], "label_scope": scope}:
        raise ValueError(f"Source {key} already refers to different data. Register a new version instead of overwriting it.")


def _copy_frame(conn, table, frame):
    # Table and columns are internal constants, never user-supplied SQL identifiers.
    buffer = io.StringIO()
    frame.to_csv(buffer, index=False, header=False, na_rep="")
    columns = ", ".join(frame.columns)
    with conn.cursor().copy(f"COPY {table} ({columns}) FROM STDIN WITH (FORMAT CSV)") as copy:
        copy.write(buffer.getvalue())


def _insert_companies(conn, staging_table, source_key):
    conn.execute(
        f"""INSERT INTO historical.companies (source_key, source_company_key)
            SELECT %s, company_key FROM {staging_table} GROUP BY company_key
            ON CONFLICT (source_key, source_company_key) DO NOTHING""", (source_key,),
    )


def load_annual(conn, frame, report):
    columns = ["company_key", "fiscal_year", "source_status", *[x.lower() for x in RAW_FEATURES], "division", "major_group", "source_row"]
    numeric_definitions = ", ".join(f"{x.lower()} numeric" for x in RAW_FEATURES)
    with conn.transaction():
        _register_source(conn, ANNUAL_SOURCE, "american_bankruptcy_dataset.csv", "company_status")
        conn.execute(f"""CREATE TEMP TABLE stage_annual (
            company_key text, fiscal_year smallint, source_status text, {numeric_definitions},
            division text, major_group numeric, source_row integer) ON COMMIT DROP""")
        _copy_frame(conn, "stage_annual", frame[columns])
        _insert_companies(conn, "stage_annual", ANNUAL_SOURCE)
        features = ", ".join(x.lower() for x in RAW_FEATURES)
        selected = ", ".join("s." + x.lower() for x in RAW_FEATURES)
        conn.execute(f"""INSERT INTO historical.annual_financial_records
            (company_id, fiscal_year, {features}, division, major_group, source_row)
            SELECT c.company_id, s.fiscal_year, {selected}, s.division, s.major_group, s.source_row
            FROM stage_annual s JOIN historical.companies c
              ON c.source_company_key = s.company_key AND c.source_key = %s
            ON CONFLICT (company_id, fiscal_year) DO NOTHING""", (ANNUAL_SOURCE,))
        conn.execute("""INSERT INTO historical.bankruptcy_outcomes (company_id, source_status, label_scope)
            SELECT c.company_id, min(s.source_status), 'company_status'
            FROM stage_annual s JOIN historical.companies c
              ON c.source_company_key = s.company_key AND c.source_key = %s
            GROUP BY c.company_id ON CONFLICT (company_id) DO NOTHING""", (ANNUAL_SOURCE,))
        conn.execute("INSERT INTO historical.ingestion_runs (ingestion_id, source_key, quality_report) VALUES (%s, %s, %s)",
                     (uuid.uuid4(), ANNUAL_SOURCE, Jsonb(report)))


def load_benchmark(conn, frame, report):
    rename = {name: "w" + name for name in WINDOW_FEATURES}
    columns = ["company_key", "anchor_year", "source_status", "source_split", "source_row", *rename.values()]
    definitions = ", ".join(f"{name} numeric" for name in rename.values())
    with conn.transaction():
        _register_source(conn, BENCHMARK_SOURCE, "dataset_paper.zip", "benchmark_sample")
        conn.execute(f"""CREATE TEMP TABLE stage_benchmark (
            company_key text, anchor_year smallint, source_status text, source_split text,
            source_row integer, {definitions}) ON COMMIT DROP""")
        _copy_frame(conn, "stage_benchmark", frame.rename(columns=rename)[columns])
        _insert_companies(conn, "stage_benchmark", BENCHMARK_SOURCE)
        conn.execute("""INSERT INTO historical.bankruptcy_outcomes
            (company_id, source_status, label_scope, reference_fiscal_year)
            SELECT c.company_id, s.source_status, 'benchmark_sample', s.anchor_year
            FROM stage_benchmark s JOIN historical.companies c
              ON c.source_company_key = s.company_key AND c.source_key = %s
            ON CONFLICT (company_id) DO NOTHING""", (BENCHMARK_SOURCE,))
        conn.execute("""INSERT INTO historical.benchmark_samples
            (company_id, anchor_fiscal_year, source_split, source_row)
            SELECT c.company_id, s.anchor_year, s.source_split, s.source_row
            FROM stage_benchmark s JOIN historical.companies c
              ON c.source_company_key = s.company_key AND c.source_key = %s
            ON CONFLICT (company_id) DO NOTHING""", (BENCHMARK_SOURCE,))
        for window in (1, 2, 3):
            selected = ", ".join(f"s.w{window}_{name}" for name in BENCHMARK_FIELDS)
            conn.execute(f"""INSERT INTO historical.benchmark_financial_records
                (sample_id, window_position, {', '.join(BENCHMARK_FIELDS)})
                SELECT b.sample_id, {window}, {selected}
                FROM stage_benchmark s JOIN historical.companies c
                  ON c.source_company_key = s.company_key AND c.source_key = %s
                JOIN historical.benchmark_samples b USING (company_id)
                ON CONFLICT (sample_id, window_position) DO NOTHING""", (BENCHMARK_SOURCE,))
        conn.execute("INSERT INTO historical.ingestion_runs (ingestion_id, source_key, quality_report) VALUES (%s, %s, %s)",
                     (uuid.uuid4(), BENCHMARK_SOURCE, Jsonb(report)))


def load_all(conn, annual, benchmark, reports):
    # A failure in either source rolls back both source loads and their audit entries.
    with conn.transaction():
        load_annual(conn, annual, reports["annual"])
        load_benchmark(conn, benchmark, reports["benchmark"])


def query_frame(conn, statement, params=None):
    cursor = conn.execute(statement, params)
    return pd.DataFrame(cursor.fetchall(), columns=[c.name for c in cursor.description])


def export_queries(conn, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for path in sorted((ROOT / "sql" / "queries").glob("*.sql")):
        frame = query_frame(conn, path.read_text())
        frame.to_csv(output_dir / f"{path.stem}.csv", index=False)
        results[path.stem] = len(frame)
    return results


def domain_counts(conn):
    tables = ["data_sources", "companies", "annual_financial_records", "bankruptcy_outcomes", "benchmark_samples", "benchmark_financial_records"]
    return {table: conn.execute(f"SELECT count(*) AS n FROM historical.{table}").fetchone()["n"] for table in tables}


def verify_loaded_data(conn, annual, benchmark, output_dir=None):
    counts = domain_counts(conn)
    expected = {
        "data_sources": 2, "companies": int(annual.company_key.nunique() + benchmark.company_key.nunique()),
        "annual_financial_records": len(annual),
        "bankruptcy_outcomes": int(annual.company_key.nunique() + benchmark.company_key.nunique()),
        "benchmark_samples": len(benchmark), "benchmark_financial_records": len(benchmark) * 3,
    }
    if counts != expected:
        raise AssertionError(f"PostgreSQL row counts differ from prepared data: {counts} != {expected}")
    sql_counts = query_frame(conn, (ROOT / "sql" / "queries" / "02_annual_outcome_counts.sql").read_text())
    py_counts = annual.groupby("fiscal_year").source_status.agg(observations="size", failed_company_observations=lambda x: int((x == "failed").sum())).reset_index()
    pd.testing.assert_frame_equal(sql_counts[py_counts.columns], py_counts, check_dtype=False)

    sql_financial = query_frame(conn, (ROOT / "sql" / "queries" / "04_financial_outcome_comparison.sql").read_text()).set_index("source_status")
    columns = ["mean_total_assets", "mean_total_revenue", "mean_ebit_to_assets", "mean_liabilities_to_assets", "mean_current_ratio"]
    py_financial = pd.DataFrame({
        "source_status": benchmark.source_status,
        "mean_total_assets": benchmark["3_total_assets"],
        "mean_total_revenue": benchmark["3_total_revenue"],
        "mean_ebit_to_assets": benchmark["3_ebit"] / benchmark["3_total_assets"].replace(0, np.nan),
        "mean_liabilities_to_assets": benchmark["3_total_liabilities"] / benchmark["3_total_assets"].replace(0, np.nan),
        "mean_current_ratio": benchmark["3_current_assets"] / benchmark["3_total_current_liabilities"].replace(0, np.nan),
    }).groupby("source_status")[columns].mean().sort_index()
    np.testing.assert_allclose(sql_financial.loc[py_financial.index, columns].astype(float), py_financial, rtol=1e-9, atol=1e-8, equal_nan=True)
    integrity = conn.execute((ROOT / "sql" / "queries" / "08_integrity_checks.sql").read_text()).fetchone()
    if any(integrity.values()):
        raise AssertionError(f"Unexpected integrity result: {integrity}")
    result = {"status": "passed", "domain_row_counts": counts, "annual_counts_match_pandas": True,
              "financial_group_means_match_pandas": True, "comparison_rtol": 1e-9, "integrity": integrity}
    if output_dir:
        write_json(Path(output_dir) / "database_verification.json", result)
    return result


def benchmark_training_frame(conn):
    rows = query_frame(conn, f"""SELECT s.sample_id, s.source_company_key AS company_key,
        s.anchor_fiscal_year AS anchor_year, s.source_split, s.source_status,
        f.window_position, {', '.join('f.' + c for c in BENCHMARK_FIELDS)}
        FROM historical.benchmark_labeled_samples s
        JOIN historical.benchmark_financial_records f USING (sample_id)
        WHERE s.source_key = %s ORDER BY s.sample_id, f.window_position""", (BENCHMARK_SOURCE,))
    if rows.empty:
        raise ValueError("No benchmark data in PostgreSQL. Run python -m historical load first.")
    index = ["sample_id", "company_key", "anchor_year", "source_split", "source_status"]
    wide = rows.pivot(index=index, columns="window_position", values=BENCHMARK_FIELDS)
    wide.columns = [f"{window}_{name}" for name, window in wide.columns]
    wide = wide.reset_index()
    wide[WINDOW_FEATURES] = wide[WINDOW_FEATURES].astype(float)
    return wide[index + WINDOW_FEATURES]

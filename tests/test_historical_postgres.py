"""Integration checks on an explicitly selected disposable PostgreSQL test database.

Set TEST_DATABASE_URL. The database name must end in _test to protect research data.
The pinned downloaded source artifacts must already exist under data/raw.
"""

import os
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse

import psycopg

from historical.baseline import train_baseline
from historical.database import (
    connect, domain_counts, export_queries, initialize, load_all, verify_loaded_data,
)
from historical.dataset import read_sources


@unittest.skipUnless(os.getenv("TEST_DATABASE_URL"), "Set TEST_DATABASE_URL to run PostgreSQL integration tests.")
class HistoricalPostgresTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dsn = os.environ["TEST_DATABASE_URL"]
        if not urlparse(dsn).path.endswith("_test"):
            raise ValueError("Integration tests require a database name ending in _test.")
        cls.conn = connect(dsn)
        cls.annual, cls.benchmark, cls.quality = read_sources()
        initialize(cls.conn)
        load_all(cls.conn, cls.annual, cls.benchmark, cls.quality)

    @classmethod
    def tearDownClass(cls):
        cls.conn.close()

    def test_real_source_counts_and_sql_pandas_agreement(self):
        result = verify_loaded_data(self.conn, self.annual, self.benchmark)
        self.assertEqual(result["domain_row_counts"]["annual_financial_records"], 78682)
        self.assertEqual(result["domain_row_counts"]["benchmark_samples"], 6190)

    def test_reloading_real_sources_does_not_duplicate_records(self):
        before = domain_counts(self.conn)
        load_all(self.conn, self.annual, self.benchmark, self.quality)
        self.assertEqual(domain_counts(self.conn), before)

    def test_database_rejects_duplicate_and_orphan_records(self):
        company = self.conn.execute("SELECT company_id FROM historical.annual_financial_records LIMIT 1").fetchone()["company_id"]
        year = self.conn.execute("SELECT fiscal_year FROM historical.annual_financial_records WHERE company_id=%s LIMIT 1", (company,)).fetchone()["fiscal_year"]
        with self.assertRaises(psycopg.errors.UniqueViolation):
            with self.conn.transaction():
                self.conn.execute("INSERT INTO historical.annual_financial_records (company_id,fiscal_year,source_row) VALUES (%s,%s,2)", (company, year))
        with self.assertRaises(psycopg.errors.ForeignKeyViolation):
            with self.conn.transaction():
                self.conn.execute("INSERT INTO historical.annual_financial_records (company_id,fiscal_year,source_row) VALUES (-1,2000,2)")
        with self.assertRaises(psycopg.errors.CheckViolation):
            with self.conn.transaction():
                self.conn.execute("UPDATE historical.bankruptcy_outcomes SET source_status='unknown' WHERE company_id=%s", (company,))

    def test_both_source_loads_roll_back_when_second_source_fails(self):
        before = self.conn.execute("SELECT count(*) AS n FROM historical.ingestion_runs").fetchone()["n"]
        bad = self.benchmark.copy()
        bad.loc[0, "source_split"] = "invalid"
        with self.assertRaises(psycopg.errors.CheckViolation):
            load_all(self.conn, self.annual, bad, self.quality)
        after = self.conn.execute("SELECT count(*) AS n FROM historical.ingestion_runs").fetchone()["n"]
        self.assertEqual(after, before)

    def test_model_predictions_match_sql_confusion_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            result = train_baseline(self.conn, directory, Path(directory) / "artifacts")
            exported = export_queries(self.conn, Path(directory) / "queries")
            self.assertEqual(len(exported), 9)
            rows = self.conn.execute("""SELECT p.split,
                count(*) FILTER (WHERE predicted_failed AND o.source_status='failed') AS tp,
                count(*) FILTER (WHERE predicted_failed AND o.source_status='alive') AS fp,
                count(*) FILTER (WHERE NOT predicted_failed AND o.source_status='failed') AS fn,
                count(*) FILTER (WHERE NOT predicted_failed AND o.source_status='alive') AS tn
                FROM historical.model_predictions p JOIN historical.benchmark_samples s USING (sample_id)
                JOIN historical.bankruptcy_outcomes o USING (company_id)
                WHERE model_run_id=%s GROUP BY p.split""", (result["model_run_id"],)).fetchall()
            for row in rows:
                expected = result["metrics"][row["split"]]["logistic_validation_f1"]["confusion_matrix"]
                self.assertEqual([row["tn"], row["fp"], row["fn"], row["tp"]], list(expected.values()))
            self.assertEqual(result["company_overlap_between_splits"], 0)
            self.assertTrue((Path(directory) / "figures" / "test_confusion_matrix.png").exists())


if __name__ == "__main__":
    unittest.main()

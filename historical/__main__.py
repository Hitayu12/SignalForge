"""Command-line entry point for the historical research pipeline."""

import argparse
import json
from pathlib import Path

from . import database
from .dataset import read_sources
from .sources import DEFAULT_DATA, DEFAULT_REPORTS, MANIFEST, fetch_sources, write_json


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fetch", "profile", "init", "load", "verify", "queries", "eda", "train", "run"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_REPORTS)
    parser.add_argument("--database-url", help="Defaults to DATABASE_URL, then the local Compose database.")
    args = parser.parse_args(argv)
    if args.command in ["fetch", "run"]:
        sources = fetch_sources(args.data_dir)
        print(json.dumps({"downloaded_or_verified": sources}), flush=True)
        if args.command == "fetch":
            return
    if args.command in ["profile", "load", "verify", "run"]:
        annual, benchmark, quality = read_sources(args.data_dir)
        quality["source_manifest"] = MANIFEST
        write_json(args.output_dir / "data_quality.json", quality)
        if args.command == "profile":
            print(json.dumps({"annual_rows": len(annual), "benchmark_samples": len(benchmark), "quality_report": str(args.output_dir / "data_quality.json")}))
            return
    with database.connect(args.database_url) as conn:
        if args.command in ["init", "load", "run"]:
            database.initialize(conn)
        if args.command in ["load", "run"]:
            database.load_all(conn, annual, benchmark, quality)
            first = database.domain_counts(conn)
            # Repeated input must not add financial rows, companies, labels, or samples.
            database.load_all(conn, annual, benchmark, quality)
            second = database.domain_counts(conn)
            if first != second:
                raise AssertionError("The second load changed domain row counts.")
            load_report = {"first_load_counts": first, "second_load_counts": second, "idempotent": True,
                           "note": "Audit entries are appended for each successful load; source/domain rows remain unique."}
            write_json(args.output_dir / "load_report.json", load_report)
            print(json.dumps(load_report), flush=True)
        if args.command in ["verify", "load", "run"]:
            result = database.verify_loaded_data(conn, annual, benchmark, args.output_dir)
            print(json.dumps(result), flush=True)
        if args.command in ["eda", "run"]:
            from .eda import run_eda
            print(json.dumps(run_eda(conn, args.output_dir)), flush=True)
        if args.command in ["train", "run"]:
            from .baseline import train_baseline
            result = train_baseline(conn, args.output_dir)
            print(json.dumps({"model_run_id": result["model_run_id"], "test_metrics": result["metrics"]["test"],
                              "threshold": result["parameters"]["threshold"]}), flush=True)
        if args.command in ["queries", "run"]:
            exported = database.export_queries(conn, args.output_dir / "queries")
            print(json.dumps({"query_result_rows": exported}), flush=True)


if __name__ == "__main__":
    main()

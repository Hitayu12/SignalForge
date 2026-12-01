"""Validate sources and retain their distinct label meanings and ID namespaces."""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from .sources import DEFAULT_DATA, MANIFEST, verify_sources


RAW_FEATURES = [f"X{i}" for i in range(1, 19)]
BENCHMARK_FIELDS = [
    "current_assets", "total_assets", "cost_of_goods_sold", "total_long_term_debt",
    "depreciation_and_amortization", "ebit", "ebitda", "gross_profit", "inventory",
    "total_current_liabilities", "net_income", "retained_earnings", "total_receivables",
    "total_revenue", "market_value", "total_liabilities", "net_sales", "total_operating_expenses",
]
WINDOW_FEATURES = [f"{window}_{name}" for window in (1, 2, 3) for name in BENCHMARK_FIELDS]


def _require_columns(frame, columns):
    absent = sorted(set(columns) - set(frame.columns))
    if absent:
        raise ValueError(f"Missing required source columns: {absent}")


def _numeric(frame, columns):
    for name in columns:
        original = frame[name]
        numeric = pd.to_numeric(original, errors="coerce")
        if (original.notna() & numeric.isna()).any():
            raise ValueError(f"Non-numeric values in {name}; no silent coercion is allowed.")
        if np.isinf(numeric.astype(float).to_numpy()).any():
            raise ValueError(f"Infinite values in {name}.")
        frame[name] = numeric


def _year(frame, column):
    _numeric(frame, [column])
    values = frame[column]
    if values.isna().any() or ((values % 1) != 0).any() or not values.between(1900, 2100).all():
        raise ValueError(f"Missing or invalid fiscal year in {column}.")
    frame[column] = values.astype(int)


def _labels_and_ids(frame, id_column):
    if frame[id_column].isna().any() or frame["status_label"].isna().any():
        raise ValueError("Missing company identifiers or outcome labels.")
    frame[id_column] = frame[id_column].astype(str).str.strip()
    frame["status_label"] = frame["status_label"].astype(str).str.strip().str.lower()
    if frame[id_column].eq("").any() or not frame["status_label"].isin(["alive", "failed"]).all():
        raise ValueError("Empty company identifier or unknown outcome label.")


def _profile(frame, features, id_column, key_columns):
    return {
        "input_rows": len(frame),
        "input_columns": list(frame.columns),
        "missing_by_column": {k: int(v) for k, v in frame.isna().sum().items()},
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_key_rows": int(frame.duplicated(key_columns, keep=False).sum()),
        "input_label_distribution": {str(k): int(v) for k, v in frame.status_label.value_counts(dropna=False).items()},
        "input_companies": int(frame[id_column].nunique()),
        "financial_features": list(features),
    }


def prepare_annual(raw):
    required = ["company_name", "fyear", "status_label", *RAW_FEATURES, "Division", "MajorGroup"]
    _require_columns(raw, required)
    report = _profile(raw, RAW_FEATURES, "company_name", ["company_name", "fyear"])
    frame = raw.copy()
    frame["source_row"] = np.arange(2, len(frame) + 2)
    _labels_and_ids(frame, "company_name")
    _year(frame, "fyear")
    _numeric(frame, RAW_FEATURES)
    _numeric(frame, ["MajorGroup"])
    if (frame.MajorGroup.dropna() % 1 != 0).any() or not frame.MajorGroup.dropna().between(0, 99).all():
        raise ValueError("Invalid SIC major-group code.")
    # Remove exact data duplicates only; keep the first physical source line for provenance.
    before = len(frame)
    frame = frame.drop_duplicates(subset=required)
    if frame.duplicated(["company_name", "fyear"]).any():
        raise ValueError("Conflicting rows for the same company and fiscal year.")
    label_counts = frame.groupby("company_name").status_label.nunique()
    if (label_counts != 1).any():
        raise ValueError("The annual source now contains changing company labels; review its semantics before loading.")
    equal_pairs = [
        [a, b] for i, a in enumerate(RAW_FEATURES) for b in RAW_FEATURES[i + 1:]
        if frame[a].notna().any() and frame[a].equals(frame[b])
    ]
    report.update({
        "clean_rows": len(frame), "exact_duplicates_removed": before - len(frame),
        "clean_companies": int(frame.company_name.nunique()),
        "first_year": int(frame.fyear.min()), "last_year": int(frame.fyear.max()),
        "company_label_distribution": {k: int(v) for k, v in frame.drop_duplicates("company_name").status_label.value_counts().items()},
        "identical_financial_columns": equal_pairs,
        "label_scope": "company_status",
        "companies_with_changing_labels": int((label_counts > 1).sum()),
        "warning": "Labels are constant within each company. Failed-company observations are not annual bankruptcy events. Source units and filing dates are not independently verified.",
        "published_company_count": 8262,
        "published_company_count_matches_artifact": int(frame.company_name.nunique()) == 8262,
    })
    frame = frame.rename(columns={"company_name": "company_key", "fyear": "fiscal_year", "status_label": "source_status", "Division": "division", "MajorGroup": "major_group", **{x: x.lower() for x in RAW_FEATURES}})
    return frame.reset_index(drop=True), report


def validate_benchmark_partitions(frame):
    if set(frame.source_split) != {"train", "validation", "test"}:
        raise ValueError("All three source partitions are required.")
    if frame.duplicated("company_key").any():
        raise ValueError("Benchmark companies overlap between samples or partitions.")
    bounds = frame.groupby("source_split").anchor_year.agg(["min", "max"])
    if not (bounds.loc["train", "max"] < bounds.loc["validation", "min"] <= bounds.loc["validation", "max"] < bounds.loc["test", "min"]):
        raise ValueError("Benchmark partitions are not chronological.")
    for split, rows in frame.groupby("source_split"):
        if set(rows.source_status) != {"alive", "failed"}:
            raise ValueError(f"Both classes are required in the {split} partition.")


def prepare_benchmark(parts):
    prepared, profiles = [], {}
    for split in ["train", "validation", "test"]:
        raw = parts[split]
        _require_columns(raw, ["cik", "fyear", "status_label", *WINDOW_FEATURES])
        profiles[split] = _profile(raw, WINDOW_FEATURES, "cik", ["cik", "fyear"])
        frame = raw.copy()
        frame["source_row"] = np.arange(2, len(frame) + 2)
        _labels_and_ids(frame, "cik")
        _year(frame, "fyear")
        _numeric(frame, WINDOW_FEATURES)
        frame["source_split"] = split
        frame = frame.rename(columns={"cik": "company_key", "fyear": "anchor_year", "status_label": "source_status"})
        prepared.append(frame)
    frame = pd.concat(prepared, ignore_index=True)
    validate_benchmark_partitions(frame)
    report = {
        "clean_rows": len(frame), "clean_companies": int(frame.company_key.nunique()),
        "financial_window_rows": len(frame) * 3,
        "label_scope": "benchmark_sample", "source_partitions": profiles,
        "split_summary": [
            {"split": split, "rows": len(rows), "first_year": int(rows.anchor_year.min()), "last_year": int(rows.anchor_year.max()),
             "labels": {k: int(v) for k, v in rows.source_status.value_counts().items()}}
            for split, rows in frame.groupby("source_split", sort=False)
        ],
        "company_overlap_between_splits": 0,
        "warning": "These are the authors' released benchmark labels, not independently verified filing dates. Actual partition years differ from the 2022 paper. Window positions are retained as source positions; no SEC identity or calendar-year linkage to the annual CSV is assumed.",
    }
    return frame, report


def read_sources(data_dir=DEFAULT_DATA):
    verify_sources(data_dir)
    data_dir = Path(data_dir)
    annual, annual_report = prepare_annual(pd.read_csv(data_dir / "american_bankruptcy_dataset.csv"))
    with zipfile.ZipFile(data_dir / "dataset_paper.zip") as archive:
        parts = {split: pd.read_csv(io.BytesIO(archive.read(f"dataset_paper/financial_{split}.csv"))) for split in ["train", "validation", "test"]}
    benchmark, benchmark_report = prepare_benchmark(parts)
    return annual, benchmark, {"source_revision": MANIFEST["revision"], "annual": annual_report, "benchmark": benchmark_report}

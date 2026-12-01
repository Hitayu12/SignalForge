"""Pinned, checksum-verified artifacts from the dataset authors."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data" / "raw"
DEFAULT_REPORTS = ROOT / "reports" / "historical"
ANNUAL_SOURCE = "sowide_annual_v1"
BENCHMARK_SOURCE = "sowide_benchmark_v1"
MANIFEST = json.loads((ROOT / "data" / "source_manifest.json").read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def artifact_url(filename):
    return f"https://raw.githubusercontent.com/sowide/bankruptcy_dataset/{MANIFEST['revision']}/{filename}"


def verify_sources(data_dir=DEFAULT_DATA):
    for filename, expected in MANIFEST["artifacts"].items():
        path = Path(data_dir) / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run python -m historical fetch first.")
        if path.stat().st_size != expected["bytes"] or sha256(path) != expected["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}; remove it and fetch the pinned source again.")


def fetch_sources(data_dir=DEFAULT_DATA):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    for filename, expected in MANIFEST["artifacts"].items():
        path = data_dir / filename
        if path.exists():
            if sha256(path) != expected["sha256"]:
                raise ValueError(f"Checksum mismatch for cached {path}; remove the damaged file before fetching.")
            continue
        partial = path.with_suffix(path.suffix + ".part")
        try:
            with requests.get(artifact_url(filename), stream=True, timeout=(10, 60)) as response:
                response.raise_for_status()
                size = 0
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        size += len(chunk)
                        if size > expected["bytes"]:
                            raise ValueError(f"Unexpected download size for {filename}.")
                        stream.write(chunk)
            if size != expected["bytes"] or sha256(partial) != expected["sha256"]:
                raise ValueError(f"Downloaded artifact failed verification: {filename}")
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)
    verify_sources(data_dir)
    return {name: spec["sha256"] for name, spec in MANIFEST["artifacts"].items()}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def pipeline_hash():
    digest = hashlib.sha256()
    paths = sorted((ROOT / "historical").glob("*.py")) + sorted((ROOT / "sql").rglob("*.sql"))
    paths += [ROOT / "data" / "source_manifest.json", ROOT / "data" / "data_dictionary.json",
              ROOT / "requirements-research.txt", ROOT / "constraints-research.txt"]
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def environment_metadata(conn):
    packages = ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "psycopg", "joblib"]
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in packages},
            "postgresql": conn.execute("SHOW server_version").fetchone()["server_version"]}

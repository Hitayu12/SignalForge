# SignalForge

SignalForge is my personal research and software project for exploring company financial distress. It combines financial metrics, source evidence, peer comparisons, and hypothetical scenarios in a Python and Streamlit application.

Maintained by Hitayu Parikh. Contributor credit: Hitayu Parikh and Mohit Unecha.

## Current capabilities

- Company lookup by name or ticker using Yahoo Finance.
- Financial statement analysis and deterministic distress scoring.
- Peer benchmarking and an interactive Scenario Lab.
- Web evidence retrieval and source links through Tavily.
- Single-provider reasoning or a collaborative council using Groq, IBM watsonx.ai, and a local classifier.
- NLP analysis of distress language, report Q&A, and JSON or Markdown exports.
- A separate historical research pipeline with PostgreSQL, audited source data, SQL analysis, EDA, and a chronological logistic-regression baseline.

## Run locally

From the project directory:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Add your credentials to `.env`, then start the application:

```bash
python -m streamlit run app.py
```

Configure at least one reasoning provider: `GROQ_API_KEY`, or all four `WATSONX_*` values. `TAVILY_API_KEY` enables web evidence retrieval. Keys stay in the ignored `.env` file.

Use the sidebar to choose the reasoning mode and provider, and select **Test LLM Connection** before starting an analysis. Enter a company name or ticker and select **Run Failure Forensics**.

IBM watsonx.ai is an optional inference provider. Its client uses IBM IAM authentication and the same application-facing reasoning contracts as Groq.

## Historical research pipeline

This pipeline runs independently of the dashboard and requires no AI API keys. Start Docker Desktop, then run:

```bash
python -m pip install -r requirements-research.txt
docker compose up -d --wait db
python -m historical run
```

The command downloads checksum-pinned data from the dataset authors, validates and profiles it, initializes PostgreSQL, verifies two repeat loads, runs EDA, trains the baseline, stores predictions, and exports SQL query results.

See [the pipeline guide](docs/historical_pipeline.md) for the schema, source-label distinctions, commands, and verification steps. Generated evidence is in [reports/historical](reports/historical/); the schema and analytical queries are in [sql](sql/).

## Research scope

The live-company dashboard remains a research prototype. Its composite risk score is a deterministic indicator, and its local classifier uses synthetic distress scenarios. The historical pipeline has a separate model trained on the authors' released benchmark samples. That model is evaluated on held-out chronological data and is not yet connected to live-company scoring.

Some financial metrics may be estimated when source data is unavailable. Source availability and provider failures affect the report, so inspect the evidence and model status alongside the conclusions.

The annual CSV's repeated company-level labels are not treated as yearly bankruptcy events. Its anonymous identities are kept separate from the released benchmark and from live-company data. Scenario results are hypothetical and do not establish that an action would have prevented a company's failure.

SEC filing ingestion, additional model comparisons, probability calibration, and integration of the historical research into the dashboard remain future work.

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

## Research scope

The current application is a research prototype. Its composite risk score is a deterministic indicator, and its local logistic classifier is trained on synthetic distress scenarios rather than historical bankruptcy outcomes. Scenario results are hypothetical and do not establish that an action would have prevented a company's failure.

Some financial metrics may be estimated when source data is unavailable. Source availability and provider failures affect the report, so inspect the evidence and model status alongside the conclusions.

The next phase focuses on a historical-data pipeline, PostgreSQL storage, SEC filing ingestion, and evaluated bankruptcy prediction models. Those capabilities are planned rather than implemented in the current application.

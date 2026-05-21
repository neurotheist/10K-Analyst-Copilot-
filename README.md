# 10-K Analyst Copilot

A tool-augmented financial analysis assistant that combines SEC EDGAR ingestion, XBRL financial facts, hybrid retrieval over 10-K text, deterministic financial tools, and structured analyst memo generation.

The project is designed to demonstrate a realistic applied AI/data-engineering workflow rather than a simple chatbot: numbers come from XBRL and deterministic Python tools, qualitative claims come from retrieved filing chunks, and memos are rendered with citation verification.

## What it does

- Downloads SEC company filings and XBRL facts.
- Builds a searchable 10-K index using chunking, BM25, dense embeddings, and optional reranking.
- Answers analyst-style questions through an LLM tool-use loop.
- Computes financial ratios, DuPont decomposition, earnings quality, peer comparison, and bank-specific metrics.
- Generates structured investment memos with Pydantic schemas and post-generation citation checks.
- Provides a Streamlit UI for Q&A, memo generation, and peer comparison.
- Includes an evaluation harness for benchmark questions, tool-routing checks, latency, and cost reporting.

## Architecture

```mermaid
flowchart TD
    A[SEC EDGAR] --> B[Ingestion Scripts]
    B --> C[XBRL Facts Cache]
    B --> D[Raw 10-K HTML]
    D --> E[Filing Parser]
    E --> F[Section Chunker]
    F --> G[Hybrid Search Index]
    C --> H[Financial Tools]
    G --> I[Retrieval Tool]
    H --> J[Tool Registry]
    I --> J
    J --> K[LLM Agent]
    J --> L[Memo Generator]
    K --> M[Q&A Answer + Trace]
    L --> N[Markdown/JSON Memo]
    K --> O[Streamlit UI]
    L --> O
```

## Quick start

### 1. Create environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure environment variables

Copy the example file:

```bash
cp .env.example .env
```

Edit `.env`. For full LLM answers and memo drafting, set:

```bash
ANTHROPIC_API_KEY=your_key_here
ANTHROPIC_MODEL=claude-sonnet-4-6
```

Without an API key, deterministic financial tools and no-LLM memo generation still work on the included sample store.

### 3. Run the existing sample demos

```bash
python scripts/demo_financial_analysis.py
python scripts/generate_memo.py NVDA --no-llm --print
python evals/run_eval.py
```

### 4. Ingest real SEC data

Edit `config/watchlist.yaml`, then run:

```bash
python scripts/ingest_watchlist.py
```

This creates local caches under `data/cache/` and raw filings under `data/raw/`. These directories are intentionally ignored by git.

### 5. Build the search index

```bash
python scripts/build_search_index.py
```

First run warning: this downloads sentence-transformer models and can take 5-10 minutes depending on connection and hardware. The model cache can be around 500MB. Subsequent runs are faster.

### 6. Ask the agent a question

```bash
python scripts/demo_agent.py "What does JPMorgan say about cybersecurity risks?"
```

For qualitative questions, verify that the answer cites real chunk IDs and that the cited chunks actually support the claim.

### 7. Generate an analyst memo

```bash
python scripts/generate_memo.py JPM --year 2024
```

Outputs:

```text
memos/JPM_2024_memo.md
memos/JPM_2024_memo.json
```

Use no-LLM deterministic mode when you want a fast, fully local memo based only on computed facts and retrieved citations:

```bash
python scripts/generate_memo.py JPM --year 2024 --no-llm --print
```

### 8. Launch the UI

```bash
streamlit run app.py
```

The UI has three tabs:

- Q&A with tool-call trace.
- Memo generation.
- Peer comparison table.

## Docker

```bash
docker build -t 10k-analyst-copilot .
docker run --env-file .env -p 8501:8501 10k-analyst-copilot
```

Then open the Streamlit URL shown in the terminal.

## Evaluation

Run the benchmark:

```bash
python evals/run_eval.py --benchmark evals/benchmark.jsonl
```

The script writes a report like:

```text
evals/results_YYYY-MM-DD_HHMMSS.md
```

Metrics currently reported:

- answer contains expected strings,
- expected tool routing hit rate,
- latency,
- estimated cost.

To make the evaluation portfolio-grade, expand `evals/benchmark.jsonl` to 50-100 hand-labeled questions with expected answers and citations.

## Suggested demo questions

Structured/numeric:

```text
What was NVDA's net margin in 2024?
Why did NVDA's ROE change?
Compare NVDA and AMD in 2024 on profitability.
```

Qualitative/search, after building the search index:

```text
What does JPMorgan say about cybersecurity risks?
What are the main regulatory risks mentioned by BAC?
Summarize Wells Fargo's commercial real estate risk discussion.
```

Hybrid:

```text
Compare JPM and BAC on efficiency ratio and explain the qualitative risks each mentions.
Which banks look stronger on ROTCE and what risks should an analyst read first?
```

## Repo layout

```text
app.py                         Streamlit UI
scripts/                       Ingestion, index build, demos, memo generation
src/agent/                     Tool-use LLM agent and registry
src/data/                      Sample and real SEC-backed data stores
src/ingestion/                 EDGAR client, XBRL loader, filing parser
src/retrieval/                 Chunking, BM25 + dense search, reranker
src/tools/                     Ratios, DuPont, bank metrics, peer comparison
src/memo/                      Structured memo schema, generator, renderer, risk diff
configs/ / config/             Watchlist
memos/                         Generated memo outputs
evals/                         Benchmark and evaluation runner
tests/                         Unit tests
```

## Notes and limitations

- This is an educational/portfolio project, not investment advice.
- LLM output should always be checked against cited chunks.
- XBRL concepts vary by company and sector; some ratios can be missing or not meaningful.
- Banks require bank-specific metrics; use the bank metrics tool for NIM, efficiency ratio, loan-to-deposit ratio, provision rate, and ROTCE.
- The first search-index build is slow because embedding and reranking models are downloaded.

## CV-ready description

> Built a tool-augmented RAG system for financial analysis combining SEC filing ingestion, XBRL extraction, hybrid retrieval, deterministic financial tools, and structured analyst memo generation with citation verification.

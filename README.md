# 🛒 Hybrid RAG - Retail Sales Intelligence

A **Hybrid Retrieval-Augmented Generation** system that combines **DuckDB SQL** and **Qdrant Vector Search** to query a 6.4 million row retail sales dataset using natural language.

## Architecture

![Hybrid RAG Architecture](architecture.png)

### How It Works

```
User Query → Python Router (deterministic) → SQL Chain ─or─ Qdrant Search → LLM Synthesis → Answer
```

| Component | Purpose | Technology |
|-----------|---------|------------|
| **Python Keyword Router** | Classifies queries as SQL or Semantic (no LLM, no hallucination) | Pure Python regex/keywords |
| **Text-to-SQL Chain** | LLM outputs raw SQL only — no JSON wrapping | Ollama llama3.2 + DuckDB |
| **Semantic Search** | Fuzzy concept matching via vector similarity | Qdrant + Ollama Embeddings |
| **Answer Synthesis** | Converts raw data into clean English | Ollama llama3.2 |
| **Web UI** | Chat interface | Gradio |

### Query Routing

| User Query Type | Route | Example |
|----------------|-------|---------|
| Aggregations, math, counts | **SQL** | "What are the top 10 brands by revenue?" |
| Date/email/customer filters | **SQL** | "What did mystar46@gmail.com buy in August 2023?" |
| Exact product lookups | **SQL** | "Give me stats on Tiger Beer" |
| Fuzzy concept search | **Semantic** | "Find products similar to baking items" |

### Key Design Decisions

1. **Deterministic routing over LLM-based agents** — Small local models (3B params) cannot reliably format JSON tool calls and write SQL simultaneously. Keyword routing eliminates this failure mode entirely.

2. **Raw SQL output over JSON-wrapped tool calls** — Asking the LLM to output *only* SQL (no JSON) reduces cognitive load and dramatically improves query accuracy.

3. **Auto-retry with error feedback** — If DuckDB returns an error, the error message is fed back to the LLM for self-correction (1 retry).

4. **Separation of concerns** — Each LLM call does exactly one thing: generate SQL *or* summarize data. Never both at once.

## Tech Stack

- **LLM**: Ollama llama3.2:latest (3B params, fully local)
- **SQL Database**: DuckDB (in-process analytical DB, 6.4M rows)
- **Vector Database**: Qdrant (Docker, port 6333, 1K row sample)
- **Embeddings**: Ollama llama3.2 (3072-dim)
- **Framework**: LangChain (ChatOllama, QdrantVectorStore)
- **Web UI**: Gradio (port 7860)
- **Language**: Python 3.13

## Setup & Run

### Prerequisites
- Python 3.13+
- [Ollama](https://ollama.ai) with `llama3.2` model pulled
- Docker (for Qdrant)

### Quick Start

```bash
# 1. Start Qdrant
docker run -d -p 6333:6333 qdrant/qdrant

# 2. Setup environment
cd relational_rag
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# 3. Ingest sample data into Qdrant (one-time)
python3 scripts/ingest_qdrant.py

# 4. Launch the web UI
python3 scripts/app.py
# Open http://localhost:7860
```

## Folder Structure

| Path | Purpose |
|------|---------|
| `scripts/hybrid_agent.py` | Main pipeline — router, SQL chain, semantic search, synthesis |
| `scripts/app.py` | Gradio web UI |
| `scripts/ingest_qdrant.py` | Vector database ingestion script |
| `scripts/query_qdrant.py` | Standalone Qdrant query script |
| `db/sales.duckdb` | DuckDB warehouse (auto-created from CSV) |

## Example Queries

```
"What are the top 10 best-selling products by quantity?"
"How much did mystar46@gmail.com spend in total?"
"Give me stats on Tiger Beer"
"Which brand generates the highest total revenue?"
"Compare online vs in-store: which has higher average order value?"
"Find products similar to baking items"
```

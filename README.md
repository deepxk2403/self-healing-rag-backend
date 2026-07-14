# Self-Healing RAG — Backend

FastAPI server for a production-style RAG pipeline:

**hybrid retrieval (dense + BM25 sparse) → cross-encoder reranking →
citation-enforced generation**, plus **query decomposition**, **dynamic learning**,
and **RAGAS-style evaluation**.

This is a **standalone** project. It needs Python, an LLM API key (OpenRouter by
default), and **Qdrant** (run via Docker) for hybrid search.

## Requirements

- Python 3.10+
- An LLM API key (OpenRouter by default)
- **Docker Desktop** (to run Qdrant for hybrid search)

## Setup & Run (Windows / PowerShell)

```powershell
# 1. Start Qdrant (hybrid vector DB) via Docker
docker compose up -d

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
copy .env.example .env
#   then edit .env and set OPENAI_API_KEY (your OpenRouter key)

# 5. Start the API server
python api_server.py
```

Or use the helper script for steps 2–5:

```powershell
.\start_backend.ps1
```

## Setup & Run (macOS / Linux)

```bash
docker compose up -d
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then edit .env
python api_server.py
# or: ./start_backend.sh
```

> No Docker? Set `QDRANT_URL=` (empty) in `.env` to fall back to embedded on-disk
> Qdrant. Hybrid search works but is best supported on the server.

## Evaluation

```powershell
python evaluate.py            # RAGAS-style scores on the default question set
python evaluate.py my.json    # custom [{"question","reference"}, ...]
```

Metrics: **faithfulness, answer relevancy, context precision, context recall** —
computed with the existing LLM as judge + local embeddings (also available via
`POST /api/evaluate` and the frontend **Evaluation** tab).

## Endpoints

The server runs on **http://localhost:8000**.

| Method | Path                  | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | `/`                   | Health / service info                |
| GET    | `/api/health`         | Detailed component health            |
| POST   | `/api/query`          | Run a query through the RAG          |
| POST   | `/api/feedback`       | Submit feedback for learning         |
| GET    | `/api/statistics`     | System + learning stats              |
| POST   | `/api/ingest/text`    | Ingest pasted text (incremental)     |
| POST   | `/api/ingest/files`   | Upload PDF/DOCX/TXT/MD (incremental) |
| GET    | `/api/sources`        | List ingested sources                |
| DELETE | `/api/sources/{id}`   | Delete a source and its vectors      |
| POST   | `/api/evaluate`       | RAGAS-style evaluation scores        |
| POST   | `/api/upload`         | Back-compat: ingest list of strings  |
| GET    | `/api/architecture`   | Architecture details                 |
| WS     | `/ws`                 | Streaming query results              |

## Pipeline

```
Query
  -> Query Decomposition (optional)
  -> Hybrid retrieval  (dense embeddings + BM25 sparse, fused by Qdrant)  -> top-20
  -> Cross-encoder reranking                                              -> top-5
  -> Dynamic few-shot learning (optional)
  -> Citation-enforced generation (every claim cites [n]; output validated)
  -> Cited answer + source files
```

## Document ingestion

The knowledge base is built **dynamically** from user content — no hardcoded data.

```
paste text / upload file (PDF, DOCX, TXT, MD)
   -> parse -> RecursiveCharacterTextSplitter (512/50) -> hash (dedup)
   -> embed ONLY new chunks (dense + BM25 sparse) -> insert into Qdrant -> persisted
```

- **Hybrid vectors persist** in **Qdrant** (Docker server by default) and survive restarts.
- Source metadata is tracked in `./storage/sources.json` (listing, dedup, deletion).
- Uploading the **same content twice is skipped** (content-hash de-duplication).
- New uploads **only embed the new chunks** — the index is never rebuilt.

Interactive API docs: **http://localhost:8000/docs**

## Project structure

```
self-healing-rag-backend/
├── api_server.py            # FastAPI app + routes (entry point)
├── self_healing_rag.py      # Orchestrates the pipeline
├── config.py                # LLM + embedding + Qdrant (hybrid) configuration
├── ingestion.py             # Parse / chunk (Recursive) / hash / source manifest
├── query_decomposition.py   # Complex query handling
├── reranker.py              # Cross-encoder reranking
├── dynamic_prompting.py     # Feedback-driven learning
├── evaluation.py            # RAGAS-style metrics (LLM-as-judge)
├── evaluate.py              # Offline evaluation CLI
├── docker-compose.yml       # Qdrant (hybrid vector DB)
├── demo.py                  # Programmatic usage example
├── requirements.txt
├── .env.example
├── start_backend.ps1 / .sh
├── qdrant_storage/          # Persistent vectors (gitignored, auto-created)
├── storage/                 # Source manifest (gitignored, auto-created)
└── README.md
```

## Run the demo

```powershell
python demo.py
```

## Notes

- All modules import each other flatly (e.g. `from hyde import ...`), so run
  commands from the **project root** (this folder).
- CORS is open (`*`) so the separate frontend can call the API during development.

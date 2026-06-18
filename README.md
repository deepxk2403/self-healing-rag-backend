# Self-Healing RAG — Backend

FastAPI server for the Self-Healing RAG system (HyDE, Query Decomposition, CRAG,
Cross-Encoder Reranking, and Dynamic Learning).

This is a **standalone** project. It runs independently of the frontend and only
needs Python + an OpenAI API key.

## Requirements

- Python 3.10+
- An OpenAI API key

## Setup & Run (Windows / PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env
#   then edit .env and set OPENAI_API_KEY

# 4. Start the API server
python api_server.py
```

Or use the helper script (does all of the above):

```powershell
.\start_backend.ps1
```

## Setup & Run (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then edit .env
python api_server.py
# or: ./start_backend.sh
```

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
| POST   | `/api/upload`         | Back-compat: ingest list of strings  |
| GET    | `/api/architecture`   | Architecture details                 |
| WS     | `/ws`                 | Streaming query results              |

## Document ingestion

The knowledge base is built **dynamically** from user content — there is no
hardcoded sample data. Ingestion flow:

```
paste text / upload file (PDF, DOCX, TXT, MD)
   -> parse -> chunk -> hash (dedup) -> embed ONLY new chunks
   -> insert into Qdrant -> persisted on disk
```

- **Vectors persist** in **Qdrant** (embedded on-disk under `./qdrant_storage` by
  default — no Docker needed) and **survive restarts**.
- Source metadata is tracked in `./storage/sources.json` (used for listing,
  de-duplication, and deletion).
- Uploading the **same content twice is skipped** (content-hash de-duplication).
- New uploads **only embed the new chunks** — the existing index is never rebuilt.

To use a Qdrant **server** instead of embedded mode, set `QDRANT_URL`
(e.g. `http://localhost:6333`) in `.env`.

Interactive API docs: **http://localhost:8000/docs**

## Project structure

```
self-healing-rag-backend/
├── api_server.py            # FastAPI app + routes (entry point)
├── self_healing_rag.py      # Orchestrates the full pipeline
├── config.py                # LLM + embedding + Qdrant configuration
├── ingestion.py             # Parse / chunk / hash / source manifest
├── hyde.py                  # Hypothetical Document Embeddings
├── query_decomposition.py   # Complex query handling
├── corrective_rag.py        # CRAG validation + fallback
├── reranker.py              # Cross-encoder reranking
├── dynamic_prompting.py     # Feedback-driven learning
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

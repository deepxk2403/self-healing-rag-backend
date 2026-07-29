# Self-Healing RAG — Backend

A **FastAPI** RAG service that answers questions over your own documents. It builds a
knowledge base from PDF / DOCX / TXT / MD files, then answers questions through a REST
endpoint using **hybrid retrieval (dense + BM25) → cross-encoder reranking →
citation-enforced generation**, plus **query decomposition**, **dynamic learning**, and
**RAGAS-style evaluation**.

> The core requirement — a FastAPI retrieval endpoint over a small document set — is met by
> `POST /api/query` backed by a vector store. Hybrid search, reranking, citations, and
> evaluation are deliberate enhancements (see **Design decisions** below). The minimal core
> still runs with embedded Qdrant and a single endpoint — no Docker required.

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

## Tech stack

| Area | Choice |
|------|--------|
| API | FastAPI + Uvicorn (REST + WebSocket) |
| Vector store | Qdrant — hybrid (dense + BM25); embedded on-disk fallback (no Docker) |
| Embeddings | Local `BAAI/bge-small-en-v1.5` (LlamaIndex / sentence-transformers) |
| Keyword vectors | BM25 via FastEmbed |
| Reranking | Cross-encoder `ms-marco-MiniLM` |
| LLM | Any OpenAI-compatible model via OpenRouter (configurable) |
| Orchestration | LlamaIndex + LangChain |
| Parsing / chunking | pypdf, python-docx, `RecursiveCharacterTextSplitter` (512 / 50) |

## Requirements

- Python 3.10+
- An LLM API key (OpenRouter by default; any OpenAI-compatible key works)
- **Docker Desktop** — optional, only for full server-mode Qdrant

## Dataset

Sample documents are included in the `data/` folder (Markdown files about RAG concepts).
Replace or add your own PDF / DOCX / TXT / MD files there. The knowledge base starts empty
and is built by ingesting these files (see *Load documents* below).

---

## Setup & Run

### Option A — No Docker (embedded Qdrant, simplest)

**Windows / PowerShell:**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then edit .env: set OPENAI_API_KEY and QDRANT_URL= (empty)
python api_server.py            # http://localhost:8000
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then edit .env: set OPENAI_API_KEY and QDRANT_URL= (empty)
python api_server.py
```

Set `QDRANT_URL=` (empty) in `.env` to use the embedded on-disk store — no Docker needed.

### Option B — With Docker (Qdrant server, full hybrid mode)

**Windows / PowerShell:**
```powershell
docker compose up -d            # starts Qdrant on :6333
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env          # then edit .env: set OPENAI_API_KEY (keep QDRANT_URL=http://localhost:6333)
python api_server.py
```

**macOS / Linux:**
```bash
docker compose up -d
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then edit .env
python api_server.py
```

**Helper scripts** (do the venv + install + run steps): `.\start_backend.ps1` (Windows) or `./start_backend.sh` (macOS/Linux).

---

## Load documents

With the server running, ingest the files from `data/`:

```bash
# Upload files (one -F per file)
curl -X POST http://localhost:8000/api/ingest/files \
  -F "files=@data/01-what-is-rag.md" \
  -F "files=@data/02-embeddings-and-vector-search.md" \
  -F "files=@data/03-hybrid-search.md"
```

Or ingest raw text:

```bash
curl -X POST http://localhost:8000/api/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text":"Your content here","name":"note"}'
```

## Ask a question

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What is hybrid search and why is it useful?"}'
```

Returns the answer, `citations` (`[n]` → source), `uncited_warning`, and retrieval metadata.

## Evaluation

```powershell
python evaluate.py            # RAGAS-style scores on the default question set
python evaluate.py my.json    # custom [{"question","reference"}, ...]
```

Metrics: **faithfulness, answer relevancy, context precision, context recall** — computed
with the existing LLM as judge + local embeddings. Also available via `POST /api/evaluate`.

## Demo (programmatic, no HTTP)

```powershell
python demo.py                # ingests a few sample docs and runs example queries
```

---

## Endpoints

The server runs on **http://localhost:8000** (interactive docs at `/docs`).

| Method | Path                  | Description                          |
|--------|-----------------------|--------------------------------------|
| GET    | `/`                   | Health / service info                |
| GET    | `/api/health`         | Detailed component health            |
| POST   | `/api/query`          | Ask a question (retrieval → answer)  |
| POST   | `/api/ingest/text`    | Ingest pasted text (incremental)     |
| POST   | `/api/ingest/files`   | Upload PDF/DOCX/TXT/MD (incremental) |
| GET    | `/api/sources`        | List ingested sources                |
| DELETE | `/api/sources/{id}`   | Delete a source and its vectors      |
| POST   | `/api/evaluate`       | RAGAS-style evaluation scores        |
| POST   | `/api/feedback`       | Submit feedback for learning         |
| GET    | `/api/statistics`     | System + learning stats              |
| POST   | `/api/upload`         | Back-compat: ingest list of strings  |
| WS     | `/ws`                 | Streaming query results              |

## Configuration (`.env`)

| Variable | Default | Notes |
|----------|---------|-------|
| `OPENAI_API_KEY` | — | Required. OpenRouter key (or any OpenAI-compatible key) |
| `OPENAI_BASE_URL` | `https://openrouter.ai/api/v1` | Use `https://api.openai.com/v1` for OpenAI |
| `LLM_MODEL` | `openai/gpt-4o-mini` | Provider-prefixed for OpenRouter |
| `QDRANT_URL` | `http://localhost:6333` | Leave **empty** for embedded (no Docker) |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Local embeddings, no key needed |

## How ingestion works

```
paste text / upload file (PDF, DOCX, TXT, MD)
   -> parse -> RecursiveCharacterTextSplitter (512/50) -> hash (dedup)
   -> embed ONLY new chunks (dense + BM25 sparse) -> insert into Qdrant -> persisted
```

- Hybrid vectors persist in Qdrant and survive restarts.
- Source metadata is tracked in `./storage/sources.json` (listing, dedup, deletion).
- Re-uploading the same content is skipped (content-hash de-duplication).
- New uploads only embed the new chunks — the index is never rebuilt.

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
├── demo.py                  # Programmatic usage example
├── docker-compose.yml       # Qdrant (hybrid vector DB)
├── requirements.txt
├── .env.example
├── start_backend.ps1 / .sh
├── data/                    # Sample source documents (5-10 files)
├── qdrant_storage/          # Persistent vectors (gitignored, embedded mode)
├── storage/                 # Source manifest (gitignored, auto-created)
└── README.md
```

---

## Design decisions

### Approach & why I chose it

I built a classic **retrieve → rerank → generate** pipeline and hardened the two weakest
points of naive RAG — retrieval quality and hallucination:

- **Hybrid retrieval (dense + BM25).** Pure semantic search captures meaning but misses exact terms (names, codes, specific phrases); keyword search catches those but misses paraphrase. Fusing both improves recall, so I used **Qdrant**, which supports both vector types in one collection.
- **Cross-encoder reranking.** Vector search is fast but imprecise. A cross-encoder re-scores the top candidates jointly for precision — a fast-recall / precise-rank two-stage design.
- **Citation-enforced generation.** The prompt requires a `[n]` citation for every claim, the output is validated for citations, and the model is told to say "not in the documents" when the answer isn't present — making answers verifiable and preventing confident wrong answers.
- **Local embeddings.** Embeddings run locally (`bge-small`), so ingestion is free, private, and offline — only the final generation step calls an LLM.
- **FastAPI + LlamaIndex + LangChain.** FastAPI for a clean async API; LlamaIndex for indexing/retrieval; LangChain for query decomposition. Ingestion is incremental (only new chunks embedded) with content-hash de-duplication, and vectors persist across restarts.

### Tradeoffs I made

- **Qdrant server vs. embedded:** config-driven — embedded on-disk for zero-setup local runs, Docker server for full hybrid search. Simpler to evaluate, still production-realistic.
- **Local `bge-small` (384-d) vs. a larger hosted embedding model:** chose cost / privacy / offline over a few points of retrieval accuracy.
- **Custom RAGAS-style evaluation vs. the `ragas` library:** the library was incompatible with my LangChain version, so I implemented the same four metrics as LLM-as-judge evaluators — less "standard," but no dependency conflict and fully integrated.
- **Document-level de-duplication (not chunk-level):** simpler and catches the common case (re-uploading the same file), at the cost of not de-duplicating overlapping content across different files.
- **Scope beyond "minimal":** I added hybrid search, reranking, citations, and evaluation. This adds moving parts (Docker/keys), but the minimal core still runs with embedded Qdrant and one endpoint.

### What I'd improve with more time

Add authentication and **isolated per-user knowledge bases** (multi-tenancy — the code
already namespaces sources, so it's a clean extension), **stream answers** token-by-token
over the existing WebSocket, **auto-generate the evaluation set** from the ingested
documents (so scoring works on any corpus without hand-written references), and add access
control for a real deployment.

## Notes

- Modules import each other flatly (e.g. `from reranker import Reranker`), so run commands from the **project root** (this folder).
- CORS is open (`*`) for easy local access from tools or an optional frontend.

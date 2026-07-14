"""
Central LLM / embedding configuration.

The system talks to an OpenAI-compatible chat endpoint (OpenRouter by default)
for all LLM calls, and uses a LOCAL sentence-transformers model for embeddings
(OpenRouter does not expose an embeddings endpoint).

Configure via environment variables (see .env.example):
  OPENAI_API_KEY   - API key for the chat endpoint (an OpenRouter key by default)
  OPENAI_BASE_URL  - Base URL for the chat endpoint
  LLM_MODEL        - Model id (provider-prefixed for OpenRouter, e.g. openai/gpt-4o-mini)
  EMBED_MODEL      - Local HuggingFace embedding model id
  EMBED_DIM        - Embedding vector size (must match EMBED_MODEL)
  QDRANT_URL       - If set, connect to a Qdrant server; otherwise use embedded on-disk
  QDRANT_PATH      - On-disk storage folder for embedded Qdrant
  QDRANT_COLLECTION- Qdrant collection name
"""

import os

# OpenAI-compatible chat endpoint (OpenRouter by default)
LLM_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")

# Local embedding model (no API required)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
EMBED_DIM = int(os.getenv("EMBED_DIM", "384"))  # BAAI/bge-small-en-v1.5 -> 384

# Reported context window for the configured model (used by llama-index)
LLM_CONTEXT_WINDOW = int(os.getenv("LLM_CONTEXT_WINDOW", "128000"))

# Qdrant vector store (HYBRID: dense + BM25 sparse). Hybrid needs the Qdrant
# server, so QDRANT_URL defaults to a local Docker server. Set it empty only to
# fall back to embedded on-disk mode (hybrid support there is best-effort).
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_PATH = os.getenv("QDRANT_PATH", "./qdrant_storage")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "self_healing_rag")

# BM25 sparse model (FastEmbed) used for the keyword half of hybrid search.
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")

# Retrieval sizing: hybrid fetches HYBRID_TOP_K candidates, rerank keeps RERANK_TOP_K.
HYBRID_TOP_K = int(os.getenv("HYBRID_TOP_K", "20"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))

# Chunking parameters (RecursiveCharacterTextSplitter; used during ingestion)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "50"))


def get_llama_llm(temperature: float = 0.3):
    """LLM client for llama-index (HyDE query engine, answer generation)."""
    from llama_index.llms.openai_like import OpenAILike

    return OpenAILike(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        api_base=LLM_BASE_URL,
        temperature=temperature,
        is_chat_model=True,
        context_window=LLM_CONTEXT_WINDOW,
    )


def get_langchain_llm(temperature: float = 0.0):
    """LLM client for LangChain (CRAG grading, query decomposition)."""
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=temperature,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
    )


def get_embed_model():
    """Local embedding model for the vector index."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=EMBED_MODEL)


def get_qdrant_client():
    """Sync Qdrant client: a server if QDRANT_URL is set, else embedded on-disk."""
    from qdrant_client import QdrantClient

    if QDRANT_URL:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)
    return QdrantClient(path=QDRANT_PATH)


def get_qdrant_aclient():
    """Async Qdrant client (server only) — required for hybrid queries."""
    if not QDRANT_URL:
        return None
    from qdrant_client import AsyncQdrantClient

    return AsyncQdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY or None)


def get_vector_store(client=None):
    """
    Persistent Qdrant-backed vector store in HYBRID mode for llama-index.

    Dense vectors come from the local embedding model; sparse BM25 vectors are
    produced by FastEmbed. QdrantVectorStore manages the (named-vector) collection
    schema, so existing vectors survive restarts and new content is appended
    incrementally via insert_nodes().
    """
    from llama_index.vector_stores.qdrant import QdrantVectorStore

    return QdrantVectorStore(
        collection_name=QDRANT_COLLECTION,
        client=client or get_qdrant_client(),
        aclient=get_qdrant_aclient(),
        enable_hybrid=True,
        fastembed_sparse_model=SPARSE_MODEL,
        batch_size=20,
    )

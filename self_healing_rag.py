"""
Complete Self-Healing RAG System

Integrates all components: HyDE, Query Decomposition, CRAG, Cross-Encoder Reranking,
and Dynamic Learning into a unified self-healing RAG system.
"""

import os
from typing import List, Dict, Any, Optional
from datetime import datetime
from langchain_core.documents import Document

# Import all components
import re
from query_decomposition import QueryDecomposer
from reranker import Reranker
from dynamic_prompting import LearningManager, PromptOptimizationTracker

# Core dependencies
from llama_index.core import VectorStoreIndex, Settings

import config
from ingestion import (
    SourceManifest,
    parse_file,
    source_type,
    content_hash,
    build_nodes,
    new_source_id,
    now_iso,
)


class SelfHealingRAGSystem:
    """
    Complete self-healing RAG system with all advanced techniques
    """
    
    def __init__(
        self,
        openai_api_key: str = None,
        tavily_api_key: str = None,
        enable_web_search: bool = False
    ):
        """
        Initialize RAG system
        
        Args:
            openai_api_key: OpenAI API key
            tavily_api_key: Tavily API key for web search
            enable_web_search: Whether to enable web search fallback
        """
        # API key configuration
        if openai_api_key:
            os.environ["OPENAI_API_KEY"] = openai_api_key
            config.LLM_API_KEY = openai_api_key

        print("🚀 Initializing Self-Healing RAG System...")

        # Core LLM configuration (OpenRouter chat endpoint + local embeddings)
        self.llm = config.get_llama_llm(temperature=0.3)
        Settings.llm = self.llm
        Settings.embed_model = config.get_embed_model()
        
        # Initialize components
        print("  📦 Loading components...")
        self.query_decomposer = QueryDecomposer(model="gpt-4o-mini")
        self.reranker = Reranker()
        self.learning_manager = LearningManager(similarity_top_k=2)
        self.optimization_tracker = PromptOptimizationTracker()

        # Persistent Qdrant vector store in HYBRID mode (dense + BM25 sparse).
        # The index is loaded from the existing store WITHOUT re-embedding;
        # new content is appended incrementally via insert_nodes().
        print("  🗄️  Connecting to Qdrant (hybrid: dense + BM25 sparse)...")
        self.vector_store = config.get_vector_store()
        self.vector_index = VectorStoreIndex.from_vector_store(self.vector_store)
        self.manifest = SourceManifest()

        # Statistics
        self.query_stats = {
            "total_queries": 0,
            "decomposed_queries": 0,
            "reranked": 0,
            "learning_applied": 0,
            "avg_processing_time": 0.0
        }
        
        print("✅ System initialized successfully!")
    
    # ----------------------------------------------------------------
    # Dynamic, incremental ingestion
    # ----------------------------------------------------------------
    def _ingest(self, source_name: str, stype: str, text: str) -> Dict[str, Any]:
        """Shared ingestion: dedup -> chunk -> embed only new nodes -> persist."""
        text = (text or "").strip()
        if not text:
            raise ValueError("No extractable text found in the provided content.")

        # Document-level de-duplication: skip if identical content already exists.
        h = content_hash(text)
        existing = self.manifest.has_hash(h)
        if existing:
            return {
                "status": "duplicate",
                "source": existing,
                "message": f"Already ingested as '{existing['name']}'.",
            }

        source_id = new_source_id()
        nodes = build_nodes(source_id, source_name, text)

        # Embeds ONLY these new nodes and appends them to the persistent store.
        self.vector_index.insert_nodes(nodes)

        record = {
            "id": source_id,
            "name": source_name,
            "type": stype,
            "hash": h,
            "num_chunks": len(nodes),
            "chars": len(text),
            "created_at": now_iso(),
        }
        self.manifest.add(record)
        print(f"  ✅ Ingested '{source_name}' ({len(nodes)} chunks)")
        return {"status": "ingested", "source": record}

    def ingest_text(self, text: str, name: str = None) -> Dict[str, Any]:
        """Ingest pasted/raw text."""
        name = name or f"Pasted text ({now_iso()[:19].replace('T', ' ')})"
        return self._ingest(name, "text", text)

    def ingest_file(self, filename: str, data: bytes) -> Dict[str, Any]:
        """Parse an uploaded file (PDF/DOCX/TXT/MD) and ingest its text."""
        text = parse_file(filename, data)
        return self._ingest(filename, source_type(filename), text)

    def list_sources(self) -> List[Dict[str, Any]]:
        """Return metadata for all ingested sources."""
        return self.manifest.list()

    def delete_source(self, source_id: str) -> bool:
        """Remove a source and its vectors from the store."""
        record = self.manifest.get(source_id)
        if not record:
            return False
        # Deletes all chunks whose ref_doc_id == source_id from the vector store.
        self.vector_index.delete_ref_doc(source_id)
        self.manifest.remove(source_id)
        print(f"  🗑️  Deleted source '{record['name']}'")
        return True

    def has_documents(self) -> bool:
        """True if at least one source has been ingested."""
        return self.manifest.count() > 0

    def load_documents(self, documents: List[str]):
        """Back-compat: ingest a list of raw text strings incrementally."""
        results = []
        for i, text in enumerate(documents):
            results.append(self.ingest_text(text, name=f"Document {i + 1}"))
        return results

    def hybrid_retrieve(self, query: str, top_k: int = None) -> List[Document]:
        """
        Hybrid retrieval: dense (semantic) + BM25 sparse (keyword), fused by Qdrant.

        Args:
            query: User query
            top_k: Number of fused candidates to return

        Returns:
            List of retrieved documents (langchain Document containers)
        """
        top_k = top_k or config.HYBRID_TOP_K
        print(f"🔍 Hybrid retrieval (dense + BM25) for: '{query[:50]}...'")

        retriever = self.vector_index.as_retriever(
            vector_store_query_mode="hybrid",
            similarity_top_k=top_k,
            sparse_top_k=top_k,
        )
        nodes = retriever.retrieve(query)

        docs = []
        for node in nodes:
            docs.append(Document(
                page_content=node.text if hasattr(node, 'text') else str(node),
                metadata=node.metadata if hasattr(node, 'metadata') else {},
            ))

        print(f"  ✅ Retrieved {len(docs)} candidates")
        return docs
    
    def process_query(
        self,
        query: str,
        enable_decomposition: bool = True,
        enable_reranking: bool = True,
        enable_learning: bool = True,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Pipeline: decomposition -> hybrid retrieval -> cross-encoder rerank ->
        citation-enforced generation -> dynamic learning.
        """
        start_time = datetime.now()
        print("=" * 70)
        print("RAG PIPELINE (hybrid retrieval + rerank + citations)")
        print(f"Query: {query}")
        print("=" * 70)

        self.query_stats["total_queries"] += 1
        techniques_used = ["Hybrid Search (Dense + BM25)"]

        # Step 1: Query enhancement (decomposition)
        sub_queries = [query]
        candidates = []

        if enable_decomposition and self.query_decomposer.is_complex_query(query):
            print("STEP 1: Query Decomposition")
            try:
                sub_queries = self.query_decomposer.decompose(query)
                if len(sub_queries) > 1:
                    print(f"  decomposed into {len(sub_queries)} sub-queries")
                    for sq in sub_queries:
                        candidates.extend(self.hybrid_retrieve(sq))
                    self.query_stats["decomposed_queries"] += 1
                    techniques_used.append("Query Decomposition")
                else:
                    sub_queries = [query]
                    candidates = self.hybrid_retrieve(query)
            except Exception as e:
                print(f"  decomposition error: {e}")
                sub_queries = [query]
                candidates = self.hybrid_retrieve(query)
        else:
            print("STEP 1: Hybrid Retrieval")
            candidates = self.hybrid_retrieve(query)

        # De-duplicate candidates by content
        seen = set()
        unique = []
        for doc in candidates:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                unique.append(doc)
        candidates = unique
        print(f"  candidate documents: {len(candidates)}")

        # Step 2: Cross-encoder reranking (top-k)
        final_docs = candidates[: config.RERANK_TOP_K]
        if enable_reranking and len(candidates) > 1:
            print("STEP 2: Cross-Encoder Reranking")
            try:
                doc_texts = [d.page_content for d in candidates]
                reranked = self.reranker.rerank(
                    query, doc_texts, top_k=min(config.RERANK_TOP_K, len(doc_texts))
                )
                by_text = {d.page_content: d for d in candidates}
                final_docs = [by_text[t] for t in reranked if t in by_text]
                print(f"  reranked to top {len(final_docs)}")
                self.query_stats["reranked"] += 1
                techniques_used.append("Cross-Encoder Reranking")
            except Exception as e:
                print(f"  reranking error: {e}")
                final_docs = candidates[: config.RERANK_TOP_K]

        # Step 3: Dynamic few-shot learning
        few_shot_context = ""
        if enable_learning:
            try:
                few_shot_context = self.learning_manager.get_dynamic_prompt(query)
                if few_shot_context:
                    self.query_stats["learning_applied"] += 1
                    techniques_used.append("Dynamic Learning")
            except Exception as e:
                print(f"  learning error: {e}")

        # Step 4: Citation-enforced generation
        print("STEP 4: Citation-Enforced Generation")
        gen = self.generate_answer(query, final_docs, few_shot_context)
        techniques_used.append("Citation-Enforced Generation")
        if gen["uncited"]:
            print("  warning: answer contains claims without citations")

        processing_time = (datetime.now() - start_time).total_seconds()
        n = self.query_stats["total_queries"]
        self.query_stats["avg_processing_time"] = (
            (self.query_stats["avg_processing_time"] * (n - 1) + processing_time) / n
        )

        result = {
            "query": query,
            "sub_queries": sub_queries,
            "answer": gen["answer"],
            "citations": gen["citations"],
            "sources": gen["sources"],
            "uncited_warning": gen["uncited"],
            "documents_retrieved": len(candidates),
            "final_documents": len(final_docs),
            "document_contents": [d.page_content[:200] + "..." for d in final_docs[:5]],
            "processing_time": round(processing_time, 2),
            "techniques_used": techniques_used,
            "timestamp": datetime.now().isoformat(),
        }
        print(f"Pipeline completed in {processing_time:.2f}s")
        return result

    def generate_answer(
        self,
        query: str,
        documents: List[Document],
        few_shot_context: str = "",
    ) -> Dict[str, Any]:
        """
        Generate a citation-enforced answer. Context documents are numbered and
        the model must cite sources as [n] for every factual claim; the output is
        validated for the presence of citations.
        """
        if not documents:
            return {
                "answer": "I couldn't find relevant information in the knowledge base to answer that.",
                "citations": [],
                "sources": [],
                "uncited": False,
            }

        sources = []
        blocks = []
        for i, doc in enumerate(documents, 1):
            name = doc.metadata.get("source_name", f"doc-{i}")
            sources.append({"n": i, "source": name})
            blocks.append(f"[{i}] (source: {name})\n{doc.page_content}")
        context = "\n\n".join(blocks)

        rules = (
            "You are a precise assistant. Answer the question using ONLY the context below. "
            "For every factual claim, cite the supporting source using its bracket number, "
            "e.g. [1] or [2]. Every sentence that states a fact must include at least one "
            "citation. If the context does not contain the answer, say so plainly. Do not "
            "use outside knowledge."
        )

        parts = []
        if few_shot_context:
            parts.append(few_shot_context)
            parts.append("\n---\n")
        parts.extend([rules, "\nContext:", context, f"\nQuestion: {query}", "\nCited answer:"])
        prompt = "\n".join(parts)

        try:
            answer = self.llm.complete(prompt).text.strip()
        except Exception as e:
            return {"answer": f"Error generating answer: {e}", "citations": [], "sources": sources, "uncited": True}

        cited_nums = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer)})
        citations = [s for s in sources if s["n"] in cited_nums]
        return {"answer": answer, "citations": citations, "sources": sources, "uncited": len(cited_nums) == 0}

    def add_feedback(self, query: str, answer: str, is_positive: bool):
        """
        Add user feedback to learning system
        
        Args:
            query: Original query
            answer: Generated answer
            is_positive: Whether feedback is positive
        """
        if is_positive:
            self.learning_manager.add_good_example(
                query=query,
                answer=answer,
                feedback_score=1.0
            )
            print("📚 ✓ Added to learning system")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get system performance statistics"""
        stats = self.query_stats.copy()
        stats["learning_examples"] = len(self.learning_manager.good_examples)

        total = max(1, stats["total_queries"])
        stats["decomposition_rate"] = f"{(stats['decomposed_queries'] / total * 100):.1f}%"
        stats["reranking_rate"] = f"{(stats['reranked'] / total * 100):.1f}%"
        stats["learning_rate"] = f"{(stats['learning_applied'] / total * 100):.1f}%"
        stats["avg_processing_time"] = f"{stats['avg_processing_time']:.2f}s"
        return stats

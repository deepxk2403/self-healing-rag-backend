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
from hyde import build_hyde_engine, configure_hyde_llm
from query_decomposition import QueryDecomposer
from corrective_rag import CRAGSystem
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
        self.crag_system = CRAGSystem(
            grader_model="gpt-4o-mini",
            generator_model="gpt-4o-mini",
            web_search_enabled=enable_web_search,
            tavily_api_key=tavily_api_key
        )
        self.optimization_tracker = PromptOptimizationTracker()

        # Persistent vector store (Qdrant) + source manifest.
        # The index is loaded from the existing store WITHOUT re-embedding;
        # new content is appended incrementally via insert_nodes().
        print("  🗄️  Connecting to vector store...")
        self.vector_store = config.get_vector_store()
        self.vector_index = VectorStoreIndex.from_vector_store(self.vector_store)
        self.manifest = SourceManifest()

        # HyDE engine is built once over the live index; nodes inserted later
        # are visible to retrieval without rebuilding the engine.
        self.hyde_engine = build_hyde_engine(self.vector_index)

        # Statistics
        self.query_stats = {
            "total_queries": 0,
            "hyde_used": 0,
            "decomposed_queries": 0,
            "crag_activated": 0,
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

    def enhanced_retrieve(
        self,
        query: str,
        use_hyde: bool = True,
        top_k: int = 5
    ) -> List[Document]:
        """
        Enhanced retrieval with optional HyDE
        
        Args:
            query: User query
            use_hyde: Whether to use HyDE transformation
            top_k: Number of documents to retrieve
            
        Returns:
            List of retrieved documents
        """
        print(f"🔍 Retrieving documents for: '{query[:50]}...'")
        
        if use_hyde and self.hyde_engine:
            print("  🧠 Using HyDE transformation...")
            response = self.hyde_engine.query(query)
            nodes = response.source_nodes
            self.query_stats["hyde_used"] += 1
        else:
            print("  📖 Using standard retrieval...")
            retriever = self.vector_index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)
        
        # Convert to Document objects
        docs = []
        for node in nodes:
            doc = Document(
                page_content=node.text if hasattr(node, 'text') else str(node),
                metadata=node.metadata if hasattr(node, 'metadata') else {}
            )
            docs.append(doc)
        
        print(f"  ✅ Retrieved {len(docs)} documents")
        return docs
    
    def process_query(
        self,
        query: str,
        enable_decomposition: bool = True,
        enable_hyde: bool = True,
        enable_crag: bool = True,
        enable_reranking: bool = True,
        enable_learning: bool = True
    ) -> Dict[str, Any]:
        """
        Process query through complete self-healing pipeline
        
        Args:
            query: User question
            enable_decomposition: Use query decomposition
            enable_hyde: Use HyDE transformation
            enable_crag: Use CRAG validation
            enable_reranking: Use cross-encoder reranking
            enable_learning: Use dynamic few-shot learning
            
        Returns:
            Dict with answer and metadata
        """
        start_time = datetime.now()
        
        print(f"\n{'='*70}")
        print(f"🔄 SELF-HEALING RAG PIPELINE")
        print(f"{'='*70}")
        print(f"Query: {query}")
        print(f"{'='*70}\n")
        
        self.query_stats["total_queries"] += 1
        techniques_used = []
        
        # Step 1: Query Enhancement (Decomposition)
        sub_queries = [query]
        all_documents = []
        
        if enable_decomposition and self.query_decomposer.is_complex_query(query):
            print("📊 STEP 1: Query Decomposition")
            print("-" * 70)
            try:
                sub_queries = self.query_decomposer.decompose(query)
                if len(sub_queries) > 1:
                    print(f"  ✓ Decomposed into {len(sub_queries)} sub-queries:")
                    for i, sq in enumerate(sub_queries, 1):
                        print(f"    {i}. {sq}")
                    
                    # Retrieve for each sub-query
                    for sq in sub_queries:
                        docs = self.enhanced_retrieve(sq, use_hyde=enable_hyde, top_k=3)
                        all_documents.extend(docs)
                    
                    self.query_stats["decomposed_queries"] += 1
                    techniques_used.append("Query Decomposition")
                else:
                    all_documents = self.enhanced_retrieve(query, use_hyde=enable_hyde)
            except Exception as e:
                print(f"  ⚠ Decomposition error: {e}")
                all_documents = self.enhanced_retrieve(query, use_hyde=enable_hyde)
        else:
            print("📊 STEP 1: Standard Retrieval")
            print("-" * 70)
            all_documents = self.enhanced_retrieve(query, use_hyde=enable_hyde)
        
        if enable_hyde:
            techniques_used.append("HyDE")
        
        print(f"\n  📄 Total documents retrieved: {len(all_documents)}\n")
        
        # Step 2: Document Validation (CRAG)
        filtered_docs = all_documents
        if enable_crag and all_documents:
            print("🔍 STEP 2: CRAG Document Validation")
            print("-" * 70)
            try:
                result = self.crag_system.run(query, all_documents)
                filtered_docs = result.get("documents", all_documents)
                
                removed = len(all_documents) - len(filtered_docs)
                if removed > 0:
                    print(f"  🚨 Filtered out {removed} irrelevant document(s)")
                    self.query_stats["crag_activated"] += 1
                    techniques_used.append("CRAG")
                else:
                    print(f"  ✓ All documents passed relevance check")
            except Exception as e:
                print(f"  ⚠ CRAG error: {e}")
                filtered_docs = all_documents
        
        print(f"\n  📄 Documents after CRAG: {len(filtered_docs)}\n")
        
        # Step 3: Precision Reranking
        final_docs = filtered_docs
        if enable_reranking and len(filtered_docs) > 1:
            print("🎯 STEP 3: Cross-Encoder Reranking")
            print("-" * 70)
            try:
                doc_texts = [doc.page_content for doc in filtered_docs]
                reranked_texts = self.reranker.rerank(query, doc_texts, top_k=min(5, len(doc_texts)))
                
                # Map back to Document objects
                final_docs = []
                for text in reranked_texts:
                    for doc in filtered_docs:
                        if doc.page_content == text:
                            final_docs.append(doc)
                            break
                
                print(f"  ✓ Reranked to top {len(final_docs)} documents")
                self.query_stats["reranked"] += 1
                techniques_used.append("Cross-Encoder Reranking")
            except Exception as e:
                print(f"  ⚠ Reranking error: {e}")
                final_docs = filtered_docs[:5]
        
        print(f"\n  📄 Final documents: {len(final_docs)}\n")
        
        # Step 4: Dynamic Few-Shot Learning
        few_shot_context = ""
        if enable_learning:
            print("🧠 STEP 4: Dynamic Few-Shot Learning")
            print("-" * 70)
            try:
                few_shot_context = self.learning_manager.get_dynamic_prompt(query)
                if few_shot_context:
                    self.query_stats["learning_applied"] += 1
                    techniques_used.append("Dynamic Learning")
                    print("  ✓ Applied learned examples")
                else:
                    print("  ℹ No relevant past examples found")
            except Exception as e:
                print(f"  ⚠ Learning error: {e}")
        
        print()
        
        # Step 5: Answer Generation
        print("✍️ STEP 5: Answer Generation")
        print("-" * 70)
        answer = self.generate_answer(query, final_docs, few_shot_context)
        print("  ✓ Answer generated\n")
        
        # Calculate processing time
        end_time = datetime.now()
        processing_time = (end_time - start_time).total_seconds()
        
        # Update stats
        n = self.query_stats["total_queries"]
        self.query_stats["avg_processing_time"] = (
            (self.query_stats["avg_processing_time"] * (n - 1) + processing_time) / n
        )
        
        result = {
            "query": query,
            "sub_queries": sub_queries,
            "answer": answer,
            "documents_retrieved": len(all_documents),
            "documents_after_crag": len(filtered_docs),
            "final_documents": len(final_docs),
            "document_contents": [doc.page_content[:200] + "..." for doc in final_docs[:3]],
            "processing_time": round(processing_time, 2),
            "techniques_used": techniques_used,
            "timestamp": datetime.now().isoformat()
        }
        
        print(f"{'='*70}")
        print(f"✅ Pipeline completed in {processing_time:.2f}s")
        print(f"📊 Techniques: {', '.join(techniques_used)}")
        print(f"{'='*70}\n")
        
        return result
    
    def generate_answer(
        self,
        query: str,
        documents: List[Document],
        few_shot_context: str = ""
    ) -> str:
        """
        Generate answer from documents
        
        Args:
            query: User query
            documents: Retrieved and validated documents
            few_shot_context: Optional few-shot examples
            
        Returns:
            Generated answer
        """
        if not documents:
            return "I apologize, but I couldn't find relevant information to answer your question."
        
        # Combine document content
        context = "\n\n".join([
            f"[Document {i+1}]\n{doc.page_content}"
            for i, doc in enumerate(documents[:3])
        ])
        
        # Build prompt
        prompt_parts = []
        
        if few_shot_context:
            prompt_parts.append(few_shot_context)
            prompt_parts.append("\n---\n")
        
        prompt_parts.extend([
            "You are a technical assistant answering questions about RAG systems and AI.",
            "Provide accurate, concise answers based on the context below.\n",
            "Context:",
            context,
            f"\nQuestion: {query}",
            "\nProvide a clear, technical answer:"
        ])
        
        prompt = "\n".join(prompt_parts)
        
        try:
            response = self.llm.complete(prompt)
            return response.text.strip()
        except Exception as e:
            return f"Error generating answer: {e}"
    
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
        
        # Calculate rates
        total = max(1, stats["total_queries"])
        stats["hyde_rate"] = f"{(stats['hyde_used'] / total * 100):.1f}%"
        stats["decomposition_rate"] = f"{(stats['decomposed_queries'] / total * 100):.1f}%"
        stats["crag_rate"] = f"{(stats['crag_activated'] / total * 100):.1f}%"
        stats["reranking_rate"] = f"{(stats['reranked'] / total * 100):.1f}%"
        stats["learning_rate"] = f"{(stats['learning_applied'] / total * 100):.1f}%"
        stats["avg_processing_time"] = f"{stats['avg_processing_time']:.2f}s"
        
        return stats

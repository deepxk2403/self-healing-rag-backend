"""
FastAPI Server for Self-Healing RAG System

Provides REST API and WebSocket endpoints for the RAG system
"""

import os
import sys

# Ensure UTF-8 console output on Windows so emoji log lines don't raise
# UnicodeEncodeError (cp1252) and mask real startup errors.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from fastapi import (
    FastAPI, WebSocket, WebSocketDisconnect, HTTPException, UploadFile, File, Form
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import asyncio
from dotenv import load_dotenv
import traceback

# Load environment variables
load_dotenv()

# Import RAG system
from self_healing_rag import SelfHealingRAGSystem
from reranker import BiEncoderVsCrossEncoderDemo

# Initialize FastAPI app
app = FastAPI(
    title="Self-Healing RAG API",
    description="Advanced RAG system with HyDE, CRAG, Cross-Encoder Reranking, and Dynamic Learning",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global RAG system instance
rag_system: Optional[SelfHealingRAGSystem] = None


# Pydantic models
class QueryRequest(BaseModel):
    query: str
    enable_decomposition: bool = True
    enable_reranking: bool = True
    enable_learning: bool = True


class FeedbackRequest(BaseModel):
    query: str
    answer: str
    is_positive: bool


class DocumentUpload(BaseModel):
    documents: List[str]


class IngestTextRequest(BaseModel):
    text: str
    name: Optional[str] = None


class EvaluateRequest(BaseModel):
    dataset: Optional[List[Dict[str, str]]] = None


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize RAG system on startup"""
    global rag_system
    
    print("🚀 Starting Self-Healing RAG API Server...")
    
    try:
        # Get API key from environment
        openai_api_key = os.getenv("OPENAI_API_KEY")
        if not openai_api_key:
            print("⚠️  WARNING: OPENAI_API_KEY not found in environment")
        
        # Initialize system (loads the persistent vector store; no sample data)
        rag_system = SelfHealingRAGSystem(
            openai_api_key=openai_api_key,
            enable_web_search=True,
            tavily_api_key=os.getenv("TAVILY_API_KEY")
        )

        print(f"✅ RAG System initialized ({rag_system.manifest.count()} source(s) loaded)")
        
    except Exception as e:
        print(f"❌ Error initializing RAG system: {e}")
        traceback.print_exc()


# Health check endpoint
@app.get("/")
async def root():
    """Root endpoint - health check"""
    return {
        "status": "online",
        "service": "Self-Healing RAG API",
        "version": "1.0.0",
        "endpoints": {
            "query": "/api/query",
            "feedback": "/api/feedback",
            "statistics": "/api/statistics",
            "ingest_text": "/api/ingest/text",
            "ingest_files": "/api/ingest/files",
            "sources": "/api/sources",
            "evaluate": "/api/evaluate",
            "upload": "/api/upload",
            "architecture": "/api/architecture",
            "websocket": "/ws"
        }
    }


@app.get("/api/health")
async def health_check():
    """Detailed health check"""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    return {
        "status": "healthy",
        "system_ready": rag_system.vector_index is not None,
        "documents_loaded": rag_system.has_documents(),
        "source_count": rag_system.manifest.count(),
        "components": {
            "query_decomposer": "ready",
            "hybrid_retrieval": "ready",
            "reranker": "ready",
            "learning_manager": "ready"
        }
    }


@app.post("/api/query")
async def query_rag(request: QueryRequest):
    """
    Process a query through the RAG pipeline
    
    Args:
        request: Query request with configuration
        
    Returns:
        Query result with answer and metadata
    """
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    if not rag_system.has_documents():
        raise HTTPException(
            status_code=400,
            detail="No documents loaded. Upload a file or paste text to build your knowledge base first.",
        )
    
    try:
        result = rag_system.process_query(
            query=request.query,
            enable_decomposition=request.enable_decomposition,
            enable_reranking=request.enable_reranking,
            enable_learning=request.enable_learning
        )
        
        return JSONResponse(content=result)
        
    except Exception as e:
        print(f"Error processing query: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/feedback")
async def submit_feedback(request: FeedbackRequest):
    """
    Submit user feedback for learning
    
    Args:
        request: Feedback data
        
    Returns:
        Confirmation
    """
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        rag_system.add_feedback(
            query=request.query,
            answer=request.answer,
            is_positive=request.is_positive
        )
        
        return {
            "status": "success",
            "message": "Feedback recorded"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/statistics")
async def get_statistics():
    """
    Get system performance statistics
    
    Returns:
        Statistics dictionary
    """
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    
    try:
        stats = rag_system.get_statistics()
        learning_stats = rag_system.learning_manager.get_example_stats()

        return {
            "system_stats": stats,
            "learning_stats": learning_stats
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/evaluate")
async def evaluate(request: EvaluateRequest):
    """Run RAGAS-style evaluation (faithfulness, answer relevancy, context precision/recall)."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    if not rag_system.has_documents():
        raise HTTPException(status_code=400, detail="No documents loaded to evaluate against.")

    from starlette.concurrency import run_in_threadpool
    from evaluation import RagasStyleEvaluator

    try:
        evaluator = RagasStyleEvaluator(rag_system)
        report = await run_in_threadpool(evaluator.evaluate, request.dataset)
        return report
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest/text")
async def ingest_text(request: IngestTextRequest):
    """Ingest pasted/raw text into the knowledge base (incremental)."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    if not request.text or not request.text.strip():
        raise HTTPException(status_code=400, detail="Text is empty.")

    try:
        return rag_system.ingest_text(request.text, name=request.name)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ingest/files")
async def ingest_files(files: List[UploadFile] = File(...)):
    """Ingest one or more uploaded files (PDF / DOCX / TXT / MD), incrementally."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    results = []
    for upload in files:
        try:
            data = await upload.read()
            result = rag_system.ingest_file(upload.filename, data)
            results.append({"filename": upload.filename, **result})
        except ValueError as e:
            results.append({"filename": upload.filename, "status": "error", "message": str(e)})
        except Exception as e:
            traceback.print_exc()
            results.append({"filename": upload.filename, "status": "error", "message": str(e)})

    return {"results": results}


@app.get("/api/sources")
async def list_sources():
    """List all ingested sources."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")
    return {"sources": rag_system.list_sources()}


@app.delete("/api/sources/{source_id}")
async def delete_source(source_id: str):
    """Delete a source and its vectors from the knowledge base."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        ok = rag_system.delete_source(source_id)
        if not ok:
            raise HTTPException(status_code=404, detail="Source not found")
        return {"status": "deleted", "id": source_id}
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/upload")
async def upload_documents(request: DocumentUpload):
    """Back-compat: ingest a list of raw text strings (now incremental)."""
    if rag_system is None:
        raise HTTPException(status_code=503, detail="RAG system not initialized")

    try:
        results = rag_system.load_documents(request.documents)
        ingested = sum(1 for r in results if r.get("status") == "ingested")
        return {
            "status": "success",
            "message": f"Ingested {ingested} of {len(request.documents)} documents",
            "results": results,
        }
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/architecture")
async def get_architecture_info():
    """
    Get architecture information and comparisons
    
    Returns:
        Architecture details
    """
    try:
        bi_vs_cross = BiEncoderVsCrossEncoderDemo.explain_difference()
        
        return {
            "encoder_comparison": bi_vs_cross,
            "pipeline_stages": {
                "1_query_enhancement": {
                    "techniques": ["HyDE", "Query Decomposition"],
                    "purpose": "Transform raw queries into optimal retrieval requests"
                },
                "2_retrieval": {
                    "techniques": ["Vector Search", "Bi-Encoder"],
                    "purpose": "Fast semantic recall of candidate documents"
                },
                "3_validation": {
                    "techniques": ["CRAG", "Relevance Grading"],
                    "purpose": "Filter irrelevant documents, trigger fallback"
                },
                "4_reranking": {
                    "techniques": ["Cross-Encoder"],
                    "purpose": "Precision scoring for final document selection"
                },
                "5_generation": {
                    "techniques": ["Dynamic Few-Shot", "LLM Generation"],
                    "purpose": "Generate accurate answer from validated context"
                },
                "6_learning": {
                    "techniques": ["Feedback Loop", "Example Storage"],
                    "purpose": "Continuous improvement from successful interactions"
                }
            }
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# WebSocket endpoint for real-time query processing
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    """
    WebSocket endpoint for streaming query results
    
    Clients can send queries and receive real-time updates
    """
    await websocket.accept()
    
    if rag_system is None:
        await websocket.send_json({
            "type": "error",
            "message": "RAG system not initialized"
        })
        await websocket.close()
        return
    
    try:
        while True:
            # Receive query from client
            data = await websocket.receive_json()
            
            query = data.get("query", "")
            config = data.get("config", {})
            
            if not query:
                await websocket.send_json({
                    "type": "error",
                    "message": "Empty query"
                })
                continue
            
            # Send processing started event
            await websocket.send_json({
                "type": "processing_started",
                "query": query
            })
            
            try:
                # Process query
                result = rag_system.process_query(
                    query=query,
                    enable_decomposition=config.get("enable_decomposition", True),
                    enable_reranking=config.get("enable_reranking", True),
                    enable_learning=config.get("enable_learning", True)
                )
                
                # Send result
                await websocket.send_json({
                    "type": "result",
                    "data": result
                })
                
            except Exception as e:
                await websocket.send_json({
                    "type": "error",
                    "message": str(e)
                })
                
    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"WebSocket error: {e}")
        traceback.print_exc()


if __name__ == "__main__":
    import uvicorn
    
    print("🌟 Starting Self-Healing RAG API Server...")
    print("📚 Loading environment variables...")
    
    # Run server
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

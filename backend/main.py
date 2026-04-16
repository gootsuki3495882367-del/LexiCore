from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import os

from .rag.engine import get_engine, query_lexicore
from .ingestion.indexer import get_vector_store
from llama_index.core import VectorStoreIndex

app = FastAPI(title="LexiCore API", description="Precision RAG for Legal Analysis")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class ConsultRequest(BaseModel):
    query: str

class SourceItem(BaseModel):
    id: str
    title: str
    content: str
    metadata: dict

class ConsultResponse(BaseModel):
    answer: str
    sources: list[SourceItem]

# Global engine reference (simplified for MVP)
engine = None

@app.on_event("startup")
def startup_event():
    global engine
    try:
        # Check if OpenAI key exists, needed for embeddings/LLM
        if "OPENAI_API_KEY" not in os.environ:
            print("WARNING: OPENAI_API_KEY not set. Queries may fail.")
        vector_store = get_vector_store()
        index = VectorStoreIndex.from_vector_store(vector_store)
        engine = get_engine(index)
    except Exception as e:
        print(f"Engine initialization failed (mock DB might not be up): {e}")

@app.post("/v1/legal-consult", response_model=ConsultResponse)
async def legal_consult(request: ConsultRequest):
    global engine
    if engine is None:
        raise HTTPException(status_code=500, detail="Engine not initialized.")
        
    response = query_lexicore(engine, request.query)
    
    # Extract references from response.source_nodes
    sources = []
    # CitationQueryEngine generates node IDs differently depending on if it chunks.
    # But usually `source_nodes` retains original Node info.
    for i, source_node in enumerate(response.source_nodes):
        node = source_node.node
        meta = node.metadata
        sources.append(SourceItem(
            id=f"[{i + 1}]",
            title=meta.get("title", "Unknown Statute"),
            content=node.get_content().strip()[:500] + "...",
            metadata={
                "chapter": meta.get("chapter", ""),
                "article": meta.get("section", ""),
                "robust_id": meta.get("source_id", ""),
                "status": meta.get("status", "Active"),
                "authority_level": meta.get("authority_level", "Unknown")
            }
        ))
        
    return ConsultResponse(
        answer=str(response),
        sources=sources
    )

@app.get("/v1/source/{source_id}")
async def get_source(source_id: str):
    # In a real system, query PostgreSQL for the specific ID.
    import json
    mock_path = os.path.join(os.path.dirname(__file__), 'mock_statutes.json')
    if os.path.exists(mock_path):
        with open(mock_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for item in data:
                if item["id"] == source_id:
                    return item
    raise HTTPException(status_code=404, detail="Source not found.")

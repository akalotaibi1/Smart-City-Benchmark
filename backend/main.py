"""
backend/main.py
FastAPI application for the Smart City benchmark orchestration layer.
"""

from fastapi import FastAPI, HTTPException
from typing import Optional, List
from pydantic import BaseModel
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from backend.router import run_query, ALL_MODEL_NAMES

app = FastAPI(
    title="Smart City AI Benchmark API",
    description="Unified API to benchmark LLMs and SLMs.",
    version="1.0"
)

class QueryRequest(BaseModel):
    model: str
    query: str
    query_id: str = "T000"

class QueryResponse(BaseModel):
    model: str
    query_id: str
    response: str
    latency_ms: float
    tokens_in: int
    tokens_out: int
    tokens_per_sec: float
    peak_ram_mb: float
    cost_usd: float
    error: Optional[str] = None

@app.get("/models")
def get_models():
    """List all available models in the system."""
    return {"models": ALL_MODEL_NAMES}

@app.post("/query", response_model=QueryResponse)
def execute_query(req: QueryRequest):
    """
    Executes a query against the specified model, wrapped with instrumentation.
    """
    if req.model not in ALL_MODEL_NAMES:
        raise HTTPException(status_code=400, detail=f"Model {req.model} not available. Choose from {ALL_MODEL_NAMES}")
        
    snapshot = run_query(req.model, req.query, query_id=req.query_id)
    return snapshot.to_dict()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

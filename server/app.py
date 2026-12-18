"""
Unified Digital Companion (UDC) Production FastAPI Application.

Serves unified REST endpoints for:
- Multi-stage Intent Router (/api/route)
- Legal Awareness RAG (/api/legal/ask, /api/v1/ask, /api/v1/search)
- University Support Hybrid RAG (/api/university/ask, /ask, /escalations)
- Live Evaluation Benchmarks, Settings, Datasets & Paper Downloads
- Static Multi-Page Dashboard Frontend mounted at /
"""

from __future__ import annotations

import os
import threading

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Any, Dict, Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from server.udc_engine import (
    LEGAL_CSV,
    LEGAL_EXT_CSV,
    PAPER_PDF,
    ROOT_DIR,
    UNIV_CSV,
    UDCEngine,
)

FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="Unified Digital Companion (UDC) API",
    version="1.0.0",
    description="Grounded Multi-Domain Legal Awareness & Campus Support RAG System (Confluence 2026 / Springer LNEE).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_engine: Optional[UDCEngine] = None
_engine_lock = threading.Lock()


def get_engine() -> UDCEngine:
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = UDCEngine()
    return _engine


# ------------------------------------------------------------------
# Request Schemas
# ------------------------------------------------------------------
class LegalAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    category: Optional[str] = None
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class LegalSearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    filters: Optional[Dict[str, Any]] = None


class UniversityAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)
    category: Optional[str] = None


class RouteAskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class SettingsUpdateRequest(BaseModel):
    legal_top_k: Optional[int] = Field(default=None, ge=1, le=20)
    legal_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    legal_max_length: Optional[int] = Field(default=None, ge=64, le=2048)
    university_top_k: Optional[int] = Field(default=None, ge=1, le=20)
    university_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    university_bm25_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    university_dense_weight: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cache_enabled: Optional[bool] = None


# ------------------------------------------------------------------
# Health & Compatibility Routes
# ------------------------------------------------------------------
@app.get("/health")
@app.get("/api/health")
@app.get("/api/v1/health")
def health_check() -> Dict[str, Any]:
    eng = get_engine()
    return {
        "status": "healthy",
        "service": "Unified Digital Companion (UDC) RAG Backend",
        "version": "1.0.0",
        "legal_records": eng.legal_count,
        "university_records": eng.univ_count,
        "loaded_at": eng.loaded_at,
        "cache_entries": len(eng._cache),
        "escalations_logged": len(eng.escalations),
    }


@app.post("/api/route")
def route_query(req: RouteAskRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.route_query(req.question, top_k=req.top_k)


@app.post("/api/legal/ask")
@app.post("/api/v1/ask")
def ask_legal(req: LegalAskRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.ask_legal(
        req.question,
        top_k=req.top_k,
        category=req.category,
        min_score=req.min_score,
    )


@app.post("/api/legal/search")
@app.post("/api/v1/search")
def search_legal(req: LegalSearchRequest) -> Dict[str, Any]:
    eng = get_engine()
    filters = req.filters or {}
    category = filters.get("category")
    min_score = float(filters.get("min_score", 0.0) or 0.0)
    return eng.ask_legal(req.query, top_k=req.top_k, category=category, min_score=min_score)


@app.get("/api/v1/categories")
def legal_categories() -> Dict[str, Any]:
    eng = get_engine()
    return {"categories": dict(eng.legal_cat_counts), "total": eng.legal_count}


@app.post("/api/university/ask")
@app.post("/ask")
def ask_university(req: UniversityAskRequest) -> Dict[str, Any]:
    eng = get_engine()
    return eng.ask_university(req.question, top_k=req.top_k, category=req.category)


@app.get("/api/university/escalations")
@app.get("/escalations")
def get_escalations() -> Dict[str, Any]:
    eng = get_engine()
    return {"escalations": list(eng.escalations), "count": len(eng.escalations)}


# ------------------------------------------------------------------
# Evaluation, Metrics, Datasets & Settings Endpoints
# ------------------------------------------------------------------
@app.get("/api/metrics")
@app.get("/api/v1/stats")
def get_metrics() -> Dict[str, Any]:
    eng = get_engine()
    return eng.get_metrics()


@app.post("/api/evaluate")
def run_evaluation(sample_n: int = Query(default=25, ge=5, le=100)) -> Dict[str, Any]:
    eng = get_engine()
    return eng.run_live_evaluation(sample_n=sample_n)


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    eng = get_engine()
    return {"settings": eng.settings, "logs": list(eng.recent_logs)}


@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    eng = get_engine()
    updates = {k: v for k, v in req.model_dump().items() if v is not None}
    if "university_bm25_weight" in updates and "university_dense_weight" in updates:
        if abs(updates["university_bm25_weight"] + updates["university_dense_weight"] - 1.0) > 0.02:
            raise HTTPException(status_code=422, detail="BM25 weight + Dense weight must sum to 1.0")
    eng.settings.update(updates)
    eng.clear_cache()
    eng._log(f"Updated settings: {list(updates.keys())}")
    return {"status": "updated", "settings": eng.settings}


@app.post("/api/cache/clear")
def clear_cache() -> Dict[str, Any]:
    eng = get_engine()
    cleared = eng.clear_cache()
    return {"status": "cleared", "cleared_entries": cleared}


@app.post("/api/indices/rebuild")
def rebuild_indices() -> Dict[str, Any]:
    eng = get_engine()
    eng.load_indices()
    return {
        "status": "rebuilt",
        "legal_records": eng.legal_count,
        "university_records": eng.univ_count,
        "loaded_at": eng.loaded_at,
    }


@app.get("/api/logs")
def get_logs() -> Dict[str, Any]:
    eng = get_engine()
    return {"logs": list(eng.recent_logs)}


@app.get("/api/download/dataset/{module}")
def download_dataset(module: str):
    key = module.strip().lower()
    if key == "legal" and LEGAL_CSV.exists():
        return FileResponse(str(LEGAL_CSV), media_type="text/csv", filename="final_merged_legal_qa.csv")
    if key in ("legal-10k", "statutes", "bns") and LEGAL_EXT_CSV.exists():
        return FileResponse(str(LEGAL_EXT_CSV), media_type="application/gzip", filename="indian_statutory_legal_qa_10k.csv.gz")
    if key in ("university", "campus") and UNIV_CSV.exists():
        return FileResponse(str(UNIV_CSV), media_type="text/csv", filename="campus_passages.csv")
    raise HTTPException(status_code=404, detail=f"Dataset '{module}' not found")


@app.get("/api/download/report")
def download_report():
    eng = get_engine()
    data = eng.get_metrics()
    return JSONResponse(
        content=data,
        headers={"Content-Disposition": "attachment; filename=UDC_Complete_Report.json"},
    )


@app.get("/api/download/paper")
def download_paper():
    if not PAPER_PDF.exists():
        raise HTTPException(status_code=404, detail="CRC_587.pdf not found")
    return FileResponse(str(PAPER_PDF), media_type="application/pdf", filename="CRC_587.pdf")


# Mount frontend static dashboard cleanly at / for unified local & Render deployment
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("server.app:app", host="0.0.0.0", port=port)

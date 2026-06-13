"""
openFDA-rag API

  uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from agent.orchestrator import run_chat
from agent.schemas import ChatRequest, ChatResponse
from api.audit_routes import router as audit_router
from environment import get_llm_config, load_env
from services.xlsx_export import exports_dir

app = FastAPI(
    title="openFDA RAG API",
    description="Hybrid RAG over prescription drug labels (Postgres + Qdrant)",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(audit_router)


@app.on_event("startup")
def startup() -> None:
    load_env()
    exports_dir()


@app.get("/health")
def health() -> dict:
    cfg = get_llm_config()
    return {
        "status": "ok",
        "llm_provider": cfg.llm_provider.value,
        "embedding_provider": cfg.embedding_provider.value,
        "llm_model": cfg.llm_model,
        "embedding_model": cfg.embedding_model,
        "qdrant_index_built_with": "openai",
        "embedding_match": cfg.embedding_provider.value == "openai",
    }


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return run_chat(request)


@app.get("/downloads/{filename}")
def download_file(filename: str) -> FileResponse:
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    root = exports_dir().resolve()
    path = (root / filename).resolve()
    if root not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid filename")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(
        path,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=filename,
    )


def main() -> None:
    import uvicorn

    load_env()
    host = os.getenv("API_HOST", "0.0.0.0")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run("api.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()

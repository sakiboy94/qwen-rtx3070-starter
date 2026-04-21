"""
QwenFamBot – FastAPI application entry-point.

Run with:
    uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import logging

from fastapi import Depends, FastAPI

from app.clients import call_inference_backend
from app.config import Settings, get_settings
from app.schemas import ChatRequest, ChatResponse

logging.basicConfig(level="INFO")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="QwenFamBot",
    description="Minimal FastAPI wrapper around a llama-server (or vLLM) inference backend.",
    version="0.2.0",
)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health", tags=["ops"])
async def health(settings: Settings = Depends(get_settings)) -> dict:
    """Liveness probe – always returns 200 if the app process is up."""
    return {
        "status": "ok",
        "backend_url": str(settings.llama_server_url),
        "model": settings.llama_model,
        "env": settings.app_env,
    }


@app.post("/chat", response_model=ChatResponse, tags=["chat"])
async def chat(
    request: ChatRequest,
    settings: Settings = Depends(get_settings),
) -> ChatResponse:
    """
    Send a single-turn message to the Qwen model and receive a reply.

    The system prompt can be overridden per-request; otherwise the default
    from settings is used.
    """
    logger.info("chat request | model=%s tokens=%d", settings.llama_model, request.max_tokens)
    reply, model = await call_inference_backend(request, settings)
    logger.info("chat reply   | model=%s chars=%d", model, len(reply))
    return ChatResponse(reply=reply, model=model)

"""
HTTP client for the llama-server (or any OpenAI-compatible inference backend).

Keeping the HTTP logic here means:
  - The FastAPI routes stay thin.
  - Swapping llama-server for vLLM later requires changes only in this file.
  - Unit tests can mock `call_inference_backend` without touching route code.
"""
from __future__ import annotations

import httpx
from fastapi import HTTPException

from app.config import Settings
from app.schemas import ChatRequest


async def call_inference_backend(request: ChatRequest, settings: Settings) -> tuple[str, str]:
    """
    Send *request* to the configured inference backend.

    Returns
    -------
    reply : str
        The assistant's text response.
    model : str
        Model name echoed back by the server.

    Raises
    ------
    HTTPException(502)
        On network errors or unexpected response shapes.
    """
    system_prompt = request.system_prompt or settings.default_system_prompt

    payload = {
        "model": settings.llama_model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": request.message},
        ],
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
    }

    try:
        async with httpx.AsyncClient(timeout=settings.llama_http_timeout) as client:
            resp = await client.post(str(settings.llama_server_url), json=payload)
            resp.raise_for_status()
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Could not reach inference backend: {exc}",
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Inference backend returned HTTP {exc.response.status_code}",
        ) from exc

    data = resp.json()

    try:
        reply: str = data["choices"][0]["message"]["content"]
        model: str = data.get("model", settings.llama_model)
    except (KeyError, IndexError, TypeError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Unexpected response shape from inference backend: {exc}",
        ) from exc

    return reply, model

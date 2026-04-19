import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import httpx

load_dotenv()

LLAMA_SERVER_URL = os.getenv("LLAMA_SERVER_URL", "http://127.0.0.1:8080/v1/chat/completions")
LLAMA_MODEL = os.getenv("LLAMA_MODEL", "qwen3-8b")
DEFAULT_SYSTEM_PROMPT = os.getenv(
    "DEFAULT_SYSTEM_PROMPT",
    "You are a helpful assistant. Answer clearly and concisely. Provide step-by-step explanations only when the user explicitly asks for them or when they are necessary.",
)
LLAMA_HTTP_TIMEOUT = float(os.getenv("LLAMA_HTTP_TIMEOUT", "120"))

app = FastAPI(title="QwenFamBot")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)

class ChatResponse(BaseModel):
    reply: str


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "llama_server": LLAMA_SERVER_URL,
        "model": LLAMA_MODEL,
    }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    payload = {
        "model": LLAMA_MODEL,
        "messages": [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": request.message},
        ],
        "max_tokens": request.max_tokens,
        "temperature": request.temperature,
    }

    try:
        async with httpx.AsyncClient(timeout=LLAMA_HTTP_TIMEOUT) as client:
            response = await client.post(LLAMA_SERVER_URL, json=payload)
            response.raise_for_status()
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail=f"Could not reach llama-server: {exc}") from exc
    except httpx.HTTPStatusError as exc:
        raise HTTPException(status_code=502, detail=f"llama-server returned {exc.response.status_code}") from exc

    data = response.json()

    try:
        reply = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise HTTPException(status_code=502, detail="Unexpected response shape from llama-server") from exc

    return ChatResponse(reply=reply)
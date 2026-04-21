"""Pydantic request / response models for the chat API."""
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message text.")
    system_prompt: str | None = Field(
        default=None,
        description="Optional override for the system prompt. "
                    "Falls back to DEFAULT_SYSTEM_PROMPT from settings.",
    )
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.4, ge=0.0, le=2.0)


class ChatResponse(BaseModel):
    reply: str
    model: str
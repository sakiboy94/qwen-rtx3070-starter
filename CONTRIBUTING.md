# Contributing

## Scope

This repository is Windows-first and currently documents the verified Qwen3-8B Q4_K_M flow for RTX 3070 8GB systems. Keep changes aligned with that supported baseline unless the work is explicitly expanding scope.

## Local-Only Artifacts

Do not commit:

- `llama.cpp/`
- `venv/` or `.venv/`
- `models/`
- `cache/`
- `runs/`
- generated build outputs or downloaded model weights

## Documentation Rules

- Keep `README.md` as the public clone-to-run entrypoint.
- Keep `Running Qwen Locally on RTX 3070 (8GB VRAM) — Complete Guide.md` as the deep reference document.
- When commands or defaults change, update both places if both are affected.

## App Changes

- Keep `app.py` generic and environment-driven.
- Avoid hardcoding persona-specific defaults unless they are clearly documented as examples.
- Preserve the local-first assumption: `llama-server` runs separately and the FastAPI app proxies to it.

## Validation

Before proposing changes, verify at least the affected parts of the documented flow:

1. Python dependencies install cleanly from `requirements.txt`.
2. `app.py` imports and starts under `uvicorn`.
3. The README commands remain consistent with the actual repo structure.
4. New scripts use repo-root-relative paths so a fresh clone can follow them without guesswork.
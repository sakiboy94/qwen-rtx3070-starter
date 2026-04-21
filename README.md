# QwenFamBot

Windows-first local Qwen setup and starter FastAPI wrapper for NVIDIA RTX 3070 8GB systems.

This repository is designed so a fresh clone can walk through the currently verified flow for Qwen3-8B Q4_K_M on Windows:

1. install prerequisites,
2. clone and build `llama.cpp` locally with CUDA,
3. download the model weights,
4. run CLI inference,
5. start the OpenAI-compatible `llama-server`, and
6. start the FastAPI app layer on top of it.

## Current Scope

- Supported platform: Windows-first
- Verified hardware target: RTX 3070 Laptop GPU, 8GB VRAM, 32GB RAM
- Verified model flow: `Qwen3-8B Q4_K_M`
- Included app layer: FastAPI wrapper in `app.py`
- Planned later: Qwen coder, MoE, and VL variants

## What Is In This Repo

- `app.py`: minimal FastAPI wrapper that forwards `/chat` requests to a running `llama-server`
- `requirements.txt`: Python dependencies for the wrapper and model download tooling
- `.env.example`: example local configuration for the wrapper
- `scripts/`: Windows helper scripts for prerequisite checks, local `llama.cpp` setup, model download, and server startup
- `Running Qwen Locally on RTX 3070 (8GB VRAM) — Complete Guide.md`: full deep-dive reference guide

## What Is Not Committed

The following stay local and are intentionally ignored:

- `llama.cpp/`
- `venv/` or `.venv/`
- `models/`
- `cache/`
- `runs/`
- downloaded weights and generated runtime artifacts

That keeps the GitHub repo small and reproducible while still documenting the complete setup flow.

## Prerequisites

Install these before starting:

- Git
- Python 3.11+
- Visual Studio 2022 with the `Desktop development with C++` workload
- CUDA Toolkit 12.x

Optional verification:

```powershell
nvcc --version
```

## Quick Start

If you want the shortest supported path, use the helper scripts in `scripts/` instead of typing every setup command manually.

### Optional Helper Scripts

Run these from the repo root:

```powershell
.\scripts\Test-WindowsPrereqs.ps1
.\scripts\Setup-LlamaCpp.ps1
.\scripts\Download-Qwen3Model.ps1
.\scripts\Start-LlamaServer.ps1
.\scripts\Start-AppServer.ps1 -Reload
```

What they do:

- `Test-WindowsPrereqs.ps1`: checks for `git`, `python`, `cmake`, CUDA visibility, and common Windows setup paths
- `Setup-LlamaCpp.ps1`: clones `llama.cpp` into `./llama.cpp`, installs its Python requirements, and builds CUDA-enabled Release binaries
- `Download-Qwen3Model.ps1`: downloads the verified Bartowski GGUF into the expected local model path and renames it to this repo's filename convention
- `Start-LlamaServer.ps1`: starts the recommended single-user local `llama-server` with the verified Qwen3-8B model path
- `Start-AppServer.ps1`: starts the FastAPI wrapper with `uvicorn`

### 1. Clone This Repo

```powershell
git clone <your-github-repo-url>
Set-Location .\QwenFamBot
```

### 2. Create a Python Environment

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 3. Configure the FastAPI Wrapper

Copy the example environment file and adjust values only if needed:

```powershell
Copy-Item .env.example .env
```

Current defaults:

- `LLAMA_SERVER_URL=http://127.0.0.1:8080/v1/chat/completions`
- `LLAMA_MODEL=qwen3-8b`
- `DEFAULT_SYSTEM_PROMPT=...`

### 4. Clone and Build `llama.cpp` Locally

This repo does not vendor `llama.cpp`. Clone it into the expected local path:

```powershell
git clone https://github.com/ggml-org/llama.cpp .\llama.cpp
Set-Location .\llama.cpp
pip install -r requirements.txt
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j 8
Set-Location ..
```

After this build, your binaries will be under `./llama.cpp/build/bin/Release/`.

### 5. Download the Verified Model

Keep the Hugging Face cache local to this repo for easier cleanup:

```powershell
$env:HF_HOME = "$PWD\cache\huggingface"
```

Download the currently verified model and rename it to the local filename this repo uses:

```powershell
.\venv\Scripts\hf.exe download bartowski/Qwen_Qwen3-8B-GGUF Qwen_Qwen3-8B-Q4_K_M.gguf --local-dir .\models\text\qwen3-8b\gguf
Rename-Item .\models\text\qwen3-8b\gguf\Qwen_Qwen3-8B-Q4_K_M.gguf Qwen3-8B-Q4_K_M.gguf
```

### 6. Add CUDA Runtime DLLs to the Current Shell

If your normal PowerShell session does not already see CUDA, prepend its `bin` directory:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;$env:PATH"
```

Adjust `v12.5` if your installed CUDA version differs.

### 7. Run a CLI Smoke Test

```powershell
.\llama.cpp\build\bin\Release\llama-cli.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf `
  -ngl 99 `
  -fa on `
  -n 32 `
  -p "Say hello in one sentence."
```

If this succeeds, the local model path, CUDA runtime visibility, and binary build are all working.

### 8. Start `llama-server`

Preferred helper:

```powershell
.\scripts\Start-LlamaServer.ps1
```

Equivalent manual command:

```powershell
.\llama.cpp\build\bin\Release\llama-server.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf `
  --jinja `
  -ngl 99 `
  -fa on `
  -c 8192 `
  --parallel 1 `
  --host 127.0.0.1 `
  --port 8080
```

This exposes:

- Web UI: `http://127.0.0.1:8080/`
- OpenAI-compatible API: `http://127.0.0.1:8080/v1/`

### 9. Start the FastAPI App

Open a second PowerShell window in the repo root:

Preferred helper:

```powershell
.\scripts\Start-AppServer.ps1 -Reload
```

Equivalent manual command:

```powershell
.\venv\Scripts\Activate.ps1
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

This exposes:

- Health check: `http://127.0.0.1:8000/health`
- Chat endpoint: `http://127.0.0.1:8000/chat`

### 10. Test the FastAPI Endpoint

#### `curl.exe`

```powershell
curl.exe -X POST "http://127.0.0.1:8000/chat" `
  -H "Content-Type: application/json" `
  -d '{"message":"Give me a short summary of what this FastAPI wrapper is doing."}'
```

#### Postman

- Method: `POST`
- URL: `http://127.0.0.1:8000/chat`
- Header: `Content-Type: application/json`
- Body:

```json
{
  "message": "Give me a short summary of what this FastAPI wrapper is doing."
}
```

Expected response shape:

```json
{
  "reply": "..."
}
```

## App Configuration

`app.py` reads these environment variables:

- `LLAMA_SERVER_URL`
- `LLAMA_MODEL`
- `DEFAULT_SYSTEM_PROMPT`
- `LLAMA_HTTP_TIMEOUT`

That lets you keep the repo generic while still adapting the local behavior without editing code.

## Reference Guide

For the full deep-dive setup, troubleshooting, CLI flags, VRAM tuning, streaming examples, Continue integration, and future model notes, see:

- `Running Qwen Locally on RTX 3070 (8GB VRAM) — Complete Guide.md`

## Roadmap

Planned next expansions:

- Qwen coder models for local code assistance
- Qwen MoE variants for higher-capability hybrid setups
- Qwen VL flows for multimodal inference
- richer FastAPI app features such as streaming, chat history, and UI integration

## Contributing

See `CONTRIBUTING.md` for repo-specific guidance on scope, ignored local artifacts, documentation expectations, and validation.
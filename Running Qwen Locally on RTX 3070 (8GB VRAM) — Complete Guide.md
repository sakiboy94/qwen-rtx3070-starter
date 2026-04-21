# Running Qwen Locally on RTX 3070 (8GB VRAM) — Complete Guide

## Overview

This guide covers the end-to-end workflow for running Qwen models locally on an MSI GP66 Leopard with an RTX 3070 (8GB VRAM) and 32GB system RAM. It covers model selection, quantization, llama.cpp vs ONNX Runtime, Python inference, streaming, multimodal inputs, and VS Code integration via the Continue extension.

***

## 1. Recommended Qwen Variants for 8GB VRAM

### Text-Only Inference

**Qwen3-8B Q4_K_M** is the top recommendation for an 8GB GPU in 2026. Benchmarked specifically on the RTX 3070, Q4_K_M quantization uses approximately 5.06 GB for model weights plus a KV cache that grows linearly with context — totalling ~6.09 GB at 4K context, ~6.21 GB at 8K, ~6.46 GB at 16K, and ~6.96 GB at 32K. This means the model fits entirely in VRAM at all tested context sizes without any CPU offloading.[^1]

Qwen3-8B also dramatically outperforms its predecessor on benchmarks: MMLU-Pro score of 74 vs Qwen2.5-7B's 45.0, GPQA 59 vs 36.4, and MATH 90 vs 49.8. Both models share the same 131,072-token context window, but Qwen3-8B generates up to 32,768 output tokens vs 8,192 for Qwen2.5-7B.[^2][^3]

### Coding (VS Code / Continue)

**Qwen2.5-Coder-7B-Instruct** (Q4_K_M GGUF) is the community favourite for code autocomplete via the Continue extension on exactly this hardware config (8GB VRAM, 32GB RAM). It runs entirely in VRAM and was designed around Fill-in-the-Middle (FIM) tasks, making it ideal for VS Code completions. The Qwen2.5-Coder series goes up to 32B, but 7B is the sweet spot for 8GB VRAM.[^4]

### Multimodal (Vision+Language)

**Qwen2.5-VL-7B-Instruct** (GGUF) is the primary multimodal option supported by llama.cpp's `llama-mtmd-cli`. For better performance, **Qwen3-VL-8B** offers 15–60% faster decode speed and 20–40% lower time-to-first-token compared to Qwen2.5-VL-7B in head-to-head benchmarks. Note: multimodal models are heavier — use partial GPU offloading (see Section 5).[^5][^6][^7]

### MoE Bonus Option

**Qwen3-30B-A3B** is a Mixture-of-Experts model that only activates ~3B parameters per inference step, yet has 30B total parameters. With Q1 quantization it uses only ~5.84 GB VRAM, enabling surprisingly capable responses on 8GB hardware while heavily offloading to system RAM. Expect ~3–5 tokens/sec due to CPU offload overhead.[^8][^9][^10]

### Quick Reference Table

| Model | Type | VRAM (Q4_K_M) | Best Use Case |
|---|---|---|---|
| Qwen3-8B | Text | ~6.1 GB full GPU | General chat, reasoning, coding |
| Qwen2.5-Coder-7B | Code | ~4.8 GB full GPU | VS Code autocomplete / FIM |
| Qwen2.5-VL-7B-Instruct | Vision+Text | ~5.5 GB + mmproj | Image analysis (partial GPU) |
| Qwen3-VL-8B | Vision+Text | ~5.8 GB + mmproj | Better multimodal, faster |
| Qwen3-30B-A3B | MoE Text | ~5.8 GB (Q1) | Long-context with CPU hybrid |

***

## 2. Environment Setup

### Prerequisites

Install the following before proceeding:

- **CUDA Toolkit 12.x** — from [developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads)
- **Visual Studio 2022** with "Desktop development with C++" workload (includes CMake)[^11]
- **Git**, **Python 3.11+**, **pip**
- **huggingface_hub**: `pip install huggingface_hub`

Verify CUDA: `nvcc --version`

### Recommended Workspace Layout

Before downloading any weights, keep the project split by model type and family so future code and vision models do not all land in one flat folder:

```text
QwenFamBot/
  cache/
    huggingface/
  models/
    text/
      qwen3-8b/
        gguf/
        hf/
    code/
      qwen2.5-coder-7b/
        gguf/
    vision/
      qwen2.5-vl-7b/
        gguf/
        mmproj/
  runs/
    inference/
```

On Windows PowerShell, keep the Hugging Face cache inside the project for easier cleanup and portability:

```powershell
$env:HF_HOME = "$PWD\cache\huggingface"
```

For `llama.cpp` GPU binaries, a regular PowerShell session also needs the CUDA runtime DLLs on `PATH`. If `nvcc` is not recognized, or `llama-cli.exe` exits immediately with no output, prepend your installed CUDA `bin` folder before running inference:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;$env:PATH"
```

Replace `v12.5` with the CUDA version installed on your machine.

Use this naming pattern for later downloads:

- Text models: `./models/text/<model-name>/...`
- Coding models: `./models/code/<model-name>/...`
- Vision models: `./models/vision/<model-name>/...`

***

## 3. Downloading Model Weights

### Option A — Pre-quantized GGUF (Recommended — Skip Conversion)

The fastest path is downloading an already-quantized GGUF from Hugging Face. Official Qwen GGUFs exist on the Qwen organization's HF page:[^12]

```bash
# Install CLI tool
pip install huggingface_hub

# Optional: keep the HF cache local to this repo for the current PowerShell session
$env:HF_HOME = "$PWD\cache\huggingface"

# Download Qwen3-8B Q4_K_M (best for 8GB VRAM)
hf download Qwen/Qwen3-8B-GGUF qwen3-8b-q4_k_m.gguf --local-dir ./models/text/qwen3-8b/gguf

# Download Qwen3-8B Q8_0 (higher quality, overflows to RAM)
hf download Qwen/Qwen3-8B-GGUF qwen3-8b-q8_0.gguf --local-dir ./models/text/qwen3-8b/gguf

# Download bartowski's imatrix-quantized versions (higher quality quants)
hf download bartowski/Qwen_Qwen3-8B-GGUF Qwen_Qwen3-8B-Q4_K_M.gguf --local-dir ./models/text/qwen3-8b/gguf

# Rename bartowski's prefixed file so the rest of this guide uses one local filename convention
mv ./models/text/qwen3-8b/gguf/Qwen_Qwen3-8B-Q4_K_M.gguf ./models/text/qwen3-8b/gguf/Qwen3-8B-Q4_K_M.gguf

# Download Qwen2.5-Coder-7B for coding
hf download Qwen/Qwen2.5-Coder-7B-Instruct-GGUF \
  qwen2.5-coder-7b-instruct-q4_k_m.gguf --local-dir ./models/code/qwen2.5-coder-7b/gguf
```

For your first bare-inference test on Windows PowerShell, use this exact one-liner:

```powershell
$env:HF_HOME = "$PWD\cache\huggingface"
.\venv\Scripts\hf.exe download bartowski/Qwen_Qwen3-8B-GGUF Qwen_Qwen3-8B-Q4_K_M.gguf --local-dir .\models\text\qwen3-8b\gguf
Rename-Item .\models\text\qwen3-8b\gguf\Qwen_Qwen3-8B-Q4_K_M.gguf Qwen3-8B-Q4_K_M.gguf
```

If `hf` is available on your `PATH`, the equivalent command is:

```powershell
hf download bartowski/Qwen_Qwen3-8B-GGUF Qwen_Qwen3-8B-Q4_K_M.gguf --local-dir .\models\text\qwen3-8b\gguf
Rename-Item .\models\text\qwen3-8b\gguf\Qwen_Qwen3-8B-Q4_K_M.gguf Qwen3-8B-Q4_K_M.gguf
```

Bartowski's repo prefixes the downloaded filename with `Qwen_`. This guide assumes you rename it once to `Qwen3-8B-Q4_K_M.gguf` and use that local file name everywhere after download.

### Option B — Download Base Model + Convert Yourself

Use this path if you need a custom or fine-tuned model not already in GGUF format:[^13]

```bash
# Download the base HF model
hf download Qwen/Qwen3-8B --local-dir ./models/text/qwen3-8b/hf

# Install conversion dependencies
pip install transformers torch sentencepiece
```

***

## 4. Quantization Commands (GGUF / Q4 / Q8)

### Step 1 — Build llama.cpp with CUDA (Windows)

```powershell
# Clone and build with CUDA support
git clone https://github.com/ggml-org/llama.cpp .\llama.cpp
Set-Location .\llama.cpp

# Install Python deps for conversion scripts
pip install -r requirements.txt

# Build with CUDA GPU support
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j 8

# Return to the project root before running the rest of this guide
Set-Location ..
```

The key build flag is `-DGGML_CUDA=ON` — without it, everything runs on CPU only. On Windows, run this from the "x64 Native Tools Command Prompt for VS 2022" if CMake cannot find the compiler.[^14][^15][^16] From this point onward, the Windows examples in this guide assume your current directory is the project root (`QwenFamBot`), not `.\llama.cpp`.

### Step 2 — Convert HF Model to F16 GGUF

```powershell
# BF16 output (recommended — Qwen3 is trained in BF16)
python .\llama.cpp\convert_hf_to_gguf.py .\models\text\qwen3-8b\hf `
  --outtype bf16 `
  --outfile .\models\text\qwen3-8b\gguf\Qwen3-8B-BF16.gguf

# OR fp16
python .\llama.cpp\convert_hf_to_gguf.py .\models\text\qwen3-8b\hf `
  --outtype f16 `
  --outfile .\models\text\qwen3-8b\gguf\Qwen3-8B-F16.gguf
```

### Step 3 — Quantize to Target Format

```powershell
# Q4_K_M — Recommended for 8GB VRAM (best size/quality balance)
.\llama.cpp\build\bin\Release\llama-quantize.exe `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-BF16.gguf `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf `
  Q4_K_M

# Q8_0 — Higher quality, ~9GB (overflows into system RAM, slower)
.\llama.cpp\build\bin\Release\llama-quantize.exe `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-BF16.gguf `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-Q8_0.gguf `
  Q8_0

# Q5_K_M — Middle ground (~6.2GB, fits 8GB with modest context)
.\llama.cpp\build\bin\Release\llama-quantize.exe `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-BF16.gguf `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-Q5_K_M.gguf `
  Q5_K_M
```

### Optional — imatrix-Enhanced Quantization (Better Quality)

The importance matrix method uses a calibration dataset to reduce quantization error, especially useful for 4-bit:[^13]

```powershell
# Step 1: Compute importance matrix
.\llama.cpp\build\bin\Release\llama-imatrix.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-BF16.gguf `
  -f calibration-text.txt `
  --chunk 512 `
  -o .\models\text\qwen3-8b\gguf\Qwen3-8B-imatrix.dat `
  -ngl 80

# Step 2: Quantize with imatrix data
.\llama.cpp\build\bin\Release\llama-quantize.exe `
  --imatrix .\models\text\qwen3-8b\gguf\Qwen3-8B-imatrix.dat `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-BF16.gguf `
  .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M-imat.gguf `
  Q4_K_M
```

### Quantization Format Comparison

| Format | Size (8B) | VRAM Fit | Quality | Speed |
|---|---|---|---|---|
| F16 | ~16 GB | No (full CPU) | Best | Slowest |
| Q8_0 | ~8.5 GB | Partial (overflows) | Near-FP16 | Fast |
| Q6_K | ~6.6 GB | Borderline | Very high | Fast |
| Q5_K_M | ~6.2 GB | Yes (tight) | High | Fast |
| **Q4_K_M** | **~5.0 GB** | **Yes (comfortable)** | **Good** | **Fastest** |
| Q3_K_M | ~3.9 GB | Yes (spacious) | Moderate | Fastest |

***

## 5. Running Inference — llama.cpp

### Common Windows Path Mistakes

Keep your current directory at the project root (`QwenFamBot`) for the Windows commands in this section. The binary paths in this guide start with `.\llama.cpp\...`, while the model paths start with `.\models\...`, so they only line up correctly when you run them from the project root.

Two common failure modes are:

- `The term './build/bin/Release/llama-server.exe' is not recognized` — this happens when you run a `./build/...` command from the project root instead of from inside `.\llama.cpp`.
- `failed to open GGUF file ... No such file or directory` — this happens when you `cd` into `.\llama.cpp\build\bin\Release` and keep using a model path like `.\models\...`, which no longer points at your project root.

If you are unsure where you are, reset first:

```powershell
Set-Location "C:\Users\saqib\Documents\PythonProjects\QwenFamBot"
```

### 5.1 CLI Text Inference

Before running `llama-cli.exe` from a normal Windows PowerShell session, make sure the CUDA runtime DLLs are visible in that shell:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;$env:PATH"
```

This guide assumes you ran the rename step from Section 3, so the local model path below is `Qwen3-8B-Q4_K_M.gguf`.

```powershell
# Full GPU offload — Qwen3-8B Q4_K_M (all layers to GPU)
.\llama.cpp\build\bin\Release\llama-cli.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf `
  --jinja --color `
  -ngl 99 `
  -fa on `
  --temp 0.6 `
  --top-k 20 `
  --top-p 0.95 `
  --min-p 0 `
  --presence-penalty 1.5 `
  -c 32768 `
  -n 8192 `
  --no-context-shift
```

Key flags explained:[^17][^12]
- `-ngl 99` — offload all transformer layers to GPU (-1 also works)[^18]
- `-fa on` — Flash Attention, reduces VRAM usage and speeds up generation on this Windows build
- `-c 32768` — context window size (reduce to 8192 to save VRAM)
- `--jinja` — use the chat template embedded in the GGUF file
- `--no-context-shift` — stop at context limit instead of rotating (prevents quality degradation)
- `--presence-penalty 1.5` — prevents repetitive/endless generation in Qwen3[^17]

If you are running on a single GPU, you can omit `-sm row`. It is mainly useful for multi-GPU split behavior.

For a first smoke test on Windows, prefer a short one-shot prompt instead of interactive mode:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;$env:PATH"
.\llama.cpp\build\bin\Release\llama-cli.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf `
  -ngl 99 `
  -fa on `
  -n 32 `
  -p "Say hello in one sentence."
```

Expected output includes lines similar to:

- `ggml_cuda_init: found 1 CUDA devices`
- `Loading model...`
- a generated one-sentence response

If you see no output at all and PowerShell immediately returns to the prompt, jump to the troubleshooting note below.

### 5.1.1 Windows Troubleshooting — Silent Exit

If `llama-cli.exe --version` or a normal inference command returns immediately with no text, check the process exit code:

```powershell
.\llama.cpp\build\bin\Release\llama-cli.exe --version
$LASTEXITCODE
```

If the exit code is `-1073741515`, that is Windows error `0xC0000135`, which means a runtime DLL is missing from the current shell. For this setup, the missing dependency is typically the CUDA runtime because the shell does not include `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin` on `PATH`.

Fix it for the current session:

```powershell
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;$env:PATH"
```

Then retry:

```powershell
.\llama.cpp\build\bin\Release\llama-cli.exe --version
```

### 5.2 OpenAI-Compatible Server (Recommended for VS Code)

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

This is the recommended single-user Windows configuration for an RTX 3070 with 8GB VRAM. It intentionally keeps the server local-only, uses a smaller context window for more VRAM headroom, and avoids the older bare `-fa` syntax that fails on newer builds.

If you kept Bartowski's original filename instead of renaming it in Section 3, change only the model filename:

```powershell
.\llama.cpp\build\bin\Release\llama-server.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen_Qwen3-8B-Q4_K_M.gguf `
  --jinja `
  -ngl 99 `
  -fa on `
  -c 8192 `
  --parallel 1 `
  --host 127.0.0.1 `
  --port 8080
```

Keep the command above in the project root. If you `cd` into `.\llama.cpp\build\bin\Release`, the relative model path must be rewritten or the load will fail with "No such file or directory".

Once running, the server exposes:
- Web UI: `http://localhost:8080/`
- OpenAI-compatible API: `http://localhost:8080/v1/`[^17]

### 5.2.1 Streaming PowerShell Test

Run this in a second PowerShell window while `llama-server.exe` is already running. It uses the OpenAI-compatible endpoint with `stream = true` and prints tokens as they arrive.

Paste this as a real multi-line PowerShell block. If it gets collapsed into one long line, PowerShell will throw parser errors such as `Unexpected token 'messages'` because the hashtable entries and loop body are no longer separated correctly.

On Windows PowerShell 5.1, load `System.Net.Http` first and use `ReadAsStreamAsync().Result` instead of `ReadAsStream()`. The newer synchronous method is not consistently available there.

```powershell
Add-Type -AssemblyName System.Net.Http

$body = @{
  model = "qwen3-8b"
  messages = @(
    @{ role = "system"; content = "You are a helpful assistant." }
    @{ role = "user"; content = "Explain in 3 short bullet points what this local server is doing." }
  )
  max_tokens = 128
  temperature = 0.6
  stream = $true
} | ConvertTo-Json -Depth 5

$client = [System.Net.Http.HttpClient]::new()
$request = [System.Net.Http.HttpRequestMessage]::new(
  [System.Net.Http.HttpMethod]::Post,
  "http://127.0.0.1:8080/v1/chat/completions"
)
$request.Headers.Accept.ParseAdd("text/event-stream")
$request.Content = [System.Net.Http.StringContent]::new(
  $body,
  [System.Text.Encoding]::UTF8,
  "application/json"
)

$response = $client.Send($request, [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead)
$response.EnsureSuccessStatusCode()

$stream = $response.Content.ReadAsStreamAsync().Result
$reader = [System.IO.StreamReader]::new($stream)
while (-not $reader.EndOfStream) {
  $line = $reader.ReadLine()

  if ([string]::IsNullOrWhiteSpace($line) -or -not $line.StartsWith("data: ")) {
    continue
  }

  $data = $line.Substring(6)
  if ($data -eq "[DONE]") {
    break
  }

  $event = $data | ConvertFrom-Json
  $chunk = $event.choices[0].delta.content
  if ($chunk) {
    Write-Host -NoNewline $chunk
  }
}

Write-Host
$reader.Dispose()
$stream.Dispose()
$response.Dispose()
$request.Dispose()
$client.Dispose()
```

### 5.2.2 `curl.exe` Windows Test

If you want a third client option with no Python code, use `curl.exe` from PowerShell against the same OpenAI-compatible endpoint:

```powershell
$body = '{"model":"qwen3-8b","messages":[{"role":"system","content":"You are a helpful assistant."},{"role":"user","content":"Reply with one short sentence confirming this local API is working."}],"max_tokens":64,"temperature":0.6}'

curl.exe -s -X POST "http://127.0.0.1:8080/v1/chat/completions" `
  -H "Content-Type: application/json" `
  -d $body |
  ConvertFrom-Json |
  Select-Object -ExpandProperty choices |
  Select-Object -First 1 |
  ForEach-Object { $_.message.content }
```

### 5.3 Direct Download + Run (One-liner)

llama.cpp can stream a GGUF directly from Hugging Face Hub without separate download:[^19]

```powershell
.\llama.cpp\build\bin\Release\llama-cli.exe `
  -hf Qwen/Qwen3-8B-GGUF:Q4_K_M `
  --jinja --color -ngl 99 -fa on `
  --temp 0.6 --top-k 20 --top-p 0.95 `
  -c 8192
```

### 5.4 Partial GPU Offload for Larger Models

When a model is too large for full GPU loading, use partial offloading — overflow layers run on CPU/RAM:[^20][^18]

```powershell
# Q8_0 partial offload (~9GB model, 8GB VRAM → ~28 layers GPU, rest CPU)
.\llama.cpp\build\bin\Release\llama-server.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-Q8_0.gguf `
  -ngl 28 `
  -fa on `
  --threads 8 `
  -c 8192 `
  --port 8080
```

To calculate layers to offload: `available_vram_bytes / per_layer_size_bytes`. For Qwen3-8B Q4_K_M, all 36 layers fit in 8GB, so use `-ngl 99` or `-ngl -1`.[^18]

***

## 6. Running Inference — ONNX Runtime

ONNX Runtime via `onnxruntime-genai` is Microsoft's alternative inference stack. Benchmarks show it can be up to 2.62x faster than llama.cpp for prompt processing at larger batch sizes, and up to 3.47x faster in some configurations. For single-user local inference on 8GB VRAM, the difference is smaller, but ONNX Runtime handles multimodal models (Qwen2.5-VL) very cleanly through its Python API.[^21]

> **Limitation**: As of early 2026, exporting Qwen3 to ONNX via `optimum-cli` has compatibility issues. **ONNX Runtime GenAI is best for Qwen2.5 / Qwen2.5-VL** — for Qwen3, stick with llama.cpp/Ollama.[^22]

### 6.1 Install ONNX Runtime GenAI

```bash
# CUDA 12.x (RTX 3070 uses CUDA 12)
pip install onnxruntime-genai-cuda

# Also install nightly for Qwen2.5-VL multimodal support
pip install -i https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/ORT-Nightly/pypi/simple/ \
  --pre onnxruntime-genai-cuda

pip install numpy==1.26.4  # Must be < 2.0.0
pip install transformers pillow torch==2.7.0
```


### 6.2 Export Qwen2.5-7B to ONNX

```bash
# CLI export via Hugging Face Optimum
pip install optimum[exporters]

# Export for text generation
optimum-cli export onnx \
  --model Qwen/Qwen2.5-7B-Instruct \
  --task text-generation-with-past \
  --device cuda \
  --dtype fp16 \
  --optimize O4 \
  ./qwen2.5-7b-onnx/
```


For **Qwen2.5-VL multimodal**, use the `onnxruntime_genai` builder:[^23]

```python
from onnxruntime_genai.models.builder import build_model

build_model(
    model_name="Qwen/Qwen2.5-VL-7B-Instruct",
    input_path="./pytorch",        # HF downloaded model directory
    output_path="./onnx-cuda",
    precision="fp16",              # fp16 recommended for RTX 3070
    execution_provider="cuda",
    cache_dir="./cache"
)
```

### 6.3 ONNX Text Inference with Streaming

```python
import onnxruntime_genai as og

model = og.Model("./qwen2.5-7b-onnx")
tokenizer = og.Tokenizer(model)
tokenizer_stream = tokenizer.create_stream()

prompt = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nExplain transformers in 3 sentences.<|im_end|>\n<|im_start|>assistant\n"
input_tokens = tokenizer.encode(prompt)

params = og.GeneratorParams(model)
params.set_search_options(
    max_length=2048,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.1
)
params.input_ids = input_tokens

generator = og.Generator(model, params)

print("Response:", end=" ", flush=True)
while not generator.is_done():
    generator.generate_next_token()
    new_token = generator.get_next_tokens()
    print(tokenizer_stream.decode(new_token), end="", flush=True)
print()
del generator
```


### 6.4 ONNX Runtime vs llama.cpp — Decision Matrix

| Criterion | llama.cpp (GGUF) | ONNX Runtime GenAI |
|---|---|---|
| Qwen3 support | ✅ Full (native) | ⚠️ Limited (export issues) |
| Qwen2.5-VL support | ✅ Via llama-mtmd-cli | ✅ Via onnxruntime-genai |
| Setup complexity | Medium | Higher |
| Single-user speed | Fast | Comparable / faster at batch[^21] |
| Python API | llama-cpp-python | onnxruntime-genai |
| OpenAI-compatible server | ✅ Built-in | ❌ Needs extra wrapper |
| VS Code integration | ✅ Easy via Ollama/llama-server | ❌ Manual |
| Memory control | Fine-grained (-ngl) | Less granular |
| Multimodal | ✅ Qwen2.5-VL, Qwen3-VL | ✅ Qwen2.5-VL |

**Recommendation**: Use **llama.cpp** for Qwen3 (text), **ONNX Runtime GenAI** for Qwen2.5-VL (multimodal/vision) if you need cleaner Python API integration.

***

## 7. Python Inference with llama-cpp-python

### 7.1 Install with CUDA on Windows

Open **PowerShell** (not Command Prompt):[^24]

```powershell
# Set CMake args for CUDA build
$env:CMAKE_ARGS = "-DGGML_CUDA=on"
$env:FORCE_CMAKE = "1"

# Install with GPU support
pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir
```

### 7.2 Basic Text Inference

```python
from llama_cpp import Llama

llm = Llama(
  model_path="./models/text/qwen3-8b/gguf/Qwen3-8B-Q4_K_M.gguf",
    n_gpu_layers=-1,          # Offload ALL layers to GPU
    n_ctx=16384,              # Context window
    n_batch=512,              # Batch size for prompt processing
    flash_attn=True,          # Enable Flash Attention
    verbose=False
)

response = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user",   "content": "Write a Python function to reverse a linked list."}
    ],
    max_tokens=1024,
    temperature=0.6,
    top_p=0.95,
    repeat_penalty=1.1
)
print(response['choices']['message']['content'])
```


### 7.3 Streaming Output

Streaming emits tokens as they are generated rather than waiting for the full response:[^25]

```python
from llama_cpp import Llama

llm = Llama(
  model_path="./models/text/qwen3-8b/gguf/Qwen3-8B-Q4_K_M.gguf",
    n_gpu_layers=-1,
    n_ctx=8192,
    flash_attn=True,
    verbose=False
)

stream = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": "Explain the difference between REST and GraphQL."}
    ],
    max_tokens=2048,
    temperature=0.7,
    stream=True   # ← Enable streaming
)

print("Response: ", end="", flush=True)
for chunk in stream:
    delta = chunk['choices']['delta']
    if 'content' in delta:
        print(delta['content'], end="", flush=True)
print()
```

### 7.4 Minimal Python OpenAI Client Test

If the server from Section 5.2 is already running, this is the smallest Python smoke test for the OpenAI-compatible API.

Install the client library first if needed:

```powershell
pip install openai
```

```python
from openai import OpenAI

client = OpenAI(
  base_url="http://127.0.0.1:8080/v1",
  api_key="not-needed"
)

response = client.chat.completions.create(
  model="qwen3-8b",
  messages=[
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Give me a one-paragraph summary of what this local endpoint is doing."}
  ],
  max_tokens=128,
  temperature=0.6,
)

print(response.choices[0].message.content)
```

### 7.5 Streaming via llama-server + OpenAI Python SDK

If the server is running (Section 5.2), any OpenAI-compatible client works:[^26]

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8080/v1",
    api_key="not-needed"
)

stream = client.chat.completions.create(
    model="qwen3-8b",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user",   "content": "Explain async/await in Python."}
    ],
    max_tokens=1024,
    temperature=0.6,
    stream=True
)

for chunk in stream:
    content = chunk.choices.delta.content
    if content:
        print(content, end="", flush=True)
print()
```

### 7.6 Minimal FastAPI Wrapper for a Chat App

Once `llama-server.exe` is working locally, the next step toward a real application is to put a very small FastAPI layer in front of it. This does not replace `llama-server`; it gives you a stable app endpoint where you can later add conversation history, authentication, rate limits, logging, and your own prompt rules without changing the inference server itself.

Keep `llama-server.exe` running on `http://127.0.0.1:8080` and install the wrapper dependencies:

```powershell
pip install fastapi uvicorn httpx
```

Create `app.py` in the project root:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import httpx

LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"

app = FastAPI(title="QwenFamBot")


class ChatRequest(BaseModel):
  message: str
  system_prompt: str = "You are a helpful assistant."
  max_tokens: int = 256
  temperature: float = 0.6


class ChatResponse(BaseModel):
  reply: str


@app.get("/health")
async def health() -> dict:
  return {
    "status": "ok",
    "llama_server": "http://127.0.0.1:8080/v1"
  }


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
  payload = {
    "model": "qwen3-8b",
    "messages": [
      {"role": "system", "content": request.system_prompt},
      {"role": "user", "content": request.message},
    ],
    "max_tokens": request.max_tokens,
    "temperature": request.temperature,
  }

  try:
    async with httpx.AsyncClient(timeout=120.0) as client:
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
```

Run the wrapper:

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Test it from a second PowerShell window:

```powershell
$body = @{
  message = "Give me a short summary of what this FastAPI wrapper is doing."
} | ConvertTo-Json

Invoke-RestMethod `
  -Uri "http://127.0.0.1:8000/chat" `
  -Method Post `
  -ContentType "application/json" `
  -Body $body
```

Expected response shape:

```json
{
  "reply": "..."
}
```

Why start this way:

- `llama-server` stays focused on model serving and GPU inference.
- FastAPI becomes your app boundary for future frontend or mobile clients.
- You can later add chat history, user sessions, and streaming without changing the model runtime command.

***

## 8. Multimodal Inference (Vision + Text)

### 8.1 llama.cpp — llama-mtmd-cli

llama.cpp supports Qwen2.5-VL and Qwen2-VL natively through the `libmtmd` library and `llama-mtmd-cli` binary. Both the main LLM GGUF and a separate multimodal projector (`mmproj`) file are needed.[^27][^7]

#### Download the Models

```bash
# Download LLM weights (Q4_K_M for 8GB VRAM)
hf download Mungert/Qwen2.5-VL-7B-Instruct-GGUF \
  Qwen2.5-VL-7B-Instruct-q4_k_m.gguf \
  --local-dir ./models

# Download vision projector (keep in F16 for best quality)
hf download Mungert/Qwen2.5-VL-7B-Instruct-GGUF \
  Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf \
  --local-dir ./models
```


#### Run Image Inference

```bash
# Single image
./build/bin/Release/llama-mtmd-cli.exe \
  -m ./models/vision/qwen2.5-vl-7b/gguf/Qwen2.5-VL-7B-Instruct-q4_k_m.gguf \
  --mmproj ./models/vision/qwen2.5-vl-7b/mmproj/Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf \
  -p "Describe what you see in this image in detail." \
  --image ./photo.jpg \
  -ngl 28 \
  -c 8192 \
  --temp 0.7
```

> **VRAM Note**: For multimodal, use `-ngl 28` (partial offload) instead of `-ngl 99` to avoid OOM. The mmproj file also loads into VRAM. Monitor with `nvidia-smi`.[^28]

#### Interactive Chat with Images

```bash
./build/bin/Release/llama-mtmd-cli.exe \
  -m ./models/vision/qwen2.5-vl-7b/gguf/Qwen2.5-VL-7B-Instruct-q4_k_m.gguf \
  --mmproj ./models/vision/qwen2.5-vl-7b/mmproj/Qwen2.5-VL-7B-Instruct-mmproj-f16.gguf \
  -ngl 28 \
  -c 8192 \
  --color \
  --jinja
# Interactive mode: type your prompt, then enter image path when prompted
```

### 8.2 ONNX Runtime GenAI — Multimodal (Qwen2.5-VL)

```python
import onnxruntime_genai as og

# Load the exported ONNX model (see Section 6.2 for export)
config = og.Config("./qwen2.5-vl-7b-instruct/onnx-cuda")
config.clear_providers()
config.append_provider("cuda")   # Use RTX 3070 GPU
model = og.Model(config)

processor = model.create_multimodal_processor()
tokenizer = og.Tokenizer(model)

# Load one or more images
images = og.Images.open("screenshot.png")

# Text prompt
prompt = "What code is visible in this screenshot? Explain what it does."

# Process inputs
inputs = processor(prompt, images=images)

params = og.GeneratorParams(model)
params.set_search_options(
    max_length=2048,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.1
)

generator = og.Generator(model, params)
generator.set_inputs(inputs)

print("Response:", end=" ", flush=True)
while not generator.is_done():
    generator.generate_next_token()
    new_token = generator.get_next_tokens()
    print(tokenizer.decode(new_token), end="", flush=True)
print()
del generator
```


### 8.3 HuggingFace Transformers — Qwen2.5-VL Python

For direct HF inference without GGUF (uses BF16, needs ~16GB VRAM or CPU offload):

```python
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

model = Qwen2VLForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-VL-7B-Instruct",
    torch_dtype=torch.float16,
    device_map="auto"             # Splits across GPU+CPU automatically
)
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")

messages = [{
    "role": "user",
    "content": [
        {"type": "image", "image": "file:///path/to/image.jpg"},
        {"type": "text",  "text": "Describe the main content of this image."}
    ]
}]

text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
image_inputs, video_inputs = process_vision_info(messages)
inputs = processor(text=[text], images=image_inputs, return_tensors="pt").to("cuda")

generated_ids = model.generate(**inputs, max_new_tokens=512)
output = processor.batch_decode(
    [out[len(inp):] for inp, out in zip(inputs.input_ids, generated_ids)],
    skip_special_tokens=True
)
print(output)
```


***

## 9. Memory & VRAM Tuning for 8GB GPU

### GPU Layer Offloading

The `-ngl` (n_gpu_layers) flag is the primary VRAM control knob in llama.cpp:[^18]

```bash
-ngl -1     # Offload ALL layers to GPU (equivalent to -ngl 999)
-ngl 99     # Same effect — caps at actual layer count
-ngl 28     # Offload 28 of 36 layers, rest runs on CPU/RAM
-ngl 0      # CPU only
```

For Qwen3-8B Q4_K_M, all 36 layers fit in 8GB — use `-ngl -1` or `-ngl 99`.[^1][^18]

### Flash Attention

Add `-fa on` to significantly reduce KV cache memory usage. Especially important when running larger context windows. On newer Windows builds of `llama.cpp`, the flag now expects an explicit value instead of bare `-fa`.[^29]

```powershell
.\llama.cpp\build\bin\Release\llama-server.exe -m .\model.gguf -ngl 99 -fa on -c 32768
```

### Context Size vs VRAM

KV cache grows linearly with context. On the RTX 3070:[^1]
- 4K context → ~6.09 GB total
- 8K context → ~6.21 GB total
- 16K context → ~6.46 GB total
- 32K context → ~6.96 GB total

Keep context at 8192–16384 for comfortable operation. Drop to 4096 if running other GPU processes.

### Windows Virtual Memory (Page File)

For models that partially overflow VRAM into system RAM, increase the Windows page file:[^30]

1. Search **"Adjust the appearance and performance of Windows"**
2. Click **Advanced → Change** under Virtual Memory
3. Uncheck "Automatically manage paging file size"
4. Set custom size: **Initial 16384 MB, Maximum 32768 MB** on your SSD
5. Restart

With 32GB physical RAM, models up to ~38–40 GB GGUF size can run with partial GPU offload and spillover into page file (slowly).[^20][^30]

### Other Flags

```bash
--no-mmap       # Prevents OS from caching model file in RAM (reduces RSS memory bloat)
--mlock         # Locks model into RAM (prevents swapping, needs admin rights)
-b 512          # Batch size — reduce to 256 if OOM during prompt processing
```

***

## 10. VS Code Integration (Continue Extension + Ollama)

For the smoothest VS Code integration, use **Ollama** as the serving backend — it handles model management automatically and integrates natively with the **Continue** extension.[^31][^32]

### 10.1 Install Ollama

Download from [ollama.com](https://ollama.com) and install. Ollama automatically detects and uses the RTX 3070 via CUDA.[^33]

```bash
# Pull and run Qwen3-8B instantly
ollama pull qwen3:8b
ollama run qwen3:8b

# Pull Qwen2.5-Coder-7B for coding tasks
ollama pull qwen2.5-coder:7b

# Pull Qwen2.5-VL for multimodal
ollama pull qwen2.5vl:7b
```


Ollama exposes an OpenAI-compatible endpoint at `http://localhost:11434`.

### 10.2 Install and Configure Continue Extension

1. In VS Code, open Extensions (`Ctrl+Shift+X`) and search **"Continue"**
2. Install the official **Continue** extension by `continue.dev`[^34]
3. Open the Continue config: `Ctrl+Shift+P` → "Continue: Open Config"[^31]

### 10.3 Configure `config.json`

Edit the config file (typically `C:\Users\<you>\.continue\config.json`):[^32]

```json
{
  "models": [
    {
      "title": "Qwen3-8B (Local)",
      "provider": "ollama",
      "model": "qwen3:8b",
      "apiBase": "http://localhost:11434"
    },
    {
      "title": "Qwen3-8B via llama-server",
      "provider": "openai",
      "model": "qwen3-8b",
      "apiBase": "http://localhost:8080/v1",
      "apiKey": "not-needed"
    }
  ],
  "tabAutocompleteModel": {
    "title": "Qwen2.5-Coder Autocomplete",
    "provider": "ollama",
    "model": "qwen2.5-coder:7b"
  },
  "contextProviders": [
    {"name": "diff"},
    {"name": "open"},
    {"name": "codebase"}
  ]
}
```

If you want the smallest possible Continue setup that talks only to your local `llama-server`, this is the minimal snippet to add under `models`:

```json
{
  "title": "Qwen3-8B via llama-server",
  "provider": "openai",
  "model": "qwen3-8b",
  "apiBase": "http://127.0.0.1:8080/v1",
  "apiKey": "not-needed"
}
```

Why this works:

- `provider: "openai"` tells Continue to use its OpenAI-compatible client.
- `apiBase` points at your local `llama-server` endpoint instead of a cloud API.
- `apiKey: "not-needed"` satisfies clients that expect a key field even though your local server does not require authentication.
- `model: "qwen3-8b"` is the name Continue will send in requests; this local server setup accepts it even though the loaded GGUF file may have a longer filename on disk.


This gives you:
- **Chat panel** (sidebar): Full Qwen3-8B for Q&A, code review, refactoring
- **Tab autocomplete**: Qwen2.5-Coder-7B for FIM inline completions

> **Note on GitHub Copilot coexistence**: Continue and GitHub Copilot can run side-by-side. Continue uses `Tab` for autocomplete by default; Copilot uses `Alt+\`. You can configure keybindings in VS Code settings to avoid conflicts.

***

## 11. Streaming with HuggingFace Transformers

For native HF streaming (text-only, on 8GB GPU with quantization):

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer
import torch

model_name = "Qwen/Qwen3-8B"

# Load in 4-bit quantization via bitsandbytes (stays in ~5GB VRAM)
from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16
)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
streamer = TextStreamer(tokenizer, skip_special_tokens=True)

messages = [
    {"role": "system", "content": "You are a helpful AI assistant."},
    {"role": "user",   "content": "Write a FastAPI endpoint for JWT authentication."}
]

text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer([text], return_tensors="pt").to("cuda")

# Streaming generation — tokens print as they generate
model.generate(
    **inputs,
    max_new_tokens=1024,
    temperature=0.6,
    top_p=0.95,
    do_sample=True,
    streamer=streamer   # ← Real-time streaming
)
```


Install bitsandbytes: `pip install bitsandbytes`

***

## 12. Quick-Start Cheatsheet

```powershell
# ── SETUP ──────────────────────────────────────────────────────
git clone https://github.com/ggml-org/llama.cpp .\llama.cpp
Set-Location .\llama.cpp
pip install -r requirements.txt
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j 8
Set-Location ..

# ── DOWNLOAD MODEL ─────────────────────────────────────────────
pip install huggingface_hub
hf download bartowski/Qwen_Qwen3-8B-GGUF Qwen_Qwen3-8B-Q4_K_M.gguf --local-dir .\models\text\qwen3-8b\gguf
Rename-Item .\models\text\qwen3-8b\gguf\Qwen_Qwen3-8B-Q4_K_M.gguf Qwen3-8B-Q4_K_M.gguf

# ── RUN CHAT (CLI) ─────────────────────────────────────────────
$env:PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.5\bin;$env:PATH"
.\llama.cpp\build\bin\Release\llama-cli.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf `
  --jinja --color -ngl 99 -fa on --temp 0.6 --top-k 20 --top-p 0.95 -c 8192

# ── RUN SERVER (OpenAI API) ────────────────────────────────────
.\llama.cpp\build\bin\Release\llama-server.exe `
  -m .\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf `
  --jinja -ngl 99 -fa on -c 8192 --parallel 1 --host 127.0.0.1 --port 8080

# ── OLLAMA (Easiest) ────────────────────────────────────────────
ollama pull qwen3:8b
ollama run qwen3:8b

# ── VSCODE CONTINUE ────────────────────────────────────────────
# Install Continue extension → configure config.json → point to localhost:11434 or :8080
```

---

## References

1. [Best Local LLMs for 8GB VRAM: Real Hardware Benchmarks (2026)](https://localllm.in/blog/best-local-llms-8gb-vram-2025) - After benchmarking five models on an RTX 3070 with llama.cpp, the verdict is clear: Qwen3.5-9B (Q4_K...

2. [Qwen 3 8B vs Qwen 2.5 7B: Key Differences Explained](https://blogs.novita.ai/qwen-3-and-qwen-2-5/) - Hardware: Qwen 3 8B requires slightly more VRAM for inference (17.89GB) and fine-tuning (105.25GB) c...

3. [Qwen2.5 7B Instruct vs Qwen3 VL 8B Instruct Comparison](https://llm-stats.com/models/compare/qwen-2.5-7b-instruct-vs-qwen3-vl-8b-instruct) - Qwen2.5 7B Instruct outperforms in 0 benchmarks, while Qwen3 VL 8B Instruct is better at 3 benchmark...

4. [What is the best code auto complete model for 8 Gb VRAM + 32 Gb RAM?](https://www.reddit.com/r/LocalLLaMA/comments/1o3b4e0/what_is_the_best_code_auto_complete_model_for_8/) - What is the best code auto complete model for 8 Gb VRAM + 32 Gb RAM?

5. [Mungert/Qwen2.5-VL-7B-Instruct-GGUF](https://huggingface.co/Mungert/Qwen2.5-VL-7B-Instruct-GGUF) - We’re on a journey to advance and democratize artificial intelligence through open source and open s...

6. [[Experiment] Qwen3-VL-8B VS Qwen2.5-VL-7B test results](https://www.reddit.com/r/LocalLLaMA/comments/1o9xf4q/experiment_qwen3vl8b_vs_qwen25vl7b_test_results/) - [Experiment] Qwen3-VL-8B VS Qwen2.5-VL-7B test results

7. [Multimodal Models - llama.cpp - Mintlify](https://www.mintlify.com/ggml-org/llama.cpp/inference/multimodal) - Currently supported modalities: Images: Vision models like Gemma 3, SmolVLM, Qwen2-VL, Pixtral; Audi...

8. [Qwen LLM: All Versions & Hardware Requirements](https://www.hardware-corner.net/llm-database/Qwen/) - In 2025, the Qwen3 series debuted with models from 0.6B to 235B, including highly efficient MoE vari...

9. [Qwen 3 Performance: Quick Benchmarks Across Different Setups](https://www.reddit.com/r/LocalLLaMA/comments/1kdsp4z/qwen_3_performance_quick_benchmarks_across/) - One user with a 12GB VRAM card reported around 12 tokens per second at Q6 , and someone else with an...

10. [I have an RTX 3070 with 8GB VRAM and for me Qwen3:30B-A3B is ...](https://news.ycombinator.com/item?id=44135367) - Qwen3:30B-A3B Q1 with a 1k Q4 context uses 5.84GB of vram. Guidelines | FAQ | Lists | API | Security...

11. [How to build llama.cpp on Windows with NVIDIA GPU?](https://blog.gopenai.com/how-to-build-llama-cpp-on-windows-with-nvidia-gpu-226a28069a76) - If you have RTX 3090/4090 GPU on your Windows machine, and you want to build llama.cpp to serve your...

12. [Qwen/Qwen3-8B-GGUF - Hugging Face](https://huggingface.co/Qwen/Qwen3-8B-GGUF) - Qwen3 is the latest generation of large language models in Qwen series, offering a comprehensive sui...

13. [llama.cpp¶](https://qwen.readthedocs.io/en/latest/quantization/llama.cpp.html)

14. [llama.cpp/docs/build.md at master · ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) - LLM inference in C/C++. Contribute to ggml-org/llama.cpp development by creating an account on GitHu...

15. [Complete Llama.cpp Build Guide 2025 (Windows + GPU Acceleration) #LlamaCpp #CUDA](https://www.youtube.com/watch?v=L4yNhSX2ihs) - Build Llama.cpp from source the right way. With a focus on understanding and comprehension, this ste...

16. [llama.cpp didn’t use GPU to accelerate inference for gguf file. · Issue #12614 · ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/issues/12614) - Greetings, everyone. I have build the llama.cpp project using following command: cmake -B build -DGG...

17. [llama.cpp - Qwen - Read the Docs](https://qwen.readthedocs.io/en/latest/run_locally/llama.cpp.html) - In this guide, we will show how to “use” llama.cpp to run models on your local machine, in particula...

18. [llama.cpp n_gpu_layers Explained: What -1, 0, and 99 Actually Do](https://bmdpat.com/blog/llama-cpp-n-gpu-layers-explained-2026) - The --n-gpu-layers flag (or -ngl for short) tells llama.cpp how many of those layers to move from sy...

19. [GGUF usage with llama.cpp - Hugging Face](https://huggingface.co/docs/hub/en/gguf-llamacpp) - We’re on a journey to advance and democratize artificial intelligence through open source and open s...

20. [LLMs & Their Size In VRAM Explained - TechTactician.com](https://techtactician.com/llm-gpu-vram-requirements-explained/) - To run an open-source LLM locally on your GPU efficiently, you'll need to fit all of the data it nee...

21. [Accelerating Phi-2, CodeLlama, Gemma and other Gen AI ...](https://onnxruntime.ai/blogs/accelerating-phi-2) - Improvements with ONNX Runtime for inferencing popular Gen AI models

22. [please share how export qwen3 to onnx foramt, many thanks!](https://huggingface.co/onnx-community/Qwen3-1.7B-ONNX/discussions/1) - When I try to export qwen3 4B to onnx format by optimum lib, it reports the following error : ValueE...

23. [Qwen Vision Models - ONNX Runtime GenAI - Mintlify](https://mintlify.wiki/microsoft/onnxruntime-genai/multimodal/qwen-vision) - Use Qwen's advanced vision-language models with ONNX Runtime GenAI

24. [How to make it work with CUDA-support? · abetlen llama-cpp-python](https://github.com/abetlen/llama-cpp-python/discussions/1691) - I have setup llama-server successfully so that it consumes my RTX 4000 via CUDA (v 11), both via doc...

25. [Example with `stream = True`? · abetlen llama-cpp-python](https://github.com/abetlen/llama-cpp-python/discussions/319) - Hi, is there an example on how to use Llama.create_completion with stream = True? (In general, I thi...

26. [Streaming output using OpenAI Python library with llama.cpp HTTP Server ...](https://github.com/ggml-org/llama.cpp/discussions/6264) - Hi, I'm using the OpenAI Python library with the llama.cpp HTTP Server and Jupyter Notebook. I'm try...

27. [server: Bring back multimodal support · Issue #8010 · ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp/issues/8010) - Multimodal has been removed since #5882 Current llama.cpp multimodal roadmap (update 9th april 2025)...

28. [Efficient inference using llama-mtmd-cli for high resolution images ...](https://github.com/ggml-org/llama.cpp/issues/17801) - Results showing reduced VRAM usage while maintaining the performance metrics. All these numbers were...

29. [Deploying Qwen2.5-Coder with Llama.cpp and UV - Blog](https://paiml.com/blog/2024-12-01-deploying-qwen-with-llamacpp/) - Deploying Qwen2.5-Coder with Llama.cpp and UV

30. [How to Run LLMs Larger than RAM - Ryan A. Gibson](https://ryanagibson.com/posts/run-llms-larger-than-ram/) - A short experiment on running larger LLMs on low-end consumer hardware, with comments on performance...

31. [Building a Fully Offline AI-Assisted Code Editor with Ollama, Qwen ...](https://logus.graphics/blog/offline-ai-coding-with-ollama-qwen-continue/) - A complete guide to setting up a privacy-focused, offline AI coding assistant using Ollama, Qwen-Cod...

32. [Setting Up Continue.dev with Ollama for Local LLMs in VSCode](https://www.danielkliewer.com/blog/2024-12-19-continue.dev-ollama) - Complete setup guide for connecting Continue.dev extension with Ollama to run local large language m...

33. [How to Set Up and Run Qwen3 Locally With Ollama - DataCamp](https://www.datacamp.com/tutorial/qwen3-ollama) - In this tutorial, I'll explain step-by-step how to run Qwen3 locally using Ollama. We'll also build ...

34. [Large Language Models (LLMs)](https://krupeshanadkat.com/setup-ai-code-completions-in-vs-code-using-ollama/) - Learn how to set up AI-powered code completions in VS Code using Ollama. Follow this guide to boost ...

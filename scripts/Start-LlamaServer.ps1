[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$ModelPath = '.\models\text\qwen3-8b\gguf\Qwen3-8B-Q4_K_M.gguf',
    [string]$BindHost = '127.0.0.1',
    [int]$Port = 8080,
    [int]$ContextSize = 8192,
    [int]$Parallel = 1,
    [int]$GpuLayers = 99,
    [string]$FlashAttention = 'on'
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$binaryPath = Join-Path $repoRoot 'llama.cpp\build\bin\Release\llama-server.exe'
$resolvedModelPath = Join-Path $repoRoot $ModelPath
$fallbackModelPath = Join-Path $repoRoot '.\models\text\qwen3-8b\gguf\Qwen_Qwen3-8B-Q4_K_M.gguf'

if (-not (Test-Path $binaryPath)) {
    throw "Could not find llama-server.exe at '$binaryPath'. Run .\scripts\Setup-LlamaCpp.ps1 first."
}

if (-not (Test-Path $resolvedModelPath)) {
    if (Test-Path $fallbackModelPath) {
        $resolvedModelPath = $fallbackModelPath
    }
    else {
        throw "Could not find the model file at '$resolvedModelPath'. Run .\scripts\Download-Qwen3Model.ps1 first or pass -ModelPath explicitly."
    }
}

$arguments = @(
    '-m', $resolvedModelPath,
    '--jinja',
    '-ngl', $GpuLayers,
    '-fa', $FlashAttention,
    '-c', $ContextSize,
    '--parallel', $Parallel,
    '--host', $BindHost,
    '--port', $Port
)

if ($PSCmdlet.ShouldProcess($binaryPath, "Start llama-server on $BindHost`:$Port")) {
    Push-Location $repoRoot
    try {
        & $binaryPath @arguments
    }
    finally {
        Pop-Location
    }
}
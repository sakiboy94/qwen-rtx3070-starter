[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$RepositoryUrl = 'https://github.com/ggml-org/llama.cpp',
    [string]$Destination = 'llama.cpp',
    [switch]$SkipPythonRequirements
)

$ErrorActionPreference = 'Stop'

function Get-PythonExecutable {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RepoRoot
    )

    $venvPython = Join-Path $RepoRoot 'venv\Scripts\python.exe'
    if (Test-Path $venvPython) {
        return $venvPython
    }

    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        throw 'Python was not found. Install Python 3.11+ or create the repo venv first.'
    }

    return $pythonCommand.Source
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$destinationPath = Join-Path $repoRoot $Destination
$pythonExe = Get-PythonExecutable -RepoRoot $repoRoot

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw 'git was not found on PATH.'
}

if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) {
    throw 'cmake was not found on PATH.'
}

if (-not (Test-Path $destinationPath)) {
    if ($PSCmdlet.ShouldProcess($destinationPath, 'Clone llama.cpp repository')) {
        & git clone $RepositoryUrl $destinationPath
    }
}

if (-not (Test-Path (Join-Path $destinationPath '.git'))) {
    throw "Expected a git repository at '$destinationPath'."
}

if (-not $SkipPythonRequirements) {
    if ($PSCmdlet.ShouldProcess((Join-Path $destinationPath 'requirements.txt'), 'Install llama.cpp Python requirements')) {
        & $pythonExe -m pip install -r (Join-Path $destinationPath 'requirements.txt')
    }
}

Push-Location $destinationPath
try {
    if ($PSCmdlet.ShouldProcess($destinationPath, 'Configure llama.cpp CMake build')) {
        & cmake -B build -DGGML_CUDA=ON
    }

    if ($PSCmdlet.ShouldProcess($destinationPath, 'Build llama.cpp Release binaries')) {
        & cmake --build build --config Release -j 8
    }
}
finally {
    Pop-Location
}

Write-Host "llama.cpp is ready at $destinationPath"
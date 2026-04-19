[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$RepoId = 'bartowski/Qwen_Qwen3-8B-GGUF',
    [string]$RemoteFile = 'Qwen_Qwen3-8B-Q4_K_M.gguf',
    [string]$LocalFile = 'Qwen3-8B-Q4_K_M.gguf'
)

$ErrorActionPreference = 'Stop'

function Get-HfCommand {
    param(
        [Parameter(Mandatory = $true)]
        [string]$RepoRoot
    )

    $venvHf = Join-Path $RepoRoot 'venv\Scripts\hf.exe'
    if (Test-Path $venvHf) {
        return $venvHf
    }

    $hfCommand = Get-Command hf -ErrorAction SilentlyContinue
    if ($null -ne $hfCommand) {
        return $hfCommand.Source
    }

    throw 'Could not find hf.exe. Install requirements.txt into the repo venv or add hf to PATH.'
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$targetDir = Join-Path $repoRoot 'models\text\qwen3-8b\gguf'
$cacheDir = Join-Path $repoRoot 'cache\huggingface'
$downloadedPath = Join-Path $targetDir $RemoteFile
$localPath = Join-Path $targetDir $LocalFile
$hfCommand = Get-HfCommand -RepoRoot $repoRoot

New-Item -ItemType Directory -Force -Path $targetDir | Out-Null
New-Item -ItemType Directory -Force -Path $cacheDir | Out-Null

$env:HF_HOME = $cacheDir

if ($PSCmdlet.ShouldProcess($targetDir, "Download $RemoteFile from $RepoId")) {
    & $hfCommand download $RepoId $RemoteFile --local-dir $targetDir
}

if ($downloadedPath -ne $localPath -and (Test-Path $downloadedPath)) {
    if (-not (Test-Path $localPath)) {
        if ($PSCmdlet.ShouldProcess($downloadedPath, "Rename model to $LocalFile")) {
            Rename-Item -Path $downloadedPath -NewName $LocalFile
        }
    }
    else {
        Write-Warning "Both '$downloadedPath' and '$localPath' exist. Leaving both files in place."
    }
}

Write-Host "Model directory: $targetDir"
Write-Host "Expected local model path: $localPath"
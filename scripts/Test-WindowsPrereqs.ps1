[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'

function Get-CommandPath {
    param(
        [Parameter(Mandatory = $true)]
        [string]$Name
    )

    $command = Get-Command $Name -ErrorAction SilentlyContinue
    if ($null -eq $command) {
        return $null
    }

    return $command.Source
}

$repoRoot = Split-Path -Parent $PSScriptRoot
$vswherePath = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
$cudaRoot = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA'
$cudaBins = @()

if (Test-Path $cudaRoot) {
    $cudaBins = Get-ChildItem $cudaRoot -Directory | ForEach-Object {
        Join-Path $_.FullName 'bin'
    }
}

$pythonPath = Get-CommandPath -Name 'python'
$gitPath = Get-CommandPath -Name 'git'
$cmakePath = Get-CommandPath -Name 'cmake'
$nvccPath = Get-CommandPath -Name 'nvcc'

$report = @(
    [pscustomobject]@{ Name = 'git'; Found = [bool]$gitPath; Details = $gitPath },
    [pscustomobject]@{ Name = 'python'; Found = [bool]$pythonPath; Details = $pythonPath },
    [pscustomobject]@{ Name = 'cmake'; Found = [bool]$cmakePath; Details = $cmakePath },
    [pscustomobject]@{ Name = 'nvcc on PATH'; Found = [bool]$nvccPath; Details = $nvccPath },
    [pscustomobject]@{ Name = 'Visual Studio Installer'; Found = (Test-Path $vswherePath); Details = $vswherePath },
    [pscustomobject]@{ Name = 'CUDA install root'; Found = (Test-Path $cudaRoot); Details = $cudaRoot },
    [pscustomobject]@{ Name = 'Repo root'; Found = $true; Details = $repoRoot }
)

$report | Format-Table -AutoSize

if ($cudaBins.Count -gt 0) {
    Write-Host ''
    Write-Host 'Detected CUDA bin directories:'
    $cudaBins | ForEach-Object { Write-Host "- $_" }
}

$missing = $report | Where-Object { -not $_.Found -and $_.Name -in @('git', 'python', 'cmake') }
if ($missing.Count -gt 0) {
    Write-Error "Missing required prerequisites: $($missing.Name -join ', ')"
}

if (-not $nvccPath -and $cudaBins.Count -gt 0) {
    Write-Warning 'CUDA is installed but nvcc is not on PATH in this shell. Prepend the desired CUDA bin folder before running inference.'
}

Write-Host ''
Write-Host 'Prerequisite check completed.'
[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$BindHost = '127.0.0.1',
    [int]$Port = 8000,
    [switch]$Reload
)

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $repoRoot 'venv\Scripts\python.exe'

if (Test-Path $venvPython) {
    $pythonExe = $venvPython
}
else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if ($null -eq $pythonCommand) {
        throw 'Could not find python.exe. Create the repo venv first or install Python 3.11+.'
    }

    $pythonExe = $pythonCommand.Source
}

$arguments = @('-m', 'uvicorn', 'app.main:app', '--host', $BindHost, '--port', $Port)
if ($Reload) {
    $arguments += '--reload'
}

if ($PSCmdlet.ShouldProcess($pythonExe, "Start FastAPI app on $BindHost`:$Port")) {
    Push-Location $repoRoot
    try {
        & $pythonExe @arguments
    }
    finally {
        Pop-Location
    }
}
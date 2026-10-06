[CmdletBinding()]
param(
    [string]$OutputDirectory = "dist"
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot ".."))
Set-Location $projectRoot
$pythonCommand = "python"
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"
if (Test-Path $venvPython) {
    $pythonCommand = $venvPython
}

if (-not $env:MKLROOT -and
    -not (Test-Path "C:\Program Files (x86)\Intel\oneAPI\mkl\latest") -and
    -not (Test-Path "C:\Program Files\Intel\oneAPI\mkl\latest")) {
    throw "Intel oneAPI MKL was not found. Set MKLROOT before building a wheel."
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
& $pythonCommand -m pip install --upgrade build twine
& $pythonCommand -m build --wheel --outdir $OutputDirectory
& $pythonCommand -m twine check (Join-Path $OutputDirectory "*.whl")

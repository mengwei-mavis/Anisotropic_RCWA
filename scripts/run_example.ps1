param(
    [Parameter(Position = 0)]
    [string]$Example = "examples\run_wsm_ag_spectrum.py",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExampleArgs
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

function Add-PathFront([string]$PathValue) {
    if (-not $PathValue -or -not (Test-Path -LiteralPath $PathValue)) {
        return
    }
    $parts = $env:PATH -split [IO.Path]::PathSeparator
    if ($parts -notcontains $PathValue) {
        $env:PATH = $PathValue + [IO.Path]::PathSeparator + $env:PATH
    }
}

if (-not $env:MKLROOT) {
    foreach ($candidate in @(
        "C:\Program Files (x86)\Intel\oneAPI\mkl\latest",
        "C:\Program Files\Intel\oneAPI\mkl\latest"
    )) {
        if (Test-Path -LiteralPath $candidate) {
            $env:MKLROOT = $candidate
            break
        }
    }
}

if ($env:MKLROOT) {
    Add-PathFront (Join-Path $env:MKLROOT "bin")
}
Add-PathFront "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin"
Add-PathFront "C:\Program Files\Intel\oneAPI\compiler\latest\bin"
Add-PathFront "C:\mingw64\bin"

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
$PythonExe = if (Test-Path -LiteralPath $VenvPython) { $VenvPython } else { (Get-Command python).Source }
$env:RCWA_BUILD_DIR = Join-Path $Root "build"

& $PythonExe $Example @ExampleArgs

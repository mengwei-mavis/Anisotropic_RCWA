param(
    [string]$Preset = "release",
    [string]$Python = "python",
    [switch]$SkipVenv,
    [switch]$SkipBuild,
    [switch]$SkipTests,
    [switch]$Clean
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

function Use-DefaultMklRoot {
    if ($env:MKLROOT -and (Test-Path -LiteralPath $env:MKLROOT)) {
        return
    }
    $candidates = @(
        "C:\Program Files (x86)\Intel\oneAPI\mkl\latest",
        "C:\Program Files\Intel\oneAPI\mkl\latest"
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            $env:MKLROOT = $candidate
            return
        }
    }
}

Use-DefaultMklRoot
if ($env:MKLROOT) {
    Add-PathFront (Join-Path $env:MKLROOT "bin")
}
Add-PathFront "C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin"
Add-PathFront "C:\Program Files\Intel\oneAPI\compiler\latest\bin"
Add-PathFront "C:\mingw64\bin"

$BuildDir = if ($Preset -eq "debug") { Join-Path $Root "build-debug" } else { Join-Path $Root "build" }
if ($Clean -and (Test-Path -LiteralPath $BuildDir)) {
    $resolvedBuild = (Resolve-Path -LiteralPath $BuildDir).Path
    if (-not $resolvedBuild.StartsWith($Root.Path, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to clean path outside repository: $resolvedBuild"
    }
    Remove-Item -LiteralPath $resolvedBuild -Recurse -Force
}

if ($SkipVenv) {
    $PythonExe = (Get-Command $Python).Source
} else {
    $VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        & $Python -m venv (Join-Path $Root ".venv")
    }
    $PythonExe = $VenvPython
    & $PythonExe -m pip install -U pip
    & $PythonExe -m pip install -r (Join-Path $Root "requirements.txt")
}

Write-Host "Using Python: $PythonExe"
& $PythonExe (Join-Path $Root "scripts\check_env.py") --warn-only

if (-not $SkipBuild) {
    cmake --preset $Preset -DPython3_EXECUTABLE="$PythonExe"
    cmake --build --preset $Preset
}

if (-not $SkipTests) {
    ctest --preset $Preset
}

& $PythonExe (Join-Path $Root "scripts\check_env.py") --build-dir $BuildDir
Write-Host ""
Write-Host "Environment is ready."
Write-Host "Run an example with:"
Write-Host "  .\scripts\run_example.ps1 examples\run_wsm_ag_spectrum.py"

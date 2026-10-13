[CmdletBinding()]
param(
    [string]$OutputDirectory = "",
    [switch]$EnvironmentOnly
)

$ErrorActionPreference = "Stop"
$projectRoot = (Resolve-Path (Join-Path $PSScriptRoot ".."))
Set-Location $projectRoot
$configFile = if ($env:RCWA_CONFIG_FILE) { $env:RCWA_CONFIG_FILE } else { Join-Path $projectRoot "config.json" }
$configFile = (Resolve-Path -LiteralPath $configFile).Path
$configRoot = Split-Path $configFile -Parent
$config = Get-Content -LiteralPath $configFile -Raw -Encoding UTF8 | ConvertFrom-Json
$env:RCWA_CONFIG_FILE = $configFile

foreach ($setting in $config.paths.PSObject.Properties) {
    $envName = $setting.Name.ToUpperInvariant()
    if (-not $setting.Value -or [Environment]::GetEnvironmentVariable($envName, "Process")) {
        continue
    }
    $value = [string]$setting.Value
    if (-not [IO.Path]::IsPathRooted($value)) {
        $value = Join-Path $configRoot $value
    }
    [Environment]::SetEnvironmentVariable($envName, [IO.Path]::GetFullPath($value), "Process")
}

$runtimeDirs = @($env:RCWA_ONEAPI_MKL_BIN, $env:RCWA_ONEAPI_COMPILER_BIN, $env:RCWA_MINGW_BIN)
if ($env:MKLROOT) {
    $runtimeDirs += Join-Path $env:MKLROOT "bin"
}
$oneapiRoots = @($env:ONEAPI_ROOT) + @($config.search_paths.oneapi_roots)
foreach ($root in $oneapiRoots) {
    if (-not $root) { continue }
    if (-not [IO.Path]::IsPathRooted($root)) {
        $root = Join-Path $configRoot $root
    }
    $runtimeDirs += Join-Path $root "mkl/latest/bin"
    $runtimeDirs += Join-Path $root "compiler/latest/bin"
}
$runtimeDirs = @($runtimeDirs | Where-Object { $_ -and (Test-Path -LiteralPath $_ -PathType Container) } | Select-Object -Unique)
$env:PATH = (@($runtimeDirs) + @($env:PATH -split [IO.Path]::PathSeparator) | Select-Object -Unique) -join [IO.Path]::PathSeparator

if ($EnvironmentOnly) { return }
if (-not $OutputDirectory) {
    $OutputDirectory = $env:RCWA_DIST_DIR
}
$pythonCommand = "python"
if ($env:RCWA_PYTHON_EXECUTABLE -and (Test-Path -LiteralPath $env:RCWA_PYTHON_EXECUTABLE)) {
    $pythonCommand = $env:RCWA_PYTHON_EXECUTABLE
}

$mklRoots = @($env:MKLROOT)
foreach ($root in $oneapiRoots) {
    if (-not $root) { continue }
    if (-not [IO.Path]::IsPathRooted($root)) {
        $root = Join-Path $configRoot $root
    }
    $mklRoots += Join-Path $root "mkl/latest"
}
if (-not (@($mklRoots) | Where-Object { $_ -and (Test-Path -LiteralPath (Join-Path $_ "include/mkl_lapacke.h")) })) {
    throw "Intel oneAPI MKL was not found. Update config.json paths.mklroot before building a wheel."
}

& $pythonCommand -c "import build, twine, scikit_build_core, pybind11, numpy"
if ($LASTEXITCODE -ne 0) {
    throw "Required build packages are missing from the configured local Python. Automatic installation is disabled."
}
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
& $pythonCommand -m build --wheel --no-isolation --outdir $OutputDirectory
if ($LASTEXITCODE -ne 0) { throw "Building the wheel with local dependencies failed." }
& $pythonCommand -m twine check (Join-Path $OutputDirectory "*.whl")
if ($LASTEXITCODE -ne 0) { throw "Checking the wheel failed." }

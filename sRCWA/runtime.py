from __future__ import annotations

import importlib
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
import struct
import sys
import time
from contextlib import contextmanager
from pathlib import Path

__all__ = [
    "CONFIG_FILE", "configPath", "configPaths", "configValue",
    "setupEnv", "buildDir", "loadBackend", "extDir", "timer",
]


PACKAGE_DIR = Path(__file__).resolve().parent
_SOURCE_CONFIG = PACKAGE_DIR.parent / "config.json"
_PACKAGE_CONFIG = PACKAGE_DIR / "config.json"
CONFIG_FILE = Path(os.environ.get("RCWA_CONFIG_FILE") or (
    _PACKAGE_CONFIG if _PACKAGE_CONFIG.is_file() else _SOURCE_CONFIG
)).expanduser().resolve()

try:
    with CONFIG_FILE.open(encoding="utf-8-sig") as config_file:
        _CONFIG = json.load(config_file)
except (OSError, ValueError) as exc:
    raise RuntimeError(f"Cannot read RCWA configuration {CONFIG_FILE}: {exc}") from exc


def configValue(section: str, name: str):
    """Read a required setting, reporting its configuration file on errors."""
    try:
        settings = _CONFIG[section]
        if name != name.lower():
            raise ValueError("RCWA configuration keys must use lowercase names")
        return settings[name]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Missing RCWA setting {section}.{name} in {CONFIG_FILE}") from exc


def _resolve_path(value: str, base: Path) -> Path:
    return (base / Path(value).expanduser()).resolve()


def configPath(name: str) -> Path | None:
    """Resolve JSON paths relative to the file; environment overrides to cwd."""
    configured = configValue("paths", name)
    override = os.environ.get(name.upper())
    value = override if override is not None else configured
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(f"RCWA path {name} must be a string or null in {CONFIG_FILE}")
    return _resolve_path(value, Path.cwd() if override else CONFIG_FILE.parent)


def configPaths(name: str) -> list[Path]:
    """Resolve a configured list of dependency search directories."""
    values = configValue("search_paths", name)
    if not isinstance(values, list) or any(not isinstance(value, str) for value in values):
        raise ValueError(f"RCWA search_paths.{name} must be a list of strings in {CONFIG_FILE}")
    return [_resolve_path(value, CONFIG_FILE.parent) for value in values]


_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORY_PATHS: set[str] = set()
_REQUIRED_SIMULATION_METHODS = (
    "bandStructure",
    "addLayer",
    "setRegionRectangle",
    "setRegionSegments",
    "setMaterialNK",
    "spectrum",
    "diffractionOrders",
    "spectrumForAngles",
    "spectrumAndThermalForAngles",
    "diffractionOrdersForAngles",
    "spectrumForPairs",
    "diffractionOrdersForPairs",
    "S",
    "sParametersAnalyticContinuation",
    "findAbsorptivityPeak",
    "zeroOrderAmplitudes",
    "directionalThermalChannels",
    "thermalBody",
    "fieldGrid",
)
_REQUIRED_MODULE_FUNCTIONS = (
    "DifferentiableRCWA",
    "metasurfaceBands",
    "reciprocalPath",
    "materialModelTensors",
    "materialModelTensorsBatch",
    "new",
    "NativeThermalSystem",
    "solveThermalBalance",
    "evolveThermalTemperatures",
    "integrateThermalAdaptive",
)


def loadBackend():
    """Import the compiled extension and prepare native runtime search paths."""
    path = extDir()
    binary = _extension_file(path)
    if binary is None:
        raise RuntimeError(f"rcwa_cpp extension is missing from configured directory {path}; build rcwa_cpp first")
    if binary.stat().st_size == 0:
        raise RuntimeError(
            f"Empty rcwa_cpp extension at {binary}. Wait for linking to finish or rebuild target rcwa_cpp."
        )
    _apply_runtime_environment(_runtime_dirs(path))
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    importlib.invalidate_caches()
    return _import_backend(binary)


def _import_backend(binary: Path):
    try:
        module = importlib.import_module("rcwa_cpp")
    except ImportError as exc:
        raise RuntimeError(
            f"Could not load {binary} with {sys.executable} (Python {sys.version.split()[0]}, "
            f"{8 * struct.calcsize('P')}-bit). {exc} "
            "Check the extension and its native dependencies."
        ) from exc
    if Path(module.__file__).resolve() != binary.resolve():
        raise RuntimeError(f"rcwa_cpp was loaded from {module.__file__}, expected {binary}; restart with the configured build")
    _check_api(module)
    return module


def extDir() -> Path:
    path = configPath("rcwa_extension")
    if path is not None:
        return path
    if _extension_file(PACKAGE_DIR) is not None:
        return PACKAGE_DIR
    return buildDir() / "python"


def buildDir() -> Path:
    path = configPath("rcwa_build")
    if path is None:
        raise ValueError("paths.rcwa_build is not configured; installed wheels do not define a source build directory")
    return path


def _extension_file(path: Path) -> Path | None:
    for suffix in EXTENSION_SUFFIXES:
        binary = path / ("rcwa_cpp" + suffix)
        if binary.is_file():
            return binary
    return None


def _check_api(module: object) -> None:
    simulation = getattr(module, "Simulation", None)
    missing = [
        method
        for method in _REQUIRED_SIMULATION_METHODS
        if not hasattr(simulation, method)
    ]
    missing_functions = [
        function
        for function in _REQUIRED_MODULE_FUNCTIONS
        if not hasattr(module, function)
    ]
    if not missing and not missing_functions:
        return
    module_file = getattr(module, "__file__", "<unknown>")
    missing_text = ", ".join(
        [f"Simulation.{method}" for method in missing] + missing_functions
    )
    raise RuntimeError(
        f"Loaded stale rcwa_cpp extension from {module_file}; missing {missing_text}. "
        "Rebuild target rcwa_cpp in the configured build directory."
    )


def setupEnv() -> None:
    _apply_runtime_environment(_runtime_dirs())


def _apply_runtime_environment(runtime_dirs: list[Path]) -> None:
    os.environ.update(_runtime_environment(runtime_dirs))
    _add_dll_dirs(runtime_dirs)


def _search_path(existing: str, runtime_dirs: list[Path]) -> str:
    existing_parts = [
        part for part in existing.split(os.pathsep) if part
    ]
    seen = {_path_key(part) for part in existing_parts}
    prepended: list[str] = []
    for path in runtime_dirs:
        key = _path_key(path)
        if key not in seen:
            prepended.append(str(path))
            seen.add(key)
    return os.pathsep.join(prepended + existing_parts)


def _runtime_environment(runtime_dirs: list[Path]) -> dict[str, str]:
    """Build only the updates owned by RCWA, validating before application."""
    env = {}
    if runtime_dirs:
        env["PATH"] = _search_path(os.environ.get("PATH", ""), runtime_dirs)
    blas_threads = int(os.environ.get("RCWA_BLAS_THREADS", configValue("runtime", "blas_threads")))
    if blas_threads < 0:
        raise ValueError("RCWA_BLAS_THREADS must be a nonnegative integer")
    if blas_threads > 0:
        env["MKL_NUM_THREADS"] = str(blas_threads)
        env["OMP_NUM_THREADS"] = str(blas_threads)
        env["MKL_THREADING_LAYER"] = os.environ.get(
            "MKL_THREADING_LAYER", configValue("runtime", "threading_layer"))
    return env


def _runtime_dirs(module_dir: Path | None = None) -> list[Path]:
    candidates = [
        extDir() if module_dir is None else module_dir,
        configPath("rcwa_oneapi_mkl_bin"),
        configPath("rcwa_oneapi_compiler_bin"),
        configPath("rcwa_mingw_bin"),
        Path(sys.executable).parent,
    ]
    mkl_root = configPath("mklroot")
    if mkl_root is not None:
        candidates.append(mkl_root / "bin")
    candidates.extend(_oneapi_bin_candidates())
    seen: set[str] = set()
    out: list[Path] = []
    for path in candidates:
        if path is None or not path.is_dir():
            continue
        key = _path_key(path.resolve())
        if key not in seen:
            out.append(path)
            seen.add(key)
    return out


def _oneapi_bin_candidates() -> list[Path]:
    candidates: list[Path] = []
    roots = configPaths("oneapi_roots")
    if os.environ.get("ONEAPI_ROOT"):
        roots.insert(0, Path(os.environ["ONEAPI_ROOT"]).resolve())
    for root in roots:
        for pattern in ("mkl/*/bin", "compiler/*/bin", "20*/bin"):
            candidates.extend(sorted(root.glob(pattern), reverse=True))
    return candidates


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def _add_dll_dirs(paths: list[Path]) -> None:
    add_directory = getattr(os, "add_dll_directory", None)
    if add_directory is None:
        return
    for path in paths:
        key = _path_key(path.resolve())
        if key not in _DLL_DIRECTORY_PATHS:
            _DLL_DIRECTORY_HANDLES.append(add_directory(key))
            _DLL_DIRECTORY_PATHS.add(key)


@contextmanager
def timer(label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"[time] {label}: {time.perf_counter() - start:.3f}s")

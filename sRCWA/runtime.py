from __future__ import annotations

import importlib
from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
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
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def configPath(name: str) -> Path | None:
    """Resolve JSON paths relative to the file; environment overrides to cwd."""
    if name != name.lower():
        raise ValueError("RCWA configuration keys must use lowercase names")
    override = os.environ.get(name.upper())
    value = override or configValue("paths", name)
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


ROOT = PACKAGE_DIR.parent
DEFAULT_BUILD_DIR = configPaths("build_dirs")[0]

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
    "resonanceBands",
    "reciprocalPath",
    "materialModelTensors",
    "materialModelTensorsBatch",
    "new",
    "NativeThermalSystem",
    "solveThermalBalance",
    "evolveThermalTemperatures",
    "integrateThermalAdaptive",
)
_API_SOURCE_ROOTS = (
    ROOT / "bindings",
    ROOT / "include" / "rcwa",
    ROOT / "src" / "rcwa",
)
_API_SOURCE_PATHS = (
    ROOT / "CMakeLists.txt",
    ROOT / "pyproject.toml",
)


def loadBackend():
    """Import the compiled extension and prepare native runtime search paths."""
    path = extDir()
    _apply_runtime_environment(_runtime_dirs(path))
    if path.exists() and str(path) not in sys.path:
        sys.path.insert(0, str(path))
    importlib.invalidate_caches()
    try:
        module = importlib.import_module("rcwa_cpp")
    except ImportError as exc:
        raise RuntimeError(
            "rcwa_cpp Python extension is not available. Build target rcwa_cpp first, "
            "run `python -m pip install -e .` from the project root, or configure "
            "paths.rcwa_build_dir / paths.rcwa_extension_dir in config.json."
        ) from exc
    _check_api(module)
    return module


def extDir() -> Path:
    path = configPath("rcwa_extension_dir")
    if path is not None:
        return path
    if _extension_mtime(PACKAGE_DIR) is not None:
        return PACKAGE_DIR
    return buildDir() / "python"


def buildDir() -> Path:
    path = configPath("rcwa_build_dir")
    if path is not None:
        return path

    builds = []
    for path in _build_candidates():
        mtime = _extension_mtime(path / "python")
        if mtime is not None:
            builds.append((path, mtime))
    if not builds:
        return DEFAULT_BUILD_DIR

    source_mtime = _source_mtime()
    for path, mtime in builds:
        if mtime >= source_mtime:
            return path
    return max(builds, key=lambda item: item[1])[0]


def _build_candidates() -> list[Path]:
    preferred = configPaths("build_dirs")
    discovered = sorted(
        (path for path in ROOT.glob("build-*") if path.is_dir()),
        key=lambda path: path.name.casefold(),
    )
    candidates: list[Path] = []
    seen: set[str] = set()
    for path in [*preferred, *discovered]:
        key = _path_key(path)
        if key not in seen:
            candidates.append(path)
            seen.add(key)
    return candidates


def _extension_mtime(path: Path) -> float | None:
    for suffix in EXTENSION_SUFFIXES:
        binary = path / ("rcwa_cpp" + suffix)
        if binary.is_file():
            return binary.stat().st_mtime
    return None


def _source_mtime() -> float:
    existing = [path for path in _API_SOURCE_PATHS if path.exists()]
    for root in _API_SOURCE_ROOTS:
        if root.exists():
            existing.extend(root.rglob("*.cpp"))
            existing.extend(root.rglob("*.hpp"))
    if not existing:
        return 0.0
    return max(path.stat().st_mtime for path in existing)


def _check_api(module: object) -> None:
    simulation = getattr(module, "Simulation", None)
    missing = [
        method
        for method in _REQUIRED_SIMULATION_METHODS
        if simulation is None or not hasattr(simulation, method)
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
        "Rebuild target rcwa_cpp, or unset RCWA_BUILD_DIR so the package can select a newer build."
    )


def setupEnv() -> None:
    _apply_runtime_environment(_runtime_dirs())


def _apply_runtime_environment(runtime_dirs: list[Path]) -> None:
    env = _command_environment(runtime_dirs)
    for key in ("PATH", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "MKL_THREADING_LAYER"):
        if key in env:
            os.environ[key] = env[key]
    _add_dll_dirs(runtime_dirs)


def _command_environment(runtime_dirs: list[Path]) -> dict[str, str]:
    env = os.environ.copy()
    if runtime_dirs:
        existing_parts = [
            part for part in env.get("PATH", "").split(os.pathsep) if part
        ]
        seen = {_path_key(part) for part in existing_parts}
        prepended: list[str] = []
        for path in runtime_dirs:
            key = _path_key(path)
            if key not in seen:
                prepended.append(str(path))
                seen.add(key)
        env["PATH"] = os.pathsep.join(prepended + existing_parts)
    try:
        blas_threads = int(env.get("RCWA_BLAS_THREADS", configValue("runtime", "blas_threads")))
    except (TypeError, ValueError):
        blas_threads = int(configValue("runtime", "blas_threads"))
    if blas_threads > 0:
        env["MKL_NUM_THREADS"] = str(blas_threads)
        env["OMP_NUM_THREADS"] = str(blas_threads)
        env.setdefault("MKL_THREADING_LAYER", configValue("runtime", "threading_layer"))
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
        key = str(path.resolve())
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
        if not root.exists():
            continue
        for subdir in ("mkl", "compiler"):
            parent = root / subdir
            if parent.exists():
                for version in sorted(parent.iterdir(), reverse=True):
                    candidates.append(version / "bin")
        for version in sorted(root.glob("20*"), reverse=True):
            candidates.append(version / "bin")
    return candidates


def _path_key(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.path.expanduser(str(path))))


def _add_dll_dirs(paths: list[Path]) -> None:
    add_directory = getattr(os, "add_dll_directory", None)
    if add_directory is None:
        return
    for path in paths:
        if not path.exists():
            continue
        key = str(path.resolve())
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

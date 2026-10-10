from __future__ import annotations

import importlib
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

__all__ = ["setupEnv", "buildDir", "loadBackend", "extDir", "timer"]


PACKAGE_DIR = Path(__file__).resolve().parent
ROOT = PACKAGE_DIR.parent
DEFAULT_BUILD_DIR = ROOT / "build"
ONEAPI_MKL_BIN = Path(os.environ.get(
    "RCWA_ONEAPI_MKL_BIN",
    r"C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin",
))
ONEAPI_COMPILER_BIN = Path(os.environ.get(
    "RCWA_ONEAPI_COMPILER_BIN",
    r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
))
MINGW_BIN = Path(os.environ.get("RCWA_MINGW_BIN", r"C:\mingw64\bin"))

_DLL_DIRECTORY_HANDLES: list[object] = []
_DLL_DIRECTORY_PATHS: set[str] = set()
_EXTENSION_GLOBS = ("rcwa_cpp*.pyd", "rcwa_cpp*.so", "rcwa_cpp*.dylib")
_REQUIRED_SIMULATION_METHODS = (
    "addLayer",
    "setRegionRectangle",
    "setMaterialNK",
    "getSpectrum",
    "getDiffractionOrders",
    "getSpectrumForAngles",
    "getSpectrumAndDirectionalThermalChannelsForAngles",
    "getDiffractionOrdersForAngles",
    "getSpectrumForAnglePolarizationPairs",
    "getDiffractionOrdersForAnglePolarizationPairs",
    "getSParameters",
    "getSParametersAnalyticContinuation",
    "getSParametersAnalyticContinuationAtGamma",
    "findAbsorptivityPeak",
    "getZeroOrderAmplitudes",
    "getDirectionalThermalChannels",
    "getFieldGrid",
)
_REQUIRED_MODULE_FUNCTIONS = (
    "materialModelTensors",
    "materialModelTensorsBatch",
    "new",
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
    module_dir = extDir()
    _apply_runtime_environment(runtimeLibraryDirs(module_dir))
    addDllDirectories([module_dir, Path(sys.executable).parent])
    if module_dir.exists() and str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    importlib.invalidate_caches()
    try:
        module = importlib.import_module("rcwa_cpp")
    except ImportError as exc:
        raise RuntimeError(
            "rcwa_cpp Python extension is not available. Build target rcwa_cpp first, "
            "run `python -m pip install -e .` from the project root, or set "
            "RCWA_BUILD_DIR to the CMake build directory containing python/rcwa_cpp."
        ) from exc
    requireSimulationApi(module)
    return module


def extDir() -> Path:
    configured_extension_dir = os.environ.get("RCWA_EXTENSION_DIR")
    if configured_extension_dir:
        return absolutePath(Path(configured_extension_dir))

    package_extension_dir = extensionDirectoryFrom(PACKAGE_DIR)
    if package_extension_dir is not None:
        return package_extension_dir

    return buildDir() / "python"


def buildDir() -> Path:
    configured = os.environ.get("RCWA_BUILD_DIR")
    if configured:
        return absolutePath(Path(configured))

    candidates = [
        candidate
        for candidate in candidateBuildDirectories()
        if hasExtension(candidate / "python")
    ]
    source_mtime = apiSourceMtime() if candidates else 0.0
    for candidate in candidates:
        if extensionIsCurrent(candidate / "python", source_mtime):
            return candidate
    if candidates:
        return max(candidates, key=lambda path: newestExtensionMtime(path / "python") or 0.0)
    return DEFAULT_BUILD_DIR


def candidateBuildDirectories() -> list[Path]:
    preferred = [DEFAULT_BUILD_DIR, ROOT / "build-debug"]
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


def extensionDirectoryFrom(path: Path) -> Path | None:
    return path if hasExtension(path) else None


def hasExtension(module_dir: Path) -> bool:
    if not module_dir.exists():
        return False
    return any(any(module_dir.glob(pattern)) for pattern in _EXTENSION_GLOBS)


def extensionIsCurrent(module_dir: Path, source_mtime: float | None = None) -> bool:
    extension_mtime = newestExtensionMtime(module_dir)
    if source_mtime is None:
        source_mtime = apiSourceMtime()
    return extension_mtime is not None and extension_mtime >= source_mtime


def newestExtensionMtime(module_dir: Path) -> float | None:
    files = extensionFiles(module_dir)
    if not files:
        return None
    return max(path.stat().st_mtime for path in files)


def extensionFiles(module_dir: Path) -> list[Path]:
    if not module_dir.exists():
        return []
    files: list[Path] = []
    for pattern in _EXTENSION_GLOBS:
        files.extend(module_dir.glob(pattern))
    return files


def apiSourceMtime() -> float:
    existing = [path for path in _API_SOURCE_PATHS if path.exists()]
    for root in _API_SOURCE_ROOTS:
        if root.exists():
            existing.extend(root.rglob("*.cpp"))
            existing.extend(root.rglob("*.hpp"))
    if not existing:
        return 0.0
    return max(path.stat().st_mtime for path in existing)


def requireSimulationApi(module: object) -> None:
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


def absolutePath(path: Path) -> Path:
    return path if path.is_absolute() else (Path.cwd() / path).resolve()


def setupEnv() -> None:
    _apply_runtime_environment(runtimeLibraryDirs())


def _apply_runtime_environment(runtime_dirs: list[Path]) -> None:
    env = _command_environment(runtime_dirs)
    for key in ("PATH", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "MKL_THREADING_LAYER"):
        if key in env:
            os.environ[key] = env[key]
    addDllDirectories(runtime_dirs)


def commandEnvironment() -> dict[str, str]:
    return _command_environment(runtimeLibraryDirs())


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
        blas_threads = int(env.get("RCWA_BLAS_THREADS", "1"))
    except (TypeError, ValueError):
        # A malformed optional tuning variable should not prevent importing
        # the package.  Keep the deterministic single-thread default.
        blas_threads = 1
    if blas_threads > 0:
        env["MKL_NUM_THREADS"] = str(blas_threads)
        env["OMP_NUM_THREADS"] = str(blas_threads)
        env.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    return env


def runtimeLibraryDirs(module_dir: Path | None = None) -> list[Path]:
    candidates = [
        extDir() if module_dir is None else module_dir,
        ONEAPI_MKL_BIN,
        ONEAPI_COMPILER_BIN,
        MINGW_BIN,
        Path(sys.executable).parent,
    ]
    candidates.extend(_oneapi_bin_candidates())
    seen: set[str] = set()
    out: list[Path] = []
    for path in candidates:
        if not path.exists():
            continue
        key = str(path.resolve())
        if key not in seen:
            out.append(path)
            seen.add(key)
    return out


def _oneapi_bin_candidates() -> list[Path]:
    candidates: list[Path] = []
    roots = [
        Path(value)
        for value in (
            os.environ.get("ONEAPI_ROOT"),
            r"C:\Program Files (x86)\Intel\oneAPI",
            r"C:\Program Files\Intel\oneAPI",
        )
        if value
    ]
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


def addDllDirectories(paths: list[Path]) -> None:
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

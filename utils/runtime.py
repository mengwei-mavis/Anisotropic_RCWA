from __future__ import annotations

import importlib
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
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
    "GetSpectrum",
    "GetDiffractionOrders",
    "GetSpectrumForAngles",
    "GetDiffractionOrdersForAngles",
    "GetSpectrumForAnglePolarizationPairs",
    "GetDiffractionOrdersForAnglePolarizationPairs",
    "GetSParameters",
    "GetZeroOrderAmplitudes",
)
_API_SOURCE_PATHS = (
    ROOT / "bindings" / "rcwa_cpp.cpp",
    ROOT / "bindings" / "rcwa_binding_utils.cpp",
    ROOT / "bindings" / "rcwa_binding_utils.hpp",
    ROOT / "bindings" / "rcwa_simulation.cpp",
    ROOT / "bindings" / "rcwa_simulation.hpp",
    ROOT / "include" / "rcwa" / "layer.hpp",
    ROOT / "include" / "rcwa" / "rcwa_solver.hpp",
    ROOT / "include" / "rcwa" / "material_models.hpp",
    ROOT / "include" / "rcwa" / "smatrix.hpp",
    ROOT / "include" / "rcwa" / "solver_internal.hpp",
    ROOT / "include" / "rcwa" / "spectrum.hpp",
    ROOT / "src" / "rcwa" / "layer.cpp",
    ROOT / "src" / "rcwa" / "material_models.cpp",
    ROOT / "src" / "rcwa" / "rcwa_solver.cpp",
    ROOT / "src" / "rcwa" / "smatrix.cpp",
    ROOT / "src" / "rcwa" / "spectrum.cpp",
)


def load_rcwa_cpp():
    """Import the compiled extension while keeping build/runtime plumbing out of examples."""
    apply_runtime_environment()
    module_dir = module_directory()
    add_dll_directories([module_dir, Path(sys.executable).parent])
    if module_dir.exists() and str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))
    importlib.invalidate_caches()
    try:
        module = importlib.import_module("rcwa_cpp")
    except ImportError as exc:
        raise RuntimeError(
            "rcwa_cpp Python extension is not available. Build target rcwa_cpp first, "
            "or set RCWA_BUILD_DIR to the CMake build directory containing python/rcwa_cpp."
        ) from exc
    require_simulation_api(module)
    return module


cRCWA = load_rcwa_cpp


def module_directory() -> Path:
    return build_directory() / "python"


def build_directory() -> Path:
    configured = os.environ.get("RCWA_BUILD_DIR")
    if configured:
        return absolute_path(Path(configured))

    candidates = [candidate for candidate in candidate_build_directories() if has_extension(candidate / "python")]
    for candidate in candidates:
        if extension_is_current(candidate / "python"):
            return candidate
    if candidates:
        return max(candidates, key=lambda path: newest_extension_mtime(path / "python") or 0.0)
    return DEFAULT_BUILD_DIR


def candidate_build_directories() -> list[Path]:
    return [DEFAULT_BUILD_DIR]


def has_extension(module_dir: Path) -> bool:
    return module_dir.exists() and any(module_dir.glob(pattern) for pattern in _EXTENSION_GLOBS)


def extension_is_current(module_dir: Path) -> bool:
    extension_mtime = newest_extension_mtime(module_dir)
    source_mtime = api_source_mtime()
    return extension_mtime is not None and extension_mtime >= source_mtime


def newest_extension_mtime(module_dir: Path) -> float | None:
    files = extension_files(module_dir)
    if not files:
        return None
    return max(path.stat().st_mtime for path in files)


def extension_files(module_dir: Path) -> list[Path]:
    if not module_dir.exists():
        return []
    files: list[Path] = []
    for pattern in _EXTENSION_GLOBS:
        files.extend(module_dir.glob(pattern))
    return files


def api_source_mtime() -> float:
    existing = [path for path in _API_SOURCE_PATHS if path.exists()]
    if not existing:
        return 0.0
    return max(path.stat().st_mtime for path in existing)


def require_simulation_api(module: object) -> None:
    simulation = getattr(module, "Simulation", None)
    missing = [
        method
        for method in _REQUIRED_SIMULATION_METHODS
        if simulation is None or not hasattr(simulation, method)
    ]
    if not missing:
        return
    module_file = getattr(module, "__file__", "<unknown>")
    missing_text = ", ".join(f"Simulation.{method}" for method in missing)
    raise RuntimeError(
        f"Loaded stale rcwa_cpp extension from {module_file}; missing {missing_text}. "
        "Rebuild target rcwa_cpp, or unset RCWA_BUILD_DIR so examples can select a newer build."
    )


def absolute_path(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


def apply_runtime_environment() -> None:
    env = command_environment()
    for key in ("PATH", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "MKL_THREADING_LAYER"):
        if key in env:
            os.environ[key] = env[key]
    add_dll_directories(runtime_library_dirs())


def command_environment() -> dict[str, str]:
    env = os.environ.copy()
    runtime_dirs = runtime_library_dirs()
    if runtime_dirs:
        env["PATH"] = os.pathsep.join([str(path) for path in runtime_dirs] + [env.get("PATH", "")])
    blas_threads = int(env.get("RCWA_BLAS_THREADS", "1"))
    if blas_threads > 0:
        env["MKL_NUM_THREADS"] = str(blas_threads)
        env["OMP_NUM_THREADS"] = str(blas_threads)
        # The Python extension can be loaded beside NumPy's own BLAS runtime.
        # Sequential MKL avoids runtime-threading collisions; users can still
        # override it explicitly when validating a specific deployment.
        env.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    return env


def runtime_library_dirs() -> list[Path]:
    candidates = [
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
    root = Path(r"C:\Program Files (x86)\Intel\oneAPI")
    if not root.exists():
        return []
    candidates: list[Path] = []
    for subdir in ("mkl", "compiler"):
        parent = root / subdir
        if parent.exists():
            for version in sorted(parent.iterdir(), reverse=True):
                candidates.append(version / "bin")
    for version in sorted(root.glob("20*"), reverse=True):
        candidates.append(version / "bin")
    return candidates


def add_dll_directories(paths: list[Path]) -> None:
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
def timed_step(label: str):
    start = time.perf_counter()
    try:
        yield
    finally:
        print(f"[time] {label}: {time.perf_counter() - start:.3f}s")

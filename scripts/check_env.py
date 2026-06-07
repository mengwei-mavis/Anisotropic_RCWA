from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD_DIR = ROOT / "build"


class Check:
    def __init__(self, name: str, ok: bool, detail: str, required: bool = True) -> None:
        self.name = name
        self.ok = ok
        self.detail = detail
        self.required = required


def run_command(args: list[str]) -> tuple[bool, str]:
    try:
        completed = subprocess.run(
            args,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
    except Exception as exc:  # pragma: no cover - diagnostic helper
        return False, str(exc)
    output = completed.stdout.strip().splitlines()
    first_line = output[0] if output else ""
    return completed.returncode == 0, first_line


def command_check(name: str, command: str, version_args: list[str]) -> Check:
    path = shutil.which(command)
    if not path:
        return Check(name, False, f"{command} not found on PATH")
    ok, version = run_command([path, *version_args])
    detail = f"{path}"
    if version:
        detail += f" ({version})"
    return Check(name, ok, detail)


def python_version_check() -> Check:
    version = sys.version_info
    ok = version >= (3, 9)
    detail = f"{sys.executable} ({platform.python_version()})"
    return Check("Python >= 3.9", ok, detail)


def python_package_check(package: str) -> Check:
    spec = importlib.util.find_spec(package)
    if spec is None:
        return Check(f"Python package {package}", False, f"install with: {sys.executable} -m pip install -r requirements.txt")
    return Check(f"Python package {package}", True, str(spec.origin or "available"))


def compiler_check() -> Check:
    cxx = os.environ.get("CXX")
    candidates = [cxx] if cxx else []
    if os.name == "nt":
        candidates.extend(["g++", "clang++", "cl"])
        mingw = Path(r"C:\mingw64\bin\g++.exe")
        if mingw.exists():
            candidates.insert(0, str(mingw))
    else:
        candidates.extend(["g++", "clang++", "c++"])

    seen: set[str] = set()
    tried: list[str] = []
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        path = shutil.which(candidate) or (candidate if Path(candidate).exists() else None)
        tried.append(candidate)
        if path:
            ok, version = run_command([path, "--version"])
            if path.lower().endswith("cl.exe") or Path(path).name.lower() == "cl":
                ok, version = run_command([path])
            detail = path
            if version:
                detail += f" ({version})"
            return Check("C++ compiler", ok or bool(path), detail)
    return Check("C++ compiler", False, "tried: " + ", ".join(tried))


def mkl_candidates() -> list[Path]:
    out: list[Path] = []
    env = os.environ.get("MKLROOT")
    if env:
        out.append(Path(env))
    if os.name == "nt":
        out.extend([
            Path(r"C:\Program Files (x86)\Intel\oneAPI\mkl\latest"),
            Path(r"C:\Program Files\Intel\oneAPI\mkl\latest"),
        ])
    else:
        out.extend([
            Path("/opt/intel/oneapi/mkl/latest"),
            Path("/opt/intel/mkl"),
        ])
    return out


def mkl_check() -> Check:
    for root in mkl_candidates():
        include = root / "include"
        headers = [include / "mkl_lapacke.h", include / "mkl_cblas.h"]
        libs = [
            root / "lib" / "mkl_rt.lib",
            root / "lib" / "intel64" / "mkl_rt.lib",
            root / "bin" / "mkl_rt.dll",
            root / "lib" / "libmkl_rt.so",
            root / "lib" / "intel64" / "libmkl_rt.so",
            root / "lib" / "libmkl_rt.dylib",
        ]
        if all(path.exists() for path in headers) and any(path.exists() for path in libs):
            return Check("Intel oneAPI MKL", True, str(root))
    hint = "install oneAPI MKL or set MKLROOT to the MKL root directory"
    return Check("Intel oneAPI MKL", False, hint)


def cmake_preset_check() -> Check:
    preset = ROOT / "CMakePresets.json"
    return Check("CMake presets", preset.exists(), str(preset))


def extension_check(build_dir: Path) -> Check:
    module_dir = build_dir / "python"
    patterns = ("rcwa_cpp*.pyd", "rcwa_cpp*.so", "rcwa_cpp*.dylib")
    matches = [path for pattern in patterns for path in module_dir.glob(pattern)]
    if matches:
        newest = max(matches, key=lambda path: path.stat().st_mtime)
        return Check("rcwa_cpp extension", True, str(newest), required=False)
    return Check("rcwa_cpp extension", False, f"build with: cmake --build --preset release", required=False)


def collect_checks(build_dir: Path) -> list[Check]:
    checks = [
        python_version_check(),
        python_package_check("numpy"),
        python_package_check("matplotlib"),
        python_package_check("pybind11"),
        command_check("CMake", "cmake", ["--version"]),
        command_check("Git", "git", ["--version"]),
        compiler_check(),
        mkl_check(),
        cmake_preset_check(),
        extension_check(build_dir),
    ]
    return checks


def print_checks(checks: list[Check]) -> None:
    width = max(len(check.name) for check in checks)
    for check in checks:
        marker = "OK" if check.ok else ("WARN" if not check.required else "FAIL")
        print(f"[{marker:4}] {check.name:<{width}}  {check.detail}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the local RCWA build environment.")
    parser.add_argument("--build-dir", default=str(DEFAULT_BUILD_DIR), help="CMake build directory to inspect.")
    parser.add_argument("--warn-only", action="store_true", help="Always return success after printing checks.")
    args = parser.parse_args()

    checks = collect_checks(Path(args.build_dir))
    print_checks(checks)
    failed = [check for check in checks if check.required and not check.ok]
    if failed and not args.warn_only:
        print()
        print("Required environment checks failed. Fix the FAIL rows above, then rerun setup.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

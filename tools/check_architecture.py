"""Check native dependency ownership and build registration without dependencies.

This checks architectural boundaries, not mathematical equivalence of algorithms.
Run from any directory: python /path/to/repository/tools/check_architecture.py
"""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
NUMERICAL_HEADERS = {
    "fftw3.h": "src/rcwa/fourier.cpp",
    "mkl_lapacke.h": "src/rcwa/matrix.cpp",
    "lapacke.h": "src/rcwa/matrix.cpp",
    "mkl_cblas.h": "src/rcwa/matrix.cpp",
    "cblas.h": "src/rcwa/matrix.cpp",
    "mkl_pardiso.h": "src/rcwa/sparse.cpp",
    "mkl_spblas.h": "src/rcwa/sparse.cpp",
}


def check():
    errors = []
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8-sig")
    cmake = re.sub(r"#[^\n]*", "", cmake)
    registered = set(re.findall(r"\b(?:src/rcwa|bindings|tests)/[\w]+\.cpp\b", cmake))
    sources = set()
    for directory in ("src/rcwa", "include/rcwa", "bindings", "tests"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.suffix not in (".cpp", ".hpp"):
                continue
            relative = path.relative_to(ROOT).as_posix()
            if path.suffix == ".cpp":
                sources.add(relative)
            for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
                include = re.match(r'\s*#\s*include\s*[<"]([^>"]+)[>"]', line)
                if not include:
                    continue
                header = include[1]
                owner = NUMERICAL_HEADERS.get(header)
                if owner is not None and relative != owner:
                    errors.append(f"{relative}:{line_number}: {header} belongs to {owner}")
                if directory in ("src/rcwa", "include/rcwa"):
                    if header.startswith("pybind11/") or "bindings/" in header:
                        errors.append(f"{relative}:{line_number}: native code must not depend on Python bindings")
    errors.extend(f"{path}: C++ source missing from CMakeLists.txt" for path in sorted(sources - registered))
    errors.extend(f"{path}: registered C++ source does not exist" for path in sorted(registered - sources))
    return errors


if __name__ == "__main__":
    violations = check()
    if violations:
        print("\n".join(violations))
        raise SystemExit(1)
    print("Architecture checks passed: native dependency ownership and C++ source registration.")

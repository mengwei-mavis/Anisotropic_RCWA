from __future__ import annotations

from . import _backend, ext_dir


def main() -> None:
    print(f"backend: {getattr(_backend, '__file__', '<unknown>')}")
    print(f"module directory: {ext_dir()}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


source_root = Path(sys.argv.pop(1)).resolve() if len(sys.argv) >= 2 else Path.cwd()
runtime_path = source_root / "asyrcwa" / "runtime.py"
spec = importlib.util.spec_from_file_location("asyrcwa_runtime_under_test", runtime_path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load runtime module from {runtime_path}")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class RuntimeEnvironmentTests(unittest.TestCase):
    def test_command_environment_does_not_duplicate_runtime_paths(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            runtime_dir = Path(temporary_directory).resolve()
            original_path = os.pathsep.join((str(runtime_dir), "existing-entry"))
            with mock.patch.object(runtime, "runtime_library_dirs", return_value=[runtime_dir]):
                with mock.patch.dict(os.environ, {"PATH": original_path}, clear=False):
                    environment = runtime.command_environment()

            path_parts = environment["PATH"].split(os.pathsep)
            matching_parts = [
                part
                for part in path_parts
                if runtime._path_key(part) == runtime._path_key(runtime_dir)
            ]
            self.assertEqual(matching_parts, [str(runtime_dir)])

    def test_runtime_directory_tracks_selected_build(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            build_dir = Path(temporary_directory).resolve()
            with mock.patch.dict(
                os.environ,
                {"RCWA_EXTENSION_DIR": "", "RCWA_BUILD_DIR": ""},
                clear=False,
            ):
                with mock.patch.object(
                    runtime,
                    "extension_directory_from",
                    return_value=None,
                ):
                    with mock.patch.object(runtime, "build_directory", return_value=build_dir):
                        selected = runtime.module_directory_without_environment()

            self.assertEqual(selected, build_dir / "python")

    def test_oneapi_root_environment_is_discovered(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory).resolve()
            mkl_bin = root / "mkl" / "latest" / "bin"
            compiler_bin = root / "compiler" / "latest" / "bin"
            mkl_bin.mkdir(parents=True)
            compiler_bin.mkdir(parents=True)
            with mock.patch.dict(os.environ, {"ONEAPI_ROOT": str(root)}, clear=False):
                candidates = runtime._oneapi_bin_candidates()

            self.assertIn(mkl_bin, candidates)
            self.assertIn(compiler_bin, candidates)


if __name__ == "__main__":
    unittest.main()

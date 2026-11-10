"""Current API names and configured backend paths are strict contracts."""
import copy
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import sRCWA
from sRCWA import runtime


class CurrentContractTests(unittest.TestCase):
    def test_material_and_polarization_names_are_exact(self):
        sim = sRCWA.new()
        for canonical in ("Air", "Si", "Ge", "Drude", "MagnetoDrude", "WSM"):
            parameters = {"eps_inf": 1.0, "wp_rad_s": 1e15, "gamma_rad_s": 1e12} if canonical == "Drude" else None
            sim.setMaterialModel("material", canonical, parameters)
            with self.assertRaises(ValueError):
                sim.setMaterialModel("material", canonical.lower(), parameters)
        sim.setMaterial("air", 1.0)
        sim.setSuperstrate("air")
        sim.setSubstrate("air")
        rows = sim.spectrum([1.31], ["TE", "TM"], Workers=1)
        self.assertEqual(len(rows), 2)
        for old in ("te", "tm", "both", "lcp", "rcp", "TE "):
            with self.assertRaises(ValueError):
                sim.spectrum([1.31], [old], Workers=1)
        for old in ("VL", "NV", "normal", "vectorfield"):
            with self.assertRaises(ValueError):
                sim.setFourierConvergenceOptions(PolarizationBasis=old)

    def test_nk_units_and_extrapolation_are_exact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "material.txt"
            path.write_text("1.0 1.5 0\n2.0 1.5 0\n", encoding="utf-8")
            sim = sRCWA.new()
            sim.setMaterialNK("film", str(path), WavelengthUnit="um", Extrapolation="error")
            for options in ({"WavelengthUnit": "UM"}, {"Extrapolation": "ERROR"}):
                with self.assertRaises(ValueError):
                    sim.setMaterialNK("film", str(path), **options)

    def test_removed_config_key_cannot_be_revived_by_environment(self):
        with patch.dict(os.environ, {"RCWA_INSTANCE_DIR": "somewhere"}):
            with self.assertRaises(ValueError):
                runtime.configPath("rcwa_instance_dir")
        with self.assertRaises(ValueError):
            runtime.configPaths("build_dirs")

    def test_missing_build_does_not_discover_another_build(self):
        config = copy.deepcopy(runtime._CONFIG)
        config["paths"]["rcwa_build_dir"] = None
        with patch.object(runtime, "_CONFIG", config), patch.dict(os.environ, {"RCWA_BUILD_DIR": ""}):
            with self.assertRaises(ValueError):
                runtime.buildDir()
        with patch.object(runtime, "_extension_file", return_value=None), patch.object(runtime.importlib, "import_module") as load:
            with self.assertRaises(RuntimeError):
                runtime.loadBackend()
            load.assert_not_called()

    def test_cached_extension_from_another_path_is_rejected(self):
        configured = runtime._extension_file(runtime.extDir())
        wrong = SimpleNamespace(__file__=str(configured.parent / "different.pyd"))
        with patch.object(runtime.importlib, "import_module", return_value=wrong), patch.object(runtime, "_apply_runtime_environment"):
            with self.assertRaisesRegex(RuntimeError, "expected"):
                runtime.loadBackend()

    def test_invalid_threads_are_not_silently_replaced(self):
        for value in ("invalid", "1.5", "-1"):
            with patch.dict(os.environ, {"RCWA_BLAS_THREADS": value}):
                with self.assertRaises(ValueError):
                    runtime._command_environment([])


if __name__ == "__main__":
    unittest.main()

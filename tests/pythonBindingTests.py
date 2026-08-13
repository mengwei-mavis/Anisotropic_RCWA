from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

import numpy as np


extension_dir = Path(sys.argv.pop(1)).resolve() if len(sys.argv) >= 2 else None
source_root = Path(sys.argv.pop(1)).resolve() if len(sys.argv) >= 2 else None
if source_root is not None:
    sys.path.insert(0, str(source_root))
if extension_dir is not None:
    os.environ["RCWA_EXTENSION_DIR"] = str(extension_dir)

import asyrcwa as rcwa


class AutomaticFieldBindingTests(unittest.TestCase):
    def make_simulation(self):
        simulation = rcwa.New(Lattice=1.0, Orders=(1, 0))
        simulation.SetMaterial("glass", 2.25)
        simulation.SetSuperstrate("Air")
        simulation.SetSubstrate("Air")
        simulation.AddLayer("film", 0.4, "glass")
        simulation.SetExcitationPlanewave(
            (12.0, 3.0),
            sAmplitude=0j,
            pAmplitude=1.0,
        )
        return simulation

    def test_compact_grid_inherits_state_and_derives_geometry(self):
        grid = self.make_simulation().GetFieldGrid(
            1.2,
            "Hy",
            Points=(7, 5),
        )

        self.assertEqual(grid["plane"], "xz")
        self.assertEqual((grid["u_axis"], grid["v_axis"]), ("x", "z"))
        self.assertEqual(grid["values"].shape, (1, 5, 7))
        self.assertEqual(grid["Hy"].shape, (5, 7))
        self.assertTrue(np.shares_memory(grid["values"], grid["Hy"]))
        np.testing.assert_allclose(grid["magnitude"], np.abs(grid["Hy"]))
        np.testing.assert_allclose(grid["x_um"], np.linspace(-0.5, 0.5, 7))
        np.testing.assert_allclose(grid["z_um"], np.linspace(0.0, 0.4, 5))
        np.testing.assert_allclose(grid["interfaces_z_um"], (0.0, 0.4))
        self.assertEqual(grid["layer_names"], ("film",))
        self.assertEqual(grid["polarization"], "TM")
        self.assertEqual(grid["theta_deg"], 12.0)
        self.assertEqual(grid["phi_deg"], 3.0)

    def test_compact_grid_matches_legacy_explicit_request(self):
        simulation = self.make_simulation()
        compact = simulation.GetFieldGrid(1.2, "Hy", Points=(7, 5))
        legacy = simulation.GetFieldGrid(
            1.2,
            "TM",
            12.0,
            3.0,
            ["Hy"],
            "xz",
            -0.5,
            0.5,
            7,
            0.0,
            0.4,
            5,
            0.0,
        )

        np.testing.assert_allclose(compact["values"], legacy["values"])

    def test_compact_plane_and_overrides(self):
        simulation = self.make_simulation()
        rows = simulation.GetFieldPlane(1.2, "Hy", Points=(3, 2))
        self.assertEqual(rows.shape, (6,))

        line = simulation.GetFieldGrid(1.2, "Hy", Points=(1, 5))
        np.testing.assert_allclose(line["x_um"], (0.0,))

        xy = simulation.GetFieldGrid(
            1.2,
            ("Ex", "Ey"),
            Plane="xy",
            Points=4,
        )
        self.assertEqual(xy["values"].shape, (2, 4, 4))
        self.assertAlmostEqual(xy["z_um"], 0.2)

        padded = simulation.GetFieldGrid(
            1.2,
            "E",
            Points=(3, 4),
            Padding=(0.1, 0.2),
        )
        np.testing.assert_allclose(padded["z_um"], np.linspace(-0.1, 0.6, 4))

    def test_auto_plane_tracks_y_only_periodicity(self):
        simulation = rcwa.New(Lattice=(1.0, 2.0), Orders=(0, 1))
        simulation.AddLayer("film", 0.25, "Air")
        grid = simulation.GetFieldGrid(1.3, "E", Points=(5, 3))

        self.assertEqual(grid["plane"], "yz")
        np.testing.assert_allclose(grid["y_um"], np.linspace(-1.0, 1.0, 5))
        np.testing.assert_allclose(grid["z_um"], np.linspace(0.0, 0.25, 3))

    def test_empty_finite_stack_gets_a_wavelength_scale_cross_section(self):
        simulation = rcwa.New(Lattice=1.0, Orders=(0, 0))
        grid = simulation.GetFieldGrid(2.0, "E", Points=(3, 5))

        np.testing.assert_allclose(grid["z_um"], np.linspace(-1.0, 1.0, 5))
        self.assertEqual(grid["layer_names"], ())
        np.testing.assert_allclose(grid["interfaces_z_um"], (0.0,))
        self.assertTrue(np.all(np.isfinite(grid["magnitude"])))


if __name__ == "__main__":
    unittest.main()

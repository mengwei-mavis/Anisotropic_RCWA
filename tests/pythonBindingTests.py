from __future__ import annotations

import os
import pathlib
import sys
import unittest

import numpy as np


extension_dir = pathlib.Path(sys.argv[1]).resolve()
os.environ["RCWA_EXTENSION_DIR"] = str(extension_dir)
sys.path.insert(0, str(extension_dir))
sys.path.insert(0, str(pathlib.Path(sys.argv[2]).resolve()))
import asyrcwa as rcwa  # noqa: E402
from asyrcwa.spectrum import (  # noqa: E402
    combine_forward_reverse_spectrum,
    measure_peak,
    solve_fr,
)
from asyrcwa.material_response import (  # noqa: E402
    bismuth_iron_garnet_epsilon_tensor,
)


class PythonBindingValidationTests(unittest.TestCase):
    def test_big_empirical_tensor_has_expected_faraday_block(self) -> None:
        epsilon = bismuth_iron_garnet_epsilon_tensor(
            8.3,
            gyration_floor=0.01,
        )
        self.assertEqual(epsilon.shape, (3, 3))
        self.assertGreater(float(np.imag(epsilon[0, 0])), 0.0)
        self.assertAlmostEqual(epsilon[0, 2], 0.0)
        self.assertAlmostEqual(epsilon[1, 2], 0.0)
        self.assertAlmostEqual(epsilon[0, 1], -0.01j)
        self.assertAlmostEqual(epsilon[1, 0], +0.01j)

    def test_multilayer_factory_matches_explicit_zero_order_simulation(self) -> None:
        def configure(simulation: object) -> object:
            gyrotropic = np.asarray(
                [
                    [4.0, 0.0, -0.15j],
                    [0.0, 4.0, 0.0],
                    [0.15j, 0.0, 4.0],
                ],
                dtype=complex,
            )
            simulation.SetMaterial("Air", 1.0 + 0.0j)
            simulation.SetMaterial("Film", gyrotropic)
            simulation.SetSuperstrate("Air")
            simulation.SetSubstrate("Air")
            simulation.AddLayer("gyrotropic film", 0.21, "Film")
            return simulation

        multilayer = configure(rcwa.NewMultilayer())
        explicit = configure(
            rcwa.New(
                Lattice=1.0,
                Orders=(0, 0),
                LatticeTruncation="Parallelogramic",
            )
        )
        basis = multilayer.GetHarmonicBasis()
        self.assertEqual(len(basis), 1)
        self.assertEqual((int(basis[0]["m"]), int(basis[0]["n"])), (0, 0))

        wavelengths = np.linspace(0.8, 1.2, 7)
        multilayer_rows = multilayer.GetSpectrumForAngles(
            wavelengths,
            (+23.0, -23.0),
            ("TM",),
            Workers=2,
        )
        explicit_rows = explicit.GetSpectrumForAngles(
            wavelengths,
            (+23.0, -23.0),
            ("TM",),
            Workers=2,
        )
        self.assertEqual(multilayer_rows.dtype, explicit_rows.dtype)
        for field in multilayer_rows.dtype.names or ():
            if field == "pol":
                np.testing.assert_array_equal(
                    multilayer_rows[field],
                    explicit_rows[field],
                )
            else:
                np.testing.assert_allclose(
                    multilayer_rows[field],
                    explicit_rows[field],
                    rtol=0.0,
                    atol=2.0e-12,
                )

    def test_compiled_peak_search_interface(self) -> None:
        simulation = rcwa.NewMultilayer()
        simulation.SetMaterial("Air", 1.0 + 0.0j)
        simulation.SetMaterial("Film", complex(2.0, 0.15) ** 2)
        simulation.SetSuperstrate("Air")
        simulation.SetSubstrate("Air")
        simulation.AddLayer("film", 0.25, "Film")

        peak = simulation.FindAbsorptivityPeak(
            (0.8, 1.2),
            "TE",
            Theta=0.0,
            Phi=0.0,
            GridPoints=9,
            Refinements=3,
            Workers=1,
        )
        self.assertGreater(peak["wavelength_um"], 0.8)
        self.assertLess(peak["wavelength_um"], 1.2)
        self.assertGreater(peak["A"], 0.0)

    def test_stacking_algorithm_frontend_selects_enhanced_t_matrix(self) -> None:
        simulation = rcwa.NewGrating(
            Lattice=1.0,
            Orders=(2, 0),
            LatticeTruncation="Parallelogramic",
        )
        simulation.SetMaterial("Air", 1.0 + 0.0j)
        simulation.SetMaterial("Ridge", 4.0 + 0.02j)
        simulation.SetSuperstrate("Air")
        simulation.SetSubstrate("Air")
        simulation.AddGratingLayer(
            "grating",
            0.4,
            "Ridge",
            "Air",
            0.47,
        )

        self.assertEqual(simulation.GetStackingAlgorithm(), "SMatrix")
        scattering = simulation.GetSpectrum(
            np.asarray([0.91]),
            Polarizations=("TE", "TM"),
            Workers=1,
        )
        simulation.SetStackingAlgorithm("EnhancedTMatrix")
        self.assertEqual(simulation.GetStackingAlgorithm(), "EnhancedTMatrix")
        enhanced = simulation.GetSpectrum(
            np.asarray([0.91]),
            Polarizations=("TE", "TM"),
            Workers=1,
        )
        for field in ("R", "T", "A", "conservation"):
            np.testing.assert_allclose(
                enhanced[field],
                scattering[field],
                rtol=0.0,
                atol=2.0e-11,
            )
        with self.assertRaisesRegex(ValueError, "SMatrix or EnhancedTMatrix"):
            simulation.SetStackingAlgorithm("classic-transfer-matrix")

    def test_dedicated_structure_interfaces_share_the_calculation_api(self) -> None:
        simulations = {
            "Multilayer": rcwa.Multilayer(),
            "Grating": rcwa.Grating(
                Lattice=1.0,
                Orders=(0, 0),
                LatticeTruncation="Parallelogramic",
            ),
            "Metasurface": rcwa.Metasurface(
                Lattice=(1.0, 1.0),
                Orders=(0, 0),
                LatticeTruncation="Parallelogramic",
            ),
        }

        for simulation in simulations.values():
            simulation.SetMaterial("Air", 1.0 + 0.0j)
            simulation.SetMaterial("Film", 2.25 + 0.05j)
            simulation.SetSuperstrate("Air")
            simulation.SetSubstrate("Air")

        simulations["Multilayer"].AddLayer("film", 0.2, "Film")
        simulations["Grating"].AddGratingLayer(
            "grating",
            Thickness=0.2,
            RidgeMaterial="Film",
            GrooveMaterial="Air",
            FillFactor=0.5,
        )
        simulations["Metasurface"].AddPatternedLayer(
            "meta",
            Thickness=0.2,
            Background="Air",
        )
        simulations["Metasurface"].SetRegionRectangle(
            "meta",
            "Film",
            Center=(0.0, 0.0),
            Angle=0.0,
            Halfwidths=(0.25, 0.25),
        )

        expected_dtype = None
        for expected_type, simulation in simulations.items():
            with self.subTest(structure=expected_type):
                self.assertEqual(simulation.GetStructureType(), expected_type)
                rows = simulation.GetSpectrum(
                    np.asarray([0.9, 1.0]),
                    Polarizations=("TE", "TM"),
                    Workers=1,
                )
                self.assertEqual(len(rows), 4)
                self.assertTrue(np.all(np.isfinite(rows["R"])))
                self.assertTrue(np.all(np.isfinite(rows["T"])))
                self.assertTrue(np.all(np.isfinite(rows["A"])))
                if expected_dtype is None:
                    expected_dtype = rows.dtype
                else:
                    self.assertEqual(rows.dtype, expected_dtype)

    def test_dedicated_structure_interfaces_reject_wrong_build_routes(self) -> None:
        multilayer = rcwa.Multilayer()
        multilayer.SetMaterial("Air", 1.0)
        with self.assertRaisesRegex(ValueError, "Grating"):
            multilayer.AddGratingLayer(
                "invalid",
                0.2,
                "Air",
                "Air",
                0.5,
            )
        with self.assertRaisesRegex(ValueError, "zeroth order"):
            multilayer.SetHarmonics(3)

        grating = rcwa.Grating(Lattice=1.0, Orders=(0, 0))
        grating.SetMaterial("Air", 1.0)
        grating.AddLayer("uniform", 0.2, "Air")
        with self.assertRaisesRegex(ValueError, "Metasurface"):
            grating.SetRegionCircle("uniform", "Air", (0.0, 0.0), 0.2)

        metasurface = rcwa.Metasurface(Lattice=1.0, Orders=(0, 0))
        metasurface.SetMaterial("Air", 1.0)
        with self.assertRaisesRegex(ValueError, "Grating"):
            metasurface.AddGratingLayer(
                "invalid",
                0.2,
                "Air",
                "Air",
                0.5,
            )

        legacy = rcwa.New(Lattice=1.0, Orders=(0, 0))
        self.assertEqual(legacy.GetStructureType(), "General")

    def test_tensor_pattern_metadata_marks_curved_joint_convergence(self) -> None:
        simulation = rcwa.Metasurface(
            Lattice=(1.0, 1.0),
            Orders=(1, 1),
            LatticeTruncation="Parallelogramic",
        )
        tensor = np.asarray(
            [
                [2.25 + 0.01j, 0.05 + 0.02j, 0.0],
                [0.05 - 0.02j, 2.56 + 0.01j, 0.0],
                [0.0, 0.0, 2.89 + 0.01j],
            ],
            dtype=complex,
        )
        simulation.SetMaterial("Air", 1.0 + 0.0j)
        simulation.SetMaterial("Tensor", tensor)
        simulation.AddPatternedLayer("meta", 0.2, "Air")
        simulation.SetRegionCircle("meta", "Tensor", (0.0, 0.0), 0.2)

        metadata = simulation.GetLayerFourierMatrices(
            "meta", 0.9
        )["metadata"]
        self.assertEqual(
            metadata["tensor_factorization_applicability"],
            "CurvedOrOblique",
        )
        self.assertTrue(metadata["factorization_uses_sampled_geometry"])
        self.assertTrue(metadata["requires_joint_convergence"])

    def test_gamma_analytic_s_parameters_allow_complex_scaled_exterior(self) -> None:
        scale = 0.38 - 0.01j
        simulation = rcwa.New(
            Lattice=(1.0, 1.0),
            Orders=(1, 1),
            LatticeTruncation="Parallelogramic",
        )
        simulation.SetMaterial("Exterior", scale, Mu=scale)
        simulation.SetMaterial("Slab", 12.0 * scale, Mu=scale)
        simulation.SetSuperstrate("Exterior")
        simulation.SetSubstrate("Exterior")
        simulation.AddLayer("slab", 0.5, "Slab")
        rows = simulation.GetSParametersAnalyticContinuationAtGamma(1.0)
        self.assertGreater(len(rows), 0)
        self.assertTrue(np.all(np.isfinite(rows["value_re"])))
        self.assertTrue(np.all(np.isfinite(rows["value_im"])))

        with self.assertRaises(ValueError):
            simulation.GetSParameters(1.0, Theta=0.0, Phi=0.0)

    def test_orders_are_exact_nonnegative_integers(self) -> None:
        rcwa.New(Lattice=(1.0, 1.0), Orders=(5, 5))
        for orders in ((5.5, 5), (-1, 5), (float("inf"), 5)):
            with self.assertRaises(ValueError):
                rcwa.New(Lattice=(1.0, 1.0), Orders=orders)

    def test_circular_basis_uses_the_physical_reciprocal_metric(self) -> None:
        sim = rcwa.New(
            Lattice=(2.0, 1.0),
            Harmonics=13,
            LatticeTruncation="Circular",
        )
        basis = sim.GetHarmonicBasis()
        self.assertEqual(len(basis), 11)
        self.assertEqual(
            {(int(row["m"]), int(row["n"])) for row in basis},
            {
                (-2, 0),
                (-1, -1),
                (-1, 0),
                (-1, 1),
                (0, -1),
                (0, 0),
                (0, 1),
                (1, -1),
                (1, 0),
                (1, 1),
                (2, 0),
            },
        )

    def test_material_parameter_typos_and_ambiguities_are_rejected(self) -> None:
        invalid = (
            ("WSM", {"fermi_energy_evv": 0.2}),
            (
                "Drude",
                {
                    "eps_inf": 3.4,
                    "plasma_frequency_rad_s": 1.39e16,
                    "damping_rate_rad_s": 2.7e13,
                    "typo": 123,
                },
            ),
            ("GrapheneKubo", {"tau_s": 1.0e-12, "tau_fs": 1000.0}),
            (
                "InAsMagneto",
                {
                    "carrier_density_cm3": 7.8e17,
                    "carrier_density_m3": 7.8e23,
                },
            ),
            ("WSM", {"temperature_k": float("nan")}),
        )
        for model, parameters in invalid:
            with self.subTest(model=model, parameters=parameters):
                with self.assertRaises(ValueError):
                    rcwa.MaterialModelTensors(model, 10.0, parameters)

    def test_tabulated_index_material_interpolates_n_and_k(self) -> None:
        def configure(material: object) -> object:
            simulation = rcwa.Multilayer()
            simulation.SetMaterial("Air", 1.0 + 0.0j)
            simulation.SetMaterial("Film", material)
            simulation.SetSuperstrate("Air")
            simulation.SetSubstrate("Air")
            simulation.AddLayer("film", 0.23, "Film")
            return simulation

        tabulated = configure(
            {
                "kind": "tabulated_index",
                "wavelength_um": np.asarray([0.5, 1.5]),
                "n": np.asarray([1.5, 2.0]),
                "k": np.asarray([0.0, 0.1]),
                "extrapolation": "error",
            }
        )
        reference = configure((1.75 + 0.05j) ** 2)
        tabulated_rows = tabulated.GetSpectrum([1.0], ("TE", "TM"))
        reference_rows = reference.GetSpectrum([1.0], ("TE", "TM"))
        for field in ("R", "T", "A", "conservation"):
            np.testing.assert_allclose(
                tabulated_rows[field],
                reference_rows[field],
                rtol=0.0,
                atol=2.0e-12,
            )

        with self.assertRaisesRegex(ValueError, "below the supplied data range"):
            tabulated.GetSpectrum([0.4], ("TE",))

    def test_drude_model_accepts_lossless_zero_damping(self) -> None:
        tensors = rcwa.MaterialModelTensors(
            "Drude",
            0.41,
            {
                "eps_inf": 1.0,
                "plasma_frequency_rad_s": 1.38e16,
                "damping_rate_rad_s": 0.0,
            },
        )
        self.assertAlmostEqual(float(np.imag(tensors["epsilon"][0, 0])), 0.0)

        with self.assertRaises(ValueError):
            rcwa.MaterialModelTensors(
                "Drude",
                0.41,
                {
                    "eps_inf": 1.0,
                    "plasma_frequency_rad_s": 1.38e16,
                    "damping_rate_rad_s": -1.0,
                },
            )

    def test_black_phosphorus_twist_aliases_are_equivalent(self) -> None:
        base = {
            "carrier_density_cm2": 5.0e13,
            "scattering_rate_ev": 0.010,
            "thickness_nm": 1.0,
            "bandgap_ev": 2.0,
            "lattice_constant_nm": 0.223,
        }
        snake_case = rcwa.MaterialModelTensors(
            "BP", 10.0, {**base, "twist_deg": 45.0}
        )["epsilon"]
        legacy = rcwa.MaterialModelTensors(
            "BP", 10.0, {**base, "twistDeg": 45.0}
        )["epsilon"]
        np.testing.assert_allclose(snake_case, legacy, rtol=0.0, atol=0.0)
        self.assertGreater(abs(snake_case[0, 1]), 0.0)

    def test_peak_measurement_refines_peak_and_requires_complete_fwhm(self) -> None:
        wavelengths = np.linspace(0.0, 2.0, 201)
        values = 1.0 - (wavelengths - 1.003) ** 2
        peak = measure_peak(wavelengths, values)
        self.assertAlmostEqual(peak.wavelength_um, 1.003, places=12)
        self.assertAlmostEqual(peak.value, 1.0, places=12)
        self.assertAlmostEqual(peak.fwhm_um, np.sqrt(2.0), places=4)

        with self.assertRaisesRegex(ValueError, "half-maximum"):
            measure_peak(
                wavelengths,
                0.8 + 0.1 * np.exp(-((wavelengths - 1.0) / 0.1) ** 2),
            )
        with self.assertRaisesRegex(ValueError, "boundary"):
            measure_peak(wavelengths, wavelengths)

    def test_spectrum_pairing_uses_exact_reverse_row_emissivity(self) -> None:
        spectrum_dtype = np.dtype(
            [
                ("lambda_um", "f8"),
                ("pol", "U4"),
                ("theta_deg", "f8"),
                ("phi_deg", "f8"),
                ("harmonics", "i4"),
                ("R", "f8"),
                ("T", "f8"),
                ("A", "f8"),
            ]
        )
        thermal_dtype = np.dtype(
            [
                ("lambda_um", "f8"),
                ("pol", "U4"),
                ("theta_deg", "f8"),
                ("phi_deg", "f8"),
                ("harmonics", "i4"),
                ("absorptivity", "f8"),
                ("emissivity", "f8"),
                ("incident_scattering", "f8"),
            ]
        )
        raw = np.asarray(
            [
                (16.5, "TM", +6.0, 0.0, 121, 0.2, 0.3, 0.5),
                (16.5, "TM", -6.0, 0.0, 121, 0.1, 0.4, 0.5),
            ],
            dtype=spectrum_dtype,
        )
        forward = np.asarray(
            [(16.5, "TM", +6.0, 0.0, 121, 0.5, 0.6, 0.5)],
            dtype=thermal_dtype,
        )
        reverse = np.asarray(
            [(16.5, "TM", -6.0, 0.0, 121, 0.5, 0.7, 0.5)],
            dtype=thermal_dtype,
        )
        paired = combine_forward_reverse_spectrum(
            raw,
            forward,
            reverse,
            forward_angle_deg=+6.0,
            reverse_angle_deg=-6.0,
        )
        self.assertEqual(len(paired), 1)
        self.assertAlmostEqual(paired[0]["T"], 0.3)
        self.assertAlmostEqual(paired[0]["A"], 0.5)
        self.assertAlmostEqual(paired[0]["emissivity_same_channel"], 0.7)
        self.assertAlmostEqual(paired[0]["emissivity_reverse_channel"], 0.6)
        self.assertAlmostEqual(paired[0]["eta"], 0.2)

        inconsistent = forward.copy()
        inconsistent["incident_scattering"] = 0.51
        with self.assertRaisesRegex(ValueError, "transmission mismatch"):
            combine_forward_reverse_spectrum(
                raw,
                inconsistent,
                reverse,
                forward_angle_deg=+6.0,
                reverse_angle_deg=-6.0,
            )

    def test_spectrum_frontend_rejects_ambiguous_requests_before_build(self) -> None:
        def fail_if_called(_module: object) -> object:
            raise AssertionError("invalid input reached build_simulation")

        invalid_wavelengths = ([16.5, 16.5], [16.5, np.nan], [])
        for wavelengths in invalid_wavelengths:
            with self.subTest(wavelengths=wavelengths):
                with self.assertRaises(ValueError):
                    solve_fr(
                        rcwa=rcwa,
                        build_simulation=fail_if_called,
                        wavelengths_um=wavelengths,
                        polarizations=("TM",),
                        angles_deg=(+6.0, -6.0),
                        phi_deg=0.0,
                    )

    def test_spectrum_batch_is_sorted_and_worker_invariant(self) -> None:
        def build(module: object) -> object:
            simulation = module.New(
                Lattice=(1.0, 1.0),
                Orders=(0, 0),
                LatticeTruncation="Parallelogramic",
            )
            simulation.SetMaterial("Air", 1.0 + 0.0j)
            simulation.SetMaterial("Film", 2.3 + 0.2j)
            simulation.SetSuperstrate("Air")
            simulation.SetSubstrate("Air")
            simulation.AddLayer("lossy film", 0.27, "Film")
            return simulation

        wavelengths = (1.1, 0.9, 1.0)
        serial = solve_fr(
            rcwa=rcwa,
            build_simulation=build,
            wavelengths_um=wavelengths,
            polarizations=("TM", "TE"),
            angles_deg=(+17.0, -17.0),
            phi_deg=11.0,
            workers_per_angle=1,
        )
        parallel = solve_fr(
            rcwa=rcwa,
            build_simulation=build,
            wavelengths_um=wavelengths,
            polarizations=("TM", "TE"),
            angles_deg=(+17.0, -17.0),
            phi_deg=11.0,
            workers_per_angle=3,
        )
        self.assertEqual(
            list(zip(serial["lambda_um"], serial["pol"])),
            [
                (0.9, "TE"),
                (0.9, "TM"),
                (1.0, "TE"),
                (1.0, "TM"),
                (1.1, "TE"),
                (1.1, "TM"),
            ],
        )
        self.assertEqual(serial.dtype, parallel.dtype)
        for field in serial.dtype.names or ():
            if field == "pol":
                np.testing.assert_array_equal(serial[field], parallel[field])
            else:
                np.testing.assert_allclose(
                    serial[field],
                    parallel[field],
                    rtol=0.0,
                    atol=2.0e-12,
                )
        self.assertLess(float(np.max(serial["eta"])), 2.0e-12)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])

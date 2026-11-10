"""Public Python contract for the native bianisotropic reverse-mode solver."""
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import sRCWA


class DifferentiableRcwaTests(unittest.TestCase):
    @staticmethod
    def constitutive():
        c = np.diag([2.3, 2.6, 2.8, 1.1, 1.3, 1.2]).astype(complex)
        c += 0.03j * np.eye(6)
        c[0, 4] = 0.07 + 0.05j
        c[4, 0] = -0.02 + 0.08j
        c[2, 5] = 0.03j
        c[5, 2] = -0.04j
        return c

    def test_gradient_contract_and_snapshot(self):
        c = self.constitutive()
        definitions = [{"constitutive": c, "thickness_um": 0.31}]
        result = sRCWA.DifferentiableRCWA(definitions, Wavelength=1.37, BottomIndex=1.4)
        gradient = result.powerGradient("T")
        self.assertEqual(gradient["layers"][0]["constitutive"].shape, (1, 1, 6, 6))
        self.assertEqual(gradient["layers"][0]["x_boundaries"], [0.0, 0.0])
        self.assertEqual(result.orders, [[0, 0]])
        self.assertGreaterEqual(result.doublings[0], 0)
        step = 2e-6
        def evaluate(delta):
            perturbed = c.copy()
            perturbed[0, 4] += 1j * delta
            return sRCWA.DifferentiableRCWA(
                [{"constitutive": perturbed, "thickness_um": 0.31}],
                Wavelength=1.37, BottomIndex=1.4,
            ).power()["T"]
        fd = (evaluate(step) - evaluate(-step)) / (2 * step)
        self.assertAlmostEqual(fd, gradient["layers"][0]["constitutive"][0, 0, 0, 4].imag, delta=1e-7)
        baseline = result.power()
        c[:] = 0
        self.assertEqual(result.power(), baseline)
        first = result.S
        first["S21"][:] = 0
        self.assertGreater(np.linalg.norm(result.S["S21"]), 0.1)
        np.testing.assert_allclose(result.powerGradient("T")["thickness_um"], gradient["thickness_um"])

    def test_vjp_complex_seed_and_reverse_incidence(self):
        c = self.constitutive()
        def solve(thickness):
            return sRCWA.DifferentiableRCWA(
                [{"constitutive": c, "thickness_um": thickness}],
                Wavelength=1.32, TopIndex=1.1, BottomIndex=1.4,
                BlochVector=(0.17, -0.11),
            )
        result = solve(0.27)
        seed = np.zeros((2, 2), complex)
        seed[0, 1] = 2 * result.S["S12"][0, 1]
        g = result.vjp({"S12": seed})
        step = 2e-6
        fd = (abs(solve(0.27 + step).S["S12"][0, 1])**2
              - abs(solve(0.27 - step).S["S12"][0, 1])**2) / (2 * step)
        self.assertAlmostEqual(fd, g["thickness_um"][0], delta=1e-8)
        incident = [0.7 + 0.2j, 0.3 - 0.4j]
        g = result.powerGradient("A", Incident=incident, FromBottom=True)
        fd = (solve(0.27 + step).power(Incident=incident, FromBottom=True)["A"]
              - solve(0.27 - step).power(Incident=incident, FromBottom=True)["A"]) / (2 * step)
        self.assertAlmostEqual(fd, g["thickness_um"][0], delta=1e-7)

    def test_invalid_inputs_and_empty_interface(self):
        result = sRCWA.DifferentiableRCWA([], Wavelength=1.5, BottomIndex=1.5)
        self.assertAlmostEqual(result.power()["R"], 0.04, delta=1e-12)
        self.assertEqual(result.powerGradient()["layers"], [])
        with self.assertRaises(ValueError):
            result.power(Incident=[1])
        with self.assertRaises(ValueError):
            result.power(Incident=[0, 0])
        with self.assertRaises(ValueError):
            result.vjp({"S21": np.ones((3, 3))})
        with self.assertRaises(ValueError):
            result.vjp({"typo": np.eye(2)})
        with self.assertRaises(ValueError):
            sRCWA.DifferentiableRCWA([{"constitutive": np.eye(3), "thickness_um": 0.3}], Wavelength=1.5)
        with self.assertRaises(ValueError):
            sRCWA.DifferentiableRCWA([{"constitutive": np.eye(6), "thickness_um": 0.3,
                                      "x_boundaries": [-0.5, 0, 0.5]}], Wavelength=1.5)
        with self.assertRaises(ValueError):
            sRCWA.DifferentiableRCWA([{"constitutive": np.eye(6), "thickness_um": -0.3}], Wavelength=1.5)

    def test_patterned_boundary_gradient(self):
        cells = np.stack([self.constitutive(), np.eye(6)]).reshape(1, 2, 6, 6)
        def solve(boundary):
            return sRCWA.DifferentiableRCWA(
                [{"constitutive": cells, "thickness_um": 0.2,
                  "x_boundaries": [-0.5, boundary, 0.5]}],
                Wavelength=1.31, Lattice=(0.7, 0.8), Orders=(1, 0), LiOrder="XThenY",
            )
        result = solve(0.13)
        derivative = result.powerGradient("T")["layers"][0]
        self.assertEqual(derivative["constitutive"].shape, (1, 2, 6, 6))
        step = 2e-6
        fd = (solve(0.13 + step).power()["T"] - solve(0.13 - step).power()["T"]) / (2 * step)
        self.assertAlmostEqual(fd, derivative["x_boundaries"][1], delta=1e-7)

    def test_zero_thickness_layer_retains_material_derivative(self):
        c = np.eye(6, dtype=complex)
        c[:3, :3] *= 2.3 + 0.15j
        result = sRCWA.DifferentiableRCWA(
            [{"constitutive": c, "thickness_um": 0.0}], Wavelength=1.31,
        )
        self.assertAlmostEqual(result.power()["T"], 1.0, delta=1e-12)
        self.assertAlmostEqual(result.powerGradient("A")["thickness_um"][0],
                               2 * np.pi * 0.15 / 1.31, delta=1e-11)

    def test_concurrent_pullbacks_share_only_immutable_factors(self):
        c = self.constitutive()
        result = sRCWA.DifferentiableRCWA(
            [{"constitutive": c, "thickness_um": 0.27},
             {"constitutive": c * 1.1, "thickness_um": 0.19}],
            Wavelength=1.32, BottomIndex=1.4, BlochVector=(0.17, -0.11),
        )
        objectives = ["R", "T", "A"] * 3
        expected = {name: result.powerGradient(name) for name in set(objectives)}
        with ThreadPoolExecutor(max_workers=3) as workers:
            actual = list(workers.map(result.powerGradient, objectives))
        for name, gradient in zip(objectives, actual):
            np.testing.assert_allclose(gradient["thickness_um"], expected[name]["thickness_um"], rtol=1e-12)
            for got, want in zip(gradient["layers"], expected[name]["layers"]):
                np.testing.assert_allclose(got["constitutive"], want["constitutive"], rtol=1e-12, atol=1e-14)

    def test_uniform_harmonics_match_full_grid_and_accumulate_shared_material_gradient(self):
        c = self.constitutive()
        uniform = [{"constitutive": c, "thickness_um": 0.27},
                   {"constitutive": 1.1*c, "thickness_um": 0.19}]
        # Distinct cells with identical values force the general coupled path.
        dense = [{**layer, "constitutive": np.stack([layer["constitutive"]]*2).reshape(1, 2, 6, 6)}
                 for layer in uniform]
        options = dict(Wavelength=1.31, Lattice=(2.1, 2.3), Orders=(1, 1),
                       BlochVector=(0.11, -0.07), BottomIndex=1.4)
        fast = sRCWA.DifferentiableRCWA(uniform, **options)
        reference = sRCWA.DifferentiableRCWA(dense, **options)
        for name, matrix in fast.S.items():
            np.testing.assert_allclose(matrix, reference.S[name], rtol=1e-10, atol=1e-11)
        rng = np.random.default_rng(2026)
        seeds = {key: rng.normal(size=(18, 18))+1j*rng.normal(size=(18, 18)) for key in fast.S}
        g = fast.vjp(seeds)
        expected = reference.vjp(seeds)
        np.testing.assert_allclose(g["thickness_um"], expected["thickness_um"], rtol=1e-9, atol=1e-10)
        for a, b in zip(g["layers"], expected["layers"]):
            np.testing.assert_allclose(a["constitutive"][0, 0], b["constitutive"].sum(axis=(0, 1)),
                                       rtol=1e-9, atol=1e-10)
        incident = np.zeros(18, complex)
        incident[[3, 4, 13]] = [0.3j, 0.7, 0.2-0.1j]
        for bottom in (False, True):
            for key, value in fast.power(Incident=incident, FromBottom=bottom).items():
                self.assertAlmostEqual(value, reference.power(Incident=incident, FromBottom=bottom)[key], delta=1e-10)
            np.testing.assert_allclose(
                fast.powerGradient("T", Incident=incident, FromBottom=bottom)["thickness_um"],
                reference.powerGradient("T", Incident=incident, FromBottom=bottom)["thickness_um"],
                rtol=1e-9, atol=1e-10)
        # Off-diagonal harmonic channels are identically zero, not free entries.
        cross = np.zeros((18, 18), complex)
        cross[0, 1] = 1
        zero = fast.vjp({"S21": cross})
        np.testing.assert_array_equal(zero["thickness_um"], [0, 0])
        for layer in zero["layers"]:
            np.testing.assert_array_equal(layer["constitutive"], 0)
        for invalid in (np.zeros((2, 2)), np.full((18, 18), np.nan)):
            with self.assertRaises(ValueError):
                fast.vjp({"S21": invalid})

    def test_tiny_nonzero_cotangents_are_not_pruned(self):
        result = sRCWA.DifferentiableRCWA(
            [{"constitutive": self.constitutive(), "thickness_um": 0.27}], Wavelength=1.31)
        seed = np.eye(2, dtype=complex)
        unit = result.vjp({"S21": seed})
        small = result.vjp({"S21": seed*1e-30})
        np.testing.assert_allclose(np.asarray(small["thickness_um"])*1e30, unit["thickness_um"], rtol=1e-12)

    def test_lamellar_blocks_match_coupled_grid_and_geometry_gradients(self):
        rng = np.random.default_rng(403)
        c = self.constitutive()
        for axis in ('x', 'y'):
            varying = 1 if axis == 'x' else 0
            invariant = 1-varying
            shape = (1, 3, 6, 6) if axis == 'x' else (3, 1, 6, 6)
            cells = np.stack([c, 1.13*c, .89*c]).reshape(shape)
            layer = {'constitutive': cells, 'thickness_um': .23,
                     axis+'_boundaries': [-.5, -.19, .12, .5]}
            # Duplicate only the invariant axis to force the coupled solver.
            # These are independent design cells; their gradients must sum.
            dense_layer = {**layer, 'constitutive': np.repeat(cells, 2, axis=invariant)}
            cover = {'constitutive': .97*c, 'thickness_um': .11}
            options = dict(Wavelength=1.31, Lattice=(4.1, 4.3), Orders=(1, 2),
                           BlochVector=(.11, -.07), BottomIndex=1.4)
            for li_order in ('XThenY', 'YThenX'):
                with self.subTest(axis=axis, li_order=li_order):
                    options['LiOrder'] = li_order
                    result = sRCWA.DifferentiableRCWA([cover, layer], **options)
                    dense = sRCWA.DifferentiableRCWA([cover, dense_layer], **options)
                    for key, value in result.S.items():
                        np.testing.assert_allclose(value, dense.S[key], rtol=2e-9, atol=2e-10)
                    size = 2*len(result.orders)
                    seeds = {key: rng.normal(size=(size, size))+1j*rng.normal(size=(size, size))
                             for key in result.S}
                    actual, expected = result.vjp(seeds), dense.vjp(seeds)
                    np.testing.assert_allclose(actual['thickness_um'], expected['thickness_um'],
                                               rtol=2e-8, atol=2e-9)
                    np.testing.assert_allclose(actual['layers'][0]['constitutive'],
                                               expected['layers'][0]['constitutive'], rtol=2e-8, atol=2e-9)
                    np.testing.assert_allclose(actual['layers'][1]['constitutive'],
                        expected['layers'][1]['constitutive'].sum(axis=invariant, keepdims=True),
                        rtol=2e-8, atol=2e-9)
                    np.testing.assert_allclose(actual['layers'][1][axis+'_boundaries'],
                                               expected['layers'][1][axis+'_boundaries'], rtol=2e-8, atol=2e-9)
                    incident = rng.normal(size=size)+1j*rng.normal(size=size)
                    for bottom in (False, True):
                        for key, value in result.power(Incident=incident, FromBottom=bottom).items():
                            self.assertAlmostEqual(value, dense.power(Incident=incident, FromBottom=bottom)[key], delta=2e-10)
                        g = result.powerGradient('A', Incident=incident, FromBottom=bottom)
                        reference = dense.powerGradient('A', Incident=incident, FromBottom=bottom)
                        np.testing.assert_allclose(g['thickness_um'], reference['thickness_um'], rtol=2e-8, atol=2e-9)
                    # A seed between distinct conserved harmonics contributes nothing.
                    cross = np.zeros((size, size), complex)
                    orders = list(map(tuple, result.orders))
                    cross[orders.index((0, 0)), orders.index((0, 1) if axis == 'x' else (1, 0))] = 1
                    zero = result.vjp({'S21': cross})
                    np.testing.assert_array_equal(zero['thickness_um'], 0)
                    for grid in zero['layers']:
                        for key in ('constitutive', 'x_boundaries', 'y_boundaries'):
                            np.testing.assert_array_equal(grid[key], 0)
                    # Independent finite difference of a moving material boundary.
                    step = 2e-6
                    def boundary_power(delta):
                        changed = {**layer, axis+'_boundaries': [-.5, -.19+delta, .12, .5]}
                        return sRCWA.DifferentiableRCWA([cover, changed], **options).power()['T']
                    fd = (boundary_power(step)-boundary_power(-step))/(2*step)
                    self.assertAlmostEqual(fd, result.powerGradient('T')['layers'][1][axis+'_boundaries'][1], delta=2e-7)

    def test_power_objective_combines_incidence_sides_and_all_weights(self):
        c = self.constitutive()
        cells = np.stack([c, 1.1*c]).reshape(1, 2, 6, 6)
        def solve(thickness):
            return sRCWA.DifferentiableRCWA(
                [{"constitutive": cells, "thickness_um": thickness}],
                Wavelength=1.31, Lattice=(0.7, 0.8), Orders=(1, 0), BottomIndex=1.4)
        result = solve(0.21)
        incidents = np.zeros((3, 6), complex)
        incidents[0, 1] = 1
        incidents[1, 4] = 1
        incidents[2, [1, 4]] = [0.7+0.1j, 0.2j]
        weights = np.array([[0.2, 0.7, -0.1], [-0.4, 0.1, 0.5], [0.1, -0.2, 0.3]])
        sides = [False, True, False]
        expected_cells = np.zeros_like(cells)
        expected_thickness = np.zeros(1)
        expected_value = 0.0
        for incident, weight, bottom in zip(incidents, weights, sides):
            p = result.power(Incident=incident, FromBottom=bottom)
            for name, coefficient in zip(["R", "T", "A"], weight):
                g = result.powerGradient(name, Incident=incident, FromBottom=bottom)
                expected_cells += coefficient*g["layers"][0]["constitutive"]
                expected_thickness += coefficient*np.asarray(g["thickness_um"])
                expected_value += coefficient*p[name]
        actual = result.powerObjective(incidents, weights, FromBottom=sides)
        self.assertAlmostEqual(actual["value"], expected_value, delta=1e-12)
        np.testing.assert_allclose(actual["gradient"]["thickness_um"], expected_thickness, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(actual["gradient"]["layers"][0]["constitutive"], expected_cells, rtol=1e-10, atol=1e-12)
        step = 2e-6
        fd = (solve(0.21+step).powerObjective(incidents, weights, FromBottom=sides)["value"]
              - solve(0.21-step).powerObjective(incidents, weights, FromBottom=sides)["value"])/(2*step)
        self.assertAlmostEqual(fd, expected_thickness[0], delta=1e-7)
        zero = result.powerObjective(incidents, np.zeros((3, 3)))
        np.testing.assert_array_equal(zero["gradient"]["thickness_um"], [0])
        for args in [(incidents, weights[:1]), ([], []), (incidents, np.full((3, 3), np.nan))]:
            with self.assertRaises(ValueError):
                result.powerObjective(*args)
        with self.assertRaises(ValueError):
            result.powerObjective(incidents, weights, FromBottom=[False])


if __name__ == "__main__":
    unittest.main()

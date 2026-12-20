"""Numerical checks through the Python bindings, including SI parameter conversion."""
import unittest

import numpy as np

import sRCWA
from sRCWA.catalog import tensors
from sRCWA.spectrum import converge


def grating(thickness, orders=(3, 0), edge=-.1, **options):
    cells = np.tile(np.eye(6, dtype=complex), (1, 2, 1, 1))
    cells[0, 0, :3, :3] *= 4
    return sRCWA.DifferentiableRCWA(
        [dict(constitutive=cells, thickness_um=thickness, x_boundaries=[-.5, edge, .5])],
        Wavelength=.7, Orders=orders, **options)


def reference(thickness, order):
    sim = sRCWA.new(Lattice=1., Orders=(order, 0))
    sim.setMaterial("Air", 1.)
    sim.setMaterial("Bar", 4.)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")
    sim.addLayer("film", thickness, "Air")
    sim.setRegionRectangle("film", "Bar", Center=(-.3, 0.), Angle=0., Halfwidths=(.2, .5))
    sim.setExcitationPlanewave((0., 0.))
    return next(r["T"] for r in sim.diffractionOrders([.7], ["TE"], Workers=1)
                if (r["m"], r["n"]) == (1, 0))


class BindingTests(unittest.TestCase):
    def test_graphene_scattering_energy(self):
        hbar_ev_s = 6.62607015e-34 / (2 * np.pi * 1.602176634e-19)
        params = dict(ef_ev=.3, T_K=300., thickness_nm=.34)
        for gamma in (.001, .01, .05):
            for wavelength in (2., 5., 10., 20.):
                def epsilon(**kw):
                    return tensors("GrapheneKubo", wavelength, dict(params, **kw))["epsilon"]
                actual = epsilon(gamma_ev=gamma)
                expected = epsilon(tau_ps=1e12 * hbar_ev_s / gamma)
                for part in (np.real, np.imag):
                    np.testing.assert_allclose(part(actual), part(expected), rtol=2e-6, atol=1e-8)
        with self.assertRaises(ValueError):
            epsilon(gamma_ev=.01, tau_ps=.5)

    def test_interface_fresnel(self):
        result = sRCWA.DifferentiableRCWA([], Wavelength=.7, BottomIndex=1.5)
        for bottom in (False, True):
            for port, power in (("R", .04), ("T", .96)):
                obj = result.orderObjective((0, 0), port, FromBottom=bottom)
                np.testing.assert_allclose(obj["value"], power, rtol=2e-6)
                self.assertEqual(obj["gradient"]["layers"], [])

    def test_grating_convergence(self):
        def evaluate(m):
            h = .27
            result = grating(h, (m, 0))
            single = result.S["S21"].dtype == np.complex64
            step = 1e-3 if single else 1e-6
            obj = result.orderObjective((1, 0), Polarization="s")
            grad = obj["gradient"]["thickness_um"][0]
            fd = (reference(h+step, m) - reference(h-step, m)) / (2*step)
            # Repeated single-precision scatterer doubling accumulates roundoff
            # with increasing order. Bound the relative error as well as the floor.
            np.testing.assert_allclose(obj["value"], reference(h, m),
                                       rtol=3e-4 if single else 1e-11, atol=1e-6 if single else 1e-11)
            np.testing.assert_allclose(grad, fd, atol=3e-3 if single else 1e-7)
            return dict(eta=obj["value"], dh=grad)

        scan = converge(evaluate, [3, 5, 9, 13, 17], atol=1e-6, rtol=.01,
                        stable_steps=2, stop_on_convergence=False)
        self.assertGreater(scan["history"][0]["values"]["dh"], 0.)
        self.assertLess(scan["values"]["dh"], 0.)
        self.assertFalse(scan["converged"])

    def test_oblique_coherent_incidence(self):
        for bottom in (False, True):
            options = dict(BlochVector=(.09, .11), TopIndex=1.1, BottomIndex=1.43,
                           LiOrder="XThenY" if bottom else "YThenX")
            def solve(edge):
                return grating(.23, (1, 1), edge, **options)
            result = solve(-.13)
            incident = np.zeros(18, dtype=complex)
            incident[[3, 4, 13]] = (.2+.1j, 1j, -.4+.3j)
            single = result.S["S21"].dtype == np.complex64
            step = 1e-3 if single else 1e-6
            plus, minus = solve(-.13+step), solve(-.13-step)
            for port in ("R", "T"):
                total = result.power(incident, bottom)[port]
                grad = result.powerGradient(port, incident, bottom)["thickness_um"]
                values = [result.orderObjective(order, port, "both", incident, bottom)
                          for order in result.orders]
                np.testing.assert_allclose(sum(v["value"] for v in values), total, atol=1e-6)
                np.testing.assert_allclose(sum(v["gradient"]["thickness_um"][0] for v in values),
                                           grad[0], atol=1e-4 if single else 1e-10)
                for pol in ("s", "p"):
                    def measure(r):
                        return r.orderObjective((1, 0), port, pol, incident, bottom)
                    fd = (measure(plus)["value"] - measure(minus)["value"]) / (2*step)
                    slope = measure(result)["gradient"]["layers"][0]["x_boundaries"][1]
                    np.testing.assert_allclose(slope, fd, atol=2e-3 if single else 1e-7)

    def test_two_dimensional_loss_gradient(self):
        cells = np.tile(np.eye(6, dtype=complex), (2, 2, 1, 1))
        cells[0, 1, :3, :3] *= 2.1
        cells[1, 1, :3, :3] *= 3.2
        def solve(loss):
            cells[1, 1, 1, 1] = 3.2 + 1j*loss
            return sRCWA.DifferentiableRCWA(
                [dict(constitutive=cells, thickness_um=.32)],
                Wavelength=.61, Orders=(1, 1), BlochVector=(.07, -.08))

        result = solve(.12)
        single = result.S["S21"].dtype == np.complex64
        step = 2e-3 if single else 1e-6
        obj = result.orderObjective((1, -1))
        grad = obj["gradient"]["layers"][0]["constitutive"][1, 1, 1, 1].imag
        def value(loss):
            return solve(loss).orderObjective((1, -1))["value"]
        fd = (value(.12+step) - value(.12-step)) / (2*step)
        self.assertGreater(abs(fd), 1e-5)
        np.testing.assert_allclose(grad, fd, atol=1e-4 if single else 1e-8)

    def test_invalid_and_evanescent_channels(self):
        result = grating(.27)
        obj = result.orderObjective((2, 0))
        self.assertEqual(obj["value"], 0.)
        self.assertEqual(obj["gradient"]["thickness_um"], [0.])
        for args in [((4, 0),), ((1, 0), "A"), ((1, 0), "T", "x")]:
            with self.assertRaises(ValueError):
                result.orderObjective(*args)
        with self.assertRaises(ValueError):
            result.orderObjective((1, 0), Incident=[1] + [0]*13)

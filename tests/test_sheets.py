"""Independent Fresnel, Joule power and continuity checks for electric sheets."""
import unittest

import numpy as np
import sRCWA
from sRCWA.catalog import grapheneConductivity, tensors

Z0 = 376.730313668
TOL = 2e-10 if sRCWA.DifferentiableRCWA([], Wavelength=1.).S["S11"].dtype == np.complex128 else 2e-4


def stack(n=1., **options):
    sim = sRCWA.new(**options)
    sim.setMaterial("Air", 1.)
    sim.setMaterial("Exit", n*n)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Exit")
    return sim


class SheetTests(unittest.TestCase):
    def check_balance(self, result):
        self.assertLess(abs(result["balance_residual"]), TOL)
        losses = result["sheets"].values()
        for loss in losses:
            self.assertAlmostEqual(loss["fraction"], loss["flux_difference"], delta=TOL)
            self.assertLess(loss["electric_residual"], TOL)
            self.assertLess(loss["magnetic_residual"], TOL)
        self.assertAlmostEqual(sum(result["layer_fractions"]) + sum(x["fraction"] for x in losses),
                               result["A"], delta=TOL)

    def test_fresnel(self):
        for n in (1., 1.52):
            sim = stack(n)
            for angle in (0., 29., 65.):
                kx = np.sin(np.deg2rad(angle))
                q = np.sqrt(np.array([1., n*n]) - kx*kx)
                for p in (False, True):
                    y = np.array([1., n*n])/q if p else q
                    for bottom in (False, True):
                        a, b = y[::-1] if bottom else y
                        sim.setExcitationPlanewave((angle, 17.), complex(not p), complex(p),
                                                   FromBottom=bottom)
                        for g in (0., 2., .4j, .13-.27j):
                            r = sim.sheetResponse({0: g/Z0}, Wavelength=1.)
                            self.check_balance(r)
                            den = abs(a+b+g)**2
                            np.testing.assert_allclose([r["R"], r["T"], r["A"]],
                                [abs(a-b-g)**2/den, 4*a*b/den, 4*a*g.real/den],
                                atol=TOL, rtol=TOL)

    def test_tensor_and_full_scattering(self):
        sim = stack()
        g = np.array([[.28+.5j, .14+.02j], [-.14+.03j, .31-.19j]])
        for bottom in (False, True):
            sim.setExcitationPlanewave((0., 0.), 1., 0., FromBottom=bottom)
            r = sim.sheetResponse({0: g/Z0}, Wavelength=.81, ReturnS=True)
            self.check_balance(r)
            e = np.linalg.solve(2*np.eye(2)+g, [0., 2.])
            np.testing.assert_allclose([r["T"], r["A"]],
                [np.vdot(e, e).real, np.vdot(e, g@e).real], atol=TOL, rtol=TOL)
            other = sim.sheetResponse({0: g/Z0}, Wavelength=.81)
            self.assertNotIn("S", other)
            self.assertAlmostEqual(r["A"], other["A"], delta=TOL)
            for name in ("S11", "S12", "S21", "S22"):
                self.assertEqual(r["S"][name].shape, (2, 2))
            t = r["S"]["S12" if bottom else "S21"]
            self.assertAlmostEqual(np.linalg.norm(t[:, 0])**2, r["T"], delta=TOL)

    def test_two_sheets(self):
        sim = stack()
        sim.addLayer("gap", .19, "Air")
        sim.setExcitationPlanewave((0., 0.), .3+.4j, -.7j)
        g1, g2 = .32+.2j, .57-.3j
        a, b = -g1/(2+g1), -g2/(2+g2)
        phase = np.exp(2j*np.pi*.19/.89)
        t = (1+a)*(1+b)*phase/(1-a*b*phase**2)
        r = a + (1+a)**2*b*phase**2/(1-a*b*phase**2)
        result = sim.sheetResponse({0: g1/Z0, 1: g2/Z0}, Wavelength=.89, ReturnS=True)
        self.check_balance(result)
        np.testing.assert_allclose([result["R"], result["T"], result["sheets"][0]["fraction"],
                                    result["sheets"][1]["fraction"]],
                                   [abs(r)**2, abs(t)**2, g1.real*abs(1+r)**2, g2.real*abs(t)**2],
                                   atol=TOL, rtol=TOL)

    def test_periodic_loss_and_internal_sheets(self):
        for orders in ((2, 0), (1, 1)):
            sim = stack(1.42, Lattice=(.78, .9), Orders=orders)
            sim.setMaterial("Film", 3.2+.18j)
            for i in range(4):
                sim.addLayer(str(i), .08, "Air" if i%2 == 0 else "Film")
            sim.setRegionRectangle("0", "Film", Center=(0, 0), Angle=0, Halfwidths=(.19, .22))
            sim.setExcitationPlanewave((13., 19.), .8+.3j, -.2j)
            result = sim.sheetResponse({0: .0009j, 2: .001+.001j, 4: .002}, Wavelength=1.07)
            self.check_balance(result)
            self.assertGreater(result["sheets"][2]["fraction"], 0.)
            self.assertGreater(result["layer_fractions"][0], 0.)
            self.assertAlmostEqual(result["sheets"][0]["fraction"], 0., delta=TOL)

    def test_nonzero_order_and_total_internal_reflection(self):
        sim = stack(.8, Lattice=1., Orders=(2, 0))
        sim.setExcitationPlanewave((0., 0.), Order=(1, 0))
        g = .37+.15j
        for wl in (.63, .93):
            a = np.sqrt(1-wl**2)
            b = np.sqrt(complex(.8**2-wl**2))
            den = abs(a+b+g)**2
            r = sim.sheetResponse({0: g/Z0}, Wavelength=wl, ReturnS=True)
            self.check_balance(r)
            np.testing.assert_allclose([r["R"], r["T"], r["A"]],
                [abs(a-b-g)**2/den, 4*a*b.real/den, 4*a*g.real/den], atol=TOL, rtol=TOL)

    def test_graphene(self):
        params = dict(ef_ev=.3, T_K=300., gamma_ev=.01)
        sigma = grapheneConductivity(10., params)
        eps = tensors("GrapheneKubo", 10., dict(params, thickness_nm=.34))["epsilon"][0, 0]
        expected = -1j*(eps-1)*8.8541878128e-12*2*np.pi*299792458/1e-5*.34e-9
        np.testing.assert_allclose(sigma, expected, rtol=TOL, atol=0.)
        sim = stack()
        sim.setExcitationPlanewave((0., 0.))
        r = sim.sheetResponse({0: sigma}, Wavelength=10.)
        self.check_balance(r)
        g = Z0*sigma
        self.assertAlmostEqual(r["A"], 4*g.real/abs(2+g)**2, delta=TOL)
        with self.assertRaises(ValueError):
            grapheneConductivity(10., dict(params, thickness_nm=.34))

    def test_invalid_inputs(self):
        sim = stack()
        sim.setExcitationPlanewave((0., 0.))
        for invalid in ({}, {-1: 0.}, {1: .1}, {0: np.nan}, {0: np.eye(3)}, {True: .01}):
            with self.assertRaises(ValueError):
                sim.sheetResponse(invalid, Wavelength=1.)

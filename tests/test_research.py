"""Momentum, dipole power and inverse-design regression tests."""
import unittest
import numpy as np
import sRCWA
from sRCWA.workflow import optimizeDesign


SINGLE = sRCWA.DifferentiableRCWA([], Wavelength=1.).S["S11"].dtype == np.complex64
TOL = 2e-4 if SINGLE else 2e-10
EPS0 = 8.8541878128e-12


def vacuum(orders=(0, 0), lattice=(.45, .44)):
    sim = sRCWA.new(Lattice=lattice, Orders=orders)
    sim.setMaterial("Air", 1.)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")
    return sim


class ResearchTests(unittest.TestCase):
    def test_film_pressure(self):
        sim = vacuum()
        sim.setExcitationPlanewave((0., 0.))
        empty = sim.opticalForce(1.)
        np.testing.assert_allclose(empty["pressure_pa"], 0, atol=TOL*EPS0)
        sim.setMaterial("Film", 4.)
        sim.addLayer("film", .125, "Film")
        for bottom in (False, True):
            sim.setExcitationPlanewave((0., 0.), .6j, .8, FromBottom=bottom)
            force = sim.opticalForce(1., UpperZ=-.17, LowerZ=.23)
            sign = -1 if bottom else 1
            np.testing.assert_allclose(force["pressure_pa"], [0, 0, sign*.36*EPS0],
                                       atol=TOL*EPS0, rtol=TOL)
            np.testing.assert_allclose(force["force_n"][2], sign*.36*EPS0*.45*.44e-12, rtol=TOL)
            self.assertEqual(force["upper_stress_pa"].shape, (3, 3))
            with self.assertRaises(ValueError):
                sim.opticalForce(1., Upper="film")

    def test_periodic_momentum(self):
        sim = vacuum((3, 0), (1., 1.))
        sim.setMaterial("bar", 4.+.1j)
        sim.addLayer("film", .27, "Air")
        sim.setRegionRectangle("film", "bar", Center=(0., 0.), Angle=0., Halfwidths=(.2, .5))
        sim.setExcitationPlanewave((9., 0.))
        theta = np.deg2rad(9.)
        momentum = np.array([np.sin(theta), 0., np.cos(theta)])
        for r in sim.diffractionAmplitudes(Wavelength=.7):
            if r["propagating"]:
                momentum -= r["efficiency"]*np.real(r["k"])
        expected = .5*EPS0*np.cos(theta)*momentum
        for z in (0., .19):
            f = sim.opticalForce(.7, UpperZ=-z, LowerZ=z)
            np.testing.assert_allclose(f["pressure_pa"], expected, atol=TOL*EPS0)

    def test_dipole(self):
        sim = vacuum()
        for axis in (0, 2):
            src = dict(Position=(0., 0., 0.), Electric=np.eye(3)[axis], Host="Air")
            ratios = []
            for na in (0., .5, 1.):
                r = sim.dipoleRadiation(src, 1., SourceBlochPoints=(17, 17), NA=na)
                self.assertAlmostEqual(r["purcell"], 1., delta=TOL)
                self.assertLess(abs(r["angular_residual"]), TOL)
                self.assertLess(abs(r["balance_residual"]), TOL)
                ratios.append(r["collection_efficiency"])
                for side in ("top", "bottom"):
                    rays = r[side]
                    self.assertGreater(len(rays), 10)
                    projected = rays[:, 2]**2 if axis == 0 else 1-rays[:, 2]**2-rays[:, 3]**2
                    np.testing.assert_allclose(rays[:, 8], (1-projected)/8, atol=TOL)
                    self.assertAlmostEqual(np.sum(rays[:, 7]), r[side+"_outgoing"], delta=TOL)
            self.assertEqual(ratios[0], 0.)
            self.assertTrue(0 < ratios[1] < ratios[2])
            self.assertAlmostEqual(ratios[2], .5, delta=TOL)

    def test_joint_objective(self):
        def evaluate(x, wavelength, angles, offsets):
            c = np.eye(6, dtype=complex)
            c[:3, :3] *= 4
            theta, phi = np.deg2rad(angles)
            k = np.sin(theta)*np.array([np.cos(phi), np.sin(phi)])
            result = sRCWA.DifferentiableRCWA(
                [dict(constitutive=c, thickness_um=x[0]+offsets[0])],
                Wavelength=wavelength, BlochVector=k)
            obj = result.orderObjective((0, 0), "R")
            return obj["value"], obj["gradient"]["thickness_um"]

        def solve(thickness, beta, iterations):
            return optimizeDesign(evaluate, [thickness], [[.04, .18]],
                                  wavelengths=[.8, 1.], angles=[(0., 0.), (30., 17.)],
                                  tolerances=[[-.01], [.01]], weights=np.arange(1, 9).reshape(2, 2, 2),
                                  beta=beta, iterations=iterations)

        for beta in (0., 20.):
            h = 2e-4 if SINGLE else 1e-6
            start = solve(.065, beta, 0)
            fd = (solve(.065+h, beta, 0)["value"]-solve(.065-h, beta, 0)["value"])/(2*h)
            np.testing.assert_allclose(start["gradient"][0], fd, rtol=.003 if SINGLE else 1e-7)
            result = solve(.065, beta, 6)
            self.assertTrue(np.all(np.diff(result["history"]) > 0))
            self.assertGreater(result["value"], start["value"]+.01)
            self.assertEqual(result["scores"].shape, (2, 2, 2))
            self.assertTrue(.04 <= result["design"][0] <= .18)

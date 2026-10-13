"""Public API and band-path integration checks against the native extension."""
import inspect
import re
import unittest

import numpy as np

import sRCWA


class FrontendApiTests(unittest.TestCase):
    def test_public_methods_have_no_get_prefix(self):
        for module in (sRCWA, sRCWA._backend):
            for name, value in vars(module).items():
                if not name.startswith('_') and inspect.isclass(value):
                    with self.subTest(name=name):
                        self.assertEqual([n for n in dir(value) if re.match(r'get[A-Z_]', n)], [])
        for name in ('spectrum', 'fieldGrid', 'sParameters', 'bandStructure',
                     'blochModes', 'resonanceBands', 'groupVelocity'):
            self.assertTrue(callable(getattr(sRCWA.Simulation, name)))
        self.assertFalse(hasattr(sRCWA.ResonanceProblem, 'track'))

    def test_spectrum_and_prepared_stack_use_new_names(self):
        sim = sRCWA.new(Lattice=(1., 1.), Orders=(0, 0))
        sim.setMaterial('film', 4.)
        sim.addLayer('slab', .17, 'film')
        direct = sim.spectrum([1.], Polarizations=['TE'])
        self.assertAlmostEqual(float(direct['R'][0]+direct['T'][0]), 1., places=12)
        prepared = sim.prepareStack(Wavelength=1.)
        cached, direct = prepared.sParameters(), sim.sParameters(1.)
        self.assertEqual(cached.dtype, direct.dtype)
        for name in direct.dtype.names:
            if direct[name].dtype.kind in 'fc':
                np.testing.assert_allclose(cached[name], direct[name], atol=1e-12)
            else:
                np.testing.assert_array_equal(cached[name], direct[name])
        self.assertEqual(sim.layerEigenmodes('slab', Wavelength=1.).fields(
            Mode=0, Points=[(0., 0., .08)]).shape, (1, 6))

    def test_pwem_and_resonance_share_path_geometry(self):
        periods = (1.2, .9)
        vertices = [(0., 0.), (.04, 0.), (.04, .04)]
        crystal = sRCWA.PWEM(np.full((9, 9), 4.), periods=periods, orders=1)
        bulk = crystal.bands(vertices, points_per_segment=3, num_bands=3)
        self.assertEqual(bulk.vertex_indices.dtype.kind, 'i')
        sim = sRCWA.new(Lattice=periods, Orders=(0, 0))
        sim.setMaterial('film', np.diag([4., 4.41, 4.]))
        sim.addLayer('slab', .5, 'film')
        slab = sim.resonanceBands([6.3-1.1j], Path=vertices,
                                  PointsPerSegment=3, StoreModes=True)
        np.testing.assert_array_equal(bulk.kpoints, slab.bloch_vectors)
        np.testing.assert_array_equal(bulk.vertex_indices, slab.vertex_indices)
        np.testing.assert_allclose(bulk.distances, slab.distance, atol=1e-14)
        self.assertTrue(slab.resolved.all())
        self.assertLess(abs(slab.k0[0, 0]-(2*np.pi-1j*np.log(3))), 1e-8)
        self.assertEqual(slab.mode(Point=1, Band=0).fields([(0., 0., .25)]).shape, (1, 6))

    def test_bloch_band_structure_preserves_uniform_medium_indices(self):
        sim = sRCWA.new(Lattice=(1., 1.), Orders=(0, 0))
        sim.setMaterial('film', np.diag([4., 4.41, 4.]))
        sim.addLayer('slab', .17, 'film')
        bands = sim.bandStructure([1.7, 1.8], [(0., 0.)], Track=False)
        for row in bands['effective_indices'][:, 0]:
            np.testing.assert_allclose(np.sort(row.real), [-2.1, -2., 2., 2.1], atol=1e-12)
            np.testing.assert_allclose(row.imag, 0., atol=1e-12)


if __name__ == '__main__':
    unittest.main()

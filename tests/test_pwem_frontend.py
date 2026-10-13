"""Run with: python -m unittest discover -s tests -p test_pwem_frontend.py"""

from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sRCWA import PWEM, UnitCell2D, UnitCell3D


class UnitCellTests(unittest.TestCase):
    def test_callable_dielectric_profile_in_periodic_disk(self):
        cell = UnitCell2D.triangular(1., resolution=41)
        profile = lambda x, y: 8 + 3*(x*x+y*y)
        cell.add_circle(radius=.4, epsilon=profile)
        t = (np.arange(41)+.5)/41-.5
        x = t[:, None] + .5*t[None, :]
        y = np.broadcast_to(np.sqrt(3)/2*t[None, :], x.shape)
        expected = np.ones((41, 41))
        # Independent nearest-center distances over neighboring lattice sites.
        distance = np.full_like(x, np.inf)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                distance = np.minimum(distance, (x-i-.5*j)**2+(y-np.sqrt(3)/2*j)**2)
        inside = distance < .4**2
        expected[inside] = 8+3*distance[inside]
        np.testing.assert_allclose(cell.sample(), expected, atol=1e-13)
        translated = UnitCell2D.triangular(1., resolution=41)
        translated.add_circle(radius=.4, epsilon=profile, center=cell.lattice_vectors[0]-cell.lattice_vectors[1])
        np.testing.assert_allclose(translated.sample(), expected, atol=1e-13)
        cell.add_circle(radius=.08, epsilon=1)
        self.assertEqual(cell.sample()[20, 20], 1)

    def test_callable_dielectric_profile_validation_and_local_frame(self):
        cell = UnitCell2D.square(1., resolution=11)
        cell.add_rectangle(size=(.8, .8), angle=90, epsilon=lambda x, y: 4+x+2*y)
        t = (np.arange(11)+.5)/11-.5
        self.assertAlmostEqual(cell.sample()[6, 7], 4+t[7]-2*t[6])
        for profile in (lambda x,y: -1, lambda x,y: np.nan,
                        lambda x,y: 1+1j, lambda x,y: np.ones((2, 2))):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                UnitCell2D.square(1., resolution=11).add_circle(radius=.3, epsilon=profile).sample()

    def test_legacy_circle_grid_and_spectrum_are_preserved(self):
        cell = UnitCell2D.square(1, resolution=512, sampling="node")
        cell.add_circle(radius=.2, epsilon=8.9)
        x, y = np.meshgrid(np.arange(512) - 256, np.arange(512) - 256, indexing="ij")
        old = np.where(x*x + y*y < (.2*512)**2, 8.9, 1.)
        np.testing.assert_array_equal(cell.sample(), old)
        native = PWEM(old, periods=(1, 1), orders=3)
        modeled = cell.pwem(orders=3)
        for pol in ("TE", "TM"):
            np.testing.assert_allclose(
                native.solve((.19, .11), polarization=pol, tm_inverse_rule="matrix"),
                modeled.solve((.19, .11), polarization=pol, tm_inverse_rule="matrix"),
                atol=1e-12, rtol=1e-12)

    def test_annulus_preserves_existing_triangular_sampling(self):
        cell = UnitCell2D.triangular(.5, resolution=128)
        cell.add_ring(inner_radius=.266*.5, outer_radius=.45*.5, epsilon=12)
        lattice = cell.lattice_vectors
        t = (np.arange(128)+.5)/128-.5
        u, v = t[:, None], t[None, :]
        old = np.ones((128, 128))
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                x = (u-i)*lattice[0, 0]+(v-j)*lattice[1, 0]
                y = (u-i)*lattice[0, 1]+(v-j)*lattice[1, 1]
                r2 = x*x+y*y
                old[(r2 >= (.266*.5)**2) & (r2 < (.45*.5)**2)] = 12
        np.testing.assert_array_equal(cell.sample(), old)
        analytic_fraction = np.pi*(.45**2-.266**2)/(np.sqrt(3)/2)
        self.assertAlmostEqual(np.mean(cell.sample() == 12), analytic_fraction, delta=.002)

    def test_periodicity_for_translated_regions(self):
        lattice = np.array([[1., 0.], [.5, np.sqrt(3)/2]])
        a = UnitCell2D(lattice, resolution=(67, 59))
        b = UnitCell2D(lattice, resolution=(67, 59))
        center = np.array([.43, .09])
        a.add_ring(inner_radius=.08, outer_radius=.24, epsilon=5, center=center)
        b.add_ring(inner_radius=.08, outer_radius=.24, epsilon=5,
                   center=center+3*lattice[0]-2*lattice[1])
        np.testing.assert_array_equal(a.sample(), b.sample())

    def test_skew_cell_includes_images_beyond_nearest_nine(self):
        lattice = np.array([[1., 0.], [4., .3]])
        cell = UnitCell2D(lattice, resolution=(41, 43))
        cell.add_circle(radius=.16, epsilon=7)
        u = (np.arange(41)[:, None]+.5)/41-.5
        v = (np.arange(43)[None, :]+.5)/43-.5
        expected, nearest = np.ones((41, 43)), np.ones((41, 43))
        for i in range(-8, 9):
            for j in range(-8, 9):
                mask = (u-i+4*(v-j))**2+(.3*(v-j))**2 < .16**2
                expected[mask] = 7
                if abs(i) <= 1 and abs(j) <= 1:
                    nearest[mask] = 7
        self.assertTrue(np.any(nearest != expected))
        np.testing.assert_array_equal(cell.sample(), expected)

    def test_rotated_rectangle_and_later_air_hole(self):
        cell = UnitCell2D.rectangular((1.4, 1.), background=2., resolution=(65, 63))
        self.assertIs(cell.add_rectangle(size=(.6, .2), angle=90, epsilon=9), cell)
        t = (np.arange(65)+.5)/65*1.4-.7
        s = (np.arange(63)+.5)/63-.5
        expected = np.where((abs(t[:, None]) < .1) & (abs(s[None, :]) < .3), 9., 2.)
        np.testing.assert_array_equal(cell.sample(), expected)
        cell.add_circle(radius=.04, epsilon=1)
        result = cell.sample()
        self.assertEqual(result[32, 31], 1)
        self.assertEqual(result[32, 40], 9)
        self.assertEqual(result[0, 0], 2)
        result[:] = -100
        self.assertGreater(cell.sample().min(), 0)

    def test_ring_hole_preserves_previous_material(self):
        cell = UnitCell2D.square(1, background=3, resolution=51)
        cell.add_circle(radius=.1, epsilon=5)
        cell.add_ring(inner_radius=.2, outer_radius=.4, epsilon=9)
        result = cell.sample()
        self.assertEqual(result[25, 25], 5)
        self.assertEqual(result[32, 25], 3)
        self.assertEqual(result[40, 25], 9)

    def test_prepared_solver_is_a_snapshot(self):
        cell = UnitCell2D.square(1, resolution=17)
        crystal = cell.pwem(orders=1)
        before = crystal.solve((.1, .2), polarization="TE")
        cell.add_circle(radius=.25, epsilon=12)
        np.testing.assert_array_equal(crystal.solve((.1, .2), polarization="TE"), before)
        self.assertGreater(np.max(abs(cell.pwem(orders=1).solve((.1, .2), polarization="TE")-before)), .01)

    def test_invalid_geometry_is_rejected_before_sampling(self):
        for args in (dict(lattice_vectors=[[1, 0], [2, 0]]),
                     dict(lattice_vectors=[[1, 0], [0, 1]], background=-1),
                     dict(lattice_vectors=[[1, 0], [0, 1]], resolution=0),
                     dict(lattice_vectors=[[1, 0], [0, 1]], sampling="unknown")):
            with self.subTest(args=args), self.assertRaises(ValueError):
                UnitCell2D(**args)
        cell = UnitCell2D.square(1)
        for args in (dict(inner_radius=.3, outer_radius=.2, epsilon=12),
                     dict(inner_radius=-.1, outer_radius=.2, epsilon=12),
                     dict(inner_radius=0, outer_radius=.2, epsilon=np.nan),
                     dict(inner_radius=0, outer_radius=.2, epsilon=np.complex128(12+1j))):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cell.add_ring(**args)
        with self.assertRaises(ValueError):
            cell.add_rectangle(size=(.2, 0), epsilon=2)
        with self.assertRaises(ValueError):
            cell.add_circle(radius=.2, epsilon=2, center=(np.inf, 0))


class UnitCell3DTests(unittest.TestCase):
    def test_sphere_matches_periodic_distance(self):
        cell = UnitCell3D.orthorhombic((1., .8, 1.2), resolution=(25, 27, 23))
        cell.add_sphere(radius=.21, center=(.42, .1, -.2), epsilon=9)
        periods = (1., .8, 1.2)
        sizes = (25, 27, 23)
        center = (.42, .1, -.2)
        axes = [(np.arange(n)+.5)*p/n-p/2 for n, p in zip(sizes, periods)]
        grid = np.meshgrid(*axes, indexing="ij", sparse=True)
        distance = sum(((x-c+p/2) % p-p/2)**2
                       for x, c, p in zip(grid, center, periods))
        expected = np.where(distance < .21**2, 9., 1.)
        np.testing.assert_array_equal(cell.sample(), expected)

    def test_periodic_box_faces_and_paint_order(self):
        cell = UnitCell3D.cubic(1., resolution=20)
        cell.add_box(size=(1, 1, 1), epsilon=4, center=(.5, .5, .5))
        np.testing.assert_array_equal(cell.sample(), np.full((20, 20, 20), 4.))
        cell.add_box(size=(.4, 1, 1), epsilon=1, center=(.5, 0, 0))
        result = cell.sample()
        self.assertEqual(np.mean(result == 1), .4)
        self.assertEqual(result[10, 10, 10], 4.)
        self.assertEqual(result[0, 0, 0], 1.)

    def test_skew_lattice_translations_and_non_nearest_images(self):
        from itertools import product
        lattice = np.array([[1., 0., 0.], [4., .3, 0.], [.2, .1, .8]])
        cell = UnitCell3D(lattice, resolution=13)
        cell.add_sphere(radius=.16, epsilon=5)
        shifted = UnitCell3D(lattice, resolution=13)
        shifted.add_sphere(radius=.16, epsilon=5, center=2*lattice[0]-lattice[1]+3*lattice[2])
        np.testing.assert_array_equal(cell.sample(), shifted.sample())
        axes = np.meshgrid(*([(np.arange(13)+.5)/13-.5]*3), indexing="ij", sparse=True)
        expected = np.ones((13, 13, 13))
        for i, j, k in product(range(-6, 7), range(-2, 3), range(-2, 3)):
            x = axes[0]-i+4*(axes[1]-j)+.2*(axes[2]-k)
            y = .3*(axes[1]-j)+.1*(axes[2]-k)
            z = .8*(axes[2]-k)
            expected[x*x+y*y+z*z < .16**2] = 5
        np.testing.assert_array_equal(cell.sample(), expected)

    def test_vector_inverse_rule_matches_full_electric_maxwell_problem(self):
        lattice = np.array([[1., 0., 0.], [.3, .9, 0.], [.2, .1, .8]])
        cell = UnitCell3D(lattice, resolution=9)
        cell.add_box(size=(.3, .5, .2), epsilon=8)
        epsilon = cell.sample()
        harmonics = np.stack(np.meshgrid(*([np.arange(-1, 2)]*3), indexing="ij"), axis=-1).reshape(-1, 3)
        differences = (harmonics[:, None, :]-harmonics[None, :, :]) % 9
        fourier = np.fft.fftn(epsilon)/epsilon.size
        convolution = fourier[tuple(np.moveaxis(differences, -1, 0))]
        metric = np.kron(convolution, np.eye(3))
        k = np.array([.13, .21, .19])
        q = (harmonics+k) @ (2*np.pi*np.linalg.inv(lattice).T)
        electric = np.zeros((81, 81), dtype=complex)
        for i, wavevector in enumerate(q):
            electric[3*i:3*i+3, 3*i:3*i+3] = np.dot(wavevector, wavevector)*np.eye(3)-np.outer(wavevector, wavevector)
        factor = np.linalg.cholesky(metric)
        reduced = np.linalg.solve(factor, electric)
        reduced = np.linalg.solve(factor, reduced.conj().T).conj().T
        eigenvalues = np.linalg.eigvalsh(reduced)
        np.testing.assert_allclose(eigenvalues[:27], 0., atol=1e-10)
        expected = np.sqrt(eigenvalues[27:])
        native = cell.pwem(orders=1).solve(k, polarization="vector", tm_inverse_rule="matrix")
        np.testing.assert_allclose(native, expected, rtol=1e-10, atol=1e-10)

    def test_invalid_3d_shapes_and_cells(self):
        with self.assertRaises(ValueError):
            UnitCell3D([[1, 0, 0], [0, 1, 0], [1, 1, 0]])
        with self.assertRaises(ValueError):
            UnitCell3D.cubic(1., resolution=(10, 10))
        cell = UnitCell3D.cubic(1.)
        with self.assertRaises(ValueError):
            cell.add_box(size=(1, .2, 0), epsilon=4)
        with self.assertRaises(ValueError):
            cell.add_sphere(radius=.2, epsilon=4, center=(0, 0))


class AnisotropicPwemTests(unittest.TestCase):
    def test_homogeneous_diagonal_dispersion_and_rotated_frame(self):
        epsilon = np.diag([2., 4., 6.])
        crystal = PWEM(np.broadcast_to(epsilon, (1, 1, 1, 3, 3)),
                       periods=(1., 1., 1.), orders=0)
        expected = 2*np.pi*.23/np.sqrt([4., 2.])
        angle = .37
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)],
                             [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]])
        rotated = PWEM(np.broadcast_to(rotation@epsilon@rotation.T, (1, 1, 1, 3, 3)),
                       lattice_vectors=rotation.T, orders=0)
        self.assertTrue(crystal.anisotropic)
        self.assertEqual(crystal.dimension, 3)
        for rule in ("matrix", "fourier"):
            np.testing.assert_allclose(crystal.solve((0, 0, .23), tm_inverse_rule=rule), expected, rtol=1e-12)
            np.testing.assert_allclose(rotated.solve((0, 0, .23), tm_inverse_rule=rule), expected, rtol=1e-12)
        np.testing.assert_array_equal(crystal.solve((0, 0, 0)), [0, 0])
        with self.assertRaises(ValueError):
            crystal.solve((0, 0, .23), polarization="TE")

    def test_isotropic_tensor_preserves_scalar_spectrum(self):
        cell = UnitCell3D.cubic(1., resolution=9)
        cell.add_sphere(radius=.3, epsilon=8.)
        epsilon = cell.sample()
        scalar = cell.pwem(orders=1)
        tensor = PWEM(epsilon[..., None, None]*np.eye(3), periods=(1, 1, 1), orders=1)
        for rule in ("matrix", "fourier"):
            for k in ((0, 0, 0), (.13, .21, .19)):
                np.testing.assert_allclose(tensor.solve(k, tm_inverse_rule=rule),
                                           scalar.solve(k, tm_inverse_rule=rule), rtol=1e-11, atol=1e-10)

    def test_nonuniform_tensor_matches_independent_electric_maxwell(self):
        lattice = np.array([[1., 0., 0.], [.3, .9, 0.], [.2, .1, .8]])
        cell = UnitCell3D(lattice, resolution=9, background=1.4)
        cell.add_box(size=(.3, .5, .2), epsilon=[[4., .6, .2], [.6, 3., .4], [.2, .4, 2.]])
        epsilon = cell.sample()
        harmonics = np.stack(np.meshgrid(*([np.arange(-1, 2)]*3), indexing="ij"), axis=-1).reshape(-1, 3)
        differences = (harmonics[:, None, :]-harmonics[None, :, :]) % 9
        fourier = np.fft.fftn(epsilon, axes=(0, 1, 2))/9**3
        blocks = fourier[tuple(np.moveaxis(differences, -1, 0))]
        metric = blocks.transpose(0, 2, 1, 3).reshape(81, 81)
        k = np.array([.13, .21, .19])
        q = (harmonics+k) @ (2*np.pi*np.linalg.inv(lattice).T)
        electric = np.zeros((81, 81), dtype=complex)
        for i, wavevector in enumerate(q):
            electric[3*i:3*i+3, 3*i:3*i+3] = np.dot(wavevector, wavevector)*np.eye(3)-np.outer(wavevector, wavevector)
        inverse_fourier = np.fft.fftn(np.linalg.inv(epsilon), axes=(0, 1, 2))/9**3
        inverse_blocks = inverse_fourier[tuple(np.moveaxis(differences, -1, 0))]
        fourier_metric = np.linalg.inv(inverse_blocks.transpose(0, 2, 1, 3).reshape(81, 81))
        crystal = cell.pwem(orders=1)
        for rule, electric_metric in (("matrix", metric), ("fourier", fourier_metric)):
            factor = np.linalg.cholesky(electric_metric)
            reduced = np.linalg.solve(factor, electric)
            reduced = np.linalg.solve(factor, reduced.conj().T).conj().T
            eigenvalues = np.linalg.eigvalsh(reduced)
            np.testing.assert_allclose(eigenvalues[:27], 0., atol=1e-10)
            native = crystal.solve(k, tm_inverse_rule=rule)
            np.testing.assert_allclose(native, np.sqrt(eigenvalues[27:]), rtol=1e-10, atol=1e-10)

    def test_tensor_validation_at_model_and_native_boundaries(self):
        tensors = [np.diag([1, -1, 1]), np.diag([1, 0, 1]),
                   np.array([[1, .1, 0], [0, 1, 0], [0, 0, 1]]), np.full((3, 3), np.nan)]
        for epsilon in tensors:
            with self.subTest(epsilon=epsilon):
                with self.assertRaises(ValueError):
                    UnitCell3D.cubic(1, background=epsilon)
                with self.assertRaises(ValueError):
                    PWEM(np.broadcast_to(epsilon, (1, 1, 1, 3, 3)), periods=(1, 1, 1), orders=0)

    def test_cylinder_periodicity_rotation_tensor_paint_and_plot(self):
        material = np.array([[4., .2, 0], [.2, 3., .1], [0, .1, 2.]])
        cell = UnitCell3D.cubic(1, resolution=21)
        cell.add_cylinder(radius=.2, length=1., direction=(0, 0, 2), epsilon=material)
        material[:] = 99  # Modeling takes a snapshot of the material.
        data = cell.sample()
        self.assertEqual(data.shape, (21, 21, 21, 3, 3))
        self.assertTrue(data.flags.c_contiguous)
        xy = (np.arange(21)+.5)/21-.5
        inside = xy[:, None]**2+xy[None, :]**2 < .2**2
        np.testing.assert_array_equal(data[..., 0, 0], np.broadcast_to(np.where(inside, 4., 1.)[..., None], (21, 21, 21)))
        shifted = UnitCell3D.cubic(1, resolution=21)
        shifted.add_cylinder(radius=.2, length=1., epsilon=[[4, .2, 0], [.2, 3, .1], [0, .1, 2]],
                             center=(1, -2, 3))
        np.testing.assert_array_equal(data, shifted.sample())
        rotated = UnitCell3D.cubic(1, resolution=21)
        rotated.add_cylinder(radius=.2, length=1., direction=(1, 0, 0), epsilon=4)
        np.testing.assert_array_equal(rotated.sample(), data[..., 0, 0].transpose(2, 1, 0))
        cell.add_sphere(radius=.09, epsilon=7)
        np.testing.assert_array_equal(cell.sample()[10, 10, 10], 7*np.eye(3))
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"tensor_cell.png"
            ax = cell.plot(resolution=7, output=output, dpi=50)
            self.assertTrue(output.is_file())
            plt.close(ax.figure)
        for args in (dict(radius=.2, length=0), dict(radius=.2, length=1, direction=(0, 0, 0))):
            with self.assertRaises(ValueError):
                cell.add_cylinder(epsilon=4, **args)


class BandPlotTests(unittest.TestCase):
    def setUp(self):
        self.cell = UnitCell2D.triangular(.5, resolution=17)
        self.bands = self.cell.pwem(orders=1).bands(
            [(.5, 0), (0, 0), (2/3, 1/3), (.5, 0)], points_per_segment=3,
            polarization="TE", num_bands=5, labels=["M", "Γ", "K", "M"])

    def tearDown(self):
        plt.close("all")

    def test_documented_shapes_and_physical_wavevectors(self):
        b = self.bands
        self.assertEqual(b.k0.shape, (10, 5))
        self.assertEqual(b.kpoints.shape, (10, 2))
        self.assertEqual(b.distances.shape, (10,))
        np.testing.assert_array_equal(b.vertex_indices, [0, 3, 6, 9])
        np.testing.assert_allclose(b.normalized_frequency, b.k0*.5/(2*np.pi))
        np.testing.assert_allclose(b.cartesian_kpoints[0], [2*np.pi, -2*np.pi/np.sqrt(3)])
        np.testing.assert_allclose(b.cartesian_kpoints[6], [8*np.pi/3, 0], atol=1e-14)

    def test_equal_segments_and_single_legend_entry_per_overlay(self):
        ax = self.bands.plot(x_axis="segments", bands=3, label="Ez", color="blue")
        np.testing.assert_allclose(ax.lines[0].get_xdata(), np.arange(10)/3)
        np.testing.assert_array_equal(ax.get_xticks(), [0, 1, 2, 3])
        self.bands.plot(ax=ax, x_axis="segments", bands=3, label="Hz", color="red")
        self.assertEqual([t.get_text() for t in ax.get_legend().texts], ["Ez", "Hz"])

    def test_cartesian_axis_and_file_output(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/"plots/bands.png"
            ax = self.bands.plot(x_axis="kx", ylim=(0, .8), output=output, dpi=60)
            np.testing.assert_allclose(ax.lines[0].get_xdata(), self.bands.cartesian_kpoints[:, 0]*.5)
            self.assertTrue(output.is_file())
            self.assertEqual(ax.get_ylim(), (0, .8))
            geometry = Path(directory)/"plots/cell.png"
            cell_ax = self.cell.plot(output=geometry, dpi=60)
            self.assertTrue(geometry.is_file())
            self.assertEqual(cell_ax.collections[0].get_array().size, 17*17)

    def test_unsupported_axes_are_rejected(self):
        for axis in ("kz", "unknown"):
            with self.assertRaises(ValueError):
                self.bands.plot(x_axis=axis)


if __name__ == "__main__":
    unittest.main()

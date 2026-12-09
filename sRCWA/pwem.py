"""Frontend for native C++ PWE; geometry sampling and plotting only.

Positive, real, nondispersive epsilon, mu=1; general 1-D/2-D/3-D cells.
3-D also accepts symmetric positive definite Cartesian dielectric tensors.
Canonical scalar names: TE (Hz), TM (Ez); 3-D uses vector. No aliases.
Berry mesh solving and overlaps also live in C++; see docs/pwem_api.md.
"""

from dataclasses import dataclass
import operator

import numpy as np

from .unit_cell import _save_figure

from .runtime import loadBackend as _load_backend

_backend = _load_backend()


def _tuple(value, dimension, name, integer=False):
    values = (value,) * dimension if np.isscalar(value) else tuple(value)
    if len(values) != dimension:
        raise ValueError(f"{name} must have {dimension} entries")
    return tuple(operator.index(v) for v in values) if integer else tuple(float(v) for v in values)


def _periods(values, dimension):
    values = _tuple(values, dimension, "periods")
    if not np.isfinite(values).all() or any(v <= 0 for v in values):
        raise ValueError("periods must be positive and finite")
    return values


@dataclass(frozen=True)
class PathGap:
    """Gap on sampled k points only, above zero-based band.

    lower/upper/width use the frequency unit requested in path_gaps().
    relative_width is width divided by midgap frequency (not a percentage).
    A path gap does not establish a complete Brillouin-zone gap.
    """
    band: int
    lower: float
    upper: float

    @property
    def width(self):
        return self.upper - self.lower

    @property
    def relative_width(self):
        return 2 * self.width / (self.upper + self.lower)


@dataclass
class BandResult:
    """Native band data; rows are sampled k points, columns are sorted bands.

    For P path vertices and S intervals/segment, Nk=(P-1)*S+1.
    kpoints: float64[Nk,D], fractional reciprocal coordinates.
    k0: float64[Nk,Nb], omega/c in rad/length, ascending at each point.
    frequencies(): float64[Nk,Nb], k0*a/(2*pi), dimensionless.
    distances: float64[Nk], cumulative Cartesian reciprocal distance.
    vertex_indices: integer[P], locations of vertices in the sampled path.
    labels: tuple[str,...] of length P. lattice_vectors: float64[D,D],
    real-space vectors stored as rows. Band columns have frequency order;
    their identities are not tracked through crossings or degeneracies.
    """
    kpoints: np.ndarray
    k0: np.ndarray
    distances: np.ndarray
    vertex_indices: np.ndarray
    labels: tuple
    periods: tuple
    normalization_length: float
    polarization: str
    lattice_vectors: np.ndarray

    @property
    def cartesian_kpoints(self):
        """float64[Nk,D], Cartesian wavevectors in rad/length."""
        return self.kpoints @ (2 * np.pi * np.linalg.inv(self.lattice_vectors).T)

    @property
    def normalized_kpoints(self):
        """Cartesian q=k*a/(2*pi), matching BerryResult coordinates."""
        return self.cartesian_kpoints * self.normalization_length / (2*np.pi)

    def frequencies(self, unit="normalized", *, length_unit=None):
        """Return frequencies in normalized units, Hz, GHz or THz.

        length_unit declares the units used for the lattice (m, mm, um, nm).
        It is required when converting to dimensional frequency.
        """
        if unit == "normalized":
            return self.k0 * self.normalization_length / (2 * np.pi)
        lengths = {"m": 1., "mm": 1e-3, "um": 1e-6, "nm": 1e-9}
        units = {"Hz": 1., "GHz": 1e9, "THz": 1e12}
        if unit not in units or length_unit not in lengths:
            raise ValueError("frequency unit must be normalized/Hz/GHz/THz; length_unit must be m/mm/um/nm")
        return self.k0 * (299792458 / (2*np.pi*lengths[length_unit]*units[unit]))

    def path_gaps(self, *, frequency_unit="normalized", length_unit=None):
        """Return tuple[PathGap] for positive gaps between adjacent bands.

        Uses the maximum of each lower band and minimum of the next band
        over all sampled points. Touching/overlapping bands are excluded.
        Units follow frequencies(); no global band-gap claim is made.
        """
        frequencies = self.frequencies(frequency_unit, length_unit=length_unit)
        lower = frequencies[:, :-1].max(axis=0)
        upper = frequencies[:, 1:].min(axis=0)
        return tuple(PathGap(int(i), float(lower[i]), float(upper[i]))
                     for i in np.flatnonzero(upper > lower))

    def _plot_axis(self, x_axis):
        if x_axis == "distance":
            x, xlabel = self.distances, "Bloch path"
        elif x_axis == "segments":
            x = np.interp(np.arange(len(self.kpoints)), self.vertex_indices,
                          np.arange(len(self.vertex_indices)))
            xlabel = "Bloch path"
        elif x_axis in ("kx", "ky", "kz"):
            component = ("kx", "ky", "kz").index(x_axis)
            if component >= self.kpoints.shape[1]:
                raise ValueError(f"{x_axis} is unavailable for this crystal dimension")
            x = self.normalized_kpoints[:, component]
            xlabel = rf"$k_{'xyz'[component]}a/(2\pi)$"
        else:
            raise ValueError("x_axis must be distance, segments, kx, ky or kz")
        return x, xlabel

    def _plot_data(self, num_bands, frequency_unit, length_unit, gap_after, x_axis):
        count = self.k0.shape[1] if num_bands is None else operator.index(num_bands)
        if not 1 <= count <= self.k0.shape[1]:
            raise ValueError("num_bands must be within the calculated band count")
        frequencies = self.frequencies(frequency_unit, length_unit=length_unit)
        gap = None
        if gap_after is not None:
            gap_after = operator.index(gap_after)
            if not 1 <= gap_after < count:
                raise ValueError("gap_after must lie between two displayed bands")
            lower = frequencies[:, gap_after - 1].max()
            upper = frequencies[:, gap_after].min()
            if upper > lower:
                gap = (lower, upper)
        x, xlabel = self._plot_axis(x_axis)
        return frequencies[:, :count], x, xlabel, gap

    def plot(self, ax=None, *, num_bands=None, x_axis="distance", ylim=None, title=None,
             label=None, output=None, figsize=(7.0, 5.5), dpi=240,
             frequency_unit="normalized", length_unit=None, gap_after=None, **kwargs):
        """Plot frequencies and return a matplotlib Axes.

        x_axis="distance" uses physical reciprocal distance; "segments"
        gives equal width to every path segment. "kx"/"ky"/"kz" plot the
        Cartesian component times normalization_length/(2*pi).
        num_bands selects the lowest bands for display; it does not recompute.
        label adds one legend entry for this polarization, useful for overlays.
        output optionally saves the figure and creates parent directories.
        kwargs go to Axes.plot (color, marker, linestyle, markersize, ...).
        The figure remains open; use plt.show() or plt.close(ax.figure).
        frequency_unit/length_unit follow frequencies(). gap_after=N shades
        a sampled path gap between bands N and N+1 (N is a positive count).
        This is not a certification of a gap over the entire Brillouin zone.
        """
        import matplotlib.pyplot as plt
        frequencies, x, xlabel, gap = self._plot_data(
            num_bands, frequency_unit, length_unit, gap_after, x_axis)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        lines = ax.plot(x, frequencies, **kwargs)
        if gap is not None:
            ax.axhspan(*gap, color="0.8", alpha=.7)
        if x_axis in ("distance", "segments"):
            ticks = x[self.vertex_indices]
            ax.set_xticks(ticks, self.labels)
            for position in ticks[1:-1]:
                ax.axvline(position, color="0.8", linewidth=.6)
        xmin, xmax = np.min(x), np.max(x)
        if xmin < xmax:
            ax.set_xlim(xmin, xmax)
        ylabel = r"$\omega a/(2\pi c_0)=a/\lambda$" if frequency_unit == "normalized" else f"Frequency ({frequency_unit})"
        ax.set(xlabel=xlabel, ylabel=ylabel)
        if ylim is not None:
            ax.set_ylim(ylim)
        if title is not None:
            ax.set_title(title)
        if label is not None:
            lines[0].set_label(label)
            ax.legend(frameon=False, markerscale=3)
        _save_figure(ax.figure, output, dpi)
        return ax


@dataclass
class BerryResult:
    """Isolated-band Berry flux on plaquettes; no files are written by solving.

    kpoints has shape (Nu+1,Nv+1,2) in fractional reciprocal coordinates.
    flux has shape (Nu,Nv), oriented along increasing (u,v), in radians,
    with A=i<u|metric grad u>. curvature is flux per signed Cartesian area
    in q=k*a/(2*pi). Band indices are zero-based. minimum_gap is in k0.
    """
    kpoints: np.ndarray
    flux: np.ndarray
    lattice_vectors: np.ndarray
    normalization_length: float
    polarization: str
    band: int
    minimum_gap: float

    @property
    def normalized_kpoints(self):
        return self.kpoints @ (self.normalization_length*np.linalg.inv(self.lattice_vectors).T)

    @property
    def curvature(self):
        q = self.normalized_kpoints
        du, dv = q[1, 0]-q[0, 0], q[0, 1]-q[0, 0]
        return self.flux/(du[0]*dv[1]-du[1]*dv[0])

    @property
    def integral(self):
        """Cartesian-oriented integral/(2*pi); not rounded to a Chern number.

        Arbitrary patches need not be quantized. Finite Fourier truncation,
        mesh resolution and band isolation also limit full-cell integrals.
        """
        return float(self.flux.sum()*np.sign(np.linalg.det(self.lattice_vectors))/(2*np.pi))

    def plot(self, ax=None, *, colorbar=True, clim=None, points=None, title=None,
             output=None, figsize=(6, 5), dpi=240, **kwargs):
        """Plot curvature in q=k*a/(2*pi); return Axes, with no automatic show.

        clim=(min,max) fixes the color scale; default is symmetric about zero.
        points optionally maps labels to fractional reciprocal coordinates.
        kwargs go to pcolormesh. output saves only the figure.
        """
        import matplotlib.pyplot as plt
        curvature = self.curvature
        if clim is None:
            limit = max(float(np.abs(curvature).max()), np.finfo(float).eps)
            clim = (-limit, limit)
        if ax is None:
            _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        q = self.normalized_kpoints
        kwargs.setdefault("cmap", "viridis_r")
        plot = ax.pcolormesh(q[..., 0], q[..., 1], curvature, shading="flat",
                             vmin=clim[0], vmax=clim[1], **kwargs)
        if colorbar:
            ax.figure.colorbar(plot, ax=ax, label=r"Berry curvature $\Omega_q$")
        reciprocal = self.normalization_length*np.linalg.inv(self.lattice_vectors).T
        for label, point in (points or {}).items():
            ax.annotate(label, np.asarray(point)@reciprocal, xytext=(7, 7), textcoords="offset points")
        ax.set(aspect="equal", xlabel=r"$k_x a/(2\pi)$", ylabel=r"$k_y a/(2\pi)$")
        if title is not None:
            ax.set_title(title)
        _save_figure(ax.figure, output, dpi)
        return ax


def reciprocal_path(vertices, points_per_segment=20, *, reciprocal_vectors=None):
    """Sample a path through the shared native band-path implementation.

    Basis vectors are Cartesian rows. Without them distances use reduced coordinates.
    Returns points, cumulative distances and vertex indices as NumPy arrays.
    """
    return _backend.reciprocalPath(
        vertices, operator.index(points_per_segment),
        [] if reciprocal_vectors is None else reciprocal_vectors)


@dataclass(frozen=True)
class _CrystalInputs:
    """Validated crystal data with one canonical lattice representation."""

    epsilon: np.ndarray
    periods: tuple
    lattice_vectors: np.ndarray
    orders: tuple
    normalization_length: float


def _crystal_inputs(epsilon, periods, orders, normalization_length, lattice_vectors):
    epsilon = np.asarray(epsilon)
    tensor = epsilon.ndim == 5 and epsilon.shape[-2:] == (3, 3)
    if not tensor and epsilon.ndim not in (1, 2, 3):
        raise ValueError("epsilon needs a scalar grid or (N1,N2,N3,3,3) tensor grid")
    dimension = 3 if tensor else epsilon.ndim
    if np.iscomplexobj(epsilon) and np.any(epsilon.imag != 0):
        raise ValueError("PWE requires real, lossless epsilon")
    if lattice_vectors is None:
        if periods is None:
            raise ValueError("provide periods or lattice_vectors")
        periods = _periods(periods, dimension)
        lattice_vectors = np.diag(periods)
    else:
        lattice = np.asarray(lattice_vectors)
        if (periods is not None or lattice.shape != (dimension, dimension)
                or np.iscomplexobj(lattice) or not np.isfinite(lattice).all()):
            raise ValueError("lattice_vectors needs a real finite DxD matrix matching epsilon and no periods")
        lattice_vectors = np.array(lattice, dtype=float, copy=True)
        periods = _periods(np.linalg.norm(lattice, axis=1), dimension)
    orders = _tuple(orders, dimension, "orders", integer=True)
    normalization_length = float(
        periods[0] if normalization_length is None else normalization_length)
    if not np.isfinite(normalization_length) or normalization_length <= 0:
        raise ValueError("normalization_length must be positive and finite")
    return _CrystalInputs(
        epsilon=np.asarray(epsilon.real, dtype=float), periods=periods,
        lattice_vectors=lattice_vectors, orders=orders,
        normalization_length=normalization_length)


def _berry_inputs(dimension, band, mesh, k_bounds):
    sizes = _tuple(mesh, 2, "mesh", integer=True)
    index = operator.index(band)
    bounds = np.asarray(k_bounds)
    if (dimension != 2 or min(sizes) < 1 or index < 0
            or bounds.shape != (2, 2) or np.iscomplexobj(bounds)
            or not np.isfinite(bounds).all() or np.any(bounds[:, 1] <= bounds[:, 0])):
        raise ValueError("berry needs a 2-D cell, positive mesh, nonnegative band and increasing real (2,2) k_bounds")
    return sizes, index, bounds


class PWEM:
    """Prepare native C++ Fourier operators once; solve real Bloch k points.

    epsilon is a scalar grid [N1,...,ND] or a 3-D tensor grid [N1,N2,N3,3,3].
    Tensor components use fixed Cartesian x,y,z axes, including oblique cells.
    Only real symmetric positive definite, nondispersive tensors are supported.
    """

    def __init__(self, epsilon, periods=None, orders=3, normalization_length=None,
                 *, lattice_vectors=None):
        inputs = _crystal_inputs(
            epsilon, periods, orders, normalization_length, lattice_vectors)
        self.periods = inputs.periods
        self.lattice_vectors = inputs.lattice_vectors
        self.orders = inputs.orders
        self.normalization_length = inputs.normalization_length
        self._native = _backend.PwemCrystal(
            inputs.epsilon, (), inputs.orders, inputs.lattice_vectors.tolist())
        self.reciprocal_vectors = 2 * np.pi * np.linalg.inv(self.lattice_vectors).T

    @property
    def dimension(self):
        return self._native.dimension

    @property
    def anisotropic(self):
        """Whether epsilon was supplied as a tensor grid (even if isotropic)."""
        return self._native.anisotropic

    @property
    def plane_wave_count(self):
        return self._native.plane_wave_count

    def _bands(self, num_bands):
        if num_bands is None:
            return 0  # Native sentinel: all eigenvalues.
        count = operator.index(num_bands)
        if count < 1:
            raise ValueError("num_bands must be positive or None")
        return count

    def solve(self, kpoint, *, polarization, num_bands=None,
              inverse_rule="fourier"):
        """Return float64[Nb] sorted k0=omega/c eigenvalues in rad/length."""
        return self._native.solve(
            kpoint, polarization, self._bands(num_bands), inverse_rule)

    def solve_modes(self, kpoint, *, polarization, num_bands=None,
                    inverse_rule="fourier"):
        """Return (k0, vectors) for scalar Ez/Hz or Cartesian vector H.

        Columns contain periodic-field Fourier coefficients in lexicographic
        order of integer harmonics, from -orders to +orders on each axis.
        TE (Hz) is Euclidean-normalized; TM (Ez) is epsilon-normalized, so
        overlaps of Ez require the epsilon convolution metric. Scalar output
        has shape (Ng, Nb). Vector output has shape (3*Ng, Nb), with rows
        3*g + {0,1,2} storing Hx, Hy, Hz and Euclidean-normalized columns.
        At q=k+G=0 the two acoustic modes use an arbitrary x/y gauge; this
        does not specify a direction-dependent limit approaching Gamma.
        kpoint is in fractional reciprocal coordinates.
        """
        return self._native.solve_modes(
            kpoint, polarization, self._bands(num_bands), inverse_rule)

    def sample_modes(self, kpoint, vectors, points, *, polarization,
                     periodic_part=False):
        """Evaluate solved Fourier coefficients at real-space sample points.

        points is a real (P,D) array of fractional coordinates relative to
        epsilon's index-zero sample, including for UnitCell.pwem snapshots.
        Cartesian displacements are points @ lattice_vectors. For centered
        UnitCell coordinates subtract the first grid point before calling.
        vectors must use the solve_modes basis for this crystal and kpoint.
        Output is complex (P,Nb) for TE Hz / TM Ez, or (P,3,Nb) for vector H.
        The full Bloch phase is included unless periodic_part=True. Points
        may lie outside the cell. No eigensolve or renormalization is done;
        coefficient columns can also represent linear superpositions.
        """
        return self._native.sample_modes(
            kpoint, vectors, np.asarray(points), polarization, periodic_part)

    def berry(self, *, band=0, mesh=40, k_bounds=((0., 1.), (0., 1.)),
              polarization, inverse_rule="fourier"):
        """Compute single-band 2-D Berry curvature entirely in native C++.

        band=0 selects the lowest band. mesh is a count or (Nu,Nv) counts of
        plaquettes; k_bounds gives (min,max) for each fractional reciprocal
        axis. Both boundaries are solved explicitly, without a seam wrap.
        Scalar TE/TM are supported (TM uses the epsilon metric). Degeneracy
        at sampled nodes or vanishing overlaps raises an error. Check mesh
        and Fourier-order convergence; unsampled crossings may be missed.
        """
        sizes, index, bounds = _berry_inputs(self.dimension, band, mesh, k_bounds)
        flux, gap = self._native.berry_curvature(bounds.ravel(), sizes, polarization, index, inverse_rule)
        axes = [np.linspace(lo, hi, n+1) for (lo, hi), n in zip(bounds, sizes)]
        points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        return BerryResult(points, flux, self.lattice_vectors.copy(), self.normalization_length,
                           polarization, index, gap)

    def _band_path(self, vertices, points_per_segment, labels):
        points, distance, indices = reciprocal_path(
            vertices, points_per_segment, reciprocal_vectors=self.reciprocal_vectors)
        if points.shape[1] != self.dimension:
            raise ValueError("path dimension must match the crystal")
        labels = tuple(str(i) for i in range(len(indices))) if labels is None else tuple(labels)
        if len(labels) != len(indices):
            raise ValueError("labels must match the path vertices")
        return points, distance, indices, labels

    def bands(self, vertices, *, points_per_segment=20, polarization,
              num_bands=8, labels=None, inverse_rule="fourier"):
        """Return BandResult; vertices are fractional reciprocal coordinates.

        P vertices with S=points_per_segment intervals give Nk=(P-1)*S+1
        sampled points, including endpoints once. Arrays k0 and
        frequencies() have shape (Nk,Nb). num_bands=None returns
        all retained bands. See BandResult for units and plotting options.
        """
        points, distance, indices, labels = self._band_path(vertices, points_per_segment, labels)
        k0 = self._native.solve_path(points, polarization, self._bands(num_bands), inverse_rule)
        return BandResult(points, k0, distance, indices, labels, self.periods,
                          self.normalization_length, polarization, self.lattice_vectors.copy())


def sample_1d_layers(period, boundaries, epsilons, *, resolution=512):
    _periods((period,), 1)
    boundaries = np.asarray(boundaries, dtype=float)
    epsilons = np.asarray(epsilons, dtype=float)
    size = operator.index(resolution)
    if (size < 1 or boundaries.ndim != 1 or epsilons.ndim != 1
            or len(boundaries) != len(epsilons) + 1 or not np.isfinite(boundaries).all()
            or not np.isfinite(epsilons).all() or np.any(epsilons <= 0)
            or boundaries[0] != 0 or boundaries[-1] != 1
            or np.any(np.diff(boundaries) <= 0)):
        raise ValueError("layers need positive epsilons and increasing fractional boundaries from 0 to 1")
    x = (np.arange(size) + .5) / size
    return epsilons[np.searchsorted(boundaries[1:], x, side="right")]


__all__ = ["BandResult", "BerryResult", "PathGap", "PWEM", "reciprocal_path", "sample_1d_layers"]

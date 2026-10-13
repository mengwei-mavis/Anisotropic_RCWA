"""Frontend for native C++ PWE; geometry sampling and plotting only.

Positive, real, nondispersive epsilon, mu=1; general 1-D/2-D/3-D cells.
3-D also accepts symmetric positive definite Cartesian dielectric tensors.
TE and TM follow Zao naming; 3-D uses vector. See docs/pwem_api.md for boundaries.
"""

from dataclasses import dataclass
import operator

import numpy as np

from . import _backend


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


@dataclass
class BandResult:
    """Native band data; rows are sampled k points, columns are sorted bands.

    For P path vertices and S intervals/segment, Nk=(P-1)*S+1.
    kpoints: float64[Nk,D], fractional reciprocal coordinates.
    k0: float64[Nk,Nb], omega/c in rad/length, ascending at each point.
    normalized_frequency: float64[Nk,Nb], k0*a/(2*pi), dimensionless.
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
    lattice_vectors: np.ndarray = None

    @property
    def normalized_frequency(self):
        """float64[Nk,Nb], dimensionless omega*a/(2*pi*c) = a/lambda."""
        return self.k0 * self.normalization_length / (2 * np.pi)

    @property
    def cartesian_kpoints(self):
        """float64[Nk,D], Cartesian wavevectors in rad/length."""
        lattice = np.diag(self.periods) if self.lattice_vectors is None else self.lattice_vectors
        return self.kpoints @ (2 * np.pi * np.linalg.inv(lattice).T)

    def plot(self, ax=None, *, bands=None, x_axis="distance", ylim=None, title=None,
             label=None, output=None, figsize=(7.0, 5.5), dpi=240, **kwargs):
        """Plot normalized frequencies and return a matplotlib Axes.

        x_axis="distance" uses physical reciprocal distance; "segments"
        gives equal width to every path segment. "kx"/"ky"/"kz" plot the
        Cartesian component times normalization_length (e.g. kx*a).
        bands selects the lowest bands for display; it does not recompute.
        label adds one legend entry for this polarization, useful for overlays.
        output optionally saves the figure and creates parent directories.
        kwargs go to Axes.plot (color, marker, linestyle, markersize, ...).
        The figure remains open; use plt.show() or plt.close(ax.figure).
        """
        from pathlib import Path
        import matplotlib.pyplot as plt
        count = self.k0.shape[1] if bands is None else operator.index(bands)
        if not 1 <= count <= self.k0.shape[1]:
            raise ValueError("bands must be within the calculated band count")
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
            x = self.cartesian_kpoints[:, component] * self.normalization_length
            xlabel = rf"$k_{'xyz'[component]}a$"
        else:
            raise ValueError("x_axis must be distance, segments, kx, ky or kz")
        if ax is None:
            _, ax = plt.subplots(figsize=figsize, constrained_layout=True)
        lines = ax.plot(x, self.normalized_frequency[:, :count], **kwargs)
        if x_axis in ("distance", "segments"):
            ticks = x[self.vertex_indices]
            ax.set_xticks(ticks, self.labels)
            for position in ticks[1:-1]:
                ax.axvline(position, color="0.8", linewidth=.6)
        if np.min(x) < np.max(x):
            ax.set_xlim(np.min(x), np.max(x))
        ax.set(xlabel=xlabel, ylabel=r"$\omega a/(2\pi c_0)=a/\lambda$")
        if ylim is not None:
            ax.set_ylim(ylim)
        if title is not None:
            ax.set_title(title)
        if label is not None:
            lines[0].set_label(label)
            ax.legend(frameon=False, markerscale=3)
        if output is not None:
            output = Path(output)
            output.parent.mkdir(parents=True, exist_ok=True)
            ax.figure.savefig(output, dpi=dpi)
        return ax


def reciprocal_path(vertices, points_per_segment=20, *, reciprocal_vectors=None):
    """Sample a path through the shared native band-path implementation.

    Basis vectors are Cartesian rows. Without them distances use reduced coordinates.
    Returns points, cumulative distances and vertex indices as NumPy arrays.
    """
    return _backend.reciprocalPath(
        vertices, operator.index(points_per_segment),
        [] if reciprocal_vectors is None else reciprocal_vectors)


class PWEM:
    """Prepare native C++ Fourier operators once; solve real Bloch k points.

    epsilon is a scalar grid [N1,...,ND] or a 3-D tensor grid [N1,N2,N3,3,3].
    Tensor components use fixed Cartesian x,y,z axes, including oblique cells.
    Only real symmetric positive definite, nondispersive tensors are supported.
    """

    def __init__(self, epsilon, periods=None, orders=3, normalization_length=None,
                 *, lattice_vectors=None):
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
            self.periods = _periods(periods, dimension)
            self.lattice_vectors = np.diag(self.periods)
            native_periods, native_lattice = self.periods, []
        else:
            lattice = np.asarray(lattice_vectors)
            if (periods is not None or lattice.shape != (dimension, dimension)
                    or np.iscomplexobj(lattice) or not np.isfinite(lattice).all()):
                raise ValueError("lattice_vectors needs a real finite DxD matrix matching epsilon and no periods")
            self.lattice_vectors = np.array(lattice, dtype=float, copy=True)
            self.periods = _periods(np.linalg.norm(lattice, axis=1), dimension)
            native_periods, native_lattice = [], self.lattice_vectors.tolist()
        self.orders = _tuple(orders, dimension, "orders", integer=True)
        self.normalization_length = float(
            self.periods[0] if normalization_length is None else normalization_length)
        if not np.isfinite(self.normalization_length) or self.normalization_length <= 0:
            raise ValueError("normalization_length must be positive and finite")
        self._native = _backend.PwemCrystal(
            np.asarray(epsilon.real, dtype=float), native_periods, self.orders, native_lattice)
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

    def _polarization(self, polarization):
        if polarization is None:
            return "vector" if self.dimension == 3 else "TM"
        name = str(polarization).upper()
        if name not in ("TE", "TM", "VECTOR"):
            raise ValueError("PWE polarization must be TE, TM or vector")
        return "vector" if name == "VECTOR" else name

    def _bands(self, num_bands):
        if num_bands is None:
            return 0  # Native sentinel: all eigenvalues.
        count = operator.index(num_bands)
        if count < 1:
            raise ValueError("num_bands must be positive or None")
        return count

    def solve(self, kpoint, *, polarization=None, num_bands=None,
              tm_inverse_rule="fourier"):
        """Return float64[Nb] sorted k0=omega/c eigenvalues in rad/length."""
        return self._native.solve(
            kpoint, self._polarization(polarization), self._bands(num_bands), tm_inverse_rule)

    def bands(self, vertices, *, points_per_segment=20, polarization=None,
              num_bands=8, labels=None, tm_inverse_rule="fourier"):
        """Return BandResult; vertices are fractional reciprocal coordinates.

        P vertices with S=points_per_segment intervals give Nk=(P-1)*S+1
        sampled points, including endpoints once. Arrays k0 and
        normalized_frequency have shape (Nk,Nb). num_bands=None returns
        all retained bands. See BandResult for units and plotting options.
        """
        points, distance, indices = reciprocal_path(
            vertices, points_per_segment, reciprocal_vectors=self.reciprocal_vectors)
        if points.shape[1] != self.dimension:
            raise ValueError("path dimension must match the crystal")
        labels = tuple(str(i) for i in range(len(indices))) if labels is None else tuple(labels)
        if len(labels) != len(indices):
            raise ValueError("labels must match the path vertices")
        pol = self._polarization(polarization)
        k0 = self._native.solve_path(points, pol, self._bands(num_bands), tm_inverse_rule)
        return BandResult(points, k0, distance, indices, labels, self.periods,
                          self.normalization_length, pol, self.lattice_vectors.copy())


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


__all__ = ["BandResult", "PWEM", "reciprocal_path", "sample_1d_layers"]

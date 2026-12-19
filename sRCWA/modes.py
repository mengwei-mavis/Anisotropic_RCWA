"""Invariant layers, coordinate maps, guided slab modes and open resonances."""
from dataclasses import dataclass
import operator

import numpy as np

from .runtime import loadBackend as _load_backend

_backend = _load_backend()
_THZ_PER_K0 = 299.792458 / (2 * np.pi)

CoordinateMap = _backend.CoordinateMap
conv1D = _backend.piecewiseConvolution
invOp = _backend.invariantOperator
invS = _backend.invariantScattering
cascade = _backend.cascade
sToG = _backend.sToG
gToS = _backend.gToS
cascadeG = _backend.cascadeG
translateS = _backend.translateS
translateG = _backend.translateG
mapK = _backend.mappedWavevectors
maxwell = _backend.maxwellOperator
MappedModes = _backend.MappedModes
mapModes = _backend.mappedModes
MappedStack = _backend.MappedStack
MappedFieldSolution = _backend.MappedFieldSolution
ModeSolution = _backend.ModeSolution
ResonanceProblem = _backend.ResonanceProblem
ResonanceMode = _backend.ResonanceMode
uniformFourier = _backend.uniformFourier
mappedBalance = _backend.mappedBalance

__all__ = [
    "CoordinateMap", "conv1D", "invOp", "invS", "cascade", "mapK",
    "maxwell", "MappedModes", "mapModes", "MappedStack", "sToG", "gToS", "cascadeG",
    "translateS", "translateG", "MappedFieldSolution", "ModeSolution", "ResonanceProblem",
    "ResonanceMode", "uniformFourier", "mappedBalance",
    "ResonanceBands", "bandPath", "metasurfaceBands", "GuidedSlabBands", "guidedSlabBands",
]


class ResonanceBands:
    """Open-z, in-plane resonance dispersion. Frequencies are k0=omega/c in rad/um."""

    def __init__(self, data, labels):
        for name, value in data.items():
            setattr(self, name, value)
        self.status = np.asarray(self.status).reshape(self.k0.shape)
        self.quality_status = np.asarray(self.quality_status).reshape(self.k0.shape)
        self.labels = tuple(labels)
        self.frequency_thz = self.k0.real * _THZ_PER_K0
        self.wavelength_um = np.divide(2 * np.pi, self.k0.real,
                                      out=np.full(self.k0.shape, np.nan),
                                      where=self.k0.real > 0)

    def mode(self, Point, Band):
        """Retrieve a solved field snapshot; requires StoreModes=True."""
        Point, Band = operator.index(Point), operator.index(Band)
        if not self.modes:
            raise ValueError("Set StoreModes=True when calculating bands to retain field snapshots")
        if not (0 <= Point < self.k0.shape[0] and 0 <= Band < self.k0.shape[1]):
            raise IndexError("band point or index out of range")
        mode = self.modes[Point * self.k0.shape[1] + Band]
        if mode is None:
            raise ValueError("No converged mode at this point")
        return mode

    def table(self):
        """Return one row per path point and branch as a structured NumPy array."""
        dtype = np.dtype([
            ("point", np.int64), ("branch", np.int64),
            ("kx_reduced", np.float64), ("ky_reduced", np.float64),
            ("frequency_thz", np.float64), ("wavelength_um", np.float64),
            ("imag_k0_rad_per_um", np.float64), ("Q", np.float64),
            ("resolved", np.bool_), ("residual", np.float64),
            ("overlap", np.float64), ("quality_status", "U24"), ("status", "U32"),
            ("search_status", "U96"),
        ])
        points, branches = self.k0.shape
        result = np.empty(points * branches, dtype=dtype)
        flat = result.reshape(points, branches)
        for i in range(points):
            for j in range(branches):
                row = flat[i, j]
                row["point"] = i
                row["branch"] = j
                row["kx_reduced"], row["ky_reduced"] = self.bloch_vectors[i]
                row["frequency_thz"] = self.frequency_thz[i, j]
                row["wavelength_um"] = self.wavelength_um[i, j]
                row["imag_k0_rad_per_um"] = self.k0[i, j].imag
                row["Q"] = self.quality_factor[i, j]
                row["resolved"] = self.resolved[i, j]
                row["residual"] = self.residual[i, j]
                row["overlap"] = self.overlap[i, j]
                row["quality_status"] = self.quality_status[i, j]
                row["status"] = self.status[i, j]
                row["search_status"] = self.search_status[i]
        return result.reshape(-1)

    def to_csv(self, Output):
        """Write the band table to CSV and return the output path."""
        import csv
        from pathlib import Path as FilePath

        output = FilePath(Output)
        output.parent.mkdir(parents=True, exist_ok=True)
        table = self.table()
        with output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(table.dtype.names)
            writer.writerows(table.tolist())
        return output

    def _plot_quantity(self, quantity, length_um):
        if quantity == "frequency_thz":
            values, label = self.frequency_thz, "Frequency (THz)"
        elif quantity == "normalized_frequency":
            length = self.period_um[0] if length_um is None else float(length_um)
            if not np.isfinite(length) or length <= 0:
                raise ValueError("length_um must be finite and positive")
            values, label = self.k0.real * length / (2*np.pi), "Normalized frequency (a/lambda)"
        elif quantity == "quality_factor":
            values, label = self.quality_factor, "Q"
        else:
            raise ValueError("quantity must be frequency_thz, normalized_frequency or quality_factor")
        return values, label

    def plot(self, ax=None, *, quantity="frequency_thz", length_um=None,
             show_unresolved=True, **kwargs):
        """Plot band lines; unresolved roots are separate markers, never joined."""
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
        values, label = self._plot_quantity(quantity, length_um)
        for band in range(self.k0.shape[1]):
            line, = ax.plot(self.distance, np.where(self.resolved[:,band], values[:,band], np.nan), **kwargs)
            if show_unresolved:
                selected = ~self.resolved[:,band] & np.isfinite(values[:,band])
                ax.scatter(self.distance[selected], values[selected,band], marker="x", color=line.get_color())
        ax.set_xticks(self.distance[self.vertex_indices], self.labels)
        for x in self.distance[self.vertex_indices]:
            ax.axvline(x, color="0.8", linewidth=.6)
        ax.set_xlim(self.distance[0], self.distance[-1])
        ax.set_ylabel(label)
        ax.set_xlabel("In-plane Bloch path")
        return ax


_BAND_PATH_PRESETS = {
    "Gamma-X": ([(0., 0.), (.5, 0.)], ("Γ", "X")),
    "Γ-X": ([(0., 0.), (.5, 0.)], ("Γ", "X")),
    "Gamma-X-M-Gamma": (
        [(0., 0.), (.5, 0.), (.5, .5), (0., 0.)],
        ("Γ", "X", "M", "Γ"),
    ),
    "Γ-X-M-Γ": (
        [(0., 0.), (.5, 0.), (.5, .5), (0., 0.)],
        ("Γ", "X", "M", "Γ"),
    ),
    "Gamma-M-X-Gamma": (
        [(0., 0.), (.5, .5), (.5, 0.), (0., 0.)],
        ("Γ", "M", "X", "Γ"),
    ),
    "Γ-M-X-Γ": (
        [(0., 0.), (.5, .5), (.5, 0.), (0., 0.)],
        ("Γ", "M", "X", "Γ"),
    ),
}


def bandPath(Path=None, Labels=None):
    """Resolve a common two-dimensional reduced Bloch path."""
    if isinstance(Path, str):
        try:
            path, preset_labels = _BAND_PATH_PRESETS[Path]
        except KeyError as exc:
            choices = ", ".join(sorted(_BAND_PATH_PRESETS))
            raise ValueError(f"unknown band path {Path!r}; choose {choices}") from exc
        if Labels is None:
            Labels = preset_labels
        Path = path
    return _band_path(Path, Labels)


def _band_path(path, labels, dimension=2):
    if path is None:
        path = np.array([(0, 0), (.5, 0), (.5, .5), (0, 0)], dtype=float)
        if labels is None:
            labels = ("\u0393", "X", "M", "\u0393")
    else:
        path = np.asarray(path)
        if np.iscomplexobj(path):
            raise ValueError("Path must use real reduced coordinates")
        path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != dimension:
        raise ValueError(f"Path must have shape (vertices,{dimension})")
    if len(path) < 2 or not np.isfinite(path).all() or np.any(np.all(np.diff(path, axis=0) == 0, axis=1)):
        raise ValueError("Path needs at least two finite vertices, with distinct consecutive vertices")
    labels = tuple(map(str, range(len(path)))) if labels is None else tuple(labels)
    if len(labels) != len(path):
        raise ValueError("Labels must match Path vertices")
    return path, labels


def metasurfaceBands(simulation, FrequencyRangeTHz, *, Path=None, Labels=None,
                     PointsPerSegment=20, MaxDecayTHz=None, Quadrature=8,
                     MinimumOverlap=.5, StoreModes=False, MaterialModels=None, Subdivisions=1,
                     SeedsTHz=None, SeedPoint=0):
    """Find open-slab poles in a complex frequency window (THz).

    Without seeds each point is searched by contour integration. SeedsTHz
    selects branches to continue in both directions from SeedPoint.
    """
    path, labels = bandPath(Path, Labels)
    steps = operator.index(PointsPerSegment)
    if not 1 <= steps <= 10000:
        raise ValueError("PointsPerSegment must be 1..10000")
    freq = np.asarray(FrequencyRangeTHz, dtype=float)
    if freq.shape != (2,) or not np.isfinite(freq).all() or not 0 < freq[0] < freq[1]:
        raise ValueError("FrequencyRangeTHz must contain two increasing positive frequencies")
    depth = freq.mean()/4 if MaxDecayTHz is None else float(MaxDecayTHz)
    if not np.isfinite(depth) or depth <= 0:
        raise ValueError("MaxDecayTHz must be finite and positive")
    seeds = np.asarray([], dtype=complex)
    if SeedsTHz is not None:
        seeds = np.atleast_1d(np.asarray(SeedsTHz, dtype=complex))
        if seeds.ndim != 1 or not seeds.size:
            raise ValueError("SeedsTHz must be a scalar or a nonempty vector")
    if isinstance(simulation, ResonanceProblem):
        if MaterialModels is not None or np.ndim(Subdivisions) != 0 or Subdivisions != 1:
            raise ValueError("Configure materials and subdivisions on the ResonanceProblem")
        problem = simulation
    else:
        for fraction in (.5, .375, .625, .25):
            reference = 299.792458 / (freq[0] + fraction*(freq[1]-freq[0]))
            try:
                problem = simulation.prepareResonance(reference, MaterialModels=MaterialModels or {},
                                                      Subdivisions=Subdivisions)
                break
            except ValueError as exc:
                if "Rayleigh" not in str(exc) or fraction == .25:
                    raise
    factor = 2*np.pi/299.792458
    data = _backend.metasurfaceBands(problem, path, steps, freq*factor, depth*factor,
                                     operator.index(Quadrature), MinimumOverlap, StoreModes,
                                     seeds*factor, operator.index(SeedPoint))
    for key in ("search_status", "root_counts", "candidate_counts", "contour_evaluations"):
        data[key] = np.asarray(data[key])
    data["frequency_range_thz"] = tuple(freq)
    data["max_decay_thz"] = depth
    return ResonanceBands(data, labels)


def _positive_pair(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        pair = (float(array), float(array))
    elif array.shape == (2,):
        pair = (float(array[0]), float(array[1]))
    else:
        raise ValueError(f"{name} must be a positive scalar or a length-2 sequence")
    if not all(np.isfinite(item) and item > 0.0 for item in pair):
        raise ValueError(f"{name} must contain finite positive values")
    return pair


@dataclass(frozen=True)
class GuidedSlabBands:
    """Guided-mode dispersion sampled on a reduced reciprocal-space path."""

    normalized_frequency: dict[str, np.ndarray]
    frequency_thz: dict[str, np.ndarray]
    bloch_vectors: np.ndarray
    distance: np.ndarray
    vertex_indices: np.ndarray
    labels: tuple[str, ...]
    period_um: tuple[float, float]
    reference_period_um: float
    harmonics: tuple[tuple[int, int], ...]
    mode_indices: dict[str, np.ndarray]

    def plot(self, ax=None, *, polarization=None, quantity="normalized_frequency", **kwargs):
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots()
        selected = tuple(self.normalized_frequency) if polarization is None else (polarization,)
        if quantity == "normalized_frequency":
            values = self.normalized_frequency
            ylabel = "Normalized frequency (a/λ)"
        elif quantity == "frequency_thz":
            values = self.frequency_thz
            ylabel = "Frequency (THz)"
        else:
            raise ValueError("quantity must be normalized_frequency or frequency_thz")
        for name in selected:
            if name not in values:
                raise ValueError(f"unknown polarization {name!r}")
            for band_index, band in enumerate(values[name].T):
                ax.plot(self.distance, band, label=name if band_index == 0 else None, **kwargs)
        ax.set_xticks(self.distance[self.vertex_indices], self.labels)
        ax.set_xlabel("Bloch path")
        ax.set_ylabel(ylabel)
        return ax


def guidedSlabBands(*, Period, Thickness, SlabIndex, SuperstrateIndex=1.0,
                    SubstrateIndex=1.0, Path=None, Labels=None,
                    PointsPerSegment=20, Harmonics=1,
                    Polarizations=("TE", "TM")):
    """Solve TE/TM guided bands of a homogeneous asymmetric slab.

    ``Path`` uses reduced reciprocal coordinates, where ``(0.5, 0)`` is X.
    ``Harmonics`` is an integer shell used to fold the slab dispersion into the
    selected Brillouin zone. The returned frequency is ``a/lambda`` when the
    first period is used as the reference length. Each mode_indices row gives
    (m, n, vertical order). Cutoff points have NaN frequency.
    """

    periods = _positive_pair(Period, "Period")
    thickness = float(Thickness)
    slab_index = float(SlabIndex)
    superstrate_index = float(SuperstrateIndex)
    substrate_index = float(SubstrateIndex)
    for value, name in (
        (thickness, "Thickness"), (slab_index, "SlabIndex"),
        (superstrate_index, "SuperstrateIndex"), (substrate_index, "SubstrateIndex"),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    shell = operator.index(Harmonics)
    if shell < 0:
        raise ValueError("Harmonics must be nonnegative")
    polarizations = tuple(Polarizations)
    if not polarizations or any(name not in ("TE", "TM") for name in polarizations):
        raise ValueError("Polarizations must contain TE and/or TM")
    path, labels = bandPath(Path, Labels)
    steps = operator.index(PointsPerSegment)
    selected = tuple(dict.fromkeys(polarizations))
    spectra, harmonics, (vectors, distance, vertices) = _backend.guidedSlabBands(
        periods, thickness, slab_index, superstrate_index, substrate_index,
        path, steps, shell, "Both" if len(selected) == 2 else selected[0])
    result, result_thz, indices = {}, {}, {}
    for name in selected:
        k0, modes = spectra[name]
        indices[name] = np.asarray(modes, dtype=int).reshape(-1, 3)
        result[name] = k0 * (periods[0] / (2 * np.pi))
        result_thz[name] = k0 * _THZ_PER_K0
    return GuidedSlabBands(
        normalized_frequency=result,
        frequency_thz=result_thz,
        bloch_vectors=vectors,
        distance=distance,
        vertex_indices=vertices,
        labels=labels,
        period_um=periods,
        reference_period_um=periods[0],
        harmonics=tuple(map(tuple, harmonics)),
        mode_indices=indices,
    )

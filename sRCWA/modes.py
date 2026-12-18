"""Native invariant layers, coordinate maps and vector Maxwell modes."""
import operator

import numpy as np

from .runtime import loadBackend as _load_backend

_backend = _load_backend()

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
]


class ResonanceBands:
    """Open-z, in-plane resonance dispersion. Frequencies are k0=omega/c in rad/um."""

    def __init__(self, data, labels):
        for name, value in data.items():
            setattr(self, name, value)
        self.distance = np.asarray(self.distance)
        self.vertex_indices = np.asarray(self.vertex_indices, dtype=int)
        self.status = np.asarray(self.status).reshape(self.k0.shape)
        self.quality_status = np.asarray(self.quality_status).reshape(self.k0.shape)
        self.labels = tuple(labels)
        self.frequency_thz = self.k0.real * (299.792458 / (2 * np.pi))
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


def _band_path(path, labels, points_per_segment):
    if path is None:
        path = np.array([(0, 0), (.5, 0), (.5, .5), (0, 0)], dtype=float)
        default_labels = ["\u0393", "X", "M", "\u0393"]
    else:
        path = np.asarray(path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 2:
            raise ValueError("Path must have shape (vertices,2)")
        default_labels = [str(i) for i in range(len(path))]
    if len(path) < 2 or not np.isfinite(path).all() or np.any(np.all(np.diff(path, axis=0) == 0, axis=1)):
        raise ValueError("Path needs at least two finite vertices, with distinct consecutive vertices")
    points_per_segment = operator.index(points_per_segment)
    if not 1 <= points_per_segment <= 10000:
        raise ValueError("PointsPerSegment must be 1..10000")
    labels = default_labels if labels is None else list(labels)
    if len(labels) != len(path):
        raise ValueError("Labels must match Path vertices")
    return path, tuple(labels), points_per_segment


def metasurfaceBands(simulation, FrequencyRangeTHz, *, Path=None, Labels=None,
                     PointsPerSegment=20, MaxDecayTHz=None, Quadrature=8,
                     MinimumOverlap=.5, StoreModes=False, MaterialModels=None, Subdivisions=1,
                     SeedsTHz=None, SeedPoint=0):
    """Find open-slab poles in a complex frequency window (THz).

    Without seeds each point is searched by contour integration. SeedsTHz
    selects branches to continue in both directions from SeedPoint.
    """
    path, labels, steps = _band_path(Path, Labels, PointsPerSegment)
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


__all__ += ["ResonanceBands", "metasurfaceBands"]

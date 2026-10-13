"""Native invariant layers, coordinate maps and vector Maxwell modes."""
from . import _backend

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

__all__ = [
    "CoordinateMap", "conv1D", "invOp", "invS", "cascade", "mapK",
    "maxwell", "MappedModes", "mapModes", "MappedStack", "sToG", "gToS", "cascadeG",
    "translateS", "translateG", "MappedFieldSolution",
]


class ResonanceBands:
    """Open-z, in-plane resonance dispersion. Frequencies are k0=omega/c in rad/um."""

    def __init__(self, data, labels):
        import numpy as np
        for name, value in data.items():
            setattr(self, name, value)
        self.distance = np.asarray(self.distance)
        self.vertex_indices = np.asarray(self.vertex_indices, dtype=int)
        self.status = np.asarray(self.status).reshape(self.k0.shape)
        self.labels = tuple(labels)
        self.frequency_thz = self.k0.real * (299.792458 / (2 * np.pi))
        self.wavelength_um = np.divide(2 * np.pi, self.k0.real,
                                      out=np.full(self.k0.shape, np.nan),
                                      where=self.k0.real > 0)

    def mode(self, Point, Band):
        """Retrieve a solved field snapshot; requires StoreModes=True."""
        import operator
        Point, Band = operator.index(Point), operator.index(Band)
        if not self.modes:
            raise ValueError("Set StoreModes=True when calculating bands to retain field snapshots")
        if not (0 <= Point < self.k0.shape[0] and 0 <= Band < self.k0.shape[1]):
            raise IndexError("band point or index out of range")
        mode = self.modes[Point * self.k0.shape[1] + Band]
        if mode is None:
            raise ValueError("No converged mode at this point")
        return mode

    def plot(self, ax=None, *, quantity="frequency_thz", length_um=None,
             show_unresolved=True, **kwargs):
        """Plot band lines; unresolved roots are separate markers, never joined."""
        import numpy as np
        import matplotlib.pyplot as plt
        if ax is None:
            _, ax = plt.subplots()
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


def resonanceBands(simulation, Seeds, *, Path=None, PointsPerSegment=20, Labels=None,
                   ReferenceWavelength=None, MaterialModels=None, Subdivisions=1,
                   MinimumOverlap=.5, DuplicateTolerance=1e-6, StoreModes=False,
                   Tolerance=1e-10, ResidualTolerance=1e-8, MaxIterations=80, Bounds=None,
                   SeedPoint=0, AdaptiveReference=False, SearchRange=None):
    """Scan open-slab resonances using complex k0 seeds (rad/um).

    Default Path is Gamma-X-M-Gamma in reduced rectangular reciprocal coordinates.
    MaterialModels maps material names to analytic k0 -> epsilon or (epsilon,mu).
    A ResonanceProblem may be passed instead of a Simulation for custom operators.
    Seed count sets returned band count; no claim of exhaustive mode discovery.
    SeedPoint is the sampled path index of Seeds; tracking runs both ways.
    AdaptiveReference re-anchors outgoing channels and retries nearby seeds.
    SearchRange=(k0_min,k0_max) limits continuation, independently of plotting.
    """
    import numpy as np
    seeds = np.atleast_1d(np.asarray(Seeds, dtype=complex))
    if seeds.ndim != 1 or not seeds.size or not np.isfinite(seeds).all() or np.any(seeds.real <= 0):
        raise ValueError("Seeds must be finite complex k0 values with positive real parts")
    if Path is None:
        path = np.array([(0,0),(.5,0),(.5,.5),(0,0)], dtype=float)
        default_labels = ["\u0393", "X", "M", "\u0393"]
    else:
        path = np.asarray(Path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 2:
            raise ValueError("Path must have shape (vertices,2)")
        default_labels = [str(i) for i in range(len(path))]
    if len(path) < 2 or not np.isfinite(path).all() or np.any(np.all(np.diff(path, axis=0) == 0, axis=1)):
        raise ValueError("Path needs at least two finite vertices, with distinct consecutive vertices")
    import operator
    PointsPerSegment, MaxIterations = operator.index(PointsPerSegment), operator.index(MaxIterations)
    if not 1 <= PointsPerSegment <= 10000 or MaxIterations < 1:
        raise ValueError("PointsPerSegment must be 1..10000 and MaxIterations must be positive")
    SeedPoint = operator.index(SeedPoint)
    if not 0 <= SeedPoint <= (len(path)-1)*PointsPerSegment:
        raise ValueError("SeedPoint must index the sampled path")
    if isinstance(simulation, _backend.ResonanceProblem) and (
            MaterialModels is not None or ReferenceWavelength is not None or
            np.ndim(Subdivisions) != 0 or Subdivisions != 1):
        raise ValueError("Configure materials, reference and subdivisions on the ResonanceProblem")
    labels = default_labels if Labels is None else list(Labels)
    if len(labels) != len(path):
        raise ValueError("Labels must match Path vertices")
    if isinstance(simulation, _backend.ResonanceProblem):
        problem = simulation
    else:
        reference = ReferenceWavelength
        if reference is None:
            reference = 2*np.pi/float(np.median(seeds.real))
        problem = simulation.prepareResonance(reference, MaterialModels=MaterialModels or {},
                                             Subdivisions=Subdivisions)
    data = _backend.resonanceBands(problem, path, PointsPerSegment, seeds,
        MinimumOverlap, DuplicateTolerance, StoreModes, Tolerance, ResidualTolerance,
        MaxIterations, Bounds, SeedPoint, AdaptiveReference, SearchRange)
    return ResonanceBands(data, labels)


__all__ += ["ResonanceBands", "resonanceBands"]

"""Guided-mode bands of a homogeneous asymmetric dielectric slab."""

from __future__ import annotations

from dataclasses import dataclass
import operator

import numpy as np

from .runtime import loadBackend


_C_THZ_UM = 299.792458
_DEFAULT_PATH = np.asarray(((0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.0)))
_DEFAULT_LABELS = ("Γ", "X", "M", "Γ")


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
    if not np.isfinite(thickness) or thickness <= 0.0:
        raise ValueError("Thickness must be finite and positive")
    for value, name in ((slab_index, "SlabIndex"), (superstrate_index, "SuperstrateIndex"), (substrate_index, "SubstrateIndex")):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive")
    shell = operator.index(Harmonics)
    if shell < 0:
        raise ValueError("Harmonics must be nonnegative")
    polarizations = tuple(Polarizations)
    if not polarizations or any(name not in ("TE", "TM") for name in polarizations):
        raise ValueError("Polarizations must contain TE and/or TM")
    path = _DEFAULT_PATH if Path is None else np.asarray(Path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2:
        raise ValueError("Path must have shape (P, 2)")
    if Labels is None:
        labels = _DEFAULT_LABELS if Path is None else tuple(map(str, range(len(path))))
    else:
        labels = tuple(Labels)
    if len(labels) != len(path):
        raise ValueError("Labels must match Path vertices")
    backend = loadBackend()
    result, result_thz, indices = {}, {}, {}
    for name in dict.fromkeys(polarizations):
        k0, modes, harmonics, vectors, distance, vertices = backend.guidedSlabBands(
            periods, thickness, slab_index, superstrate_index, substrate_index,
            path, operator.index(PointsPerSegment), shell, name)
        indices[name] = np.asarray(modes, dtype=int).reshape(-1, 3)
        result[name] = k0 * (periods[0] / (2 * np.pi))
        result_thz[name] = k0 * (_C_THZ_UM / (2 * np.pi))
    return GuidedSlabBands(
        normalized_frequency=result,
        frequency_thz=result_thz,
        bloch_vectors=np.asarray(vectors).reshape(-1, 2),
        distance=np.asarray(distance),
        vertex_indices=np.asarray(vertices, dtype=int),
        labels=labels,
        period_um=periods,
        reference_period_um=periods[0],
        harmonics=tuple(map(tuple, harmonics)),
        mode_indices=indices,
    )


__all__ = ["GuidedSlabBands", "guidedSlabBands"]

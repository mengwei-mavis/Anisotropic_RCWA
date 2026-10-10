from __future__ import annotations

from collections.abc import Callable, Sequence
from copy import deepcopy
from time import perf_counter

import numpy as np

from . import _backend

__all__ = ["solveFr", "combineFr", "summarizeFr", "plotFr", "PeakMetrics", "peak", "converge"]

PeakMetrics = _backend.PeakMetrics
peak = _backend.measurePeak


def converge(
    evaluate: Callable[[object], dict[str, object]],
    levels: Sequence[object],
    *,
    atol: float = 1e-4,
    rtol: float = 1e-3,
    stable_steps: int = 2,
    stop_on_convergence: bool = True,
) -> dict:
    """Refine user-selected settings and retain observable/error snapshots.

    evaluate(level) returns named numeric scalars/arrays on fixed physical
    samples, e.g. R/T spectra, a peak position, complex fields or loss residuals.
    Keys and shapes must stay fixed. Each sample must agree with all preceding
    stable_steps levels within atol + rtol * max(abs(old), abs(new)).
    This measures observed stability, not a bound on the exact Maxwell error.
    Choose increasing resolution levels and independently check conservation.
    """
    levels = list(levels)
    snapshots: list[dict] = []
    schema = None

    def sample(index: int) -> np.ndarray:
        nonlocal schema
        level = deepcopy(levels[index])
        start = perf_counter()
        measured = evaluate(deepcopy(level))
        if not isinstance(measured, dict) or not measured:
            raise ValueError("evaluate must return a nonempty dictionary of named numeric observables")
        if any(not isinstance(key, str) for key in measured):
            raise ValueError("observable names must be strings")
        values = {key: np.array(measured[key], copy=True) for key in sorted(measured)}
        if any(v.dtype.kind not in "biufc" or v.size == 0 for v in values.values()):
            raise ValueError("observables must be nonempty real or complex numeric arrays")
        layout = tuple((key, value.shape) for key, value in values.items())
        if schema is not None and layout != schema:
            raise ValueError("observable names and shapes must remain fixed across refinement levels")
        schema = layout
        snapshots.append(dict(level=level, values=values, elapsed_s=perf_counter() - start))
        return np.concatenate([v.ravel() for v in values.values()], dtype=np.complex128)

    result = _backend.convergenceScan(
        sample, len(levels), atol, rtol, stable_steps, stop_on_convergence
    )
    for entry, snapshot in zip(result["history"], snapshots):
        entry.update(snapshot)
    result["level"] = snapshots[-1]["level"]
    result["values"] = snapshots[-1]["values"]
    result["atol"], result["rtol"] = atol, rtol
    result["stable_steps"] = stable_steps
    return result


def solveFr(
    *,
    rcwa: object,
    build_simulation: Callable[[object], object],
    wavelengths_um: Sequence[float],
    polarizations: Sequence[str],
    angles_deg: Sequence[float],
    phi_deg: float,
    workers_per_angle: int = 0,
) -> np.ndarray:
    """solve an ordered forward/reverse angle pair and return one paired table.

    An incident ray labelled ``+theta`` is time-reversed by the outgoing row
    in the ``-theta`` Bloch sector.  Consequently
    ``emissivity_same_channel`` is the exact row deficiency from the reverse
    solve, not an assumed ``1-R(-theta)`` surrogate.

    ``T`` contains transmission into radiative exterior channels and ``A``
    contains total thermodynamic absorptivity.  Power entering a lossy
    exterior half-space is therefore included in ``A`` rather than ``T``.

    ``workers_per_angle=0`` uses the backend's hardware-limited automatic
    concurrency.  A positive value sets an explicit per-angle worker count.
    """
    return _backend.solveForwardReverseSpectrum(
        build_simulation(rcwa), wavelengths_um, polarizations, angles_deg,
        phi_deg, workers_per_angle,
    )


combineFr = _backend.combineForwardReverseSpectrum


def summarizeFr(
    spectrum: np.ndarray,
    polarizations: Sequence[str],
    *,
    include_peak_values: bool = False,
) -> None:
    for polarization in polarizations:
        rows = spectrum[spectrum["pol"] == polarization]
        if len(rows) == 0:
            print(f"{polarization}: no rows")
            continue
        worst = rows[int(np.argmax(rows["eta"]))]
        message = (
            f"{polarization}: max |A-e|={float(worst['eta']):.6f} "
            f"at lambda={float(worst['lambda_um']):.6f} um"
        )
        if include_peak_values:
            message += (
                f"; max A/e="
                f"{float(np.nanmax(rows['A'])):.3f}/"
                f"{float(np.nanmax(rows['emissivity_same_channel'])):.3f}"
            )
        print(message)


def plotFr(
    axes: np.ndarray,
    spectrum: np.ndarray,
    polarizations: Sequence[str],
    *,
    markers: dict[str, Sequence[float]] | None = None,
) -> None:
    colors = {"A": "#1f77b4", "emissivity": "#d62728", "eta": "#2ca02c"}
    marker_map = markers or {}
    for ax, polarization in zip(axes, polarizations):
        rows = spectrum[spectrum["pol"] == polarization]
        ax.plot(rows["lambda_um"], rows["A"], color=colors["A"], linewidth=2.2, label="A(+theta)")
        ax.plot(
            rows["lambda_um"],
            rows["emissivity_same_channel"],
            color=colors["emissivity"],
            linewidth=1.9,
            linestyle="--",
            label="e(+theta), scattering-row deficit",
        )
        ax.plot(rows["lambda_um"], rows["eta"], color=colors["eta"], linewidth=1.8, linestyle="-.", label="|A-e|")
        for wavelength_um in marker_map.get(polarization, ()):
            ax.axvline(wavelength_um, color="#777777", linewidth=0.8, alpha=0.28)
        ax.set_title(f"{polarization} polarization")
        ax.set_xlabel("Wavelength (um)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.8)
    axes[0].set_ylabel("Spectrum")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)

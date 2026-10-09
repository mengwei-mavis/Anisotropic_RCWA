from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


from . import _backend

__all__ = ["solve_fr", "combine_fr", "summarize_fr", "plot_fr", "PeakMetrics", "peak"]

PeakMetrics = _backend.PeakMetrics
peak = _backend.measure_peak


def solve_fr(
    *,
    rcwa: object,
    build_simulation: Callable[[object], object],
    wavelengths_um: Sequence[float],
    polarizations: Sequence[str],
    angles_deg: Sequence[float],
    phi_deg: float,
    workers_per_angle: int = 0,
) -> np.ndarray:
    """Solve an ordered forward/reverse angle pair and return one paired table.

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
    return _backend.solve_forward_reverse_spectrum(
        build_simulation(rcwa), wavelengths_um, polarizations, angles_deg,
        phi_deg, workers_per_angle,
    )


combine_fr = _backend.combine_forward_reverse_spectrum


def summarize_fr(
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


def plot_fr(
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

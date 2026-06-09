from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step
from utils.spectrum import (
    plot_fr_axes,
    solve_fr,
    summarize_fr,
)


# Parameters from Fang et al., "Dual-polarization near-infrared narrow-band
# unidirectional nonreciprocal thermal radiator".
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 1.3
inner_width_ratio = 0.3
outer_width_ratio = 0.7
inner_width_um = inner_width_ratio * period_um
outer_width_um = outer_width_ratio * period_um

Si_ring_height_um = 0.6
CeYIG_height_um = 0.8
Ag_height_um = 0.2

Si_refractive_index = 3.48
CeYIG_epsilon = 4.0
CeYIG_offdiagonal_b = 0.1
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

theta_deg = 0.8
phi_deg = 0.0
orders = (7, 7)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelengths_um = np.linspace(1.68, 1.6925, 521)
polarizations = ("TE", "TM")
# Article Fig. 2 markers: TE around 1684.90/1685.50 nm, TM around
# 1669.24/1669.74 nm.
spectrum_markers = {
    "TE": (1.68490, 1.68550),
    "TM": (1.66924, 1.66974),
}

plot_path = project_root / "images" / "ceyig_annular_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"Ce:YIG b={CeYIG_offdiagonal_b:g}."
    )

    with timed_step("solve forward/reverse spectrum"):
        spectrum = solve_fr(
            rcwa=rcwa,
            build_simulation=build_simulation,
            wavelengths_um=wavelengths_um,
            polarizations=polarizations,
            angles_deg=spectrum_angles_deg,
            phi_deg=phi_deg,
            workers_per_angle=spectrum_workers_per_angle,
        )
        summarize_fr(spectrum, polarizations, include_peak_values=True)

    with timed_step("plot spectrum"):
        plot_spectrum(spectrum)


def ceyig_epsilon_tensor() -> np.ndarray:
    eps = np.zeros((3, 3), dtype=np.complex128)
    eps[0, 0] = CeYIG_epsilon
    eps[1, 1] = CeYIG_epsilon
    eps[2, 2] = CeYIG_epsilon
    eps[0, 2] = -1j * CeYIG_offdiagonal_b
    eps[2, 0] = 1j * CeYIG_offdiagonal_b
    return eps


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)
    sim.SetMaterial("CeYIG", ceyig_epsilon_tensor())
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Si")

    sim.AddLayer("Si_rectangular_ring", Si_ring_height_um, "Air")
    sim.SetRegionRectangle(
        "Si_rectangular_ring",
        "Si",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * outer_width_um, 0.5 * outer_width_um),
    )
    sim.SetRegionRectangle(
        "Si_rectangular_ring",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * inner_width_um, 0.5 * inner_width_um),
    )
    sim.AddLayer("CeYIG", CeYIG_height_um, "CeYIG")
    sim.AddLayer("Ag", Ag_height_um, "Ag")
    return sim


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True, constrained_layout=True)
    plot_fr_axes(axes, spectrum, polarizations, markers=spectrum_markers)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(
        f"Ce:YIG annular radiator, orders={orders}, "
        f"theta={theta_deg:g} deg, b={CeYIG_offdiagonal_b:g}"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

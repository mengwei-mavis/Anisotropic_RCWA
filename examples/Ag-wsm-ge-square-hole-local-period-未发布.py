"""Evaluate a finite Ge square-hole array above Ge/WSM/Ag.

This unpublished local-period study keeps every geometry, material, solver,
and plotting parameter explicit in the script.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np
import asyrcwa
from asyrcwa.spectrum import (
    plot_fr_axes,
    solve_fr,
    summarize_fr,
)

# Solver-space convention for this structure: Air is the incident superstrate
# at z < 0. Finite layers start at z = 0 and are stacked in AddLayer order
# toward +z; the substrate begins after the last finite layer. theta is
# measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 7.1
ge_hole_width_um = 3.5
ge_square_width_um = 6.0
ge_square_hole_height_um = 4.0
ge_height_um = 4.2
wsm_height_um = 2.0
ag_height_um = 0.5

theta_deg = 1
phi_deg = 0.0
polarizations = ("TE", "TM")
wavelengths_um = np.linspace(18, 18.5, 721)
angles_deg = (+theta_deg, -theta_deg)
orders = (5, 5)
lattice_truncation = "Circular"
workers = 14
# Fourier convergence controls. "Default" preserves the original example result.
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8
workers_per_angle = max(1, workers // len(angles_deg))

wsm_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
ag_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}



plot_path = project_root / "images" / "Ag-wsm-ge-square-hole-local-period.png"
figure_size = (12.0, 4.8)
figure_dpi = 240
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object) -> object:
    validate_geometry()

    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation=lattice_truncation,
    )
    sim.SetFourierOptions(
        Formulation=fourier_formulation,
        LanczosSmoothing=lanczos_smoothing,
        LanczosPower=lanczos_power,
        LanczosWidth=lanczos_width,
        Resolution=fourier_resolution,
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", 4.0**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", wsm_parameters)
    sim.SetMaterialModel("Ag", "Drude", ag_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    # Air background, finite Ge square, and a centered air square hole.
    sim.AddLayer("Ge_square_hole", ge_square_hole_height_um, "Air")
    sim.SetRegionRectangle(
        "Ge_square_hole",
        "Ge",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_square_width_um, 0.5 * ge_square_width_um),
    )
    sim.SetRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_hole_width_um, 0.5 * ge_hole_width_um),
    )
    sim.AddLayer("Ge", ge_height_um, "Ge")
    sim.AddLayer("WSM", wsm_height_um, "WSM")
    sim.AddLayer("Ag", ag_height_um, "Ag")
    return sim


def validate_geometry() -> None:
    if not 0.0 < ge_hole_width_um < ge_square_width_um:
        raise ValueError(
            "ge_hole_width_um must be positive and smaller than ge_square_width_um."
        )
    if not ge_square_width_um < period_um:
        raise ValueError("ge_square_width_um must be smaller than period_um.")


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figure_size,
        sharey=True,
        constrained_layout=True,
    )
    plot_fr_axes(axes, spectrum, polarizations)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(f"WSM/Ag spectrum, orders={orders}")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(fig)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg.")
    with asyrcwa.timed_step("solve forward/reverse spectrum"):
        spectrum = solve_fr(
            rcwa=asyrcwa,
            build_simulation=build_simulation,
            wavelengths_um=wavelengths_um,
            polarizations=polarizations,
            angles_deg=angles_deg,
            phi_deg=phi_deg,
            workers_per_angle=workers_per_angle,
        )
        summarize_fr(spectrum, polarizations)
    with asyrcwa.timed_step("plot spectrum"):
        plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

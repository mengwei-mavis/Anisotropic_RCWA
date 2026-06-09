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


# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 8.3
hole_width_um = 2.4
Si_height_um = 2.3
Ge_height_um = 2.3
WSM_height_um = 2
Ag_height_um = 0.5

theta_deg = 5.0
phi_deg = 0.0
orders = (6, 6)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

WSM_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

wavelengths_um = np.linspace(16.4, 17.6, 300)
polarizations = ("TE", "TM")
spectrum_markers = {
    "TE": (16.594, 16.758, 17.073, 17.267),
    "TM": (16.769, 16.900, 17.449, 17.491),
}

plot_path = project_root / "images" / "wsm_ag_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg.")
    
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


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", 3.48**2 + 0.0j)
    sim.SetMaterial("Ge", 4**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("Si_nanopore", Si_height_um, "Si")
    sim.SetRegionRectangle(
        "Si_nanopore",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * hole_width_um, 0.5 * hole_width_um),
    )
    sim.AddLayer("Ge", Ge_height_um, "Ge")
    sim.AddLayer("WSM", WSM_height_um, "WSM")
    sim.AddLayer("Ag", Ag_height_um, "Ag")
    return sim


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True, constrained_layout=True)
    plot_spectrum_axes(axes, spectrum)
    fig.suptitle(f"WSM/Ag spectrum, orders={orders}")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def plot_spectrum_axes(axes: np.ndarray, spectrum: np.ndarray) -> None:
    plot_fr_axes(axes, spectrum, polarizations, markers=spectrum_markers)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))


if __name__ == "__main__":
    main()

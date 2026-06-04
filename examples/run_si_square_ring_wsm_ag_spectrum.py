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


# Parameters from Xiao et al., "Wide-angle non-reciprocal thermal radiator
# based on a periodic toroidal array structure", Optics Communications 571
# (2024) 130962. Fig. 1 shows a square-ring Si array, not a circular ring.
period_um = 1.15
Si_ring_outer_width_um = 0.91
Si_ring_inner_width_um = 0.33
Si_ring_height_um = 0.64
WSM_height_um = 0.132
Ag_height_um = 0.2

Si_refractive_index = 3.48
theta_deg = 41.8
phi_deg = 0.0
orders = (5, 5)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

WSM_parameters = {
    # The paper denotes an axial vector b=2e9 m^-1. With this repository's
    # WSM tensor convention, 2.6e9 m^-1 aligns the Fig. 4(a) peak at 9.36 um.
    "node_separation_m_inv": 2.6e9,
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

wavelength_points = 501
wavelengths_um = np.linspace(9 ,10, wavelength_points)
polarizations = ("TM",)
spectrum_markers = {"TM": (9.36,)}
reference_points = (
    ("emissivity peak", "emissivity_same_channel", 9.36, 1.00),
    ("nonreciprocity peak", "eta", 9.36, 0.887),
    ("low forward absorption", "A", 9.36, 0.13),
)

plot_path = project_root / "images" / "si_square_ring_wsm_ag_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"d1={Si_ring_inner_width_um:g} um, d2={Si_ring_outer_width_um:g} um, "
        f"h={period_um:g} um."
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
        report_reference_points(spectrum)
        report_peak_summary(spectrum)

    with timed_step("plot spectrum"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Si")

    sim.AddLayer("Si_square_ring", Si_ring_height_um, "Air")
    sim.SetRegionRectangle(
        "Si_square_ring",
        "Si",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Si_ring_outer_width_um, 0.5 * Si_ring_outer_width_um),
    )
    sim.SetRegionRectangle(
        "Si_square_ring",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Si_ring_inner_width_um, 0.5 * Si_ring_inner_width_um),
    )
    sim.AddLayer("WSM", WSM_height_um, "WSM")
    sim.AddLayer("Ag", Ag_height_um, "Ag")
    return sim


def validate_geometry() -> None:
    if not 0.0 < Si_ring_inner_width_um < Si_ring_outer_width_um < period_um:
        raise ValueError("square-ring widths must satisfy 0 < d1 < d2 < h")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TM"]
    print("Reference-point check against Fig. 4(a):")
    for label, field, wavelength_um, paper_value in reference_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        value = float(rows[field][idx])
        print(
            f"  {label}: {field}({wavelength_um:.2f} um)="
            f"{value:.3f}; paper approx. {paper_value:.3f}"
        )


def report_peak_summary(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TM"]
    print("Calculated peak wavelengths:")
    for field, label in (
        ("A", "absorption"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        idx = int(np.argmax(rows[field]))
        print(
            f"  TM {label}: lambda={float(rows['lambda_um'][idx]):.6f} um, "
            f"{field}={float(rows[field][idx]):.3f}"
        )


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.4, 4.8), constrained_layout=True)
    plot_fr_axes(np.asarray([ax]), spectrum, polarizations, markers=spectrum_markers)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_title(f"TM, theta={theta_deg:g} deg")
    fig.suptitle(f"Si square-ring/WSM/Ag spectrum, orders={orders}")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

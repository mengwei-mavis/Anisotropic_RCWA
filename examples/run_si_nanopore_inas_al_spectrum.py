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


# Parameters from Fang et al., "Dual-polarization strong nonreciprocal
# thermal radiation under near-normal incidence", Int. Commun. Heat Mass
# Transfer 148 (2023) 107031.
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 5.2
hole_fill_ratio = 0.56
hole_diameter_um = hole_fill_ratio * period_um
Si_height_um = 4.3
InAs_height_um = 3.9
Al_height_um = 0.2

Si_refractive_index = 3.48
magnetic_field_t = 5.0
Al_Drude_parameters = {
    "eps_inf": 1.0,
    "plasma_frequency_rad_s": 2.24e16,
    "damping_rate_rad_s": 1.24e14,
}
InAs_parameters = {
    "magnetic_field_t": magnetic_field_t,
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.8e17,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
}

theta_deg = 1.5
phi_deg = 0.0
orders = (5, 5)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 501
wavelengths_um = np.linspace(15.10, 15.25, wavelength_points)
polarizations = ("TE", "TM")
spectrum_markers = {
    "TE": (15.193, 15.201),
    "TM": (15.154, 15.127),
}
reference_points = (
    ("TE absorption peak", "TE", "A", 15.193, 0.98),
    ("TE emissivity peak", "TE", "emissivity_same_channel", 15.201, 0.98),
    ("TM absorption peak", "TM", "A", 15.154, 0.98),
    ("TM emissivity peak", "TM", "emissivity_same_channel", 15.127, 0.98),
)

plot_path = project_root / "images" / "si_nanopore_inas_al_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"B={magnetic_field_t:g} T, d={period_um:g} um, "
        f"hole diameter={hole_diameter_um:g} um."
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
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("Si_nanopore", Si_height_um, "Si")
    sim.SetRegionCircle(
        "Si_nanopore",
        "Air",
        Center=(0.0, 0.0),
        Radius=0.5 * hole_diameter_um,
    )
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al", Al_height_um, "Al")
    return sim


def validate_geometry() -> None:
    if not 0.0 < hole_fill_ratio < 1.0:
        raise ValueError("hole_fill_ratio must be between 0 and 1")
    if not 0.0 < hole_diameter_um < period_um:
        raise ValueError("hole_diameter_um must fit inside one period")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    print("Reference-point check against Fig. 2(a,b):")
    for label, polarization, field, wavelength_um, paper_value in reference_points:
        rows = spectrum[spectrum["pol"] == polarization]
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        value = float(rows[field][idx])
        print(
            f"  {label}: {field}({wavelength_um:.3f} um)="
            f"{value:.3f}; paper approx. {paper_value:.2f}"
        )


def report_peak_summary(spectrum: np.ndarray) -> None:
    print("Calculated peak wavelengths:")
    for polarization in polarizations:
        rows = spectrum[spectrum["pol"] == polarization]
        for field, label in (
            ("A", "absorption"),
            ("emissivity_same_channel", "emissivity"),
            ("eta", "nonreciprocity"),
        ):
            idx = int(np.argmax(rows[field]))
            print(
                f"  {polarization} {label}: lambda="
                f"{float(rows['lambda_um'][idx]):.6f} um, "
                f"{field}={float(rows[field][idx]):.3f}"
            )


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True, constrained_layout=True)
    plot_fr_axes(axes, spectrum, polarizations, markers=spectrum_markers)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(
        f"Si nanopore/InAs/Al spectrum, orders={orders}, "
        f"theta={theta_deg:g} deg, B={magnetic_field_t:g} T"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

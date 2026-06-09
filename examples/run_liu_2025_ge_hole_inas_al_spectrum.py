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


# Parameters from Liu et al., "Conductivity and nonreciprocity under 2 T
# magnetic field by InAs-based Ge arrays with circular holes inside",
# Phys. Scr. 100 (2025) 115527, Fig. 2 and Table 1.
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 8.30
Ge_height_um = 6.27
InAs_height_um = 4.50
Al_height_um = 0.20
SiO2_substrate_height_um = 1.00
Ge_square_width_um = 4.08
Ge_hole_diameter_um = 0.25

# The paper gives the magneto-optical and metal models explicitly, but not
# dispersion data for Ge/SiO2. Use the same mid-IR constants as the neighboring
# Ge/InAs examples in this repository.
Ge_refractive_index = 4.0
SiO2_refractive_index = 1.45

magnetic_field_t = 2.0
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

theta_deg = 7.0
phi_deg = 0.0
orders = (5, 5)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 601
wavelengths_um = np.linspace(15.30, 15.90, wavelength_points)
polarizations = ("TE", "TM")

target_eta_points = (
    ("TE strongest nonreciprocity", "TE", 15.630, 0.9232),
    ("TM strongest nonreciprocity", "TM", 15.658, 0.9146),
)
reference_search_half_width_um = 0.035
target_secondary_eta = {
    "TE": 0.8706,
    "TM": 0.8715,
}
spectrum_markers = {
    "TE": (15.630,),
    "TM": (15.658,),
}

plot_path = project_root / "images" / "liu_2025_ge_hole_inas_al_fig2_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Liu 2025 Fig. 2: orders={orders}, workers={workers}, "
        f"theta=+/-{theta_deg:g} deg, B={magnetic_field_t:g} T, "
        f"d={period_um:g} um, w1={Ge_square_width_um:g} um, "
        f"w2={Ge_hole_diameter_um:g} um."
    )

    with timed_step("solve forward/reverse TE/TM spectrum"):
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

    with timed_step("plot Fig. 2-style spectrum"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", Ge_refractive_index**2 + 0.0j)
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    sim.AddLayer("Ge_square_hole_array", Ge_height_um, "Air")
    sim.SetRegionRectangle(
        "Ge_square_hole_array",
        "Ge",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Ge_square_width_um, 0.5 * Ge_square_width_um),
    )
    sim.SetRegionCircle(
        "Ge_square_hole_array",
        "Air",
        Center=(0.0, 0.0),
        Radius=0.5 * Ge_hole_diameter_um,
    )
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al", Al_height_um, "Al")
    sim.AddLayer("SiO2_substrate", SiO2_substrate_height_um, "SiO2")
    return sim


def validate_geometry() -> None:
    if not 0.0 < Ge_square_width_um < period_um:
        raise ValueError("Ge_square_width_um must be positive and smaller than period_um")
    if not 0.0 < Ge_hole_diameter_um < Ge_square_width_um:
        raise ValueError("Ge_hole_diameter_um must fit inside the Ge square")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    print("Paper checkpoints from Fig. 2 text:")
    for label, polarization, wavelength_um, paper_eta in target_eta_points:
        rows = spectrum[spectrum["pol"] == polarization]
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        row = rows[idx]
        window = rows[
            np.abs(rows["lambda_um"] - wavelength_um) <= reference_search_half_width_um
        ]
        peak = window[int(np.argmax(window["eta"]))] if len(window) else row
        print(
            f"  {label}: eta at paper lambda {wavelength_um:.3f} um="
            f"{float(row['eta']):.4f}; paper {paper_eta:.4f}; "
            f"A={float(row['A']):.4f}, "
            f"e={float(row['emissivity_same_channel']):.4f}"
        )
        print(
            f"    nearest calculated eta peak in +/-{reference_search_half_width_um:.3f} um: "
            f"lambda={float(peak['lambda_um']):.4f} um, "
            f"eta={float(peak['eta']):.4f}, "
            f"A={float(peak['A']):.4f}, "
            f"e={float(peak['emissivity_same_channel']):.4f}"
        )
    for polarization, paper_eta in target_secondary_eta.items():
        print(f"  {polarization} secondary eta peak reported by paper: {paper_eta:.4f}")


def report_peak_summary(spectrum: np.ndarray) -> None:
    print("Calculated local peaks:")
    for polarization in polarizations:
        rows = spectrum[spectrum["pol"] == polarization]
        for field, label in (
            ("A", "absorptivity"),
            ("emissivity_same_channel", "emissivity"),
            ("eta", "nonreciprocity"),
        ):
            peaks = local_peak_indices(rows[field])
            text = ", ".join(
                f"{float(rows['lambda_um'][idx]):.4f} um ({float(rows[field][idx]):.3f})"
                for idx in peaks[:3]
            )
            print(f"  {polarization} {label}: {text}")


def local_peak_indices(values: np.ndarray) -> list[int]:
    peaks = [
        idx
        for idx in range(1, len(values) - 1)
        if values[idx] > values[idx - 1] and values[idx] > values[idx + 1]
    ]
    if not peaks:
        peaks = list(np.argsort(values)[::-1][:3])
    return sorted(peaks, key=lambda idx: values[idx], reverse=True)


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.8), sharey=True, constrained_layout=True)
    plot_fr_axes(axes, spectrum, polarizations, markers=spectrum_markers)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(
        f"Liu 2025 Ge-hole/InAs/Al/SiO2 spectrum, orders={orders}, "
        f"theta={theta_deg:g} deg, B={magnetic_field_t:g} T"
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

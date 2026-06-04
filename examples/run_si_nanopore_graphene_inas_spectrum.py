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


# Parameters from Liu et al., "Circular hole Si based on graphene/InAs for
# nonreciprocal thermal radiation at angle of 13 deg for mid-infrared region",
# Diamond & Related Materials 159 (2025) 112839. Target spectrum: Fig. 2.
period_um = 5.31
hole_fill_ratio = 0.4
hole_diameter_um = hole_fill_ratio * period_um
Si_nanopore_height_um = 9.60
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3
InAs_height_um = 2.06
Al_height_um = 1.0

Si_refractive_index = 3.48
SiO2_refractive_index = 1.45
graphene_model = "GrapheneKubo"
graphene_fermi_ev = 0.5
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 0.5
graphene_parameters = {
    "fermi_energy_ev": graphene_fermi_ev,
    "temperature_k": graphene_temperature_k,
    "tau_ps": graphene_relaxation_time_ps,
    "thickness_nm": graphene_thickness_nm,
}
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

theta_deg = 13.0
phi_deg = 0.0
orders = (5, 5)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 601
wavelengths_um = np.linspace(14.2, 15.2, wavelength_points)
polarizations = ("TE", "TM")
spectrum_markers = {
    "TE": (14.350, 14.408),
    "TM": (14.910, 15.030),
}
reference_points = (
    ("TE emissivity peak", "TE", "emissivity_same_channel", 14.350, 0.99),
    ("TE absorption peak", "TE", "A", 14.408, 0.99),
    ("TM emissivity peak", "TM", "emissivity_same_channel", 14.910, 0.96),
    ("TM absorption peak", "TM", "A", 15.030, 0.96),
)

plot_path = project_root / "images" / "si_nanopore_graphene_inas_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"B={magnetic_field_t:g} T, d={period_um:g} um, f={hole_fill_ratio:g}, "
        f"{graphene_model}: Ef={graphene_fermi_ev:g} eV."
    )

    with timed_step("solve Si nanopore/graphene/InAs spectrum"):
        spectrum = solve_spectrum(rcwa)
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
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    sim.AddLayer("Si_nanopore", Si_nanopore_height_um, "Si")
    sim.SetRegionCircle(
        "Si_nanopore",
        "Air",
        Center=(0.0, 0.0),
        Radius=0.5 * hole_diameter_um,
    )
    # Fig. 9 describes graphene coating on the InAs surface before forming the
    # Si circular-hole layer, so it is modeled as a continuous monolayer.
    sim.AddLayer("Graphene_sheet", graphene_height_um, "Graphene")
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al_reflector", Al_height_um, "Al")
    return sim


def solve_spectrum(rcwa: object) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=build_simulation,
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=spectrum_angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=spectrum_workers_per_angle,
    )


def validate_geometry() -> None:
    if not 0.0 < hole_fill_ratio < 1.0:
        raise ValueError("hole_fill_ratio must be between 0 and 1")
    if not 0.0 < hole_diameter_um < period_um:
        raise ValueError("hole_diameter_um must fit inside one period")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    print("Reference-point check against Fig. 2:")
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
        f"Si nanopore/graphene/InAs spectrum, orders={orders}, "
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

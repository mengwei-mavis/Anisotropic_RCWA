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


# Parameters from Zou, Wang, and Wu, "Strong nonreciprocal thermal
# graphene-based emitter under a 0.8 T magnetic field for TE polarization",
# Diamond & Related Materials 152 (2025) 112004. Target spectrum: Fig. 2.
period_um = 7.70
ZnSe_ridge_height_um = 0.80
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3
ZnSe_waveguide_height_um = 0.10
InAs_height_um = 1.55
Ag_mirror_height_um = 0.20
ZnSe_ridge_width_um = 1.30

ZnSe_epsilon = 5.73
magnetic_field_magnitude_t = 0.80
magnetic_field_t = -magnetic_field_magnitude_t
graphene_model = "GrapheneKubo"
graphene_fermi_ev = 0.10
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 0.5
graphene_parameters = {
    "fermi_energy_ev": graphene_fermi_ev,
    "temperature_k": graphene_temperature_k,
    "tau_ps": graphene_relaxation_time_ps,
    "thickness_nm": graphene_thickness_nm,
}
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
InAs_parameters = {
    "magnetic_field_t": magnetic_field_t,
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.8e17,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
}

theta_deg = 55.0
phi_deg = 65.0
orders = (30, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 501
wavelengths_um = np.linspace(15.0, 16.0, wavelength_points)
polarizations = ("TE",)
spectrum_markers = {"TE": (15.416, 15.542)}
reference_points = (
    ("absorption peak", "A", 15.416, 0.992),
    ("emissivity peak", "emissivity_same_channel", 15.542, 0.995),
)

plot_path = project_root / "images" / "graphene_znse_inas_te_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"beta={phi_deg:g} deg, |B|={magnetic_field_magnitude_t:g} T, "
        f"{graphene_model}: Ef={graphene_fermi_ev:g} eV, "
        f"tau={graphene_relaxation_time_ps:g} ps."
    )

    with timed_step("solve graphene/ZnSe/InAs TE spectrum"):
        spectrum = solve_spectrum(rcwa)
        summarize_fr(spectrum, polarizations, include_peak_values=True)
        report_reference_points(spectrum)

    with timed_step("plot spectrum"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("ZnSe", ZnSe_epsilon + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("ZnSe_grating", ZnSe_ridge_height_um, "Air")
    sim.SetRegionRectangle(
        "ZnSe_grating",
        "ZnSe",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ZnSe_ridge_width_um, 0.5 * period_um),
    )
    # Fig. 1 places graphene between the ZnSe grating and ZnSe waveguide.
    sim.AddLayer("Graphene_sheet", graphene_height_um, "Graphene")
    sim.AddLayer("ZnSe_waveguide", ZnSe_waveguide_height_um, "ZnSe")
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Ag_mirror", Ag_mirror_height_um, "Ag")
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
    if not 0.0 < ZnSe_ridge_width_um < period_um:
        raise ValueError("ZnSe_ridge_width_um must be positive and smaller than period_um")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print("Peak check against Fig. 2:")
    for label, field, paper_wavelength_um, paper_value in reference_points:
        idx = int(np.argmax(rows[field]))
        print(
            f"  {label}: {field} peak="
            f"{float(rows[field][idx]):.3f} at {float(rows['lambda_um'][idx]):.3f} um; "
            f"paper approx. {paper_value:.3f} at {paper_wavelength_um:.3f} um"
        )


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.2, 4.8), constrained_layout=True)
    plot_fr_axes(np.asarray([ax]), spectrum, polarizations, markers=spectrum_markers)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_title(f"TE, theta={theta_deg:g} deg, beta={phi_deg:g} deg")
    fig.suptitle("Graphene/ZnSe/InAs nonreciprocal thermal spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

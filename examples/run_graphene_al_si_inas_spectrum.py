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


# Parameters from Wang and Wang, "A graphene-sandwiched Al/Si/InAs
# nonreciprocal emitter under transverse electric polarization adjusted by
# azimuth angle", J. Mater. Chem. C 13 (2025) 13224-13234.
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 8.82
Al_Si_ridge_1_width_um = 1.51
ridge_gap_um = 2.78
Al_Si_ridge_2_width_um = 2.48

graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3
Al_grating_height_um = 0.35
Si_grating_height_um = 1.67
InAs_height_um = 3.4
Al_mirror_height_um = 0.1

Si_refractive_index = 3.42
graphene_model = "GrapheneKubo"
graphene_fermi_ev = 0.3
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 1.0
graphene_parameters = {
    "fermi_energy_ev": graphene_fermi_ev,
    "temperature_k": graphene_temperature_k,
    "tau_ps": graphene_relaxation_time_ps,
    "thickness_nm": graphene_thickness_nm,
}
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

theta_deg = 20.0
phi_deg = 79.0
orders = (40, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelengths_um = np.linspace(17.5, 18.5, 701)
polarizations = ("TE",)
spectrum_markers = {"TE": (17.73, 18.265)}

plot_path = project_root / "images" / "graphene_al_si_inas_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"phi={phi_deg:g} deg, B={magnetic_field_t:g} T, "
        f"{graphene_model}: Ef={graphene_fermi_ev:g} eV, "
        f"T={graphene_temperature_k:g} K, tau={graphene_relaxation_time_ps:g} ps."
    )

    with timed_step("solve graphene/Al/Si/InAs spectrum"):
        spectrum = solve_spectrum(rcwa)
        summarize_fr(spectrum, polarizations, include_peak_values=True)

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
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    # Graphene is placed only on the top surfaces of the two grating ridges.
    sim.AddLayer("Graphene_grating", graphene_height_um, "Air")
    add_double_ridge_regions(sim, "Graphene_grating", "Graphene")

    sim.AddLayer("Al_grating", Al_grating_height_um, "Air")
    add_double_ridge_regions(sim, "Al_grating", "Al")

    sim.AddLayer("Si_grating", Si_grating_height_um, "Air")
    add_double_ridge_regions(sim, "Si_grating", "Si")

    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al_mirror", Al_mirror_height_um, "Al")
    return sim


def add_double_ridge_regions(sim: object, layer: str, material: str) -> None:
    for center_x, width_um in ridge_centers_and_widths():
        sim.SetRegionRectangle(
            layer,
            material,
            Center=(center_x, 0.0),
            Angle=0.0,
            Halfwidths=(0.5 * width_um, 0.5 * period_um),
        )


def ridge_centers_and_widths() -> tuple[tuple[float, float], tuple[float, float]]:
    remaining_gap = period_um - Al_Si_ridge_1_width_um - ridge_gap_um - Al_Si_ridge_2_width_um
    if remaining_gap <= 0.0:
        raise ValueError("ridge widths and gap exceed one period")

    left_edge = -0.5 * period_um
    ridge_1_center = left_edge + 0.5 * Al_Si_ridge_1_width_um
    ridge_2_center = (
        left_edge
        + Al_Si_ridge_1_width_um
        + ridge_gap_um
        + 0.5 * Al_Si_ridge_2_width_um
    )
    return (
        (ridge_1_center, Al_Si_ridge_1_width_um),
        (ridge_2_center, Al_Si_ridge_2_width_um),
    )


def validate_geometry() -> None:
    remaining_gap = period_um - Al_Si_ridge_1_width_um - ridge_gap_um - Al_Si_ridge_2_width_um
    if remaining_gap <= 0.0:
        raise ValueError("double-ridge geometry must fit inside one period")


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


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.2, 4.8), constrained_layout=True)
    plot_fr_axes(np.asarray([ax]), spectrum, polarizations, markers=spectrum_markers)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_title(f"TE, theta={theta_deg:g} deg, phi={phi_deg:g} deg")
    fig.suptitle("Graphene/Al/Si/InAs nonreciprocal spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

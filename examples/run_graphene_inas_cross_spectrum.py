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


# Parameters from Shi et al., "Graphene-tuned nonreciprocal thermal emitter
# under near-normal illumination", Int. J. Heat Mass Transfer 244 (2025) 126966.
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 8.5
Si_cross_width_um = 4.25
Si_edge_margin_um = 2.125
Si_height_um = 9.52
InAs_height_um = 8.57
Al_height_um = 1.0
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3

Si_refractive_index = 3.48
SiO2_refractive_index = 1.45
magnetic_field_t = 4.0
InAs_model = "InAsMagneto"
graphene_model = "GrapheneKubo"
graphene_fermi_ev = 1.0
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 0.5
graphene_coverage = "cross"
graphene_parameters = {
    "fermi_energy_ev": graphene_fermi_ev,
    "temperature_k": graphene_temperature_k,
    "tau_ps": graphene_relaxation_time_ps,
    "thickness_nm": graphene_thickness_nm,
}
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

theta_deg = 0.65
phi_deg = 0.0
orders = (5, 5)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelengths_um = np.linspace(11.43, 11.62, 1001)
polarizations = ("TE",)
spectrum_markers = {"TE": (11.45, 11.46, 11.53, 11.55)}
reference_points = (
    ("absorption peak 1", "A", 11.45, 0.99),
    ("emissivity peak 1", "emissivity_same_channel", 11.46, 0.99),
    ("emissivity peak 2", "emissivity_same_channel", 11.53, 0.99),
    ("absorption peak 2", "A", 11.55, 0.84),
)

plot_path = project_root / "images" / "graphene_inas_cross_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"B={magnetic_field_t:g} T, {InAs_model}, {graphene_model}: "
        f"Ef={graphene_fermi_ev:g} eV, T={graphene_temperature_k:g} K, "
        f"tau={graphene_relaxation_time_ps:g} ps, graphene={graphene_coverage}."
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
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("InAs", InAs_model, InAs_parameters)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    add_graphene_layer(sim)
    sim.AddLayer("Si_cross", Si_height_um, "Air")
    add_analytic_cross(sim, "Si_cross", "Si")
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al", Al_height_um, "Al")
    return sim


def validate_geometry() -> None:
    expected_margin = 0.5 * (period_um - Si_cross_width_um)
    if not np.isclose(Si_edge_margin_um, expected_margin):
        raise ValueError("Table-1 w2 must equal (d - w1) / 2 for the centered cross")


def add_graphene_layer(sim: object) -> None:
    if graphene_coverage == "cross":
        # Fig. 1 describes the silicon cross as graphene-coated. Model that as
        # a graphene film sharing the same in-plane footprint as the Si cross.
        sim.AddLayer("Graphene_coating", graphene_height_um, "Air")
        add_analytic_cross(sim, "Graphene_coating", "Graphene")
        return
    if graphene_coverage == "sheet":
        sim.AddLayer("Graphene_sheet", graphene_height_um, "Graphene")
        return
    raise ValueError("graphene_coverage must be 'cross' or 'sheet'")


def add_analytic_cross(sim: object, layer: str, material: str) -> None:
    half_period = 0.5 * period_um
    half_width = 0.5 * Si_cross_width_um
    sim.SetRegionRectangle(
        layer,
        material,
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(half_width, half_period),
    )
    sim.SetRegionRectangle(
        layer,
        material,
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(half_period, half_width),
    )


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print("Reference-point check against Fig. 2:")
    for label, field, wavelength_um, paper_value in reference_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        value = float(rows[field][idx])
        print(
            f"  {label}: {field}({wavelength_um:.2f} um)="
            f"{value:.3f}; paper approx. {paper_value:.2f}"
        )


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 1, figsize=(8.2, 4.8), sharey=True, constrained_layout=True)
    plot_fr_axes(
        np.asarray([axes]),
        spectrum,
        polarizations,
        markers=spectrum_markers,
    )
    axes.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(
        f"Graphene/Si-cross/InAs spectrum, orders={orders}, "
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

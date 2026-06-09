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
# Target spectrum: Fig. 2, TE polarization, theta = 0.65 deg, phi = 0 deg.
#
# Solver-space convention for this reproduction:
# - Air is the incident superstrate at z < 0. Do not replace it with Vacuum.
# - Finite layers start at z = 0 and are stacked in AddLayer order toward +z.
# - The substrate begins after the last finite layer; here the Al reflector is
#   modeled explicitly and backed by Air, with no extra SiO2 support layer.
# - theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
# - InAsMagneto in this backend uses y-directed magnetization for positive B;
#   this script does not rotate or remap the magneto-optic tensor.
# - The graphene tuning layer is a continuous monolayer between the Si cross
#   array and InAs, not a cross-footprint coating of the Si grating.
period_um = 8.50
Si_cross_arm_length_um = period_um
Si_cross_arm_width_um = 4.25
Si_height_um = 9.52
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3
InAs_height_um = 8.57
Al_reflector_height_um = 1.00

Si_refractive_index = 3.48
magnetic_field_t = 4.0
graphene_model = "GrapheneKubo"
graphene_fermi_ev = 1.0
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 0.5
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

wavelength_points = 401
wavelengths_um = np.linspace(11.43, 11.62, wavelength_points)
polarizations = ("TE",)
spectrum_markers = {"TE": (11.45, 11.46, 11.53, 11.55)}
reference_points = (
    ("absorption peak 1", "A", 11.45, 0.99),
    ("emissivity peak 1", "emissivity_same_channel", 11.46, 0.99),
    ("emissivity peak 2", "emissivity_same_channel", 11.53, 0.99),
    ("absorption peak 2", "A", 11.55, 0.84),
)

plot_path = project_root / "images" / "shi_2025_graphene_tuned_nonreciprocal_emitter.png"
show_plot = False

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
    print(
        "Stack: Air incident side -> Si cross grating -> continuous graphene "
        "sheet -> InAs -> Al reflector -> Air backing."
    )

    with timed_step("solve Shi 2025 graphene/Si-cross/InAs/Al spectrum"):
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
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("Si_cross_grating", Si_height_um, "Air")
    sim.SetRegionCross(
        "Si_cross_grating",
        "Si",
        Center=(0.0, 0.0),
        Angle=0.0,
        ArmLength=Si_cross_arm_length_um,
        ArmWidth=Si_cross_arm_width_um,
    )
    sim.AddLayer("Graphene_sheet", graphene_height_um, "Graphene")
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al_reflector", Al_reflector_height_um, "Al")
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
    if not 0.0 < Si_cross_arm_width_um <= Si_cross_arm_length_um:
        raise ValueError("Si cross arm width must be positive and no larger than arm length")
    if Si_cross_arm_length_um > period_um:
        raise ValueError("Si cross arm length must fit inside one unit cell")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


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


def report_peak_summary(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print("Calculated TE peak wavelengths:")
    for field, label in (
        ("A", "absorption"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        idx = int(np.argmax(rows[field]))
        print(
            f"  {label}: lambda={float(rows['lambda_um'][idx]):.6f} um, "
            f"{field}={float(rows[field][idx]):.3f}"
        )


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.2, 4.8), constrained_layout=True)
    plot_fr_axes(np.asarray([ax]), spectrum, polarizations, markers=spectrum_markers)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_title(f"TE, theta={theta_deg:g} deg, phi={phi_deg:g} deg")
    fig.suptitle("Shi 2025 graphene/Si-cross/InAs/Al nonreciprocal spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

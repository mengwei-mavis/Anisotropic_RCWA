from __future__ import annotations

import math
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


# User-defined WSM/Ge/Ag grating:
#
#   Air superstrate
#   |__ sliced Ge horizontal cylinder, axis along y
#   |__ sliced WSM half-hollow/cup profile
#   |__ 0.5 um Ag reflector
#   Air substrate
#
# The model is invariant along y. The x period is intentionally tied to the
# shell maximum x width. shell_horizontal_thickness_um moves the outer
# shell/period boundary; the cylinder stays fixed.
cylinder_diameter_um = 1.40
shell_horizontal_thickness_um = 0.1
shell_vertical_thickness_um = 2.14
Ag_height_um = 0.50
shell_outer_width_um = cylinder_diameter_um + 2.0 * shell_horizontal_thickness_um
period_x_um = shell_outer_width_um
period_y_um = 1.0

cylinder_material = "Ge"
shell_material = "WSM"
reflector_material = "Ag"
background_material = "Air"

profile_slices = 56
min_feature_width_um = 1.0e-6

Ge_refractive_index = 4.0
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

theta_deg = 55.0
phi_deg = 0.0
orders = (11, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 301
wavelengths_um = np.linspace(8.0, 14.0, wavelength_points)
polarizations = ("TM",)

plot_path = project_root / "images" / "wsm_ge_half_hollow_cylinder_ag_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    validate_geometry()
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"{cylinder_material}/{shell_material}/{reflector_material} spectrum: "
        f"theta=+/-{theta_deg:g} deg, "
        f"lambda={float(wavelengths_um.min()):g}-{float(wavelengths_um.max()):g} um, "
        f"period_x={period_x_um:g} um, cylinder diameter={cylinder_diameter_um:g} um, "
        f"shell horizontal/vertical thickness={shell_horizontal_thickness_um:g}/"
        f"{shell_vertical_thickness_um:g} um, "
        f"orders={orders}, slices={profile_slices}."
    )

    with asyrcwa.timed_step("solve forward/reverse spectrum"):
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
        report_peak_summary(spectrum)

    with asyrcwa.timed_step("plot spectrum"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_x_um, period_y_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", Ge_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    patterned_height_um = patterned_profile_height_um()
    slice_thickness_um = patterned_height_um / profile_slices
    for index in range(profile_slices):
        z_mid_um = (index + 0.5) * slice_thickness_um
        shell_width_um = shell_width_at(z_mid_um)
        cylinder_width_um = cylinder_width_at(z_mid_um)
        add_centered_rect_regions(
            sim,
            f"cylinder_shell_profile_{index:03d}",
            slice_thickness_um,
            background_material,
            (
                (shell_material, shell_width_um),
                (cylinder_material, cylinder_width_um),
            ),
        )

    sim.AddLayer("Ag_reflector", Ag_height_um, reflector_material)
    return sim


def add_centered_rect_regions(
    sim: object,
    layer_name: str,
    thickness_um: float,
    background_material: str,
    regions: tuple[tuple[str, float], ...],
) -> None:
    sim.AddLayer(layer_name, thickness_um, background_material)
    for material, width_um in regions:
        if width_um <= min_feature_width_um:
            continue
        sim.SetRegionRectangle(
            layer_name,
            material,
            Center=(0.0, 0.0),
            Angle=0.0,
            Halfwidths=(0.5 * width_um, 0.5 * period_y_um),
        )


def circle_chord_width(radius_um: float, z_from_top_um: float, height_um: float) -> float:
    center_z_um = 0.5 * height_um
    argument = radius_um**2 - (z_from_top_um - center_z_um) ** 2
    return 2.0 * math.sqrt(max(0.0, argument))


def cylinder_width_at(z_um: float) -> float:
    if not 0.0 <= z_um <= cylinder_diameter_um:
        return 0.0
    return circle_chord_width(
        0.5 * cylinder_diameter_um,
        z_um,
        cylinder_diameter_um,
    )


def shell_width_at(z_um: float) -> float:
    local_z_um = z_um - shell_top_z_um()
    if not 0.0 <= local_z_um <= shell_height_um():
        return 0.0
    radius_x_um = shell_outer_half_width_um()
    radius_z_um = shell_height_um()
    return 2.0 * radius_x_um * math.sqrt(max(0.0, 1.0 - (local_z_um / radius_z_um) ** 2))


def shell_outer_half_width_um() -> float:
    return 0.5 * cylinder_diameter_um + shell_horizontal_thickness_um


def shell_top_z_um() -> float:
    return 0.5 * cylinder_diameter_um


def shell_height_um() -> float:
    return 0.5 * cylinder_diameter_um + shell_vertical_thickness_um


def patterned_profile_height_um() -> float:
    return max(
        cylinder_diameter_um,
        shell_top_z_um() + shell_height_um(),
    )


def validate_geometry() -> None:
    if not 0.0 < cylinder_diameter_um < period_x_um:
        raise ValueError("cylinder_diameter_um must fit inside period_x_um")
    if not 0.0 < shell_horizontal_thickness_um:
        raise ValueError("shell_horizontal_thickness_um must be positive")
    if not 0.0 <= shell_vertical_thickness_um:
        raise ValueError("shell_vertical_thickness_um cannot be negative")
    if period_x_um != shell_outer_width_um:
        raise ValueError("period_x_um must equal shell_outer_width_um")
    if shell_outer_width_um <= cylinder_diameter_um:
        raise ValueError("shell_outer_width_um should be wider than the cylinder")
    if profile_slices < 4:
        raise ValueError("profile_slices must be at least 4")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")
    if Ag_height_um != 0.5:
        raise ValueError("this construction keeps the requested Ag thickness fixed at 0.5 um")


def report_peak_summary(spectrum: np.ndarray) -> None:
    for polarization in polarizations:
        rows = spectrum[spectrum["pol"] == polarization]
        print(f"Calculated {polarization} peak wavelengths:")
        for field, label in (
            ("A", "absorption"),
            ("emissivity_same_channel", "emissivity"),
            ("eta", "nonreciprocity"),
        ):
            idx = int(np.argmax(rows[field]))
            print(
                f"  {label}: lambda={float(rows['lambda_um'][idx]):.6f} um, "
                f"{field}={float(rows[field][idx]):.4f}"
            )


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.4, 4.8), constrained_layout=True)
    plot_fr_axes(np.asarray([ax]), spectrum, polarizations)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_title(f"TM, theta={theta_deg:g} deg")
    fig.suptitle("Ge cylinder in WSM half-hollow profile on Ag")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

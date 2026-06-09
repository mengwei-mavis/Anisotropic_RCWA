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
period_um = 7.7
Ge_outer_width_um = 6.16
Ge_inner_diameter_um = 3.08
Ge_height_um = 8.13
InAs_height_um = 5.44
Ag_height_um = 1.0
Ge_refractive_index = 4.0
SiO2_refractive_index = 1.45
magnetic_field_t = 0.8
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

theta_deg = 4.7
phi_deg = 0.0
orders = (8, 8)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelengths_um = np.linspace(17.25, 18.5, 521)
polarizations = ("TE", "TM")

plot_path = project_root / "images" / "ge_inas_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"B={magnetic_field_t:g} T."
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
        summarize_fr(spectrum, polarizations)

    with timed_step("plot"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", Ge_refractive_index**2 + 0.0j)
    sim.SetMaterial("Frame", 1.0 + 0.0j)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")
    sim.AddLayer("Ge_hollow", Ge_height_um, "Frame")
    sim.SetRegionRectangle(
        "Ge_hollow",
        "Ge",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Ge_outer_width_um, 0.5 * Ge_outer_width_um),
    )
    sim.SetRegionCircle("Ge_hollow", "Air", Center=(0.0, 0.0), Radius=0.5 * Ge_inner_diameter_um)
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Ag", Ag_height_um, "Ag")
    return sim


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), sharey=True, constrained_layout=True)
    plot_fr_axes(axes, spectrum, polarizations)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(
        f"Ge/InAs nonreciprocal spectrum, orders={orders}, "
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

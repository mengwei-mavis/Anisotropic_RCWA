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


# Parameters from Wu et al., Optical Materials 120 (2021) 111476,
# "Strong dual-band nonreciprocal radiation based on a four-part periodic
# metal grating".
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 8.8
Al_strip_1_width_um = 1.76
Al_strip_gap_um = 3.168
Al_strip_2_width_um = 2.2
Al_grating_height_um = 0.55
InAs_height_um = 1.9
Al_mirror_height_um = 0.2

SiO2_refractive_index = 1.45
magnetic_fields_t = (0.0, 3.0)
Al_Drude_parameters = {
    "eps_inf": 1.0,
    "plasma_frequency_rad_s": 2.24e16,
    "damping_rate_rad_s": 1.24e14,
}
InAs_parameters = {
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.8e17,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
}

theta_deg = 25.0
phi_deg = 0.0
orders = (20, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelengths_um = np.linspace(12.5, 17, 651)
polarizations = ("TM",)
spectrum_markers = {"TM": (13.25, 15.858)}

plot_path = project_root / "images" / "al_inas_four_part_grating_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"B={magnetic_fields_t} T."
    )

    spectra: dict[float, np.ndarray] = {}
    for magnetic_field_t in magnetic_fields_t:
        with timed_step(f"solve spectrum, B={magnetic_field_t:g} T"):
            spectrum = solve_fr(
                rcwa=rcwa,
                build_simulation=lambda module, b=magnetic_field_t: build_simulation(module, b),
                wavelengths_um=wavelengths_um,
                polarizations=polarizations,
                angles_deg=spectrum_angles_deg,
                phi_deg=phi_deg,
                workers_per_angle=spectrum_workers_per_angle,
            )
            summarize_fr(
                spectrum,
                polarizations,
                include_peak_values=True,
            )
            spectra[magnetic_field_t] = spectrum

    with timed_step("plot spectrum"):
        plot_spectrum(spectra)


def build_simulation(rcwa: object, magnetic_field_t: float = 3.0) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)
    sim.SetMaterialModel(
        "InAs",
        "InAsMagneto",
        {**InAs_parameters, "magnetic_field_t": magnetic_field_t},
    )

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    sim.AddLayer("Al_four_part_grating", Al_grating_height_um, "Air")
    for center_x, width in al_strip_centers_and_widths():
        sim.SetRegionRectangle(
            "Al_four_part_grating",
            "Al",
            Center=(center_x, 0.0),
            Angle=0.0,
            Halfwidths=(0.5 * width, 0.5 * period_um),
        )
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al", Al_mirror_height_um, "Al")
    return sim


def al_strip_centers_and_widths() -> tuple[tuple[float, float], tuple[float, float]]:
    air_gap_2 = period_um - Al_strip_1_width_um - Al_strip_gap_um - Al_strip_2_width_um
    if air_gap_2 <= 0.0:
        raise ValueError("four-part grating dimensions exceed one period")

    # Unit-cell order along x: Al(w1), air(d1), Al(w2), air(d - w1 - d1 - w2).
    left_edge = -0.5 * period_um
    strip_1_center = left_edge + 0.5 * Al_strip_1_width_um
    strip_2_center = (
        left_edge
        + Al_strip_1_width_um
        + Al_strip_gap_um
        + 0.5 * Al_strip_2_width_um
    )
    return (
        (strip_1_center, Al_strip_1_width_um),
        (strip_2_center, Al_strip_2_width_um),
    )


def plot_spectrum(spectra: dict[float, np.ndarray]) -> None:
    fig, axes = plt.subplots(
        len(magnetic_fields_t),
        1,
        figsize=(8.0, 7.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes)
    for ax, magnetic_field_t in zip(axes, magnetic_fields_t):
        plot_fr_axes(
            np.asarray([ax]),
            spectra[magnetic_field_t],
            polarizations,
            markers=spectrum_markers,
        )
        ax.set_title(f"B={magnetic_field_t:g} T, theta={theta_deg:g} deg")
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle("Al/InAs four-part grating nonreciprocal spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

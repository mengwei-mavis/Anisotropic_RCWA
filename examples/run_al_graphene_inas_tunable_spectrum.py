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


# Parameters from Wu et al., "Tunable nonreciprocal thermal emitter based on
# metal grating and graphene", Int. J. Thermal Sciences 172 (2022) 107316.
# Target spectrum: Fig. 2.
period_um = 8.0
Al_strip_width_um = 3.36
Al_grating_height_um = 0.55
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3
InAs_height_um = 2.1
Al_mirror_height_um = 0.2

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
Al_Drude_parameters = {
    "eps_inf": 1.0,
    "plasma_frequency_rad_s": 2.24e16,
    "damping_rate_rad_s": 1.24e14,
}
InAs_eps_inf = 12.37
InAs_carrier_density_cm3 = 7.8e17
InAs_effective_mass_ratio = 0.033
InAs_damping_rate_rad_s = 1.55e11
magnetic_fields_t = (0.0, 3.0)

theta_deg = 30.0
phi_deg = 0.0
orders = (60, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 451
wavelengths_um = np.linspace(14.4, 15.5, wavelength_points)
polarizations = ("TM",)
spectrum_markers = {
    0.0: {"TM": (14.845,)},
    3.0: {"TM": (14.845,)},
}
reference_points = {
    0.0: (("reciprocal check", "eta", 14.845, 0.0),),
    3.0: (("nonreciprocal peak", "eta", 14.845, 0.93),),
}

plot_path = project_root / "images" / "al_graphene_inas_tunable_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"{graphene_model}: Ef={graphene_fermi_ev:g} eV, "
        f"tau={graphene_relaxation_time_ps:g} ps."
    )

    spectra: dict[float, np.ndarray] = {}
    for magnetic_field_t in magnetic_fields_t:
        with timed_step(f"solve Al/graphene/InAs spectrum, B={magnetic_field_t:g} T"):
            spectrum = solve_spectrum(rcwa, magnetic_field_t)
            summarize_fr(spectrum, polarizations, include_peak_values=True)
            report_reference_points(spectrum, magnetic_field_t)
            spectra[magnetic_field_t] = spectrum

    with timed_step("plot spectrum"):
        plot_spectrum(spectra)


def build_simulation(rcwa: object, magnetic_field_t: float) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    InAs_parameters = {
        "magnetic_field_t": magnetic_field_t,
        "eps_inf": InAs_eps_inf,
        "carrier_density_cm3": InAs_carrier_density_cm3,
        "effective_mass_ratio": InAs_effective_mass_ratio,
        "damping_rate_rad_s": InAs_damping_rate_rad_s,
    }
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    sim.AddLayer("Al_grating", Al_grating_height_um, "Air")
    sim.SetRegionRectangle(
        "Al_grating",
        "Al",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Al_strip_width_um, 0.5 * period_um),
    )
    sim.AddLayer("Graphene_sheet", graphene_height_um, "Graphene")
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al_mirror", Al_mirror_height_um, "Al")
    return sim


def solve_spectrum(rcwa: object, magnetic_field_t: float) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=lambda rcwa_module: build_simulation(rcwa_module, magnetic_field_t),
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=spectrum_angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=spectrum_workers_per_angle,
    )


def validate_geometry() -> None:
    if not 0.0 < Al_strip_width_um < period_um:
        raise ValueError("Al_strip_width_um must be positive and smaller than period_um")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray, magnetic_field_t: float) -> None:
    rows = spectrum[spectrum["pol"] == "TM"]
    print(f"Reference-point check against Fig. 2, B={magnetic_field_t:g} T:")
    for label, field, wavelength_um, paper_value in reference_points[magnetic_field_t]:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        value = float(rows[field][idx])
        print(
            f"  {label}: {field}({wavelength_um:.3f} um)="
            f"{value:.3f}; paper approx. {paper_value:.2f}"
        )


def plot_spectrum(spectra: dict[float, np.ndarray]) -> None:
    fig, axes = plt.subplots(
        len(magnetic_fields_t),
        1,
        figsize=(8.4, 7.2),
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
            markers=spectrum_markers[magnetic_field_t],
        )
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
        ax.set_title(f"B={magnetic_field_t:g} T, TM, theta={theta_deg:g} deg")
    fig.suptitle("Al grating/graphene/InAs tunable nonreciprocal spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

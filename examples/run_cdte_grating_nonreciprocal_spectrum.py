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


# Parameters from Wang and Qi, "Omnidirectional infrared nonreciprocal
# absorbers based on CdTe gratings", Int. J. Heat Mass Transfer 135 (2019)
# 142-148. The target spectra are Fig. 6(a) for B=3 T and Fig. 7(a) for B=6 T.
period_um = 7.24
CdTe_ridge_width_um = 3.258
CdTe_grating_height_um = 4.0
CdTe_planar_height_um = 0.6
metal_reflector_height_um = 1.0

theta_deg = 45.0
phi_deg = 0.0
orders = (35, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

CdTe_eps_inf = 7.1
CdTe_effective_mass_ratio = 0.09
CdTe_carrier_density_cm3 = 3.0e17
CdTe_transverse_resonance_rad_s = 2.652e13
CdTe_collision_frequency_rad_s = 1.24e12
magnetic_fields_t = (3.0, 6.0)

wavelength_points = 251
wavelengths_um = np.linspace(18.0, 23.0, wavelength_points)
polarizations = ("TM",)
spectrum_markers = {
    3.0: {"TM": (18.3,)},
    6.0: {"TM": (18.1, 18.35)},
}
reference_points = {
    3.0: (("field-map wavelength", "eta", 18.3),),
    6.0: (("reverse peak", "emissivity_same_channel", 18.1), ("forward peak", "A", 18.35)),
}

plot_path = project_root / "images" / "cdte_grating_nonreciprocal_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"K={period_um:g} um, W={CdTe_ridge_width_um:g} um, "
        f"d1={CdTe_grating_height_um:g} um, d2={CdTe_planar_height_um:g} um."
    )

    spectra: dict[float, np.ndarray] = {}
    for magnetic_field_t in magnetic_fields_t:
        with timed_step(f"solve CdTe grating spectrum, B={magnetic_field_t:g} T"):
            spectrum = solve_spectrum(rcwa, magnetic_field_t)
            summarize_fr(spectrum, polarizations, include_peak_values=True)
            report_reference_points(spectrum, magnetic_field_t)
            spectra[magnetic_field_t] = spectrum

    with timed_step("plot spectrum"):
        plot_spectrum(spectra)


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


def build_simulation(rcwa: object, magnetic_field_t: float) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    CdTe_parameters = {
        "magnetic_field_t": magnetic_field_t,
        "eps_inf": CdTe_eps_inf,
        "carrier_density_cm3": CdTe_carrier_density_cm3,
        "effective_mass_ratio": CdTe_effective_mass_ratio,
        "transverse_resonance_rad_s": CdTe_transverse_resonance_rad_s,
        "damping_rate_rad_s": CdTe_collision_frequency_rad_s,
    }
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterialModel("CdTe", "CdTeLorentzDrude", CdTe_parameters)
    sim.SetMaterial("Metal", -1.0e10 + 0.0j)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Metal")

    sim.AddLayer("CdTe_grating", CdTe_grating_height_um, "Air")
    sim.SetRegionRectangle(
        "CdTe_grating",
        "CdTe",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * CdTe_ridge_width_um, period_um),
    )
    sim.AddLayer("CdTe_planar", CdTe_planar_height_um, "CdTe")
    sim.AddLayer("Metal_reflector", metal_reflector_height_um, "Metal")
    return sim


def validate_geometry() -> None:
    if not 0.0 < CdTe_ridge_width_um < period_um:
        raise ValueError("CdTe_ridge_width_um must be positive and smaller than period_um")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray, magnetic_field_t: float) -> None:
    rows = spectrum[spectrum["pol"] == "TM"]
    print(f"Reference-point check, B={magnetic_field_t:g} T:")
    for label, field, wavelength_um in reference_points[magnetic_field_t]:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        print(
            f"  {label}: {field}({wavelength_um:.2f} um)="
            f"{float(rows[field][idx]):.3f}"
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
        ax.set_title(f"B={magnetic_field_t:g} T, TM, theta={theta_deg:g} deg")
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(f"CdTe grating nonreciprocal spectrum, orders={orders}")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

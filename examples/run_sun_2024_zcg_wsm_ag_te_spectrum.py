from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np


import asyrcwa
from asyrcwa.spectrum import (
    solve_fr,
    summarize_fr,
)


# Parameters from Sun et al., "Large nonreciprocity of thermal radiation for
# transverse electric wave with extremely small incident angle", Optics and
# Laser Technology 170 (2024) 110308. Target spectrum: Fig. 2.
#
# Symbolic structure:
#
#   Air superstrate
#   |__ Ge zero-contrast grating ridge, period p, width w, height hg
#   |__ Ge waveguide slab, d1
#   |__ Weyl semimetal spacer, d2
#   |__ optically thick Ag reflector
#
# The paper writes the WSM tensor with xz gyrotropy:
# eps_xz = +j eps_a and eps_zx = -j eps_a. The repository WSM model uses this
# same xz convention.
period_um = 10.0
grating_width_um = 5.0
duty_cycle = grating_width_um / period_um
grating_height_um = 0.6
# Fig. 2 text/caption states d1 = 1.0 um. Later Fig. 8/Fig. 9 captions use
# d1 = 0.98 um for the same p, f, hg, d2 setting; d1 = 0.98 um reproduces the
# Fig. 2 peak positions and amplitudes in this RCWA convention.
ge_waveguide_height_um = 0.98
WSM_height_um = 0.3
Ag_reflector_height_um = 0.5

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

theta_deg = 1.0
phi_deg = 60.0
orders = (55, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 801
wavelengths_um = np.linspace(10.0, 12.0, wavelength_points)
polarizations = ("TE",)

reference_points = (
    ("paper eta peak", "eta", 10.42, 0.66),
    ("paper emission", "emissivity_same_channel", 10.50, 0.77),
    ("paper absorption", "A", 10.50, 0.18),
    ("paper eta at emission peak", "eta", 10.50, 0.59),
)
spectrum_markers_um = (10.42, 10.50, 11.10)

plot_path = project_root / "images" / "sun_2024_zcg_wsm_ag_te_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Sun 2024 ZCG/WSM/Ag Fig. 2: "
        f"orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"phi={phi_deg:g} deg, p={period_um:g} um, w={grating_width_um:g} um, "
        f"hg={grating_height_um:g} um, d1={ge_waveguide_height_um:g} um, "
        f"d2={WSM_height_um:g} um, Ag={Ag_reflector_height_um:g} um."
    )

    with asyrcwa.timed_step("solve Sun 2024 Fig. 2 TE spectrum"):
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
        report_peak_summary(spectrum)

    with asyrcwa.timed_step("plot Sun 2024 Fig. 2 TE spectrum"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", Ge_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")
    sim.AddGratingLayer(
        "Ge_zero_contrast_grating",
        grating_height_um,
        "Ge",
        "Air",
        duty_cycle,
        Period=period_um,
        PeriodY=period_um,
    )
    sim.AddLayer("Ge_waveguide", ge_waveguide_height_um, "Ge")
    sim.AddLayer("WSM_spacer", WSM_height_um, "WSM")
    sim.AddLayer("Ag_reflector", Ag_reflector_height_um, "Ag")
    return sim


def validate_geometry() -> None:
    if not 0.0 < grating_width_um < period_um:
        raise ValueError("grating_width_um must be positive and smaller than period_um")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print("Fig. 2 reference-point check:")
    for label, field, wavelength_um, paper_value in reference_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        row = rows[idx]
        print(
            f"  {label}: {field}({wavelength_um:.3f} um)="
            f"{float(row[field]):.4f}; paper approx. {paper_value:.4f}"
        )


def report_peak_summary(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print("Calculated peak summary:")
    for field, label in (
        ("A", "absorptivity"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        idx = int(np.argmax(rows[field]))
        print(
            f"  TE {label}: lambda={float(rows['lambda_um'][idx]):.4f} um, "
            f"{field}={float(rows[field][idx]):.4f}"
        )


def plot_spectrum(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    fig, ax = plt.subplots(1, 1, figsize=(7.0, 4.8), constrained_layout=True)
    ax.plot(rows["lambda_um"], rows["A"], color="#1f4aff", linewidth=2.0, label=r"$\alpha$")
    ax.plot(
        rows["lambda_um"],
        rows["emissivity_same_channel"],
        color="#e41a1c",
        linewidth=2.0,
        label=r"$e$",
    )
    ax.plot(
        rows["lambda_um"],
        rows["eta"],
        color="#25b51f",
        linewidth=1.6,
        linestyle=(0, (3, 3)),
        label=r"$\eta$",
    )
    for marker in spectrum_markers_um:
        ax.axvline(marker, color="#777777", linewidth=0.8, alpha=0.32)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_ylim(-0.03, 0.83)
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel(r"$\alpha, e, \eta$")
    ax.set_title(f"TE, theta={theta_deg:g} deg, phi={phi_deg:g} deg, WSM xz coupling")
    ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.75)
    ax.legend(loc="upper right", frameon=False)
    fig.suptitle("Sun et al. 2024 ZCG/WSM/Ag Fig. 2 spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

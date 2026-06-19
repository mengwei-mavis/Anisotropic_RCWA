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


# Parameters from Wu and Qing, "Tunable near-perfect nonreciprocal radiation
# with a Weyl semimetal and graphene", Phys. Chem. Chem. Phys. 25 (2023)
# 9586-9591. Target spectrum: Fig. 2, TM polarization, theta = 66 deg.
#
# The article prints the WSM tensor with xy off-diagonal entries. Per the
# current reproduction choice, the built-in WSM model is used as-is, i.e. with
# the repository's xz gyrotropy convention.
#
# Symbolic structure:
#
#   Air superstrate
#   |  ng grating strips, period d, width w = f*d, height h
#   |__ nd dielectric plane, height hd
#   |__ graphene sheet, hg
#   |__ Weyl semimetal, hw
#   |__ ns dielectric substrate
period_um = 2.96
duty_cycle = 0.61
grating_width_um = duty_cycle * period_um
grating_height_um = 5.6
dielectric_plane_height_um = 2.77
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3
WSM_height_um = 0.54

grating_refractive_index = 2.41
dielectric_plane_refractive_index = 1.64
substrate_refractive_index = 2.41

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

theta_deg = 66.0
phi_deg = 0.0
orders = (35, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 501
wavelengths_um = np.linspace(7.0, 9.0, wavelength_points)
polarizations = ("TM",)
spectrum_markers = {"TM": (8.0,)}
reference_points = (
    ("paper emissivity at 8 um", "emissivity_same_channel", 8.0, 0.9989),
    ("paper absorptivity upper bound at 8 um", "A", 8.0, 0.023),
    ("paper nonreciprocity lower bound at 8 um", "eta", 8.0, 0.976),
)

plot_path = project_root / "images" / "wu_2023_wsm_graphene_grating_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Wu 2023 WSM/graphene grating Fig. 2 trial: "
        f"orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"d={period_um:g} um, f={duty_cycle:g}, h={grating_height_um:g} um, "
        f"hd={dielectric_plane_height_um:g} um, hw={WSM_height_um:g} um."
    )

    with asyrcwa.timed_step("solve Wu 2023 Fig. 2 TM spectrum"):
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

    with asyrcwa.timed_step("plot Wu 2023 Fig. 2 TM spectrum"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("GratingDielectric", grating_refractive_index**2 + 0.0j)
    sim.SetMaterial("DielectricPlane", dielectric_plane_refractive_index**2 + 0.0j)
    sim.SetMaterial("Substrate", substrate_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Substrate")

    sim.AddGratingLayer(
        "Dielectric_grating",
        grating_height_um,
        "GratingDielectric",
        "Air",
        duty_cycle,
        Period=period_um,
    )
    sim.AddLayer("Dielectric_plane", dielectric_plane_height_um, "DielectricPlane")
    sim.AddLayer("Graphene_sheet", graphene_height_um, "Graphene")
    sim.AddLayer("WSM", WSM_height_um, "WSM")
    return sim


def validate_geometry() -> None:
    if not 0.0 < duty_cycle < 1.0:
        raise ValueError("duty_cycle must be between 0 and 1")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TM"]
    print("Reference-point check against Fig. 2 text:")
    for label, field, wavelength_um, paper_value in reference_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        value = float(rows[field][idx])
        print(
            f"  {label}: {field}({wavelength_um:.3f} um)="
            f"{value:.4f}; paper approx. {paper_value:.4f}"
        )


def report_peak_summary(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TM"]
    print("Calculated peak summary:")
    for field, label in (
        ("A", "absorptivity"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        idx = int(np.argmax(rows[field]))
        print(
            f"  TM {label}: lambda={float(rows['lambda_um'][idx]):.4f} um, "
            f"{field}={float(rows[field][idx]):.4f}"
        )


def plot_spectrum(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TM"]
    fig, ax = plt.subplots(1, 1, figsize=(7.4, 4.8), constrained_layout=True)
    ax.plot(rows["lambda_um"], rows["A"], color="#1f4aff", linewidth=2.0, label=r"$\alpha$")
    ax.plot(
        rows["lambda_um"],
        rows["emissivity_same_channel"],
        color="#e41a1c",
        linewidth=2.0,
        label=r"$e$",
    )
    ax.plot(rows["lambda_um"], rows["eta"], "s", color="#16a02c", markersize=2.2, label=r"$\eta$")
    for marker in spectrum_markers["TM"]:
        ax.axvline(marker, color="#777777", linewidth=0.8, alpha=0.35)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel(r"$\alpha, e, \eta$")
    ax.set_title(f"TM, theta={theta_deg:g} deg, WSM xz coupling")
    ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.75)
    ax.legend(loc="upper left", frameon=False)
    fig.suptitle("Wu and Qing 2023 WSM/graphene grating spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

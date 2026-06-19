from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np


import asyrcwa
from asyrcwa.spectrum import solve_fr, summarize_fr


# Parameters from Zou et al., "Wide-angle strong nonreciprocal thermal
# radiation with the embedded InAs grating", Optical Materials 167 (2025)
# 117277. Target spectrum: Fig. 3, B = 1 T, theta = 60 deg, TM polarization.
#
# Paper coordinates: periodic x, thickness y, strip/magnetic-field direction z.
# Solver mapping: paper x -> solver x, paper y -> solver z, paper z -> solver y.
# The built-in InAsMagneto model is y-magnetized in solver coordinates, matching
# the paper's z-directed magnetic field under this coordinate mapping.
#
# Fig. 1 shows the InAs strip protruding above the SiO2 buffer while embedding
# by h5 into it. The split strip representation below keeps the one-dimensional
# lamellar layers on the analytic AddGratingLayer path.
period_um = 7.24
InAs_strip_width_um = 2.00
InAs_grating_width_um = 3.20
InAs_strip_height_um = 0.40
SiO2_buffer_height_um = 0.40
InAs_grating_height_um = 0.60
InAs_slab_height_um = 0.40
strip_embedding_depth_um = 0.02
Al_reflector_height_um = 0.20

SiO2_refractive_index = 1.45
magnetic_field_t = 1.0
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

theta_deg = 60.0
phi_deg = 0.0
orders = (45, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 401
wavelengths_um = np.linspace(25.2, 26.0, wavelength_points)
polarizations = ("TM",)
spectrum_markers_um = (25.40, 25.82)
reference_points = (
    ("emissivity peak", 25.40, 0.082, 0.995, 0.913),
    ("absorptivity peak", 25.82, 0.997, 0.060, 0.937),
)

plot_path = project_root / "images" / "zou_2025_embedded_inas_grating_fig3.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Zou 2025 embedded InAs grating Fig. 3: "
        f"orders={orders}, workers={workers}, B={magnetic_field_t:g} T, "
        f"theta=+/-{theta_deg:g} deg, d={period_um:g} um, "
        f"w1={InAs_strip_width_um:g} um, w2={InAs_grating_width_um:g} um."
    )

    with asyrcwa.timed_step("solve Zou 2025 Fig. 3 TM spectrum"):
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

    with asyrcwa.timed_step("plot Zou 2025 Fig. 3 spectrum"):
        plot_spectrum(spectrum)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    sim.AddGratingLayer(
        "InAs_strip_air_part",
        InAs_strip_height_um - strip_embedding_depth_um,
        "InAs",
        "Air",
        InAs_strip_width_um / period_um,
        Period=period_um,
        PeriodY=period_um,
    )
    sim.AddGratingLayer(
        "InAs_strip_embedded_part",
        strip_embedding_depth_um,
        "InAs",
        "SiO2",
        InAs_strip_width_um / period_um,
        Period=period_um,
        PeriodY=period_um,
    )
    sim.AddLayer("SiO2_buffer", SiO2_buffer_height_um - strip_embedding_depth_um, "SiO2")
    sim.AddGratingLayer(
        "InAs_grating",
        InAs_grating_height_um,
        "InAs",
        "SiO2",
        InAs_grating_width_um / period_um,
        Period=period_um,
        PeriodY=period_um,
    )
    sim.AddLayer("InAs_slab", InAs_slab_height_um, "InAs")
    sim.AddLayer("Al_reflector", Al_reflector_height_um, "Al")
    return sim


def validate_geometry() -> None:
    if not 0.0 < InAs_strip_width_um < period_um:
        raise ValueError("InAs_strip_width_um must be positive and smaller than period_um")
    if not 0.0 < InAs_grating_width_um < period_um:
        raise ValueError("InAs_grating_width_um must be positive and smaller than period_um")
    if not 0.0 <= strip_embedding_depth_um < InAs_strip_height_um:
        raise ValueError("strip_embedding_depth_um must be smaller than InAs_strip_height_um")
    if not 0.0 <= strip_embedding_depth_um < SiO2_buffer_height_um:
        raise ValueError("strip_embedding_depth_um must be smaller than SiO2_buffer_height_um")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = te_or_tm_rows(spectrum)
    print("Fig. 3 paper checkpoints:")
    for label, wavelength_um, paper_a, paper_e, paper_eta in reference_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        row = rows[idx]
        print(
            f"  {label} at {wavelength_um:.2f} um: "
            f"A={float(row['A']):.3f} (paper {paper_a:.3f}), "
            f"e={float(row['emissivity_same_channel']):.3f} (paper {paper_e:.3f}), "
            f"eta={float(row['eta']):.3f} (paper {paper_eta:.3f})"
        )


def report_peak_summary(spectrum: np.ndarray) -> None:
    rows = te_or_tm_rows(spectrum)
    print("Calculated Fig. 3 peak summary:")
    for field, label in (
        ("A", "absorptivity"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        peak_indices = top_local_peak_indices(rows[field], count=3)
        values = ", ".join(
            f"{float(rows['lambda_um'][idx]):.4f} um ({float(rows[field][idx]):.3f})"
            for idx in peak_indices
        )
        print(f"  {label}: {values}")


def top_local_peak_indices(values: np.ndarray, *, count: int) -> list[int]:
    candidates = [
        index
        for index in range(1, len(values) - 1)
        if values[index] > values[index - 1] and values[index] > values[index + 1]
    ]
    if len(candidates) < count:
        candidates = list(np.argsort(values)[::-1])
    return sorted(candidates, key=lambda index: float(values[index]), reverse=True)[:count]


def plot_spectrum(spectrum: np.ndarray) -> None:
    rows = te_or_tm_rows(spectrum)
    fig, ax = plt.subplots(1, 1, figsize=(7.4, 5.0), constrained_layout=True)
    ax.plot(rows["lambda_um"], rows["A"], color="#2ca02c", linewidth=2.0, label=r"$\alpha$")
    ax.plot(
        rows["lambda_um"],
        rows["emissivity_same_channel"],
        color="#1f4aff",
        linewidth=2.0,
        label=r"$\epsilon$",
    )
    ax.plot(
        rows["lambda_um"],
        rows["eta"],
        color="#d62728",
        linewidth=1.8,
        linestyle="-.",
        label=r"$\eta$",
    )
    for wavelength_um in spectrum_markers_um:
        ax.axvline(wavelength_um, color="#777777", linewidth=0.8, alpha=0.35)
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel(r"$\alpha, \epsilon, \eta$")
    ax.set_title(f"Fig. 3: TM, B={magnetic_field_t:g} T, theta={theta_deg:g} deg")
    ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.80)
    ax.legend(frameon=False, loc="upper left")
    fig.suptitle("Zou et al. 2025 embedded InAs grating nonreciprocal spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def te_or_tm_rows(spectrum: np.ndarray) -> np.ndarray:
    rows = spectrum[spectrum["pol"] == "TM"]
    return rows[np.argsort(rows["lambda_um"])]


if __name__ == "__main__":
    main()

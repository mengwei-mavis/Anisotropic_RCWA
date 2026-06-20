from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np


import asyrcwa
from asyrcwa.spectrum import solve_fr, summarize_fr


# Parameters from Zhu and Wang, "Nonreciprocal photothermal effect of InSb
# square-hole cylinders in the mid-infrared region", Applied Physics A 132
# (2026) 447. Target spectrum: Fig. 3, TM polarization.
#
# Paper coordinates: array periods along x and z, stack thickness along y, and
# external magnetic field along z. Solver mapping: paper x -> solver x,
# paper z -> solver y, paper y -> solver z. With this mapping the paper's
# z-directed magnetic field is the solver's y-directed magnetization. The
# backend's positive Lorentz-Drude tensor sign maps to the paper's opposite
# incidence direction, so paper B=+3 T is represented by backend B=-3 T here.
#
# Baseline SHC-a structure from Table 1:
#   Air superstrate
#   InSb square-hole cylinder layer, height h, circular cylinder diameter D,
#     centered square air hole side length d
#   InSb substrate, thickness H
#   Air backing
period_um = 2.0
substrate_height_um = 2.5
cylinder_height_um = 1.5
cylinder_diameter_um = 1.4
square_hole_side_um = 0.3
cylinder_radius_um = 0.5 * cylinder_diameter_um

theta_deg = 18.0
phi_deg = 0.0
magnetic_field_t = 3.0
magnetic_field_backend_sign = -1.0

InSb_parameters = {
    "magnetic_field_t": magnetic_field_backend_sign * magnetic_field_t,
    "eps_inf": 15.68,
    "carrier_density_m3": 5.8e23,
    "effective_mass_ratio": 0.014,
    "transverse_resonance_rad_s": 3.376e13,
    "damping_rate_rad_s": 2.017e12,
}

orders = (5, 5)
sample_count = 129
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 301
wavelengths_um = np.linspace(5.0, 5.5, wavelength_points)
polarizations = ("TM",)

reference_points = (
    ("paper peak 1", 5.153, 0.954, 0.672, 0.282),
    ("paper peak 2", 5.430, None, None, 0.206),
)
reference_search_half_width_um = 0.018
spectrum_markers_um = (5.153, 5.430)

plot_path = project_root / "images" / "zhu_2026_insb_square_hole_cylinder_fig3.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class GeometryCase:
    key: str
    label: str
    line_style: str
    color: str


cases = (
    GeometryCase("SHC", "SHC-a square-hole cylinder", "-", "#174ea6"),
    GeometryCase("SC", "SC-a solid cylinder", "--", "#c5221f"),
    GeometryCase("CHC", "CHC-a equal-area circular-hole cylinder", "-.", "#188038"),
    GeometryCase("film", "same-thickness InSb film", ":", "#5f6368"),
)


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Zhu 2026 InSb square-hole cylinder Fig. 3: "
        f"orders={orders}, sample={sample_count}, workers={workers}, "
        f"B={magnetic_field_t:g} T, theta=+/-{theta_deg:g} deg, "
        f"P={period_um:g} um, H={substrate_height_um:g} um, "
        f"h={cylinder_height_um:g} um, D={cylinder_diameter_um:g} um, "
        f"d={square_hole_side_um:g} um."
    )

    solved: dict[GeometryCase, np.ndarray] = {}
    with asyrcwa.timed_step("solve Zhu 2026 Fig. 3 TM spectra"):
        for case in cases:
            print(f"Case {case.key}: {case.label}")
            spectrum = solve_fr(
                rcwa=rcwa,
                build_simulation=lambda backend, active_case=case: build_simulation(
                    backend,
                    active_case,
                ),
                wavelengths_um=wavelengths_um,
                polarizations=polarizations,
                angles_deg=spectrum_angles_deg,
                phi_deg=phi_deg,
                workers_per_angle=spectrum_workers_per_angle,
            )
            summarize_fr(spectrum, polarizations, include_peak_values=True)
            report_peak_summary(case, spectrum)
            if case.key == "SHC":
                report_reference_points(spectrum)
            solved[case] = spectrum

    with asyrcwa.timed_step("plot Zhu 2026 Fig. 3 spectra"):
        plot_spectra(solved)


def build_simulation(rcwa: object, case: GeometryCase) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterialModel("InSb", "InSbLorentzDrude", InSb_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    if case.key == "film":
        sim.AddLayer("InSb_same_thickness_film", cylinder_height_um + substrate_height_um, "InSb")
        return sim

    sim.AddLayer(f"{case.key}_cylinder", cylinder_height_um, "Air")
    sim.SetRegionCircle(
        f"{case.key}_cylinder",
        "InSb",
        Center=(0.0, 0.0),
        Radius=cylinder_radius_um,
    )
    if case.key == "SHC":
        sim.SetRegionRectangle(
            "SHC_cylinder",
            "Air",
            Center=(0.0, 0.0),
            Angle=0.0,
            Halfwidths=(0.5 * square_hole_side_um, 0.5 * square_hole_side_um),
        )
    elif case.key == "CHC":
        # The paper does not list a CHC hole diameter separately. This
        # comparison keeps the air-hole area equal to the square-hole area.
        equal_area_radius_um = square_hole_side_um / np.sqrt(np.pi)
        sim.SetRegionCircle(
            "CHC_cylinder",
            "Air",
            Center=(0.0, 0.0),
            Radius=equal_area_radius_um,
        )
    elif case.key != "SC":
        raise ValueError(f"unknown geometry case: {case.key}")

    sim.SetLayerSampleGrid(f"{case.key}_cylinder", sample_count, sample_count)
    sim.AddLayer("InSb_substrate", substrate_height_um, "InSb")
    return sim


def validate_geometry() -> None:
    if not 0.0 < cylinder_diameter_um < period_um:
        raise ValueError("cylinder_diameter_um must be positive and smaller than period_um")
    if not 0.0 < square_hole_side_um < cylinder_diameter_um:
        raise ValueError("square_hole_side_um must be positive and smaller than cylinder diameter")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")
    if sample_count < 4 * max(orders) + 1:
        raise ValueError("sample_count is too small for the retained harmonic orders")


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = tm_rows(spectrum)
    print("Fig. 3 SHC-a paper checkpoints:")
    for label, wavelength_um, paper_a, paper_e, paper_eta in reference_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        row = rows[idx]
        window = rows[
            np.abs(rows["lambda_um"] - wavelength_um) <= reference_search_half_width_um
        ]
        peak = window[int(np.argmax(window["eta"]))] if len(window) else row
        message = (
            f"  {label}: lambda={wavelength_um:.3f} um, "
            f"A={float(row['A']):.3f}, e={float(row['emissivity_same_channel']):.3f}, "
            f"eta={float(row['eta']):.3f}"
        )
        if paper_a is not None and paper_e is not None:
            message += f"; paper A/e/eta={paper_a:.3f}/{paper_e:.3f}/{paper_eta:.3f}"
        else:
            message += f"; paper eta={paper_eta:.3f}"
        print(message)
        print(
            f"    local eta peak: lambda={float(peak['lambda_um']):.4f} um, "
            f"A={float(peak['A']):.3f}, "
            f"e={float(peak['emissivity_same_channel']):.3f}, "
            f"eta={float(peak['eta']):.3f}"
        )


def report_peak_summary(case: GeometryCase, spectrum: np.ndarray) -> None:
    rows = tm_rows(spectrum)
    print(f"Calculated peaks for {case.key}:")
    for field, label in (
        ("A", "absorptivity"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        peaks = top_local_peak_indices(rows[field], count=3)
        values = ", ".join(
            f"{float(rows['lambda_um'][idx]):.4f} um ({float(rows[field][idx]):.3f})"
            for idx in peaks
        )
        print(f"  TM {label}: {values}")


def top_local_peak_indices(values: np.ndarray, *, count: int) -> list[int]:
    candidates = [
        index
        for index in range(1, len(values) - 1)
        if values[index] > values[index - 1] and values[index] > values[index + 1]
    ]
    if len(candidates) < count:
        candidates = list(np.argsort(values)[::-1])
    return sorted(candidates, key=lambda index: float(values[index]), reverse=True)[:count]


def plot_spectra(solved: dict[GeometryCase, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), constrained_layout=True)
    ax_rad, ax_eta = axes
    for case, spectrum in solved.items():
        rows = tm_rows(spectrum)
        ax_rad.plot(
            rows["lambda_um"],
            rows["A"],
            color=case.color,
            linewidth=1.9,
            linestyle=case.line_style,
            label=f"{case.key} alpha",
        )
        ax_rad.plot(
            rows["lambda_um"],
            rows["emissivity_same_channel"],
            color=case.color,
            linewidth=1.35,
            linestyle=(0, (2, 2)),
            alpha=0.82,
            label=f"{case.key} e",
        )
        ax_eta.plot(
            rows["lambda_um"],
            rows["eta"],
            color=case.color,
            linewidth=1.9,
            linestyle=case.line_style,
            label=case.key,
        )

    for marker in spectrum_markers_um:
        ax_rad.axvline(marker, color="#777777", linewidth=0.8, alpha=0.30)
        ax_eta.axvline(marker, color="#777777", linewidth=0.8, alpha=0.30)

    ax_rad.set_title("Fig. 3(a): radiation performance")
    ax_rad.set_ylabel(r"$\alpha, e$")
    ax_rad.legend(frameon=False, fontsize=7.2, ncols=2, loc="lower right")
    ax_eta.set_title("Fig. 3(b): nonreciprocity")
    ax_eta.set_ylabel(r"$\eta = |\alpha-e|$")
    ax_eta.legend(frameon=False, fontsize=8.0, loc="upper right")
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Wavelength (um)")
        ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.78)
    fig.suptitle(
        f"Zhu and Wang 2026 InSb cylinder arrays, TM, B={magnetic_field_t:g} T, "
        f"theta={theta_deg:g} deg"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def tm_rows(spectrum: np.ndarray) -> np.ndarray:
    rows = spectrum[spectrum["pol"] == "TM"]
    return rows[np.argsort(rows["lambda_um"])]


if __name__ == "__main__":
    main()

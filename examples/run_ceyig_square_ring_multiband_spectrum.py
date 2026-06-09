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


# Parameters from Fang et al., "Near-infrared multi-band small-angle
# TE-polarization nonreciprocal thermal emitter", ICHMT 159 (2024) 108147.
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the last finite layer.
# theta is measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 1.2
inner_width_ratio = 0.3
outer_width_ratio = 0.7
inner_width_um = inner_width_ratio * period_um
outer_width_um = outer_width_ratio * period_um

Si_ring_height_um = 0.5
CeYIG_height_um = 0.65
Ag_height_um = 0.2

Si_refractive_index = 3.48
CeYIG_epsilon = 4.0
CeYIG_offdiagonal_b = 0.1
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

theta_deg = 4.0
phi_deg = 0.0
orders = (5, 5)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelengths_um = np.linspace(1.65, 1.79, 501)
polarizations = ("TE",)

target_absorption_peaks_um = (1.6688, 1.6943, 1.7280, 1.7762)
target_emission_peaks_um = (1.6593, 1.6922, 1.7405, 1.7778)
spectrum_markers = {
    "TE": target_absorption_peaks_um + target_emission_peaks_um,
}

plot_path = project_root / "images" / "ceyig_square_ring_multiband_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"Ce:YIG eps={CeYIG_epsilon:g}, b={CeYIG_offdiagonal_b:g}."
    )

    with timed_step("solve forward/reverse TE spectrum"):
        spectrum = solve_fr(
            rcwa=rcwa,
            build_simulation=build_simulation,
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
        print_detected_peaks(spectrum)
        print_reference_rows(spectrum)

    with timed_step("plot spectrum"):
        plot_spectrum(spectrum)


def ceyig_epsilon_tensor() -> np.ndarray:
    eps = np.zeros((3, 3), dtype=np.complex128)
    eps[0, 0] = CeYIG_epsilon
    eps[1, 1] = CeYIG_epsilon
    eps[2, 2] = CeYIG_epsilon
    eps[0, 2] = -1j * CeYIG_offdiagonal_b
    eps[2, 0] = 1j * CeYIG_offdiagonal_b
    return eps


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)
    sim.SetMaterial("CeYIG", ceyig_epsilon_tensor())
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Si")

    sim.AddLayer("Si_square_ring", Si_ring_height_um, "Air")
    sim.SetRegionRectangle(
        "Si_square_ring",
        "Si",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * outer_width_um, 0.5 * outer_width_um),
    )
    sim.SetRegionRectangle(
        "Si_square_ring",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * inner_width_um, 0.5 * inner_width_um),
    )
    sim.AddLayer("CeYIG", CeYIG_height_um, "CeYIG")
    sim.AddLayer("Ag", Ag_height_um, "Ag")
    return sim


def print_reference_rows(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print("Paper peak checkpoints:")
    for label, wavelengths in (
        ("A targets", target_absorption_peaks_um),
        ("e targets", target_emission_peaks_um),
    ):
        for target_um in wavelengths:
            row = rows[int(np.argmin(np.abs(rows["lambda_um"] - target_um)))]
            print(
                f"  {label} {target_um:.4f} um -> "
                f"grid {float(row['lambda_um']):.4f} um, "
                f"A={float(row['A']):.4f}, "
                f"e={float(row['emissivity_same_channel']):.4f}, "
                f"eta={float(row['eta']):.4f}"
            )


def print_detected_peaks(spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print("Detected local peaks:")
    for label, field in (
        ("A(+theta)", "A"),
        ("e(+theta)", "emissivity_same_channel"),
        ("|A-e|", "eta"),
    ):
        peaks = local_peak_indices(rows[field])
        text = ", ".join(
            f"{float(rows['lambda_um'][idx]):.4f} um ({float(rows[field][idx]):.3f})"
            for idx in peaks[:4]
        )
        print(f"  {label}: {text}")


def local_peak_indices(values: np.ndarray) -> list[int]:
    peaks = [
        idx
        for idx in range(1, len(values) - 1)
        if values[idx] > values[idx - 1] and values[idx] > values[idx + 1]
    ]
    return sorted(peaks, key=lambda idx: values[idx], reverse=True)


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8.4, 4.9), constrained_layout=True)
    plot_fr_axes(
        np.asarray([ax]),
        spectrum,
        polarizations,
        markers=spectrum_markers,
    )
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(
        f"Ce:YIG square-ring multi-band TE spectrum, orders={orders}, "
        f"theta={theta_deg:g} deg"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

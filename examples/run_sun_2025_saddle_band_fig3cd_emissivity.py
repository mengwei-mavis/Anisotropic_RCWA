from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step


# Parameters from Sun et al., "Full polarization and high coherence control of
# thermal emissions via saddle-band dispersion engineering", Nat. Commun. 16,
# 8393 (2025), Fig. 3c,d and Supplementary Information.
period_x_um = 3.040
period_y_um = 2.460
Ge_waveguide_width_um = 0.970
Ge_height_um = 0.800
Al2O3_buffer_height_um = 0.590
Au_mirror_height_um = 0.100
corrugation_depth_um = 0.160
corrugation_width_um = 0.660
delta_um = 0.280

# Supplementary Fig. 2 provides measured MIR n/k curves, but not a data table.
# These constants are read near the 5.15-5.40 um Fig. 3 window; the Ge room-
# temperature n is also consistent with Supplementary Fig. 3, n=4.16+0.000481T.
temperature_c = 20.0
Ge_refractive_index = 4.16 + 0.000481 * temperature_c
Ge_extinction_coefficient = 5.0e-4
Al2O3_refractive_index = 1.55
Al2O3_extinction_coefficient = 5.0e-4
Si_substrate_refractive_index = 3.42

Au_Drude_parameters = {
    "eps_inf": 1.0,
    "plasma_frequency_rad_s": 1.37e16,
    "damping_rate_rad_s": 4.08e13,
}

orders = (7, 7)
workers = 20

angle_points_per_half = 21
emission_angles_deg = {
    "LCP": np.linspace(-10.0, 0.0, angle_points_per_half),
    "RCP": np.linspace(0.0, 10.0, angle_points_per_half),
}
wavelength_points = 151
wavelengths_um = np.linspace(5.15, 5.50, wavelength_points)
polarizations = ("LCP", "RCP")

direction_phi_deg = {
    "x": 0.0,
    "y": 90.0,
}
reference_markers = {
    ("x", "LCP"): (("normal output", 0.0, 5.300),),
    ("x", "RCP"): (("normal output", 0.0, 5.300),),
    ("y", "LCP"): (("normal output", 0.0, 5.300), ("-5 deg output", -5.0, 5.234)),
    ("y", "RCP"): (("normal output", 0.0, 5.300), ("5 deg output", 5.0, 5.234)),
}

plot_path = project_root / "images" / "sun_2025_saddle_band_fig3cd_emissivity.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        "Sun 2025 Fig. 3c,d: "
        f"orders={orders}, analytic rectangular Fourier, workers={workers}, "
        f"delta={delta_um:g} um, L1={corrugation_depth_um:g} um, "
        f"L2={corrugation_width_um:g} um."
    )

    spectra: dict[str, dict[str, np.ndarray]] = {}
    for direction, phi_deg in direction_phi_deg.items():
        with timed_step(f"solve {direction}-direction LCP/RCP emissivity map"):
            spectra[direction] = solve_direction_spectrum(rcwa, phi_deg)
            report_direction_summary(direction, spectra[direction])

    with timed_step("plot Fig. 3c,d-style emissivity maps"):
        plot_maps(spectra)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_x_um, period_y_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial(
        "Ge",
        complex(Ge_refractive_index, Ge_extinction_coefficient) ** 2,
    )
    sim.SetMaterial(
        "Al2O3",
        complex(Al2O3_refractive_index, Al2O3_extinction_coefficient) ** 2,
    )
    sim.SetMaterialModel("Au", "Drude", Au_Drude_parameters)
    sim.SetMaterial("Si", complex(Si_substrate_refractive_index, 0.0) ** 2)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Si")

    sim.AddLayer("Ge_corrugated_waveguide", Ge_height_um, "Air")
    add_corrugated_ge_waveguide(sim)
    sim.AddLayer("Al2O3_buffer", Al2O3_buffer_height_um, "Al2O3")
    sim.AddLayer("Au_mirror", Au_mirror_height_um, "Au")
    return sim


def add_corrugated_ge_waveguide(sim: object) -> None:
    sim.SetRegionRectangle(
        "Ge_corrugated_waveguide",
        "Ge",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Ge_waveguide_width_um, 0.5 * period_y_um),
    )

    side_spacing_um = 0.5 * period_y_um - delta_um
    right_tooth_center = (
        0.5 * Ge_waveguide_width_um + 0.5 * corrugation_depth_um,
        -0.5 * side_spacing_um,
    )
    left_tooth_center = (
        -0.5 * Ge_waveguide_width_um - 0.5 * corrugation_depth_um,
        0.5 * side_spacing_um,
    )
    for center in (right_tooth_center, left_tooth_center):
        sim.SetRegionRectangle(
            "Ge_corrugated_waveguide",
            "Ge",
            Center=center,
            Angle=0.0,
            Halfwidths=(0.5 * corrugation_depth_um, 0.5 * corrugation_width_um),
        )


def solve_direction_spectrum(rcwa: object, phi_deg: float) -> dict[str, np.ndarray]:
    sim = build_simulation(rcwa)
    angles = np.concatenate([emission_angles_deg[polarization] for polarization in polarizations])
    angle_polarizations = [
        polarization
        for polarization in polarizations
        for _ in range(len(emission_angles_deg[polarization]))
    ]
    paired = sim.GetSpectrumForAnglePolarizationPairs(
        wavelengths_um,
        angles,
        angle_polarizations,
        Phi=phi_deg,
        Workers=workers,
    )
    return {
        polarization: paired[paired["pol"] == polarization]
        for polarization in polarizations
    }


def report_direction_summary(direction: str, spectrum: dict[str, np.ndarray]) -> None:
    print(f"{direction}-direction checkpoints:")
    for polarization in polarizations:
        check_angles = (-10.0, -5.0, 0.0) if polarization == "LCP" else (0.0, 5.0, 10.0)
        for angle_deg in check_angles:
            rows = spectrum[polarization][
                np.isclose(spectrum[polarization]["theta_deg"], angle_deg)
            ]
            if len(rows) == 0:
                continue
            peak = rows[int(np.argmax(rows["A"]))]
            print(
                f"  {polarization}, theta={angle_deg:g} deg: "
                f"peak {float(peak['lambda_um']):.4f} um, E={float(peak['A']):.3f}"
            )

    lcp = spectrum["LCP"][np.isclose(spectrum["LCP"]["theta_deg"], 0.0)]
    rcp = spectrum["RCP"][np.isclose(spectrum["RCP"]["theta_deg"], 0.0)]
    if len(lcp) and len(rcp):
        lcp_peak = lcp[int(np.argmax(lcp["A"]))]
        nearest_rcp = rcp[int(np.argmin(np.abs(rcp["lambda_um"] - lcp_peak["lambda_um"])))]
        ecd = (float(lcp_peak["A"]) - float(nearest_rcp["A"])) / (
            float(lcp_peak["A"]) + float(nearest_rcp["A"])
        )
        print(
            f"  normal-output ECD near LCP peak: lambda={float(lcp_peak['lambda_um']):.4f} um, "
            f"ECD={ecd:.3f}"
        )


def plot_maps(spectra: dict[str, dict[str, np.ndarray]]) -> None:
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9.8, 7.2),
        sharex=False,
        sharey=True,
        constrained_layout=True,
    )

    for row, direction in enumerate(("x", "y")):
        for col, polarization in enumerate(polarizations):
            ax = axes[row, col]
            angles = emission_angles_deg[polarization]
            image = emissivity_grid(spectra[direction][polarization], polarization)
            mesh = ax.pcolormesh(
                angles,
                wavelengths_um,
                image,
                shading="auto",
                cmap="Greys",
                vmin=0.0,
                vmax=1.0,
            )
            ax.set_title(f"Fig. 3{'c' if direction == 'x' else 'd'} {polarization}")
            ax.set_xlim(float(angles.min()), float(angles.max()))
            ax.set_ylim(float(wavelengths_um.min()), float(wavelengths_um.max()))
            ax.grid(False)
            for _, angle_deg, wavelength_um in reference_markers.get((direction, polarization), ()):
                ax.plot(angle_deg, wavelength_um, marker="o", markersize=3.5, color="#d62728")
                if direction == "y" and polarization == "LCP":
                    ax.axhline(wavelength_um, color="#d62728", linewidth=0.8, linestyle=":")
            ax.set_xlabel(f"Emission angle ({direction}) deg")
            if col == 0:
                ax.set_ylabel("Wavelength (um)")

    colorbar = fig.colorbar(mesh, ax=axes, shrink=0.88, pad=0.02)
    colorbar.set_label("Emissivity = 1 - R - T")
    fig.suptitle(
        "Sun et al. 2025 saddle-band chiral thermal emitter, "
        f"delta={delta_um:g} um, orders={orders}"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def emissivity_grid(spectrum: np.ndarray, polarization: str) -> np.ndarray:
    angles = emission_angles_deg[polarization]
    grid = np.empty((len(wavelengths_um), len(angles)))
    for ix, angle_deg in enumerate(angles):
        rows = spectrum[
            np.isclose(spectrum["theta_deg"], angle_deg)
            & (spectrum["pol"] == polarization)
        ]
        order = np.argsort(rows["lambda_um"])
        sorted_rows = rows[order]
        if len(sorted_rows) != len(wavelengths_um):
            raise RuntimeError(
                f"expected {len(wavelengths_um)} rows for {polarization} at "
                f"theta={angle_deg:g} deg, got {len(sorted_rows)}"
            )
        grid[:, ix] = sorted_rows["A"]
    return grid


def validate_geometry() -> None:
    if not 0.0 < Ge_waveguide_width_um < period_x_um:
        raise ValueError("Ge_waveguide_width_um must fit inside period_x_um")
    if not 0.0 < corrugation_depth_um < 0.5 * (period_x_um - Ge_waveguide_width_um):
        raise ValueError("corrugation_depth_um must fit in the lateral air gap")
    if not 0.0 < corrugation_width_um < period_y_um:
        raise ValueError("corrugation_width_um must be positive and smaller than period_y_um")
    if not 0.0 <= delta_um <= 0.5 * period_y_um:
        raise ValueError("delta_um must be between 0 and 0.5*period_y_um")
    if wavelength_points < 2 or angle_points_per_half < 2:
        raise ValueError("wavelength_points and angle_points_per_half must be at least 2")


if __name__ == "__main__":
    main()

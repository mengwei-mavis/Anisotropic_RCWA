"""Calculate Fig. 4 of Cortes-Lopez et al., Opt. Express 33, 46861 (2025).

DOI: 10.1364/OE.572915. Two identical stacks face a 20 nm vacuum gap:
vacuum / [P(15 nm) / (D(11 nm) / P(9 nm))^10]^10 / glass.
Uses sRCWA.ThermalSystem.transmission for the complete near-field thermal
exchange, including evanescent waves. Arrays use (frequency, wavevector)
order with pixel-center coordinates; omega=0 is excluded.
"""

from __future__ import annotations

import matplotlib
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sRCWA


speed_of_light_m_s = 299_792_458.0
omega0_rad_s = 1.0e14  # rad/s; k0 in the paper is FIXED at omega0/c.
plasma_frequency_rad_s = 2.0e14
damping_rate_rad_s = 0.01 * plasma_frequency_rad_s
k0_um_inv = omega0_rad_s / speed_of_light_m_s * 1.0e-6
dielectric_permittivity = 2.25
cell_count = 10
hmm_pair_count = 10
plasmonic_thickness_um = 0.015
dielectric_thickness_um = 0.011
hmm_plasmonic_thickness_um = 0.009
gap_thickness_um = 0.020

# Panel, kappa/k0 limits, omega/omega0 limits, matching the printed axes.
panel_ranges = (
    ("a", (0.0, 1000.0), (0.0, 2.0)),
    ("b", (0.0, 200.0), (0.5, 1.0)),
    ("c", (0.0, 200.0), (1.25, 1.75)),
)

omega_point_count = 601
kappa_point_count = 801
workers = 10

output_stem = "cortes_lopez_2025_hypercrystal_fig4"
data_dir = Path(__file__).resolve().parents[1] / "data"
plot_path = sRCWA.configPath("rcwa_images_dir") / f"{output_stem}.png"
figure_size = (10.8, 3.6)
figure_dpi = 240
save_csv = True
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(upper: bool = False) -> object:
    simulation = sRCWA.new(Lattice=1.0, Orders=(0, 0))
    simulation.setMaterial("Vacuum", 1.0)
    simulation.setMaterial("D", dielectric_permittivity)
    simulation.setMaterialModel("P", "Drude", {
        "eps_inf": 1.0,
        "wp_rad_s": plasma_frequency_rad_s,
        "gamma_rad_s": damping_rate_rad_s,
    })
    simulation.setSuperstrate("D" if upper else "Vacuum")
    simulation.setSubstrate("Vacuum" if upper else "D")
    cell = [("P", plasmonic_thickness_um)] + [
        ("D", dielectric_thickness_um), ("P", hmm_plasmonic_thickness_um)
    ] * hmm_pair_count
    layers = cell * cell_count
    # Isotropic layers: reversing their order gives the upper body's global +z model.
    for index, (material, thickness) in enumerate(reversed(layers) if upper else layers):
        simulation.addLayer(f"layer_{index}", thickness, material)
    return simulation


def pixel_centers(limits: tuple[float, float], count: int) -> np.ndarray:
    return limits[0] + (np.arange(count) + 0.5) * (limits[1] - limits[0]) / count


def solve_transmission() -> dict[str, np.ndarray]:
    system = sRCWA.ThermalSystem(
        Bodies=(build_simulation(upper=True), build_simulation(upper=False)),
        Gaps=(gap_thickness_um,),
    )
    data = {}
    for panel, k_limits, omega_limits in panel_ranges:
        omega = pixel_centers(omega_limits, omega_point_count)
        kappa = pixel_centers(k_limits, kappa_point_count)
        # Some user-selected grid sizes hit the light line exactly. Shift
        # those k samples by 1e-8 relatively and save the actual coordinates.
        matches = np.any(kappa[None, :] == omega[:, None], axis=0)
        kappa[matches] *= 1.0 + 1e-8
        result = system.transmission(
            Wavelengths=2.0 * np.pi / (k0_um_inv * omega),
            KParallel=np.column_stack((kappa * k0_um_inv, np.zeros_like(kappa))),
            Workers=workers,
        )
        data[f"{panel}_omega_over_omega0"] = omega
        data[f"{panel}_kappa_over_k0"] = kappa
        # API axes: gap profile, wavelength, wavevector, source, receiver.
        data[f"{panel}_tau_p"] = result.tm[0, :, :, 0, 1]
    return data


def plot_transmission(data: dict[str, np.ndarray]) -> None:
    figure, axes = plt.subplots(1, 3, figsize=figure_size, constrained_layout=True)
    for axis, (panel, k_limits, omega_limits) in zip(axes, panel_ranges):
        heatmap = axis.imshow(
            data[f"{panel}_tau_p"], origin="lower", aspect="auto",
            extent=(*k_limits, *omega_limits), cmap="inferno", vmin=0.0, vmax=1.0,
            interpolation="nearest",
        )
        axis.set_box_aspect(1)
        axis.set_xlabel(r"$\kappa/k_0$")
        axis.set_ylabel(r"$\omega/\omega_0$")
        axis.set_title(f"({panel})", loc="left")
    colorbar = figure.colorbar(heatmap, ax=axes, shrink=0.84, pad=0.02)
    colorbar.set_label(r"$\tau_p$")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    plt.show() if show_plot else plt.close(figure)


def save_data(data: dict[str, np.ndarray]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_dir / f"{output_stem}.npz", **data)
    if save_csv:
        for panel, _, _ in panel_ranges:
            omega, kappa = np.meshgrid(
                data[f"{panel}_omega_over_omega0"],
                data[f"{panel}_kappa_over_k0"],
                indexing="ij",
            )
            rows = np.column_stack((omega.ravel(), kappa.ravel(), data[f"{panel}_tau_p"].ravel()))
            np.savetxt(
                data_dir / f"{output_stem}_{panel}.csv", rows,
                delimiter=",", header="omega_over_omega0,kappa_over_k0,tau_p",
                comments="", fmt="%.12g",
            )


def main() -> dict[str, np.ndarray]:
    data = solve_transmission()
    save_data(data)
    plot_transmission(data)
    return data


if __name__ == "__main__":
    main()

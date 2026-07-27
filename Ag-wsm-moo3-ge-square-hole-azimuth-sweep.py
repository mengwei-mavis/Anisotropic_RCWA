"""Scan azimuth-resolved spectra for the Ge/MoO3/WSM/Ag structure."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np
import asyrcwa


project_root = Path(__file__).resolve().parent

period_um = 8.36
ge_hole_width_um = 3.31
ge_hole_layer_height_um = 3.33
moo3_height_um = 0.2
wsm_height_um = 0.48
ag_height_um = 0.5

wavelength_min_um = 15.5
wavelength_max_um = 18.3
wavelength_point_count = 1000
wavelengths_um = np.linspace(
    wavelength_min_um,
    wavelength_max_um,
    wavelength_point_count,
)
theta_deg = 8.0
phi_min_deg = 0
phi_max_deg = 360
phi_step_deg = 3
phis_deg = np.arange(
    phi_min_deg,
    phi_max_deg + phi_step_deg,
    phi_step_deg,
    dtype=float,
)
base_phis_deg = np.arange(0.0, 180.0, phi_step_deg, dtype=float)
polarizations = ("TE", "TM")
orders = (7, 7)
lattice_truncation = "Circular"
workers = 14
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8

wsm_parameters = {
    "node_separation_m_inv": 2.0e9,
    "node_separation_direction": (0.0, 1.0, 0.0),
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
ag_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
moo3_parameters = {
    "epsilon_inf": (4.0, 5.2, 2.4),
    "omega_to_cm_inv": (818.0, 545.0, 962.0),
    "omega_lo_cm_inv": (974.0, 851.0, 1010.0),
    "damping_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0.0,
}

output_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-azimuth-sweep-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-azimuth-sweep-tm.csv",
}
plot_path = (
    project_root / "images" / "Ag-wsm-moo3-ge-square-hole-azimuth-sweep.png"
)
checkpoint_path = (
    project_root / "data" / ".Ag-wsm-moo3-ge-square-hole-azimuth-sweep-checkpoint.npz"
)
figure_size = (16.0, 8.2)
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation=lattice_truncation,
    )
    sim.SetFourierOptions(
        Formulation=fourier_formulation,
        LanczosSmoothing=lanczos_smoothing,
        LanczosPower=lanczos_power,
        LanczosWidth=lanczos_width,
        Resolution=fourier_resolution,
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", 4.0**2 + 0.0j)
    sim.SetMaterialModel("MoO3", "PhononPolariton", moo3_parameters)
    sim.SetMaterialModel("WSM", "WSM", wsm_parameters)
    sim.SetMaterialModel("Ag", "Drude", ag_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")
    sim.AddLayer("Ge_square_hole", ge_hole_layer_height_um, "Ge")
    sim.SetRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_hole_width_um, 0.5 * ge_hole_width_um),
    )
    sim.AddLayer("MoO3", moo3_height_um, "MoO3")
    sim.AddLayer("WSM", wsm_height_um, "WSM")
    sim.AddLayer("Ag", ag_height_um, "Ag")
    return sim


def empty_scan() -> tuple[np.ndarray, np.ndarray]:
    values = np.full(
        (len(polarizations), len(phis_deg), 3, len(wavelengths_um)),
        np.nan,
        dtype=float,
    )
    completed = np.zeros(len(base_phis_deg), dtype=bool)
    return values, completed


def load_checkpoint() -> tuple[np.ndarray, np.ndarray]:
    if not checkpoint_path.exists():
        return empty_scan()
    with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
        saved_wavelengths = checkpoint["wavelengths_um"]
        saved_phis = checkpoint["phis_deg"]
        values = checkpoint["values"]
        completed = checkpoint["completed"]
    expected_shape = (
        len(polarizations),
        len(phis_deg),
        3,
        len(wavelengths_um),
    )
    if (
        values.shape != expected_shape
        or completed.shape != (len(base_phis_deg),)
        or not np.array_equal(saved_wavelengths, wavelengths_um)
        or not np.array_equal(saved_phis, phis_deg)
    ):
        raise RuntimeError("azimuth-sweep checkpoint does not match the configured scan")
    print(
        f"Resuming checkpoint with {int(np.count_nonzero(completed))}/"
        f"{len(base_phis_deg)} base azimuths complete.",
        flush=True,
    )
    return values, completed.astype(bool, copy=False)


def save_checkpoint(values: np.ndarray, completed: np.ndarray) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        checkpoint_path,
        wavelengths_um=wavelengths_um,
        phis_deg=phis_deg,
        values=values,
        completed=completed,
    )


def sorted_channel_rows(
    channels: np.ndarray,
    polarization: str,
    signed_theta_deg: float,
    phi_deg: float,
) -> np.ndarray:
    selected = channels[
        (channels["pol"] == polarization)
        & np.isclose(
            channels["theta_deg"], signed_theta_deg, rtol=0.0, atol=1.0e-10
        )
    ]
    selected = np.sort(selected, order="lambda_um")
    if (
        len(selected) != len(wavelengths_um)
        or not np.allclose(
            selected["lambda_um"], wavelengths_um, rtol=0.0, atol=1.0e-12
        )
        or not np.allclose(selected["phi_deg"], phi_deg, rtol=0.0, atol=1.0e-10)
    ):
        raise RuntimeError(
            f"incomplete channel data for {polarization}, "
            f"theta={signed_theta_deg:g} deg, phi={phi_deg:g} deg"
        )
    return selected


def assign_direction(
    values: np.ndarray,
    polarization_index: int,
    phi_index: int,
    absorption_rows: np.ndarray,
    emission_rows: np.ndarray,
) -> None:
    absorptivity = np.asarray(absorption_rows["absorptivity"], dtype=float)
    emissivity = np.asarray(emission_rows["emissivity"], dtype=float)
    if not np.all(np.isfinite(absorptivity)) or not np.all(np.isfinite(emissivity)):
        raise RuntimeError("azimuth spectrum contains non-finite values")
    values[polarization_index, phi_index, 0, :] = absorptivity
    values[polarization_index, phi_index, 1, :] = emissivity
    values[polarization_index, phi_index, 2, :] = np.abs(absorptivity - emissivity)


def solve_azimuth_sweep() -> np.ndarray:
    values, completed = load_checkpoint()
    pending_indices = np.flatnonzero(~completed)
    if len(pending_indices) > 0:
        simulation = build_simulation(asyrcwa)
        for sequence, base_index in enumerate(pending_indices, start=1):
            phi_deg = float(base_phis_deg[base_index])
            print(
                f"Azimuth {sequence}/{len(pending_indices)}: "
                f"phi={phi_deg:g} and {phi_deg + 180.0:g} deg.",
                flush=True,
            )
            _, channels = simulation.GetSpectrumAndDirectionalThermalChannelsForAngles(
                wavelengths_um,
                (+theta_deg, -theta_deg),
                polarizations,
                Phi=phi_deg,
                Workers=workers,
            )
            phi_index = int(round(phi_deg / phi_step_deg))
            opposite_index = int(round((phi_deg + 180.0) / phi_step_deg))
            for polarization_index, polarization in enumerate(polarizations):
                forward = sorted_channel_rows(
                    channels, polarization, +theta_deg, phi_deg
                )
                reverse = sorted_channel_rows(
                    channels, polarization, -theta_deg, phi_deg
                )
                assign_direction(
                    values,
                    polarization_index,
                    phi_index,
                    forward,
                    reverse,
                )
                assign_direction(
                    values,
                    polarization_index,
                    opposite_index,
                    reverse,
                    forward,
                )
            completed[base_index] = True
            if phi_deg == 0.0:
                values[:, -1, :, :] = values[:, 0, :, :]
            save_checkpoint(values, completed)
            print(
                f"Checkpoint: {int(np.count_nonzero(completed))}/"
                f"{len(base_phis_deg)} base azimuths complete.",
                flush=True,
            )
    values[:, -1, :, :] = values[:, 0, :, :]
    return values


def export_horizontal_tables(values: np.ndarray) -> None:
    phi_header = [str(int(phi_deg)) for phi_deg in phis_deg]
    header = [""] + phi_header + phi_header + phi_header
    for polarization_index, polarization in enumerate(polarizations):
        output_path = output_paths[polarization]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(header)
            for wavelength_index, wavelength_um in enumerate(wavelengths_um):
                row = [float(wavelength_um)]
                for quantity_index in range(3):
                    row.extend(
                        values[
                            polarization_index,
                            :,
                            quantity_index,
                            wavelength_index,
                        ].tolist()
                    )
                writer.writerow(row)
        print(f"Saved {output_path}.", flush=True)


def plot_azimuth_sweep(values: np.ndarray) -> None:
    figure, axes = plt.subplots(
        2,
        3,
        figsize=figure_size,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    quantities = (
        ("Absorptivity A", "magma"),
        ("Emissivity e", "magma"),
        ("Nonreciprocity |A-e|", "viridis"),
    )
    panel_labels = (("a", "b", "c"), ("d", "e", "f"))
    meshes: list[list[object]] = [[], []]
    for polarization_index, polarization in enumerate(polarizations):
        for quantity_index, (quantity_label, colormap) in enumerate(quantities):
            axis = axes[polarization_index, quantity_index]
            mesh = axis.pcolormesh(
                wavelengths_um,
                phis_deg,
                values[polarization_index, :, quantity_index, :],
                shading="auto",
                cmap=colormap,
                vmin=0.0,
                vmax=1.0,
                rasterized=True,
            )
            meshes[polarization_index].append(mesh)
            axis.set_title(
                f"({panel_labels[polarization_index][quantity_index]}) "
                f"{polarization} {quantity_label}"
            )
            axis.set_xlim(float(wavelengths_um[0]), float(wavelengths_um[-1]))
            axis.set_ylim(float(phis_deg[0]), float(phis_deg[-1]))
            axis.set_yticks(np.arange(0.0, 361.0, 60.0))
    for axis in axes[-1, :]:
        axis.set_xlabel("Wavelength (um)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Azimuth angle phi (deg)")
    for quantity_index, (quantity_label, _) in enumerate(quantities):
        figure.colorbar(
            meshes[0][quantity_index],
            ax=axes[:, quantity_index],
            label=quantity_label,
            pad=0.015,
        )
    figure.suptitle(
        "Ge square-hole / alpha-MoO3 / WSM / Ag azimuth-resolved spectra, "
        "theta=8 deg, twist=0 deg, orders=(7, 7)"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.", flush=True)
    plt.show() if show_plot else plt.close(figure)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.", flush=True)
    values = solve_azimuth_sweep()
    if not np.all(np.isfinite(values)):
        raise RuntimeError("azimuth sweep is incomplete")
    export_horizontal_tables(values)
    plot_azimuth_sweep(values)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return values


if __name__ == "__main__":
    main()

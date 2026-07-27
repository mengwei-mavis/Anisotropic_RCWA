"""Scan 0-89 degree spectra for the Ge/MoO3/WSM/Ag structure."""

from __future__ import annotations

import csv
from pathlib import Path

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
angle_min_deg = 0
angle_max_deg = 89
angle_step_deg = 1
angles_deg = np.arange(
    angle_min_deg,
    angle_max_deg + angle_step_deg,
    angle_step_deg,
    dtype=float,
)
polarizations = ("TE", "TM")
phi_deg = 0.0
orders = (7, 7)
lattice_truncation = "Circular"
workers = 14
angle_batch_size = 5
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
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-angle-sweep-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-angle-sweep-tm.csv",
}
checkpoint_path = (
    project_root / "data" / ".Ag-wsm-moo3-ge-square-hole-angle-sweep-checkpoint.npz"
)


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
        (len(polarizations), len(angles_deg), 3, len(wavelengths_um)),
        np.nan,
        dtype=float,
    )
    completed = np.zeros(len(angles_deg), dtype=bool)
    return values, completed


def load_checkpoint() -> tuple[np.ndarray, np.ndarray]:
    if not checkpoint_path.exists():
        return empty_scan()
    with np.load(checkpoint_path, allow_pickle=False) as checkpoint:
        saved_wavelengths = checkpoint["wavelengths_um"]
        saved_angles = checkpoint["angles_deg"]
        values = checkpoint["values"]
        completed = checkpoint["completed"]
    expected_shape = (
        len(polarizations),
        len(angles_deg),
        3,
        len(wavelengths_um),
    )
    if (
        values.shape != expected_shape
        or completed.shape != (len(angles_deg),)
        or not np.array_equal(saved_wavelengths, wavelengths_um)
        or not np.array_equal(saved_angles, angles_deg)
    ):
        raise RuntimeError("angle-sweep checkpoint does not match the configured scan")
    print(
        f"Resuming checkpoint with {int(np.count_nonzero(completed))}/"
        f"{len(angles_deg)} angles complete.",
        flush=True,
    )
    return values, completed.astype(bool, copy=False)


def save_checkpoint(values: np.ndarray, completed: np.ndarray) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        checkpoint_path,
        wavelengths_um=wavelengths_um,
        angles_deg=angles_deg,
        values=values,
        completed=completed,
    )


def signed_batch_angles(batch_angles_deg: np.ndarray) -> np.ndarray:
    signed = []
    for angle_deg in batch_angles_deg:
        signed.append(float(angle_deg))
        if angle_deg != 0.0:
            signed.append(float(-angle_deg))
    return np.asarray(signed, dtype=float)


def sorted_channel_rows(
    channels: np.ndarray,
    polarization: str,
    angle_deg: float,
) -> np.ndarray:
    selected = channels[
        (channels["pol"] == polarization)
        & np.isclose(channels["theta_deg"], angle_deg, rtol=0.0, atol=1.0e-10)
    ]
    selected = np.sort(selected, order="lambda_um")
    if len(selected) != len(wavelengths_um) or not np.allclose(
        selected["lambda_um"], wavelengths_um, rtol=0.0, atol=1.0e-12
    ):
        raise RuntimeError(
            f"incomplete channel data for {polarization}, theta={angle_deg:g} deg"
        )
    return selected


def solve_angle_sweep() -> np.ndarray:
    values, completed = load_checkpoint()
    pending_indices = np.flatnonzero(~completed)
    if len(pending_indices) == 0:
        return values

    simulation = build_simulation(asyrcwa)
    batch_count = int(np.ceil(len(pending_indices) / angle_batch_size))
    for batch_number, start in enumerate(
        range(0, len(pending_indices), angle_batch_size),
        start=1,
    ):
        batch_indices = pending_indices[start : start + angle_batch_size]
        batch_angles = angles_deg[batch_indices]
        signed_angles = signed_batch_angles(batch_angles)
        print(
            f"Batch {batch_number}/{batch_count}: theta="
            f"{batch_angles[0]:g}-{batch_angles[-1]:g} deg, "
            f"signed solves={len(signed_angles)}.",
            flush=True,
        )
        _, channels = simulation.GetSpectrumAndDirectionalThermalChannelsForAngles(
            wavelengths_um,
            signed_angles,
            polarizations,
            Phi=phi_deg,
            Workers=workers,
        )
        for angle_index, angle_deg in zip(batch_indices, batch_angles):
            for polarization_index, polarization in enumerate(polarizations):
                forward = sorted_channel_rows(channels, polarization, float(angle_deg))
                reverse = sorted_channel_rows(channels, polarization, float(-angle_deg))
                absorptivity = np.asarray(forward["absorptivity"], dtype=float)
                emissivity = np.asarray(reverse["emissivity"], dtype=float)
                if not np.all(np.isfinite(absorptivity)) or not np.all(
                    np.isfinite(emissivity)
                ):
                    raise RuntimeError(
                        f"non-finite spectrum for {polarization}, theta={angle_deg:g} deg"
                    )
                values[polarization_index, angle_index, 0, :] = absorptivity
                values[polarization_index, angle_index, 1, :] = emissivity
                values[polarization_index, angle_index, 2, :] = np.abs(
                    absorptivity - emissivity
                )
            completed[angle_index] = True
        save_checkpoint(values, completed)
        print(
            f"Checkpoint: {int(np.count_nonzero(completed))}/"
            f"{len(angles_deg)} angles complete.",
            flush=True,
        )
    return values


def export_horizontal_tables(values: np.ndarray) -> None:
    for polarization_index, polarization in enumerate(polarizations):
        output_path = output_paths[polarization]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        angle_header = [str(int(angle_deg)) for angle_deg in angles_deg]
        header = [""] + angle_header + angle_header + angle_header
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


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.", flush=True)
    values = solve_angle_sweep()
    if not np.all(np.isfinite(values)):
        raise RuntimeError("angle sweep is incomplete")
    export_horizontal_tables(values)
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return values


if __name__ == "__main__":
    main()

"""Evaluate a Ge square-hole/alpha-MoO3/WSM/Ag nonreciprocal spectrum."""

from __future__ import annotations

import csv
from pathlib import Path

project_root = Path(__file__).resolve().parent

import matplotlib
import numpy as np
import asyrcwa
from asyrcwa.spectrum import plot_fr_axes, solve_fr


# Air is the incident superstrate at z < 0. Finite layers start at z = 0
# and are stacked in AddLayer order toward +z.
period_um = 8.36
ge_hole_width_um = 3.31
ge_hole_layer_height_um = 3.33
moo3_height_um = 0.2
wsm_height_um = 0.48
ag_height_um = 0.5

theta_deg = 8
phi_deg = 0.0
polarizations = ("TE", "TM")
wavelengths_um = np.linspace(15.5, 18.3, 1501)
plot_wavelength_limits_um = {
    "TE": (15.5, 15.8),
    "TM": (15.7, 18.3),
}
angles_deg = (+theta_deg, -theta_deg)
orders = (7, 7)
lattice_truncation = "Circular"
workers = 14
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8
workers_per_angle = max(1, workers // len(angles_deg))

wsm_parameters = {
    "node_separation_m_inv": 2.0e9,
    "node_separation_direction": (0.0, -1.0, 0.0),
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

plot_path = project_root / "Ag-wsm-moo3-ge-square-hole.png"
spectrum_data_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-tm.csv",
}
figure_size = (12.0, 4.8)
figure_dpi = 240
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object) -> object:
    if not 0.0 < ge_hole_width_um < period_um:
        raise ValueError("ge_hole_width_um must be positive and smaller than period_um.")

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


def solve_spectrum() -> np.ndarray:
    return solve_fr(
        rcwa=asyrcwa,
        build_simulation=build_simulation,
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=workers_per_angle,
    )


def export_spectrum(spectrum: np.ndarray) -> None:
    expected_rows = len(wavelengths_um) * len(polarizations)
    if len(spectrum) != expected_rows or spectrum.dtype.names is None:
        raise RuntimeError("incomplete or invalid spectrum returned by backend")

    for polarization in polarizations:
        rows = np.sort(
            spectrum[spectrum["pol"] == polarization],
            order="lambda_um",
        )
        if len(rows) != len(wavelengths_um):
            raise RuntimeError(f"incomplete {polarization} spectrum returned by backend")

        data_path = spectrum_data_paths[polarization]
        data_path.parent.mkdir(parents=True, exist_ok=True)
        with data_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(spectrum.dtype.names)
            for row in rows:
                writer.writerow(row[name].item() for name in spectrum.dtype.names)
        print(f"Saved {data_path}.")


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figure_size,
        sharey=True,
        constrained_layout=True,
    )
    plot_fr_axes(axes, spectrum, polarizations)
    for ax, polarization in zip(axes, polarizations):
        ax.set_xlim(*plot_wavelength_limits_um[polarization])
    fig.suptitle(
        "Ge square-hole / alpha-MoO3 / WSM / Ag spectrum, "
        f"orders={orders}"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(fig)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    spectrum = solve_spectrum()
    export_spectrum(spectrum)
    plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

"""Evaluate a Ge square-hole/alpha-MoO3/WSM/Ag nonreciprocal spectrum."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA
from sRCWA.spectrum import plotFr, solveFr


# Air is the incident superstrate at z < 0. Finite layers start at z = 0
# and are stacked in addLayer order toward +z.
period_um = 8.32
ge_hole_width_um = 3.24
ge_hole_layer_height_um = 3.30
moo3_height_um = 0.2
wsm_height_um = 0.44
ag_height_um = 0.5

theta_deg = 8
phi_deg = 0.0
polarizations = ("TE", "TM")
wavelengths_um = np.linspace(15.3, 18.1, 1501)
plot_wavelength_limits_um = {
    "TE": (15.3, 15.9),
    "TM": (15.7, 18.3),
}
angles_deg = (+theta_deg, -theta_deg)
orders = (5, 5)
workers = 14
workers_per_angle = max(1, workers // len(angles_deg))

wsm_parameters = {
    "b_m_inv": 2.0e9,
    "direction": (0.0, 1.0, 0.0),
    "vf_m_s": 0.83e5,
    "xi": 3.0,
    "eps_b": 6.2,
    "T_K": 300.0,
    "g": 2.0,
    "tau_fs": 1000.0,
    "ef_ev": 0.15,
}
ag_parameters = {
    "eps_inf": 3.4,
    "wp_rad_s": 1.39e16,
    "gamma_rad_s": 2.7e13,
}
moo3_parameters = {
    "eps_inf": (4.0, 5.2, 2.4),
    "wt_cm_inv": (818.0, 545.0, 962.0),
    "wl_cm_inv": (974.0, 851.0, 1010.0),
    "gamma_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0.0,
}

plot_path = root / "nonreciprocal_case/images/Ag-wsm-moo3-ge-square-hole.png"
spectrum_data_paths = {
    "TE": root / "data/Ag-wsm-moo3-ge-square-hole-te.csv",
    "TM": root / "data/Ag-wsm-moo3-ge-square-hole-tm.csv",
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

    sim = rcwa.new(Lattice=(period_um, period_um), Orders=orders)
    sim.setMaterial("Air", 1.0 + 0.0j)
    sim.setMaterial("Ge", 4.0**2 + 0.0j)
    sim.setMaterialModel("MoO3", "PhononPolariton", moo3_parameters)
    sim.setMaterialModel("WSM", "WSM", wsm_parameters)
    sim.setMaterialModel("Ag", "Drude", ag_parameters)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")

    sim.addLayer("Ge_square_hole", ge_hole_layer_height_um, "Ge")
    sim.setRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_hole_width_um, 0.5 * ge_hole_width_um),
    )
    sim.addLayer("MoO3", moo3_height_um, "MoO3")
    sim.addLayer("WSM", wsm_height_um, "WSM")
    sim.addLayer("Ag", ag_height_um, "Ag")
    return sim


def solve_spectrum() -> np.ndarray:
    return solveFr(
        rcwa=sRCWA,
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
    plotFr(axes, spectrum, polarizations)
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
    print(f"Using sRCWA backend from {sRCWA.extDir()}.")
    spectrum = solve_spectrum()
    export_spectrum(spectrum)
    plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

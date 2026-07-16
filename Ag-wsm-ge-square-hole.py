from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

show_plot = False
if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import asyrcwa
from asyrcwa.spectrum import plot_fr_axes, solve_fr


project_root = Path(__file__).resolve().parent


# Air is the incident superstrate at z < 0. Finite layers start at z = 0
# and are stacked in AddLayer order toward +z.
period_um = 6.8
Ge_hole_width_um = 2.82
Ge_hole_layer_height_um = 7.62
MoO3_height_um = 0.32
WSM_height_um = 0.76
Ag_height_um = 0.5

wavelengths_um = np.linspace(15.5, 16.5, 1021)
theta_deg = 5
MoO3_twist_deg = 0.0
phi_deg = 0.0
orders = (5, 5)
workers = 10
polarizations = ("TE", "TM")
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))
spectrum_plot_path = project_root / "Ag-wsm-moo3-ge-square-hole.png"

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
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
MoO3_parameters = {
    "epsilon_inf": (4.0, 5.2, 2.4),
    "omega_to_cm_inv": (818.0, 545.0, 962.0),
    "omega_lo_cm_inv": (974.0, 851.0, 1010.0),
    "damping_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": MoO3_twist_deg,
}

def build_simulation(rcwa: object, harmonic_orders: tuple[int, int] = orders) -> object:
    if not 0.0 < Ge_hole_width_um < period_um:
        raise ValueError("Ge_hole_width_um must be positive and smaller than period_um.")

    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=harmonic_orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", 4.0**2 + 0.0j)
    sim.SetMaterialModel("MoO3", "PhononPolariton", MoO3_parameters)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("Ge_square_hole", Ge_hole_layer_height_um, "Ge")
    sim.SetRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Ge_hole_width_um, 0.5 * Ge_hole_width_um),
    )
    sim.AddLayer("MoO3", MoO3_height_um, "MoO3")
    sim.AddLayer("WSM", WSM_height_um, "WSM")
    sim.AddLayer("Ag", Ag_height_um, "Ag")
    return sim


def solve_spectrum(rcwa: object) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=lambda module: build_simulation(module, orders),
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=spectrum_angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=spectrum_workers_per_angle,
    )


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12.5, 4.8),
        sharey=True,
        constrained_layout=True,
    )
    plot_fr_axes(axes, spectrum, polarizations)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(
        "Ge square-hole / alpha-MoO3 / WSM / Ag spectrum, "
        f"orders={orders}, alpha-MoO3 twist={MoO3_twist_deg:g} deg"
    )
    spectrum_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(spectrum_plot_path, dpi=220)
    print(f"Spectrum saved to: {spectrum_plot_path}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def main() -> np.ndarray:
    spectrum = solve_spectrum(asyrcwa)
    plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

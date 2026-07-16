"""Evaluate a Ge-patch/Ge/WSM/Ag nonreciprocal spectrum.

This unpublished parameter study uses the same self-contained structure as the
paper-reproduction examples: explicit geometry, material, solver, and plotting
constants followed by build, plot, and main functions.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np
import asyrcwa
from asyrcwa.spectrum import (
    plot_fr_axes,
    solve_fr,
    summarize_fr,
)

# Solver-space convention for this structure: Air is the incident superstrate
# at z < 0. Finite layers start at z = 0 and are stacked in AddLayer order
# toward +z; the substrate begins after the last finite layer. theta is
# measured from +z, and phi is the in-plane azimuth from +x toward +y.
period_um = 6.63
ge_patch_width_um = 1.8
ge_patch_height_um = 4.72
ge_height_um = 3.93
wsm_height_um = 2.0
ag_height_um = 0.5

# Structure sketch in one period. The top finite layer is an Air layer with a
# centered Ge square patch; layers below are uniform in x-y.
#
# Top view (x-y), one period:
#
#        y
#        ^
#        |
#        +-------------------------+
#        |           Air           |
#        |      +-----------+      |
#        |      | Ge square |      |   Ge square width = 2.51 um
#        |      +-----------+      |
#        |                         |
#        +-------------------------+ --> x
#              period = 6.63 um
#
# X-Z section through the patch center; z grows in AddLayer order:
#
#        Air superstrate, z < 0
#        +-------------------------+  z = 0
#        | Air |    Ge patch  | Air |  h = 7.42 um
#        +-------------------------+
#        |           Ge            |  h = 3.83 um
#        +-------------------------+
#        |           WSM           |  h = 2.00 um
#        +-------------------------+
#        |           Ag            |  h = 0.50 um
#        +-------------------------+
#        Air substrate

theta_deg = 1
phi_deg = 0.0
polarizations = ("TE", "TM")
angles_deg = (+theta_deg, -theta_deg)
orders = (5, 5)
lattice_truncation = "Circular"
workers = 20
# Fourier convergence controls. "Default" preserves the original example result.
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8
workers_per_angle = max(1, workers // len(angles_deg))

wsm_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
# WSM material formula/unit audit, matching the source-image notation used by
# the built-in "WSM" model. All formula terms are evaluated in SI units:
#
#   rs     = e^2 / (4*pi*eps0*hbar*vF)                  -> dimensionless
#   Omega  = hbar*(omega + i/tau) / Ef                  -> dimensionless
#   f1     = eps0*rs*g*Ef/(6*hbar) * Omega*G1           -> S/m
#   f2     = i*eps0*rs*g*Ef/(6*pi*hbar)                 -> S/m
#   f3     = (1 + pi^2/3*(kB*T/Ef)^2) * 4/Omega         -> dimensionless
#   f4     = 8*Omega*integral(...)                      -> dimensionless
#   sigma  = f1 + f2*(f3 + f4)                          -> S/m
#   epsa   = b*e^2/(2*pi^2*hbar*eps0*omega)             -> dimensionless
#   epsd   = epsb + i*sigma/(omega*eps0)                -> dimensionless
#
# Critical unit conversions: fermi_energy_ev is converted to J inside the C++
# model, and tau_fs is converted to seconds by the Python binding. Passing Ef
# directly in eV or tau directly in fs into these formulas would break units.
ag_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

wavelengths_um = np.linspace(15, 16, 1001)

plot_path = project_root / "images" / "Ag-wsm-ge-gesquare.png"
figure_size = (12.0, 4.8)
figure_dpi = 240
show_plot = True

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
    sim.SetMaterialModel("WSM", "WSM", wsm_parameters)
    sim.SetMaterialModel("Ag", "Drude", ag_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("Ge_patch", ge_patch_height_um, "Air")
    sim.SetRegionRectangle(
        "Ge_patch",
        "Ge",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_patch_width_um, 0.5 * ge_patch_width_um),
    )
    sim.AddLayer("Ge", ge_height_um, "Ge")
    sim.AddLayer("WSM", wsm_height_um, "WSM")
    sim.AddLayer("Ag", ag_height_um, "Ag")
    return sim


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figure_size,
        sharey=True,
        constrained_layout=True,
    )
    plot_fr_axes(axes, spectrum, polarizations)
    for ax in axes:
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    fig.suptitle(f"WSM/Ag spectrum, orders={orders}")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(fig)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(f"Orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg.")
    with asyrcwa.timed_step("solve forward/reverse spectrum"):
        spectrum = solve_fr(
            rcwa=asyrcwa,
            build_simulation=build_simulation,
            wavelengths_um=wavelengths_um,
            polarizations=polarizations,
            angles_deg=angles_deg,
            phi_deg=phi_deg,
            workers_per_angle=workers_per_angle,
        )
        summarize_fr(spectrum, polarizations)
    with asyrcwa.timed_step("plot spectrum"):
        plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

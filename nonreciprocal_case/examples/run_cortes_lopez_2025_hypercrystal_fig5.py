"""Calculate Cortes-Lopez et al., Opt. Express 33 (2025) 46861, Fig. 5.

DOI: 10.1364/OE.572915. Local ThermalSystem.spectrum integrates the exact
multilayer transmission; spectralFlux supplies Eq. (3), including TE and TM.
S(omega) is per angular frequency, even though the plot uses omega/omega0.

Panel (a): fixed th=200 nm, tp=15 nm; vary f=wp/(wp+wd).
Panel (b): f=0.45; assume fixed th=200 nm, tp=th*(1-Fh)/Fh for Fh>0.
The main text does not specify which thickness is held fixed in panel (b).
Fh=0 uses the thick all-Drude reference of panel (a), with thickness N*215 nm;
Fh=1 is N*200 nm of resolved HMM, without an added Drude cap. The Fh=0
reference thickness is a convention, not a specified panel-(b) parameter.
"""

from __future__ import annotations

import matplotlib
import numpy as np

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA


speed_of_light_m_s = 299_792_458.0
omega0_rad_s = 1.0e14
plasma_frequency_rad_s = 2.0e14
damping_rate_rad_s = 0.01 * plasma_frequency_rad_s
dielectric_permittivity = 2.25
cell_count = 10
hmm_pair_count = 10
hmm_thickness_um = 0.200
plasmonic_thickness_um = 0.015
gap_thickness_um = 0.020
temperatures_K = (300.0, 280.0)

f_values = (0.0, 1.0, 0.1, 0.45, 0.8)
fh_values = (0.0, 1.0, 0.5, 0.7, 0.95)
omega_min = 0.01  # The static omega=0 endpoint is excluded.
omega_max = 2.0
omega_point_count = 401
omega_normalized = np.unique(np.concatenate((
    np.linspace(omega_min, omega_max, omega_point_count),
    np.linspace(1.32, 1.48, 161),  # Resolve the narrow surface-polariton peak.
)))
wavelengths_um = 2.0 * np.pi * speed_of_light_m_s * 1.0e6 / (omega0_rad_s * omega_normalized)

workers = 10
k_max_um_inv = 800.0
radial_order = 64
k_breaks_um_inv = (0.1, 0.3, 0.6, 1.0, 2.0, 4.0, 8.0, 16.0,
                   32.0, 64.0, 128.0, 256.0, 512.0)

plot_path = root / "nonreciprocal_case/images/cortes_lopez_2025_hypercrystal_fig5.png"
figure_size = (10.0, 4.0)
figure_dpi = 240
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(f: float, th: float, tp: float, upper: bool = False) -> object:
    simulation = sRCWA.new(Lattice=1.0, Orders=(0, 0))
    simulation.setMaterial("Glass", dielectric_permittivity)
    simulation.setMaterialModel("Drude", "Drude", {
        "eps_inf": 1.0,
        "wp_rad_s": plasma_frequency_rad_s,
        "gamma_rad_s": damping_rate_rad_s,
    })
    simulation.setSuperstrate("Glass" if upper else "Vacuum")
    simulation.setSubstrate("Vacuum" if upper else "Glass")
    cell = [("Drude", tp)] + [
        ("Glass", th * (1.0 - f) / hmm_pair_count),
        ("Drude", th * f / hmm_pair_count),
    ] * hmm_pair_count
    # Remove zero thicknesses and merge identical adjacent materials exactly.
    layers = []
    for material, thickness in cell * cell_count:
        if thickness == 0:
            continue
        if layers and layers[-1][0] == material:
            layers[-1] = (material, layers[-1][1] + thickness)
        else:
            layers.append((material, thickness))
    for index, (material, thickness) in enumerate(reversed(layers) if upper else layers):
        simulation.addLayer(f"layer_{index}", thickness, material)
    return simulation


def quadrature(wavelength_um: float) -> sRCWA.thermal.ThermalQuadrature:
    return sRCWA.thermal.ThermalQuadrature.radial(
        Wavelength=wavelength_um,
        KMax=k_max_um_inv,
        RadialOrder=radial_order,
        AzimuthPoints=1,  # These isotropic planar stacks are rotationally symmetric.
        Breaks=k_breaks_um_inv,
    )


def solve_spectrum(f: float, th: float, tp: float) -> np.ndarray:
    system = sRCWA.ThermalSystem(
        Bodies=(build_simulation(f, th, tp, upper=True),
                build_simulation(f, th, tp, upper=False)),
        Gaps=(gap_thickness_um,),
    )
    spectrum = system.spectrum(wavelengths_um, Quadrature=quadrature, Workers=workers)
    return spectrum.spectralFlux(Temperatures=temperatures_K)["net_per_rad_s"][:, 1]


def solve_panels() -> dict[str, np.ndarray]:
    panel_a = np.array([solve_spectrum(f, hmm_thickness_um, plasmonic_thickness_um)
                        for f in f_values])
    panel_b = []
    for fh in fh_values:
        if fh == 0:
            panel_b.append(panel_a[f_values.index(1.0)].copy())
        else:
            tp = hmm_thickness_um * (1.0 - fh) / fh
            panel_b.append(solve_spectrum(0.45, hmm_thickness_um, tp))
    return {
        "a_spectral_flux_W_s_m2": panel_a,
        "b_spectral_flux_W_s_m2": np.asarray(panel_b),
    }


def plot_spectra(data: dict[str, np.ndarray]) -> None:
    figure, axes = plt.subplots(1, 2, figsize=figure_size, constrained_layout=True)
    styles = (
        (("0.5", ":"), ("0.5", "--"), ("lime", "-"), ("blue", "-"), ("black", "-")),
        (("0.5", ":"), ("0.5", "--"), ("blue", ":"), ("blue", "--"), ("blue", "-")),
    )
    for axis, panel, fractions, symbol, lines in zip(axes, ("a", "b"), (f_values, fh_values),
                                                  ("f", "F_h"), styles):
        for fraction, flux, (color, linestyle) in zip(fractions, data[f"{panel}_spectral_flux_W_s_m2"], lines):
            axis.semilogy(omega_normalized, flux, color=color, linestyle=linestyle,
                          linewidth=1.3, label=rf"${symbol}={fraction:g}$")
        axis.set_xlim(0.0, omega_max)
        axis.set_ylim(1e-12 if panel == "a" else 1e-13, 1e-7)
        axis.set_xlabel(r"$\omega/\omega_0$")
        axis.set_ylabel(r"$S(\omega)$ [W s m$^{-2}$ rad$^{-1}$]")
        axis.set_title(f"({panel})", loc="left")
        axis.grid(True, which="major", color="0.8", linewidth=0.6)
        axis.legend(frameon=False, ncol=2, fontsize=8, loc="lower right")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    plt.show() if show_plot else plt.close(figure)


def main() -> dict[str, np.ndarray]:
    data = solve_panels()
    plot_spectra(data)
    return data


if __name__ == "__main__":
    main()

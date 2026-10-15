"""Calculate the 8-10 um spectrum of an InP block with four top bars."""

from __future__ import annotations

from pathlib import Path

import numpy as np

import sRCWA

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    plt = None


period_um = 4.0
base_height_um = 2.0
bar_length_um_value = 3.5
vertical_bar_length_um = 2.5
bar_width_um = 0.5
bar_height_um = 0.5

wavelengths_um = np.linspace(8.0, 10.0, 401)
orders = (5, 5)
workers = 14

inp_parameters = {
    "B_T": 5,
    "eps_inf": 9.61,
    "n_cm3": 1.0e18,
    "m_eff": 0.0681,
    "wt_rad_s": 5.7246e13,
    "gamma_rad_s": 2.3185e12,
}

output_png = Path("inp_four_bars_spectrum.png")
theta_deg = 30
phi_deg = 0.0
polarizations = ("TE", "TM")


def build_simulation(_rcwa: object = sRCWA) -> object:
    simulation = sRCWA.new(
        Lattice=(period_um, period_um),
        Orders=orders,
    )
    simulation.setMaterial("Air", 1.0 + 0.0j)
    simulation.setMaterialModel("InP", "LorentzDrude", inp_parameters)
    simulation.setSuperstrate("Air")
    simulation.setSubstrate("Air")

    simulation.addLayer("top_bars", bar_height_um, "Air")
    simulation.setRegionRectangle(
        "top_bars", "InP", Center=(0.25, -1.75), Angle=0.0,
        Halfwidths=(0.5 * bar_length_um_value, 0.5 * bar_width_um),
    )
    simulation.setRegionRectangle(
        "top_bars", "InP", Center=(-1.75, 0.0), Angle=90.0,
        Halfwidths=(0.5 * vertical_bar_length_um, 0.5 * bar_width_um),
    )
    simulation.setRegionRectangle(
        "top_bars", "InP", Center=(1.75, 0.0), Angle=90.0,
        Halfwidths=(0.5 * vertical_bar_length_um, 0.5 * bar_width_um),
    )
    simulation.setRegionRectangle(
        "top_bars", "InP", Center=(-0.25, 1.75), Angle=0.0,
        Halfwidths=(0.5 * bar_length_um_value, 0.5 * bar_width_um),
    )

    simulation.addLayer("base", base_height_um, "InP")
    simulation.setExcitationPlanewave((0.0, 0.0), sAmplitude=1.0 + 0.0j,
                                      pAmplitude=0.0 + 0.0j)
    return simulation


def main() -> None:
    if plt is None:
        raise RuntimeError("matplotlib is required to plot the spectra")

    rows = sRCWA.solveFr(
        rcwa=sRCWA,
        build_simulation=build_simulation,
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=(theta_deg, -theta_deg),
        phi_deg=phi_deg,
        workers_per_angle=workers,
    )
    figure, axes = plt.subplots(2, 1, figsize=(7.5, 6.0), sharex=True)
    sRCWA.plotFr(axes, rows, polarizations)
    axes[-1].set_xlabel("Wavelength (um)")
    figure.suptitle(
        f"InP four bars: absorption, emissivity and nonreciprocity "
        f"($\\theta=\\pm{theta_deg:g}^\\circ$)"
    )
    figure.tight_layout()
    figure.savefig(output_png, dpi=180)
    plt.close(figure)



if __name__ == "__main__":
    main()

"""Zheng et al., Fig. 2(c). Normal-incidence transmission of a LiNbO3 disk array."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

# Light enters from air and crosses the disk layer and film toward SiO2.
period_um = 0.600
disk_radius_um = 0.200
disk_height_um = 0.200
slab_height_um = 0.400

# TE at phi = 0 has its electric field along the extraordinary y axis.
theta_deg = 0.0
phi_deg = 0.0
polarizations = ("TE",)
frequency_hz = np.linspace(254e12, 264e12, 1001)
wavelengths_um = 299792458e6 / frequency_hz
orders = (7, 7)
workers = 4
li_order = "Auto"
disk_rectangles = 192

air_index = 1.0
substrate_index = 1.5
n_o = 2.2264
n_e = 2.1506
linbo3_epsilon = np.array(
    [
        [n_o**2, 0.0,    0.0],
        [0.0,    n_e**2, 0.0],
        [0.0,    0.0,    n_o**2],
    ],
    dtype=complex,
)

stem = "zheng_linbo3_fig2c_transmission"
data_path = root / f"data/{stem}.csv"
plot_path = root / f"isotropic_case/images/{stem}.png"
figure_size = (5.6, 4.3)
figure_dpi = 220
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object) -> object:
    sim = rcwa.new(
        Lattice=(period_um, period_um),
        Orders=orders,
    )
    sim.setMaterial("Air", air_index**2 + 0.0j)
    sim.setMaterial("SiO2", substrate_index**2 + 0.0j)
    sim.setMaterial("LiNbO3", linbo3_epsilon)
    sim.setSuperstrate("Air")
    sim.setSubstrate("SiO2")

    sim.addLayer("disks", disk_height_um, "Air")
    sim.setRegionCircle(
        "disks",
        "LiNbO3",
        Center=(0.0, 0.0),
        Radius=disk_radius_um,
        Rectangles=disk_rectangles,
    )
    sim.addLayer("film", slab_height_um, "LiNbO3")
    sim.setFourierConvergenceOptions(LiOrder=li_order)
    sim.setExcitationPlanewave((theta_deg, phi_deg))
    return sim


def plot_spectrum(spectrum: np.ndarray) -> None:
    t = spectrum["T"]
    fig, ax = plt.subplots(figsize=figure_size, constrained_layout=True)
    ax.plot(frequency_hz, t, color="#0072bd", lw=2)
    ax.set(xlabel="Frequency (Hz)", ylabel="Transmittance",
           xlim=(frequency_hz[0], frequency_hz[-1]), ylim=(0, 1))
    ax.ticklabel_format(axis="x", style="sci", scilimits=(14, 14), useMathText=True)
    ax.yaxis.set_major_formatter("{x:g}")
    ax.tick_params(direction="in", top=True, right=True, width=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)

    # Label distinct local minima in increasing frequency order.
    dips = 1 + np.flatnonzero((t[1:-1] < t[:-2]) & (t[1:-1] < t[2:]))
    for number, i in enumerate(np.sort(dips[np.argsort(t[dips])[:2]]), start=1):
        ax.annotate(f"R{number}", (frequency_hz[i], 0.2), xytext=(19, 0),
                    textcoords="offset points", va="center", fontsize=13)
        print(f"R{number}  {frequency_hz[i] / 1e12:.2f} THz  T={t[i]:.6g}")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    if show_plot:
        plt.show()
    plt.close(fig)


def main() -> np.ndarray:
    print(f"Using sRCWA backend from {sRCWA.extDir()}.")
    print(f"Orders={orders}, workers={workers}, theta={theta_deg:g} deg, phi={phi_deg:g} deg.")
    with sRCWA.timer("solve transmission spectrum"):
        sim = build_simulation(sRCWA)
        spectrum = sim.spectrum(wavelengths_um, polarizations, Workers=workers)

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        data_path,
        np.column_stack((frequency_hz, wavelengths_um, spectrum["T"])),
        delimiter=",",
        header="frequency_Hz,wavelength_um,transmittance",
        comments="",
        fmt=("%.0f", "%.12f", "%.12g"),
    )
    print(f"Saved {data_path}.")
    with sRCWA.timer("plot transmission spectrum"):
        plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

"""R/T/A spectrum for the isotropic photonic-crystal slab example.

This mirrors RCWA-python-codex/examples/isotropic_example/photonicCrystalSlab.py:
square lattice a=1, silicon epsilon=3.464^2, air circular holes r=0.2a,
slab thickness=0.5a, and air on both sides.  Only a figure is written.
"""

from __future__ import annotations


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sRCWA


output_dir = sRCWA.configPath("rcwa_isotropic_images_dir")
period = 1.0
slab_epsilon = 3.464**2
air_epsilon = 1.0
hole_radius = 0.20
slab_thickness = 0.50
frequency_min = 0.50
frequency_max = 0.55
points = 501
orders = (5, 5)
polarizations = ("TM", )


def build():
    simulation = sRCWA.new(
        Lattice=(period, period),
        Orders=orders,
    )
    simulation.setMaterial("air", air_epsilon + 0.0j)
    simulation.setMaterial("slab", slab_epsilon + 0.0j)
    simulation.setSuperstrate("air")
    simulation.setSubstrate("air")
    simulation.addLayer("slab", slab_thickness, "slab")
    simulation.setRegionCircle("slab", "air", Center=(0.0, 0.0), Radius=hole_radius)
    return simulation


def unit_cell():
    axis = np.linspace(-0.5 * period, 0.5 * period, 241)
    x, y = np.meshgrid(axis, axis)
    epsilon = np.where(x * x + y * y <= hole_radius**2, air_epsilon, slab_epsilon)
    return axis, epsilon


def main() -> None:
    normalized_frequency = np.linspace(frequency_min, frequency_max, points)
    rows = build().spectrum(period / normalized_frequency, polarizations, Workers=14)

    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), dpi=180, constrained_layout=True)
    axis, epsilon = unit_cell()
    image = axes[0].imshow(
        epsilon,
        origin="lower",
        extent=(-0.5, 0.5, -0.5, 0.5),
        cmap="viridis",
        aspect="equal",
    )
    axes[0].set_title("Photonic crystal slab unit cell")
    axes[0].set_xlabel("x / a")
    axes[0].set_ylabel("y / a")
    figure.colorbar(image, ax=axes[0], label="Re(epsilon)")

    colors = {"TE": "#2B8CBE", "TM": "#88419D"}
    for polarization in polarizations:
        selected = np.asarray(rows[rows["pol"] == polarization])
        selected = np.sort(selected, order="lambda_um")
        frequency = period / selected["lambda_um"]
        order = np.argsort(frequency)
        frequency = frequency[order]
        reflection = np.asarray(selected["R"][order], dtype=float)
        transmission = np.asarray(selected["T"][order], dtype=float)
        absorption = np.asarray(selected["A"][order], dtype=float)
        axes[1].plot(frequency, reflection, color=colors[polarization], linewidth=1.9, label=f"{polarization} R")
        axes[1].plot(frequency, transmission, color=colors[polarization], linewidth=1.3, linestyle="--", label=f"{polarization} T")
        axes[1].plot(frequency, absorption, color=colors[polarization], linewidth=1.1, linestyle=":", label=f"{polarization} A")

    axes[1].set_title("Reflection / transmission / absorption")
    axes[1].set_xlabel("Normalized frequency a / lambda")
    axes[1].set_ylabel("Normalized power")
    axes[1].set_ylim(-0.03, 1.05)
    axes[1].grid(True, alpha=0.28)
    axes[1].legend(loc="best", fontsize=8, ncol=2)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_dir / "photonic_crystal_slab_rta.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()

"""VPC1/VPC2: local 2-D Hz bands, PNG only."""

from math import sqrt
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from sRCWA import UnitCell2D

# Geometry in um; path coordinates are fractional reciprocal coordinates.
a, side, radius, index = .810, .566, .100, 3.7
resolution, order, points, num_bands = 768, 13, 40, 4
path = [(0, 0), (.5, 0), (2/3, 1/3), (0, 0)]
labels = [r"Γ", "M", "K", r"Γ"]


def main():
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    for row, (name, y, angle) in enumerate([("VPC1", a/sqrt(3), 180), ("VPC2", -a/sqrt(3), 0)]):
        cell = UnitCell2D(((a, 0), (a / 2, sqrt(3) * a / 2)), background=index**2, resolution=resolution)
        cell.addTriangle(side=side, corner_radius=radius, epsilon=1, center=(0, y), angle=angle)
        crystal = cell.pwem(orders=order)
        bands = crystal.bands(path, labels=labels, num_bands=num_bands,
                              points_per_segment=points, polarization="TE")
        cell.plot(ax=axes[row, 0], title=name, cmap="Blues", colorbar=False)
        bands.plot(ax=axes[row, 1], title=f"{name}: TE (Hz)", x_axis="segments",
                   frequency_unit="THz", length_unit="um", gap_after=1, ylim=(0, 140), color="black")
    output = root / "pwem_case/images/vpc1_vpc2_bands.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()

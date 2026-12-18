"""VPC1/VPC2: local 2-D TE (Hz) Berry curvature, PNG only."""

from math import sqrt
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from sRCWA import UnitCell2D

# Geometry in um; band=0 selects the lowest band. Paper TE corresponds to Hz.
a, side, radius, index = .810, .566, .100, 3.7
resolution, order, mesh, band = 768, 9, 40, 0


def main():
    results = []
    for y, angle in [(a/sqrt(3), 180), (-a/sqrt(3), 0)]:
        cell = UnitCell2D(((a, 0), (a / 2, sqrt(3) * a / 2)), background=index**2, resolution=resolution)
        cell.addTriangle(side=side, corner_radius=radius, epsilon=1, center=(0, y), angle=angle)
        crystal = cell.pwem(orders=order)
        results.append(crystal.berry(band=band, mesh=mesh, polarization="TE"))

    limit = max(abs(result.curvature).max() for result in results)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for ax, name, result in zip(axes, ["VPC1", "VPC2"], results):
        result.plot(ax=ax, clim=(-limit, limit), title=f"{name}: TE (Hz), band {band+1}",
                    points={"K": (2/3, 1/3), "K'": (1/3, 2/3)})
    output = root / "pwem_case/images/vpc1_vpc2_berry.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()

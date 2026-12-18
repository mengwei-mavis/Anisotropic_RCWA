"""Seed-free open-slab dispersion. Run from the repository with a built extension."""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA
from sRCWA.modes import metasurfaceBands


def square_hole(order):
    sim = sRCWA.new(Lattice=(1., 1.), Orders=(order, order))
    sim.setMaterial("film", 4.)
    sim.setMaterial("air", 1.)
    sim.addLayer("slab", .35, "film")
    sim.setRegionRectangle("slab", "air", Center=(0., 0.), Angle=0, Halfwidths=(.16, .16))
    return sim


def export(bands):
    data_path = root / "data/metasurface_bands.csv"
    search_path = root / "data/metasurface_bands_search.csv"
    plot_path = root / "isotropic_case/images/metasurface_bands.png"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    with data_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point", "kx_reduced", "ky_reduced", "branch", "frequency_THz",
                         "imag_k0_rad_per_um", "Q", "quality_status", "status", "residual",
                         "k0_error", "overlap", "search_status"])
        for i, j in zip(*np.nonzero(np.isfinite(bands.k0))):
            writer.writerow([i, *bands.bloch_vectors[i], j, bands.frequency_thz[i, j],
                             bands.k0[i, j].imag, bands.quality_factor[i, j],
                             bands.quality_status[i, j], bands.status[i, j], bands.residual[i, j],
                             bands.k0_error[i, j], bands.overlap[i, j], bands.search_status[i]])
    with search_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point", "kx_reduced", "ky_reduced", "roots", "candidates",
                         "contour_evaluations", "search_status", "max_decay_THz"])
        for i, point in enumerate(bands.bloch_vectors):
            writer.writerow([i, *point, bands.root_counts[i], bands.candidate_counts[i],
                             bands.contour_evaluations[i], bands.search_status[i], bands.max_decay_thz])

    fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    bands.plot(ax, show_unresolved=False, color="#94a3b8", linewidth=.8, zorder=1)
    x = np.broadcast_to(bands.distance[:, None], bands.k0.shape)
    finite = np.isfinite(bands.quality_factor)
    if finite.any():
        dots = ax.scatter(x[finite], bands.frequency_thz[finite], c=bands.quality_factor[finite],
                          norm=LogNorm(), cmap="viridis", s=20, zorder=3)
        fig.colorbar(dots, ax=ax, label="Total Q")
    for status, label, marker, color in (("guided", "Guided", "o", "#2563eb"),
                                         ("bic_candidate", "BIC candidate", "D", "#d94624"),
                                         ("unresolved_decay", "Unresolved decay", "x", "#991b1b")):
        mask = bands.quality_status == status
        if mask.any():
            ax.scatter(x[mask], bands.frequency_thz[mask], label=label, marker=marker,
                       color=color, s=22, zorder=4)
    for position in bands.distance[bands.search_status != "stable"]:
        ax.axvline(position, color="#dc2626", linestyle=":", linewidth=1.5)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False)
    ax.set_ylim(*bands.frequency_range_thz)
    ax.set_title("Open dielectric slab with square air holes")
    fig.savefig(plot_path, dpi=170)
    plt.close(fig)


def main():
    # Increase Orders and check convergence before interpreting absolute Q.
    bands = metasurfaceBands(square_hole(2), (160., 260.),
                             Path=[(0, 0), (.5, 0), (.5, .5), (0, 0)],
                             Labels=["Γ", "X", "M", "Γ"], PointsPerSegment=12)
    export(bands)
    print("Poles at each k:", bands.root_counts)
    print("Inspect these search points:", np.flatnonzero(bands.search_status != "stable"))


if __name__ == "__main__":
    main()

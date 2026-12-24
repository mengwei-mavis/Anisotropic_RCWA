"""Zheng et al., Fig. 2(a): folded guided bands of the bare LiNbO3 slab.

Section II A specifies SiO2 below the film. An air-clad comparison is
included because it agrees more closely with the plotted X and M points.
The plot shows the fundamental vertical orders. The CSV includes all
guided orders in the displayed frequency window, omitting cutoff points.
"""

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA


period_um = 0.6
thickness_um = 0.4
slab_index = 2.2264
max_frequency = 0.6  # a/lambda
stem = "zheng_linbo3_fig2a_bands"


def calculate_bands(substrate_index):
    # Higher shells have |k+G| a/(2*pi) >= 1.5 > n_slab * max_frequency.
    return sRCWA.guidedSlabBands(
        Period=period_um, Thickness=thickness_um, SlabIndex=slab_index,
        SuperstrateIndex=1.0, SubstrateIndex=substrate_index,
        Path=[(0, 0), (0.5, 0), (0.5, 0.5), (0, 0)],
        Labels=(r"$\Gamma$", "X", "M", r"$\Gamma$"),
        PointsPerSegment=120, Harmonics=1, Polarizations=("TE", "TM"),
    )


def plot_bands(ax, bands, substrate_index):
    # Fig. 2(a) gives each segment equal width, including the diagonal.
    x = np.arange(len(bands.bloch_vectors))
    light_line = np.linalg.norm(bands.bloch_vectors, axis=1) / substrate_index
    ax.fill_between(x, 0, light_line, color="#e7edf2", label="Below cladding light line")
    for vertex in bands.vertex_indices[1:-1]:
        ax.axvline(vertex, color="#85939f", ls=":", lw=1)

    # At Gamma, M1 propagates along x (Ey), M2 along y (Hx).
    for pol, name, mode, color in (
        ("TE", "M1", [1, 0, 0], "#1459b6"),
        ("TM", "M2", [0, 1, 0], "#c74912"),
    ):
        indices = bands.mode_indices[pol]
        freq = bands.normalized_frequency[pol]
        column = indices.tolist().index(mode)
        gamma = freq[0, column]
        lines = ax.plot(x, freq[:, indices[:, 2] == 0], color=color, lw=1.25)
        lines[0].set_label(fr"{pol}$_0$   {name} at $\Gamma$ = {gamma:.4f}")
        ax.plot(0, gamma, "o", color=color, clip_on=False, zorder=4)
        print(f"n_sub={substrate_index:g}  {name} ({pol})  a/lambda={gamma:.6f}  "
              f"{bands.frequency_thz[pol][0, column]:.4f} THz")

    ax.set(xlim=(x[0], x[-1]), ylim=(0, max_frequency))
    ax.set_xticks(bands.vertex_indices, bands.labels)
    ax.legend(loc="lower center", framealpha=1, edgecolor="none", fontsize=9)


def write_bands(writer, bands, substrate_index):
    for pol, freq in bands.normalized_frequency.items():
        for i, j in zip(*np.nonzero(freq <= max_frequency)):
            writer.writerow([substrate_index, i, *bands.bloch_vectors[i], pol,
                             *bands.mode_indices[pol][j], freq[i, j], bands.frequency_thz[pol][i, j]])


def main():
    data = root / f"data/{stem}.csv"
    image = root / f"isotropic_case/images/{stem}.png"
    data.parent.mkdir(parents=True, exist_ok=True)
    image.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5), sharey=True, layout="constrained")
    fig.get_layout_engine().set(wspace=0.06)
    cases = [(1.5, r"SiO$_2$ substrate (Sec. II A)"), (1.0, "Air on both sides (comparison)")]
    with data.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["n_sub", "point", "kx_reduced", "ky_reduced", "polarization",
                         "m", "n", "vertical_order", "a_over_lambda", "frequency_THz"])
        for ax, (index, title) in zip(axes, cases):
            bands = calculate_bands(index)
            plot_bands(ax, bands, index)
            ax.set_title(title)
            write_bands(writer, bands, index)
    axes[0].set_ylabel(r"Normalized frequency $a/\lambda$")
    fig.suptitle(fr"LiNbO$_3$ slab guided bands    $a={period_um*1000:g}$ nm, "
                 fr"$H={thickness_um*1000:g}$ nm, $n={slab_index}$")
    fig.savefig(image, dpi=180)
    plt.close(fig)
    print(image, data, sep="\n")


if __name__ == "__main__":
    main()

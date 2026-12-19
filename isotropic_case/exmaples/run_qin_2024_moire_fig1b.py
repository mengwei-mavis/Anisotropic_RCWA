"""Qin et al., Optical moire bound states in the continuum, Fig. 1(a,b).
Nature Communications 15, 9080 (2024), https://doi.org/10.1038/s41467-024-53433-9
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

stem = "qin_2024_moire_fig1b"
plot_path = root / f"isotropic_case/images/{stem}.png"
data_path = root / f"data/{stem}.csv"

# Fig. 1 caption and Methods. Dimensions in um. The Results text gives
# 3.438 instead of the 3.43 used in both the caption and Methods.
A, d = 2.965, .116
N, F1, F2 = 8, .351, .651
n_si, n_bg = 3.43, 1.45
unit_thz = 299.792458 / A
order = 17
workers = 8
intervals = 32
window = (.40, 3.60)


def grating(count, fill, shift):
    """Clip a periodic set of bars to the mirror-symmetric supercell."""
    pitch = A / count
    bars = []
    for i in range(-count, count + 1):
        left = max(-A/2, (i + shift - fill/2)*pitch)
        right = min(A/2, (i + shift + fill/2)*pitch)
        if left < right:
            bars.append((left, right))
    return bars


def union(bars):
    merged = []
    for left, right in sorted(bars):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], right))
        else:
            merged.append((left, right))
    return merged


# Central bar of grating 1 meets the central gap of grating 2.
first = grating(N, F1, 0.)
second = grating(N + 1, F2, .5)
silicon = union(first + second)


def model(harmonics=order):
    sim = sRCWA.new(Lattice=A, Orders=(harmonics, 0))
    sim.setMaterial("Si", n_si**2)
    sim.setMaterial("background", n_bg**2)
    sim.setSuperstrate("background")
    sim.setSubstrate("background")
    sim.addLayer("moire", d, "background")
    for left, right in silicon:
        sim.setRegionRectangle("moire", "Si", Center=((left+right)/2, 0.),
                               Angle=0., Halfwidths=((right-left)/2, A/2))
    return sim


def te_fraction(mode):
    # Paper z (along the bars) corresponds to y in the sRCWA layer frame.
    points = [(x*A, 0., z*d) for x in (.029, .158, .251, .406) for z in (.27, .62)]
    e = mode.fields(points)[:, :3]
    return np.sum(abs(e[:, 1])**2) / np.sum(abs(e)**2)


def solve_segment(start):
    stop = min(start + 4, intervals)
    step = .5 / intervals
    path = [(start*step, 0.), (stop*step, 0.)]
    bands = sRCWA.metasurfaceBands(
        model(), np.array(window)*unit_thz, Path=path, PointsPerSegment=stop-start,
        MaxDecayTHz=.09*unit_thz, Quadrature=5, StoreModes=True)
    rows = []
    for i in range(stop-start + int(stop == intervals)):
        k = bands.bloch_vectors[i, 0]
        modes = []
        for j in np.flatnonzero(np.isfinite(bands.k0[i])):
            if te_fraction(bands.mode(i, j)) < .99:
                continue
            pole = bands.k0[i, j]*A/(2*np.pi)
            modes.append((pole.real, pole.imag, bands.frequency_thz[i, j],
                          bands.quality_factor[i, j], bands.residual[i, j],
                          bands.quality_status[i, j], bands.search_status[i]))
        rows.extend((k, *values) for values in sorted(modes))
        print(f"kA/2pi = {k:.6f}  TE modes = {len(modes)}  {bands.search_status[i]}", flush=True)
    return rows


def connect_bands(rows):
    # The lowest branch leaves the displayed window. Match frequencies from
    # the top down, and solve any isolated interior gap from the next point.
    from itertools import groupby

    groups = [list(group) for _, group in groupby(rows, key=lambda row: row[0])]
    for previous, current, following in zip(groups, groups[1:], groups[2:]):
        for candidate in following:
            if min(abs(row[1]-candidate[1]) for row in current) < .02:
                continue
            if min(abs(row[1]-candidate[1]) for row in previous) > .04:
                continue
            k = current[0][0]
            b = sRCWA.metasurfaceBands(
                model(), np.array(window)*unit_thz, Path=[(candidate[0], 0.), (k, 0.)],
                PointsPerSegment=1, MaxDecayTHz=.09*unit_thz, StoreModes=True,
                SeedsTHz=[complex(candidate[1], candidate[2])*unit_thz])
            pole = b.k0[1, 0]*A/(2*np.pi)
            if (b.resolved[1, 0] and abs(pole.real-candidate[1]) < .02
                    and te_fraction(b.mode(1, 0)) > .99 and b.residual[1, 0] < 1e-8):
                current.append((k, pole.real, pole.imag, b.frequency_thz[1, 0],
                                b.quality_factor[1, 0], b.residual[1, 0],
                                b.quality_status[1, 0], b.search_status[1]))
                current.sort()
    size = len(groups[0])
    frequencies = np.full((len(groups), size), np.nan)
    output = []
    for i, group in enumerate(groups):
        frequencies[i, -len(group):] = [row[1] for row in group]
        output.extend((*row, j) for j, row in enumerate(group, size-len(group)+1))
    if np.nanmax(abs(np.diff(frequencies, axis=0))) > .02:
        raise RuntimeError("Unresolved branch gap. Check the local pole search.")
    return output, np.array([group[0][0] for group in groups]), frequencies


def save_and_plot(rows):
    output, k, frequencies = connect_bands(rows)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with data_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["kx_A_over_2pi", "omega_A_over_2pi_c", "imag_omega_A_over_2pi_c",
                         "frequency_THz", "Q", "residual", "quality_status", "search_status",
                         "rank_at_gamma"])
        writer.writerows(output)
    plot(k, frequencies)


def draw_structure(ax):
    from matplotlib.patches import Polygon, Rectangle

    ax.set_aspect("equal")
    ax.set_xlim(-1.63, 1.78)
    ax.set_ylim(-.53, 2.36)
    ax.axis("off")

    def bars(intervals, y, colors):
        front, top, side = colors
        dx, dy = .184, .21
        for lo, hi in reversed(intervals):
            ax.add_patch(Polygon([(lo, y+d), (hi, y+d), (hi+dx, y+d+dy),
                                  (lo+dx, y+d+dy)], fc=top, ec=side, lw=.5))
            ax.add_patch(Polygon([(hi, y), (hi+dx, y+dy), (hi+dx, y+dy+d),
                                  (hi, y+d)], fc=side, ec=side, lw=.5))
            ax.add_patch(Rectangle((lo, y), hi-lo, d, fc=front, ec=side, lw=.6))

    ax.text(-A/2, 2.205, rf"Grating 1    $a_1={1000*A/N:.3f}$ nm    $F_1={F1}$",
            color="#993f3e", fontsize=9.5)
    bars(first, 1.75, ("#d86d68", "#efa39b", "#933839"))
    ax.text(-A/2, 1.535, rf"Grating 2    $a_2={1000*A/(N+1):.3f}$ nm    $F_2={F2}$",
            color="#354990", fontsize=9.5)
    bars(second, 1.08, ("#6579c3", "#b2bfe9", "#374e94"))
    ax.annotate("", (.08, .71), (.08, .99), arrowprops=dict(arrowstyle="->", color="#536273"))
    ax.text(-A/2, .54, rf"Single Si layer     $d={d*1000:g}$ nm", weight="bold")
    bars(silicon, .05, ("#427679", "#a3ceca", "#225253"))
    for x in (-A/2, A/2):
        ax.plot([x, x], [.03, -.19], color="#263a45", lw=.8)
    ax.annotate("", (-A/2, -.13), (A/2, -.13),
                arrowprops=dict(arrowstyle="<->", color="#263a45", shrinkA=0, shrinkB=0))
    ax.text(0, -.24, rf"$A={N}a_1={N+1}a_2={1000*A:g}$ nm", ha="center", va="top")
    ax.set_title("Moiré supercell", fontsize=13, pad=12)


def plot(k, frequencies):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained",
                                     gridspec_kw={"width_ratios": (1.06, 1)})
    draw_structure(left)
    # The red, blue and orange branches in Fig. 1(b) are the 8th, 9th and
    # 15th TE-like modes at Gamma within this search window.
    colors = {8: "#de2331", 9: "#2268dc", 15: "#ed8809"}
    for rank, values in enumerate(frequencies.T, 1):
        highlight = rank in colors
        right.plot(k, values, color=colors.get(rank, "#aeb6bc"),
                   lw=2.4 if highlight else 1.25, zorder=3 if highlight else 1)
    right.set(xlim=(0., .5), ylim=window, xticks=[0., .5],
              xticklabels=[r"$\Gamma$", r"$X$"], yticks=np.arange(.6, 3.61, .6),
              ylabel=r"$\omega A/(2\pi c)$")
    right.set_xticks([.25], minor=True)
    right.tick_params(direction="in", top=True, right=True, which="both")
    right.set_title("TE-like moiré bands", fontsize=13, pad=12)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=230)
    plt.close(fig)
    print(plot_path)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for batch in pool.map(solve_segment, range(0, intervals, 4)) for r in batch]
    save_and_plot(rows)

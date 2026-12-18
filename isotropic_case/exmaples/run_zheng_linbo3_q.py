"""Zheng et al., Fig. 3(c). Radiative Q of the two LiNbO3 resonances.

Poles are calculated at real ky, kx = 0. Angles refer to propagation in
SiO2 for comparison with the figure. Air-side angles are also exported.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

period_um = 0.600
disk_radius_um = 0.200
disk_height_um = 0.200
slab_height_um = 0.400

orders = (4, 4)
li_order = "Auto"
disk_rectangles = 192
frequency_range_thz = (249.0, 264.0)
seeds_thz = (255.71 - 0.4j, 259.62 - 0.6j)
reference_thz = 256.5
angle_limits_deg = (0.8, 2.75)
# Start at Gamma to identify the modes before they hybridize.
sample_deg = np.r_[0:80:20, 78, 80:140:6, 140:155:3, 155:181, 182:201:3, 205:281:7] / 100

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

stem = "zheng_linbo3_fig3c_q"
data_path = root / f"data/{stem}.csv"
plot_path = root / f"isotropic_case/images/{stem}.png"
figure_size = (7.6, 5.1)
figure_dpi = 200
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
    return sim


def solve_q(sim: object) -> np.ndarray:
    # The reference frequency only sets the sampling grid in reduced ky.
    ky = period_um * substrate_index * reference_thz / 299.792458 * np.sin(np.deg2rad(sample_deg))
    bands = sRCWA.metasurfaceBands(
        sim, frequency_range_thz, SeedsTHz=seeds_thz,
        Path=np.column_stack((np.zeros_like(ky), ky)), PointsPerSegment=1,
    )
    valid = bands.resolved & (bands.quality_status == "finite")
    if not valid.all():
        raise RuntimeError(f"Unresolved poles (sample, branch): {np.argwhere(~valid).tolist()}")

    # Each pole has its own real frequency and therefore its own angle.
    parallel = bands.bloch_vectors[:, 1, None] * bands.wavelength_um / period_um
    substrate_deg = np.rad2deg(np.arcsin(parallel / substrate_index))
    air_deg = np.rad2deg(np.arcsin(parallel / air_index))
    result = [ky]
    # The first seed follows the low-Q branch in the plotted interval.
    for j in (1, 0):
        result.extend((substrate_deg[:, j], air_deg[:, j], bands.frequency_thz[:, j],
                       bands.k0[:, j].imag * 299.792458 / (2 * np.pi),
                       bands.quality_factor[:, j], bands.residual[:, j]))
    return np.column_stack(result)


def save_data(data: np.ndarray) -> None:
    header = ["ky_reduced"]
    for branch in ("high", "low"):
        header.extend(f"{branch}_{key}" for key in (
            "theta_sio2_deg", "theta_air_deg", "real_THz", "imag_THz", "Q", "residual"
        ))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(data_path, data, delimiter=",", header=",".join(header), comments="", fmt="%.14g")
    print(f"Saved {data_path}.")


def plot_q(data: np.ndarray) -> None:
    theta_high, q_high = data[:, 1], data[:, 5]
    theta_low, q_low = data[:, 7], data[:, 11]
    peak = np.argmax(q_high)
    print(f"Peak Q={q_high[peak]:.0f} at {theta_high[peak]:.4f} deg (SiO2), "
          f"{data[peak, 2]:.4f} deg (air).")
    high = np.interp(1.7, theta_high, q_high)
    low = np.interp(1.7, theta_low, q_low)
    print(f"Interpolated Q at 1.7 deg (SiO2): high={high:.1f}, low={low:.1f}.")

    # Two linear scales meet at Q = 250, without omitting an interval.
    fig, (upper, lower) = plt.subplots(
        2, 1, sharex=True, figsize=figure_size,
        gridspec_kw={"height_ratios": (3, 1), "hspace": 0},
    )
    fig.subplots_adjust(left=0.14, right=0.97, top=0.96, bottom=0.14)
    blue, red = "#234fc4", "#cf332b"
    for ax in (upper, lower):
        ax.plot(theta_high, q_high, color=blue, lw=1.7, label="High-Q")
        ax.plot(theta_low, q_low, color=red, lw=1.7, label="Low-Q")
        ax.set_xlim(*angle_limits_deg)
        ax.tick_params(direction="in", right=True)
    upper.set_ylim(250, max(30000, q_high[peak] * 1.06))
    upper.set_yticks([10000, 20000, 30000], ["10,000", "20,000", "30,000"])
    upper.tick_params(top=True, bottom=False)
    upper.spines["bottom"].set_visible(False)
    lower.spines["top"].set_visible(False)
    lower.set_ylim(150, 250)
    lower.set_yticks([150, 200, 250])
    lower.axhline(250, color="0.35", ls="--", lw=0.9, clip_on=False)
    lower.set_xticks(np.arange(0.8, 2.7, 0.2))
    lower.set_xlabel(r"Angle of incidence in SiO$_2$ (degrees)", fontsize=12)
    fig.supylabel("Q-factor", x=0.019)
    upper.legend(loc="upper left", frameon=False, fontsize=11)
    upper.plot(theta_high[peak], q_high[peak], "o", color=blue, ms=4)
    upper.annotate(
        f"Q = {q_high[peak]:,.0f}\n{theta_high[peak]:.3f}°",
        (theta_high[peak], q_high[peak]), xytext=(19, -2),
        textcoords="offset points", va="top", color=blue, fontsize=11,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    if show_plot:
        plt.show()
    plt.close(fig)


def main() -> np.ndarray:
    print(f"Using sRCWA backend from {sRCWA.extDir()}.")
    print(f"Orders={orders}, ky samples={len(sample_deg)}.")
    with sRCWA.timer("solve both Q branches"):
        data = solve_q(build_simulation(sRCWA))
    save_data(data)
    with sRCWA.timer("plot Q"):
        plot_q(data)
    return data


if __name__ == "__main__":
    main()

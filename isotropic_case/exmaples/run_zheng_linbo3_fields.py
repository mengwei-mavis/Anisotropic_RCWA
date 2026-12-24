"""Zheng et al., Fig. 2(b,d). Bare-slab modes and driven disk-array fields.

The saved complex arrays have shape (z, x) for Ey and (z, y) for Hx.
The plot coordinate z increases upwards from the top of the film. Component
signs and the magnetic field scale follow the native sRCWA convention.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

period_um = 0.600
disk_radius_um = 0.200
disk_height_um = 0.200
slab_height_um = 0.400

theta_deg = 0.0
phi_deg = 0.0
polarization = "TE"
orders = (7, 7)
workers = 4
li_order = "Auto"
disk_rectangles = 192
# Transmission minima of the same structure in run_zheng_linbo3_spectrum.py.
r1_thz, r2_thz = 255.71, 259.62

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

points = (241, 361)
air_height_um = 0.270  # Measured from the film surface, including the disk.
substrate_depth_um = 0.230
u_um = np.linspace(-period_um / 2, period_um / 2, points[0])
z_um = np.linspace(-slab_height_um - substrate_depth_um, air_height_um, points[1])

stem = "zheng_linbo3_fig2bd_fields"
data_path = root / f"data/{stem}.npz"
plot_path = root / f"isotropic_case/images/{stem}.png"
figure_size = (7.0, 8.4)
figure_dpi = 200
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object, *, disks: bool) -> object:
    # A single unfolded plane wave is exact in the laterally uniform slab.
    sim = rcwa.new(
        Lattice=(period_um, period_um),
        Orders=orders if disks else (0, 0),
    )
    sim.setMaterial("Air", air_index**2 + 0.0j)
    sim.setMaterial("SiO2", substrate_index**2 + 0.0j)
    sim.setMaterial("LiNbO3", linbo3_epsilon if disks else n_o**2 + 0.0j)
    sim.setSuperstrate("Air")
    sim.setSubstrate("SiO2")

    if disks:
        sim.addLayer("disks", disk_height_um, "Air")
        sim.setRegionCircle(
            "disks",
            "LiNbO3",
            Center=(0.0, 0.0),
            Radius=disk_radius_um,
            Rectangles=disk_rectangles,
        )
        sim.setFourierConvergenceOptions(LiOrder=li_order)
        sim.setFieldReconstruction("Continuous")
        sim.setExcitationPlanewave((theta_deg, phi_deg))
    else:
        # mode.fields samples finite layers. Matched spacers expose both tails.
        sim.addLayer("upper", air_height_um, "Air")
    sim.addLayer("film", slab_height_um, "LiNbO3")
    if not disks:
        sim.addLayer("lower", substrate_depth_um, "SiO2")
    return sim


def guided_fields() -> dict:
    bands = sRCWA.guidedSlabBands(
        Period=period_um,
        Thickness=slab_height_um,
        SlabIndex=n_o,
        SuperstrateIndex=air_index,
        SubstrateIndex=substrate_index,
        Path=[(0, 0), (0.5, 0)],
        PointsPerSegment=1,
        Harmonics=1,
    )
    sim = build_simulation(sRCWA, disks=False)
    fields = {}
    line = np.zeros((len(z_um), 3))
    line[:, 2] = air_height_um - z_um
    for name, pol, direction, component, index in (
        ("M1", "TE", (1, 0), "Ey", 1),
        ("M2", "TM", (0, 1), "Hx", 3),
    ):
        column = bands.mode_indices[pol].tolist().index([*direction, 0])
        wavelength = period_um / bands.normalized_frequency[pol][0, column]
        problem = sim.prepareResonance(ReferenceWavelength=wavelength)
        k0 = 2 * np.pi / wavelength
        # Start slightly off the exact pole to keep the interpolation nonsingular.
        mode = problem.withBloch(direction).solve(1.0001 * k0)
        if abs(mode.k0 - k0) > 1e-8 * k0:
            raise RuntimeError(f"{name} does not match the guided slab frequency")

        # Equal counterpropagating waves at +/-2*pi/a form the even standing
        # wave at folded Gamma. Only the depth profile needs to be sampled.
        profile = mode.fields(line)[:, index]
        fields[f"{name}_{component}"] = profile[:, None] * np.cos(2 * np.pi * u_um / period_um)
        frequency = bands.frequency_thz[pol][0, column]
        fields[f"{name}_thz"] = frequency
        print(f"{name}_{component}  {frequency:.4f} THz  residual={mode.residual:.2e}")
    return fields


def driven_fields() -> dict:
    sim = build_simulation(sRCWA, disks=True)
    fields = {}
    for name, frequency, plane, component in (
        ("R1", r1_thz, "xz", "Ey"),
        ("R2", r2_thz, "yz", "Hx"),
    ):
        grid = sim.fieldGrid(
            299.792458 / frequency,
            component,
            Plane=plane,
            Bounds=((u_um[0], u_um[-1]), (disk_height_um - z_um[-1], disk_height_um - z_um[0])),
            Points=points,
            fixed_um=0.0,
            Polarization=polarization,
            Workers=workers,
        )
        # The solver measures depth downwards from the disk top.
        fields[f"{name}_{component}"] = grid[component][::-1]
        fields[f"{name}_thz"] = frequency
        print(f"{name}_{component}  {frequency:.4f} THz  max={abs(grid[component]).max():.4f}")
    return fields


def plot_fields(fields: dict) -> None:
    cmap = LinearSegmentedColormap.from_list(
        "fields", ["#4143bb", "#79b4f3", "#90e2df", "#f1f29c", "#f69664", "#bd2029"]
    )
    fig, axes = plt.subplots(2, 2, figsize=figure_size, layout="constrained")
    for col, (component, axis, symbol) in enumerate((("Ey", "X", "E_y"), ("Hx", "Y", "H_x"))):
        for row, prefix in enumerate(("M", "R")):
            ax = axes[row, col]
            name = f"{prefix}{col + 1}"
            amplitude = abs(fields[f"{name}_{component}"])
            image = ax.imshow(
                amplitude / amplitude.max(), origin="lower", cmap=cmap, vmin=0, vmax=1,
                extent=(u_um[0], u_um[-1], z_um[0], z_um[-1]), aspect="equal",
            )
            edge = dict(color="#14253b", alpha=0.65, lw=0.65)
            ax.axhline(-slab_height_um, **edge)
            if row == 0:
                ax.axhline(0, **edge)
            else:
                r, h = disk_radius_um, disk_height_um
                ax.plot([u_um[0], -r, -r, r, r, u_um[-1]], [0, 0, h, h, 0, 0], **edge)
            ax.set_axis_off()
            text = dict(transform=ax.transAxes, color="white", fontsize=13, va="top")
            ax.text(0.04, 0.98, name, **text)
            ax.text(0.96, 0.98, fr"$|{symbol}|$", ha="right", **text)
            for end, label in [((0.20, 0.05), axis), ((0.06, 0.145), "Z")]:
                ax.annotate("", end, (0.06, 0.05), xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="-|>", color="white", shrinkA=0, shrinkB=0))
                ax.text(*end, " " + label, transform=ax.transAxes, color="white", fontsize=9)
            structure = "Bare slab" if row == 0 else "Disk array"
            ax.set_title(f"{structure}    {fields[name + '_thz']:.2f} THz", fontsize=10)
        bar = fig.colorbar(image, ax=axes[:, col], shrink=0.64, aspect=28, pad=0.095)
        bar.ax.set_title(fr"$|{symbol}|_\mathrm{{max}}$", fontsize=9)
        bar.set_ticks([0, 0.25, 0.5, 0.75, 1], labels=["0", "", "", "", "1"])
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    if show_plot:
        plt.show()
    plt.close(fig)


def main() -> dict:
    print(f"Using sRCWA backend from {sRCWA.extDir()}.")
    print(f"Disk orders={orders}, workers={workers}, points={points}.")
    with sRCWA.timer("bare slab guided modes"):
        fields = guided_fields()
    with sRCWA.timer("disk array at transmission minima"):
        fields.update(driven_fields())
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_path, x_um=u_um, y_um=u_um, z_um=z_um, **fields)
    print(f"Saved {data_path}.")
    with sRCWA.timer("plot fields"):
        plot_fields(fields)
    return fields


if __name__ == "__main__":
    main()

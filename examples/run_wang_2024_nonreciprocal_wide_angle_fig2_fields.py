"""Reproduce Wang et al. (2024), Fig. 2(e-l), magnetic-field maps.

Article: "Nonreciprocal wide-angle and narrowband thermal emitter".
Journal: Materials Today Physics 46 (2024) 101515.
DOI: 10.1016/j.mtphys.2024.101515.

The paper plots |H_z| in its x-y incidence plane.  Paper y is the stack
direction and paper z is invariant; these map to solver z and solver y,
respectively.  The requested solver component is therefore H_y.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import matplotlib.patches as patches
import numpy as np

import asyrcwa


# Wang et al., Fig. 1 and Secs. 2-3.
period_um = 2.5
inas_width_um = 2.0
inas_height_um = 0.5
sio2_slot_width_um = 0.9
sio2_slot_height_um = 0.1

# The paper describes an optically thick Ag substrate but does not state its
# thickness.  A 0.20-um reflector is already opaque for the Ag model at
# 6.52 um and keeps the sampled field plane finite.
ag_reflector_height_um = 0.20

wavelength_um = 6.52
magnetic_field_t = 3.0
phi_deg = 0.0
polarization = "TM"

# Panel order follows the published Fig. 2(e-l), including its descending
# positive-angle order on the second row.
angles_deg = (-80.0, -60.0, -40.0, -20.0, 80.0, 60.0, 40.0, 20.0)
panel_labels = tuple("efghijkl")

# This is an analytic one-dimensional lamellar geometry.  Orders=(60, 0)
# retains 121 harmonics and keeps the field-grid L2 difference from an
# orders=(80, 0) check at about 2-5% across the eight panels.
orders = (60, 0)
workers = 16

x_points = 241
y_points = 301
air_height_um = 2.40
stack_height_um = (
    sio2_slot_height_um + inas_height_um + ag_reflector_height_um
)

# Paper-specific n-InAs parameters from Eqs. (1)-(4).  In particular, the
# carrier density is 7.8e18 cm^-3, one decade above the backend default.
inas_parameters = {
    "magnetic_field_t": magnetic_field_t,
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.8e18,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
}

# The paper cites measured SiO2 and Ag optical data without tabulating it.
# These are the repository's standard mid-IR choices for comparable examples.
sio2_refractive_index = 1.45
ag_drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

plot_path = (
    project_root
    / "images"
    / "wang_2024_nonreciprocal_wide_angle_fig2_fields.png"
)
figure_size = (11.4, 7.0)
figure_dpi = 240
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object = asyrcwa) -> object:
    """Build the Ag-slot / embedded-InAs / Ag-reflector unit cell."""
    simulation = rcwa.New(Lattice=period_um, Orders=orders)
    simulation.SetMaterialModel("Air", "Air")
    simulation.SetMaterial("SiO2", sio2_refractive_index**2 + 0.0j)
    simulation.SetMaterialModel("InAs", "InAsMagneto", inas_parameters)
    simulation.SetMaterialModel("Ag", "Drude", ag_drude_parameters)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("Air")

    # Layers are added from the incident air side toward the substrate.
    simulation.AddLayer("Ag_with_SiO2_slot", sio2_slot_height_um, "Ag")
    simulation.SetRegionRectangle(
        "Ag_with_SiO2_slot",
        "SiO2",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * sio2_slot_width_um, 0.5 * period_um),
    )
    simulation.AddLayer("Ag_cavity_with_InAs", inas_height_um, "Ag")
    simulation.SetRegionRectangle(
        "Ag_cavity_with_InAs",
        "InAs",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * inas_width_um, 0.5 * period_um),
    )
    simulation.AddLayer("Ag_reflector", ag_reflector_height_um, "Ag")
    return simulation


def solve_fields(simulation: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return paper x, paper y, and |H_z| grids for the eight panels."""
    maps = []
    x_um = np.empty(0)
    paper_y_um = np.empty(0)
    for theta_deg in angles_deg:
        simulation.SetExcitationPlanewave(
            (theta_deg, phi_deg),
            sAmplitude=0j,
            pAmplitude=1.0,
        )
        grid = simulation.GetFieldGrid(
            wavelength_um,
            "Hy",
            Points=(x_points, y_points),
            Padding=(air_height_um, 0.0),
            Workers=workers,
        )
        x_um = np.asarray(grid["x_um"], dtype=float)
        # Solver +z points down the stack; paper +y points upward.
        paper_y_um = -np.asarray(grid["z_um"], dtype=float)
        maps.append(np.asarray(grid["magnitude"]))
        print(
            f"theta={theta_deg:+.0f} deg: "
            f"max |Hz|={float(np.max(maps[-1])):.6g}"
        )
    return x_um, paper_y_um, np.asarray(maps)


def add_geometry_outline(axis: plt.Axes) -> None:
    """Overlay the material boundaries visible in the paper field panels."""
    line = {"fill": False, "edgecolor": "#202020", "linewidth": 0.75}
    axis.add_patch(
        patches.Rectangle(
            (-0.5 * period_um, -stack_height_um),
            period_um,
            stack_height_um,
            **line,
        )
    )
    axis.add_patch(
        patches.Rectangle(
            (-0.5 * sio2_slot_width_um, -sio2_slot_height_um),
            sio2_slot_width_um,
            sio2_slot_height_um,
            **line,
        )
    )
    axis.add_patch(
        patches.Rectangle(
            (
                -0.5 * inas_width_um,
                -(sio2_slot_height_um + inas_height_um),
            ),
            inas_width_um,
            inas_height_um,
            **line,
        )
    )
    axis.axhline(
        -(sio2_slot_height_um + inas_height_um),
        color="#202020",
        linewidth=0.75,
    )


def plot_fields(x_um: np.ndarray, y_um: np.ndarray, fields: np.ndarray) -> None:
    figure, axes = plt.subplots(
        2,
        4,
        figsize=figure_size,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )

    # One solver-normalized scale is used for all panels.  The paper does not
    # state its COMSOL source normalization, so its absolute 0-1000 colorbar
    # cannot be transferred to the backend's native magnetic-field scale.
    global_max = float(np.max(fields))
    if global_max <= 0.0:
        raise RuntimeError("computed magnetic field is identically zero")

    mesh = None
    for axis, theta_deg, label, field in zip(
        axes.flat,
        angles_deg,
        panel_labels,
        fields,
    ):
        mesh = axis.pcolormesh(
            x_um,
            y_um,
            field,
            shading="auto",
            cmap="turbo",
            vmin=0.0,
            vmax=global_max,
            rasterized=True,
        )
        add_geometry_outline(axis)
        axis.text(
            0.96,
            0.94,
            rf"$\theta={theta_deg:+.0f}^\circ$",
            transform=axis.transAxes,
            ha="right",
            va="top",
            color="white",
            fontsize=10,
        )
        axis.text(
            -0.12,
            1.02,
            f"({label})",
            transform=axis.transAxes,
            fontsize=11,
        )
        axis.set_xlim(-0.5 * period_um, +0.5 * period_um)
        axis.set_ylim(-stack_height_um, air_height_um)
        axis.set_aspect("equal", adjustable="box")
        axis.tick_params(direction="in", length=3, labelsize=8)

    for axis in axes[1, :]:
        axis.set_xlabel(r"Paper $x$ ($\mu$m)")
    for axis in axes[:, 0]:
        axis.set_ylabel(r"Paper $y$ ($\mu$m)")

    assert mesh is not None
    colorbar = figure.colorbar(mesh, ax=axes, shrink=0.87, pad=0.025)
    colorbar.set_label(r"$|H_z|$ (solver-normalized)")
    figure.suptitle(
        rf"Wang et al. (2024), $\lambda={wavelength_um:.2f}\,\mu$m, "
        rf"$B={magnetic_field_t:g}$ T, orders={orders}"
    )

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"P={period_um:g} um, a1={inas_width_um:g} um, "
        f"h1={inas_height_um:g} um, a2={sio2_slot_width_um:g} um, "
        f"h2={sio2_slot_height_um:g} um, orders={orders}"
    )
    simulation = build_simulation()
    with asyrcwa.timed_step("solve Fig. 2(e-l) field maps"):
        x_um, y_um, fields = solve_fields(simulation)
    with asyrcwa.timed_step("plot field maps"):
        plot_fields(x_um, y_um, fields)
    return fields


if __name__ == "__main__":
    main()

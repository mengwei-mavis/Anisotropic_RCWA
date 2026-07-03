from __future__ import annotations

import math
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib


import asyrcwa


# Solver-space convention for this construction:
#
#   Air superstrate
#   |__ sliced Ge horizontal cylinder, axis along y
#   |__ sliced WSM fill of a half-hollow-cylinder/cup profile
#   |__ 0.5 um Ag reflector
#   Air substrate
#
# The model is invariant along y. Each x-z slice is represented by centered
# full-y rectangles, so Orders=(Nx, 0) is sufficient for the 1D grating axis.
# shell_horizontal_thickness_um moves the outer shell/period boundary. The
# cylinder stays fixed; reducing this value pulls the shell exterior inward.
cylinder_diameter_um = 1.40
shell_horizontal_thickness_um = 1.00
shell_vertical_thickness_um = 0.94
Ag_height_um = 0.50
shell_outer_width_um = cylinder_diameter_um + 2.0 * shell_horizontal_thickness_um
period_x_um = shell_outer_width_um
period_y_um = 1.0

cylinder_material = "Ge"
shell_material = "WSM"
reflector_material = "Ag"
background_material = "Air"

profile_slices = 96
min_feature_width_um = 1.0e-6

Ge_refractive_index = 4.0
WSM_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

theta_deg = 1.0
phi_deg = 0.0
orders = (11, 0)

structure_path = project_root / "images" / "wsm_ge_half_hollow_cylinder_ag_structure.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


air_color = "#eef4fb"
Ge_color = "#3a78b7"
WSM_color = "#8b55a2"
Ag_color = "#b9c0c9"
edge_color = "#172033"
dim_color = "#111827"


def main() -> None:
    validate_geometry()
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"{cylinder_material} cylinder embedded in {shell_material} half-hollow profile on "
        f"{reflector_material}: period={period_x_um:g} um, "
        f"cylinder diameter={cylinder_diameter_um:g} um, "
        f"shell outer width={shell_outer_width_um:g} um, "
        f"shell horizontal/vertical thickness={shell_horizontal_thickness_um:g}/"
        f"{shell_vertical_thickness_um:g} um, "
        f"Ag={Ag_height_um:g} um."
    )

    with asyrcwa.timed_step("build sliced RCWA structure"):
        build_simulation(rcwa)
        print(f"Generated {profile_slices} z-slices for the WSM/Ge profile.")

    with asyrcwa.timed_step("plot structure schematic"):
        plot_structure_schematic()


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_x_um, period_y_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", Ge_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    patterned_height_um = patterned_profile_height_um()
    slice_thickness_um = patterned_height_um / profile_slices
    for index in range(profile_slices):
        z_mid_um = (index + 0.5) * slice_thickness_um
        shell_width_um = shell_width_at(z_mid_um)
        cylinder_width_um = cylinder_width_at(z_mid_um)
        add_centered_rect_regions(
            sim,
            f"cylinder_shell_profile_{index:03d}",
            slice_thickness_um,
            background_material,
            (
                (shell_material, shell_width_um),
                (cylinder_material, cylinder_width_um),
            ),
        )

    sim.AddLayer("Ag_reflector", Ag_height_um, reflector_material)
    return sim


def add_centered_rect_regions(
    sim: object,
    layer_name: str,
    thickness_um: float,
    background_material: str,
    regions: tuple[tuple[str, float], ...],
) -> None:
    sim.AddLayer(layer_name, thickness_um, background_material)
    for material, width_um in regions:
        if width_um <= min_feature_width_um:
            continue
        sim.SetRegionRectangle(
            layer_name,
            material,
            Center=(0.0, 0.0),
            Angle=0.0,
            Halfwidths=(0.5 * width_um, 0.5 * period_y_um),
        )


def circle_chord_width(radius_um: float, z_from_top_um: float, height_um: float) -> float:
    center_z_um = 0.5 * height_um
    argument = radius_um**2 - (z_from_top_um - center_z_um) ** 2
    return 2.0 * math.sqrt(max(0.0, argument))


def cylinder_width_at(z_um: float) -> float:
    if not 0.0 <= z_um <= cylinder_diameter_um:
        return 0.0
    return circle_chord_width(
        0.5 * cylinder_diameter_um,
        z_um,
        cylinder_diameter_um,
    )


def shell_width_at(z_um: float) -> float:
    local_z_um = z_um - shell_top_z_um()
    if not 0.0 <= local_z_um <= shell_height_um():
        return 0.0
    radius_x_um = shell_outer_half_width_um()
    radius_z_um = shell_height_um()
    return 2.0 * radius_x_um * math.sqrt(max(0.0, 1.0 - (local_z_um / radius_z_um) ** 2))


def shell_outer_half_width_um() -> float:
    return 0.5 * cylinder_diameter_um + shell_horizontal_thickness_um


def shell_top_z_um() -> float:
    return 0.5 * cylinder_diameter_um


def shell_height_um() -> float:
    return 0.5 * cylinder_diameter_um + shell_vertical_thickness_um


def patterned_profile_height_um() -> float:
    return max(
        cylinder_diameter_um,
        shell_top_z_um() + shell_height_um(),
    )


def validate_geometry() -> None:
    if not 0.0 < cylinder_diameter_um < period_x_um:
        raise ValueError("cylinder_diameter_um must fit inside period_x_um")
    if not 0.0 < shell_horizontal_thickness_um:
        raise ValueError("shell_horizontal_thickness_um must be positive")
    if not 0.0 <= shell_vertical_thickness_um:
        raise ValueError("shell_vertical_thickness_um cannot be negative")
    if period_x_um != shell_outer_width_um:
        raise ValueError("period_x_um must equal shell_outer_width_um")
    if shell_outer_width_um <= cylinder_diameter_um:
        raise ValueError("shell_outer_width_um should be wider than the cylinder")
    if profile_slices < 4:
        raise ValueError("profile_slices must be at least 4")
    if Ag_height_um != 0.5:
        raise ValueError("this construction keeps the requested Ag thickness fixed at 0.5 um")


def plot_structure_schematic() -> None:
    stack_height_um = total_stack_height_um()
    half_period_um = 0.5 * period_x_um
    fig, ax = plt.subplots(1, 1, figsize=(9.8, 6.2), constrained_layout=True)
    ax.add_patch(
        Rectangle(
            (-half_period_um, 0.0),
            period_x_um,
            stack_height_um,
            facecolor=air_color,
            edgecolor=edge_color,
            linewidth=1.0,
        )
    )
    draw_sliced_structure(ax)
    annotate_structure_parameters(ax)
    ax.set_xlim(-half_period_um - 0.92, half_period_um + 1.75)
    ax.set_ylim(stack_height_um + 0.62, -0.62)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("z (um)")
    ax.set_title(f"{cylinder_material} cylinder embedded in {shell_material} half-hollow profile on Ag")
    ax.text(half_period_um + 0.22, 0.5 * cylinder_diameter_um, cylinder_material, va="center", fontsize=9)
    hollow_z0 = shell_top_z_um()
    ax.text(
        half_period_um + 0.22,
        hollow_z0 + 0.5 * shell_height_um(),
        shell_material,
        va="center",
        fontsize=9,
    )
    ax.text(
        half_period_um + 0.22,
        stack_height_um - 0.5 * Ag_height_um,
        "Ag",
        va="center",
        fontsize=9,
    )
    ax.axhline(shell_top_z_um(), color="white", linestyle="--", linewidth=0.7, alpha=0.85)
    ax.axhline(
        patterned_profile_height_um(),
        color="white",
        linestyle="--",
        linewidth=0.7,
        alpha=0.85,
    )
    ax.set_xticks(
        [
            -half_period_um,
            -0.5 * shell_outer_width_um,
            0.0,
            0.5 * shell_outer_width_um,
            half_period_um,
        ]
    )
    ax.set_yticks(
        [
            0.0,
            shell_top_z_um(),
            cylinder_diameter_um,
            patterned_profile_height_um(),
            stack_height_um,
        ]
    )
    structure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(structure_path, dpi=240)
    print(structure_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def annotate_structure_parameters(ax: plt.Axes) -> None:
    half_cylinder_um = 0.5 * cylinder_diameter_um
    half_shell_um = 0.5 * shell_outer_width_um
    z_cylinder_center_um = 0.5 * cylinder_diameter_um
    z_shell_top_um = shell_top_z_um()
    z_shell_bottom_um = patterned_profile_height_um()
    z_ag_bottom_um = total_stack_height_um()

    add_double_arrow(
        ax,
        (-half_shell_um, -0.26),
        (half_shell_um, -0.26),
        f"p_x = W_shell = {period_x_um:g} um",
        text_offset=(0.0, -0.10),
    )
    add_double_arrow(
        ax,
        (-half_cylinder_um, z_cylinder_center_um),
        (half_cylinder_um, z_cylinder_center_um),
        f"D_cyl = {cylinder_diameter_um:g} um",
        text_offset=(0.0, -0.10),
    )
    add_double_arrow(
        ax,
        (half_cylinder_um, z_shell_top_um + 0.10),
        (half_shell_um, z_shell_top_um + 0.10),
        f"t_shell,x = {shell_horizontal_thickness_um:g} um",
        text_offset=(0.0, -0.11),
    )
    add_double_arrow(
        ax,
        (-half_cylinder_um, z_shell_top_um + 0.10),
        (-half_shell_um, z_shell_top_um + 0.10),
        f"t_shell,x",
        text_offset=(0.0, -0.11),
    )
    add_double_arrow(
        ax,
        (-half_shell_um - 0.28, cylinder_diameter_um),
        (-half_shell_um - 0.28, z_shell_bottom_um),
        f"t_shell,z = {shell_vertical_thickness_um:g} um",
        text_offset=(-0.22, 0.0),
        rotation=90,
    )
    add_double_arrow(
        ax,
        (half_shell_um + 0.28, z_shell_bottom_um),
        (half_shell_um + 0.28, z_ag_bottom_um),
        f"h_Ag = {Ag_height_um:g} um",
        text_offset=(0.22, 0.0),
        rotation=90,
    )
    ax.text(
        -half_shell_um,
        z_shell_bottom_um + 0.18,
        f"z = {shell_material}/Ag contact",
        ha="left",
        va="top",
        fontsize=8,
        color=dim_color,
    )


def add_double_arrow(
    ax: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    label: str,
    *,
    text_offset: tuple[float, float] = (0.0, 0.0),
    rotation: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={"arrowstyle": "<->", "linewidth": 0.9, "color": dim_color},
    )
    tx = 0.5 * (start[0] + end[0]) + text_offset[0]
    ty = 0.5 * (start[1] + end[1]) + text_offset[1]
    ax.text(
        tx,
        ty,
        label,
        ha="center",
        va="center",
        fontsize=8,
        color=dim_color,
        rotation=rotation,
        rotation_mode="anchor",
    )


def draw_sliced_structure(ax: plt.Axes) -> None:
    patterned_height_um = patterned_profile_height_um()
    slice_thickness_um = patterned_height_um / profile_slices
    for index in range(profile_slices):
        z0_um = index * slice_thickness_um
        z_mid_um = z0_um + 0.5 * slice_thickness_um
        shell_width_um = shell_width_at(z_mid_um)
        cylinder_width_um = cylinder_width_at(z_mid_um)
        add_rect(ax, z0_um, slice_thickness_um, shell_width_um, WSM_color)
        add_rect(ax, z0_um, slice_thickness_um, cylinder_width_um, Ge_color)

    ag_z0_um = patterned_profile_height_um()
    half_period_um = 0.5 * period_x_um
    ax.add_patch(
        Rectangle(
            (-half_period_um, ag_z0_um),
            period_x_um,
            Ag_height_um,
            facecolor=Ag_color,
            edgecolor=edge_color,
            linewidth=1.0,
        )
    )


def add_rect(ax: plt.Axes, z0_um: float, thickness_um: float, width_um: float, color: str) -> None:
    if width_um <= min_feature_width_um:
        return
    ax.add_patch(
        Rectangle(
            (-0.5 * width_um, z0_um),
            width_um,
            thickness_um,
            facecolor=color,
            edgecolor=color,
            linewidth=0.0,
        )
    )


def total_stack_height_um() -> float:
    return patterned_profile_height_um() + Ag_height_um


if __name__ == "__main__":
    main()

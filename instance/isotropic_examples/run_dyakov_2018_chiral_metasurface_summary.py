"""Reproduce the main data of Dyakov et al., Phys. Rev. B 98, 235416 (2018).

Article: "Magnetic field free circularly polarized thermal emission from a
chiral metasurface", DOI 10.1103/PhysRevB.98.235416.

The calculation is deliberately organized in layers:

1. paper parameters and material definitions;
2. C4 chiral unit-cell construction;
3. normal-emission spectrum and diffraction totals;
4. momentum-resolved and thickness-resolved DCP;
5. angular emission and resonantly driven near fields;
6. one-file data export and one summary figure.

The supplied article is the main paper, not its Supplemental Material.  The
main text gives a, b, c, h1, h2 and all dielectric constants, but does not give
numerical values for the two slot-centre offsets labelled d and e in Fig. 1.
The four slots are therefore placed at the quadrant centres inferred from the
drawing (d=e=3 um).  This explicit approximation is the main source of peak
shifts relative to the published curves.  The 20-nm Si3N4 film is patterned
under the etched slots, with ZnSe as the surrounding background; h2 is the
unmodulated ZnSe slab above the semi-infinite KCl substrate.  The field panels
below are driven near fields at the two strongest computed circular
resonances; the paper's Fig. 4 instead used outgoing eigenvectors evaluated at
complex-frequency S-matrix poles.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import matplotlib.patches as patches
import numpy as np

import asyrcwa


# =============================================================================
# Layer 1 -- parameters printed in the paper
# =============================================================================

period_um = 10.0
slot_length_um = 2.0 * period_um / 5.0       # paper b = 4 um
slot_width_um = period_um / 5.0              # paper c = 2 um
slot_offset_x_um = 3.0                       # d/e inferred from Fig. 1
slot_offset_y_um = 3.0

patterned_znse_thickness_um = 4.0            # paper h1
unmodulated_znse_thickness_um = 5.0          # paper h2
sin_thickness_um = 0.020                     # 20 nm heat-source film

epsilon_air = 1.0 + 0.0j
epsilon_znse = 5.67 + 0.0j
epsilon_kcl = 2.08 + 0.0j
epsilon_sin = 10.5 + 9.2j

# The paper used 13x13=169 spatial harmonics and checked important results at
# 31x31.  A faithful normal spectrum uses 13x13.  Reduced independent map
# orders keep the complete all-panels example practical on a desktop.
spectrum_orders = (6, 6)
map_orders = (3, 3)
thickness_orders = (2, 2)
field_orders = (4, 4)
workers = 16

wavelengths_um = np.linspace(12.0, 13.5, 301)
paper_resonances_um = (12.65, 13.00)
paper_dcp_at_resonances = (-0.73, 0.87)

reduced_frequency_values = np.linspace(0.72, 0.83, 57)  # a/lambda
positive_reduced_k_values = np.linspace(0.0, 0.10, 17)

thickness_h1_values_um = np.linspace(0.5, 15.0, 16)
thickness_h2_values_um = np.linspace(0.5, 15.0, 16)
thickness_map_wavelength_um = 13.0

direction_wavelength_um = 13.0
direction_theta_deg = np.linspace(0.0, 20.0, 11)
direction_phi_deg = np.linspace(0.0, 360.0, 25)

field_points = (101, 101)

plot_path = project_root / "images" / "dyakov_2018_chiral_metasurface_summary.png"
data_path = project_root / "data" / "dyakov_2018_chiral_metasurface_summary.npz"
figure_dpi = 220
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize


# =============================================================================
# Layer 2 -- geometry and simulation construction
# =============================================================================


def chiral_slots() -> tuple[tuple[tuple[float, float], float], ...]:
    """Return one rectangle and its three C4 rotations.

    Angles are degrees in SetRegionRectangle.  The resulting sequence is a
    planar-chiral pinwheel: horizontal at upper left/lower right and vertical
    at upper right/lower left.
    """
    dx = slot_offset_x_um
    dy = slot_offset_y_um
    return (
        ((-dx, +dy), 0.0),
        ((+dy, +dx), 90.0),
        ((+dx, -dy), 0.0),
        ((-dy, -dx), 90.0),
    )


def set_materials(simulation: object) -> None:
    simulation.SetMaterial("Air", epsilon_air)
    simulation.SetMaterial("ZnSe", epsilon_znse)
    simulation.SetMaterial("KCl", epsilon_kcl)
    simulation.SetMaterial("Si3N4", epsilon_sin)


def add_slot_regions(simulation: object, layer: str, material: str) -> None:
    for center, angle_deg in chiral_slots():
        simulation.SetRegionRectangle(
            layer,
            material,
            Center=center,
            Angle=angle_deg,
            Halfwidths=(0.5 * slot_length_um, 0.5 * slot_width_um),
        )


def build_simulation(
    *,
    orders: tuple[int, int],
    h1_um: float = patterned_znse_thickness_um,
    h2_um: float = unmodulated_znse_thickness_um,
) -> object:
    """Build air / etched ZnSe / patterned Si3N4 / ZnSe / KCl.

    The 20-nm patterned layer represents the absorbing Si3N4 film covering
    the bottom of each etched rectangle.  The surrounding material in that
    thin layer and the finite h2 slab are ZnSe; KCl is the semi-infinite
    substrate in Fig. 1.  This ordering follows the paper's statement that
    h1 is the modulated ZnSe thickness and h2 the nonmodulated slab thickness.
    """
    simulation = asyrcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
    )
    set_materials(simulation)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("KCl")

    simulation.AddLayer("etched_ZnSe", float(h1_um), "ZnSe")
    add_slot_regions(simulation, "etched_ZnSe", "Air")

    simulation.AddLayer("Si3N4_heat_source", sin_thickness_um, "ZnSe")
    add_slot_regions(simulation, "Si3N4_heat_source", "Si3N4")

    simulation.AddLayer("unmodulated_ZnSe", float(h2_um), "ZnSe")
    return simulation


def select_sorted(rows: np.ndarray, polarization: str) -> np.ndarray:
    return np.sort(rows[rows["pol"] == polarization], order="lambda_um")


def safe_dcp(rcp: np.ndarray, lcp: np.ndarray) -> np.ndarray:
    denominator = rcp + lcp
    return np.divide(
        rcp - lcp,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=np.abs(denominator) > 1.0e-12,
    )


# =============================================================================
# Layer 3 -- normal spectrum, emissivity, reflection and transmission
# =============================================================================


def solve_normal_spectrum() -> dict[str, np.ndarray | float]:
    simulation = build_simulation(orders=spectrum_orders)
    raw, thermal = simulation.GetSpectrumAndDirectionalThermalChannelsForAngles(
        wavelengths_um,
        (0.0,),
        ("LCP", "RCP"),
        Phi=0.0,
        Workers=workers,
    )

    raw_lcp = select_sorted(raw, "LCP")
    raw_rcp = select_sorted(raw, "RCP")
    thermal_lcp = select_sorted(thermal, "LCP")
    thermal_rcp = select_sorted(thermal, "RCP")
    emissivity_lcp = np.asarray(thermal_lcp["emissivity"], dtype=float)
    emissivity_rcp = np.asarray(thermal_rcp["emissivity"], dtype=float)

    return {
        "emissivity_lcp": emissivity_lcp,
        "emissivity_rcp": emissivity_rcp,
        "dcp": safe_dcp(emissivity_rcp, emissivity_lcp),
        "absorptivity_lcp": np.asarray(raw_lcp["A"], dtype=float),
        "absorptivity_rcp": np.asarray(raw_rcp["A"], dtype=float),
        "reflection_lcp": np.asarray(raw_lcp["R"], dtype=float),
        "reflection_rcp": np.asarray(raw_rcp["R"], dtype=float),
        "transmission_lcp": np.asarray(raw_lcp["T"], dtype=float),
        "transmission_rcp": np.asarray(raw_rcp["T"], dtype=float),
        "harmonics": float(raw["harmonics"][0]),
    }


# =============================================================================
# Layer 4 -- momentum-resolved DCP and thickness-resolved DCP
# =============================================================================


def thermal_dcp_grid(
    rows: np.ndarray,
    wavelength_grid_um: np.ndarray,
    theta_grid_deg: np.ndarray,
) -> np.ndarray:
    result = np.empty((len(wavelength_grid_um), len(theta_grid_deg)), dtype=float)
    for wavelength_index, wavelength_um in enumerate(wavelength_grid_um):
        wavelength_mask = np.isclose(
            rows["lambda_um"], wavelength_um, rtol=0.0, atol=1.0e-10
        )
        for angle_index, theta_deg in enumerate(theta_grid_deg):
            angle_mask = np.isclose(
                rows["theta_deg"], theta_deg, rtol=0.0, atol=1.0e-10
            )
            selected = rows[wavelength_mask & angle_mask]
            lcp = float(selected[selected["pol"] == "LCP"]["emissivity"][0])
            rcp = float(selected[selected["pol"] == "RCP"]["emissivity"][0])
            result[wavelength_index, angle_index] = float(
                safe_dcp(np.asarray(rcp), np.asarray(lcp))
            )
    return result


def solve_momentum_dcp() -> dict[str, np.ndarray]:
    """Join Gamma-M (negative axis) and Gamma-X (positive axis)."""
    wavelength_grid_um = period_um / reduced_frequency_values
    q_reference = float(np.mean(reduced_frequency_values))
    theta_grid_deg = np.degrees(
        np.arcsin(positive_reduced_k_values / q_reference)
    )
    simulation = build_simulation(orders=map_orders)

    _, x_rows = simulation.GetSpectrumAndDirectionalThermalChannelsForAngles(
        wavelength_grid_um,
        theta_grid_deg,
        ("LCP", "RCP"),
        Phi=0.0,
        Workers=workers,
    )
    _, m_rows = simulation.GetSpectrumAndDirectionalThermalChannelsForAngles(
        wavelength_grid_um,
        theta_grid_deg,
        ("LCP", "RCP"),
        Phi=45.0,
        Workers=workers,
    )
    dcp_x = thermal_dcp_grid(x_rows, wavelength_grid_um, theta_grid_deg)
    dcp_m = thermal_dcp_grid(m_rows, wavelength_grid_um, theta_grid_deg)

    # Actual k*a/(2*pi)=q*sin(theta) differs slightly between q rows.  Interpolate
    # each calculated row onto a regular reduced-k grid for an unambiguous
    # pcolormesh and a directly reusable exported array.
    positive_k_mesh = reduced_frequency_values[:, None] * np.sin(
        np.radians(theta_grid_deg)[None, :]
    )
    regular_positive_k = positive_reduced_k_values
    regular_k = np.concatenate(
        (-regular_positive_k[1:][::-1], regular_positive_k)
    )
    dcp = np.empty((len(reduced_frequency_values), len(regular_k)))
    for row_index in range(len(reduced_frequency_values)):
        actual_positive_k = positive_k_mesh[row_index]
        x_interpolated = np.interp(
            regular_positive_k, actual_positive_k, dcp_x[row_index]
        )
        m_interpolated = np.interp(
            regular_positive_k, actual_positive_k, dcp_m[row_index]
        )
        dcp[row_index] = np.concatenate(
            (m_interpolated[1:][::-1], x_interpolated)
        )
    k_mesh = np.broadcast_to(regular_k[None, :], dcp.shape)
    q_mesh = np.broadcast_to(reduced_frequency_values[:, None], k_mesh.shape)
    return {
        "k_mesh": k_mesh,
        "q_mesh": q_mesh,
        "dcp": dcp,
    }


def solve_thickness_dcp() -> np.ndarray:
    dcp = np.empty(
        (len(thickness_h2_values_um), len(thickness_h1_values_um)),
        dtype=float,
    )
    for h2_index, h2_um in enumerate(thickness_h2_values_um):
        for h1_index, h1_um in enumerate(thickness_h1_values_um):
            simulation = build_simulation(
                orders=thickness_orders,
                h1_um=float(h1_um),
                h2_um=float(h2_um),
            )
            rows = simulation.GetDirectionalThermalChannels(
                (thickness_map_wavelength_um,),
                Theta=0.0,
                Phi=0.0,
                Workers=1,
                Polarizations=("LCP", "RCP"),
            )
            lcp = float(rows[rows["pol"] == "LCP"]["emissivity"][0])
            rcp = float(rows[rows["pol"] == "RCP"]["emissivity"][0])
            dcp[h2_index, h1_index] = float(
                safe_dcp(np.asarray(rcp), np.asarray(lcp))
            )
    return dcp


# =============================================================================
# Layer 5 -- angular emission and resonantly driven near fields
# =============================================================================


def solve_directionality() -> dict[str, np.ndarray]:
    simulation = build_simulation(orders=map_orders)
    lcp = np.empty((len(direction_theta_deg), len(direction_phi_deg)))
    rcp = np.empty_like(lcp)
    for phi_index, phi_deg in enumerate(direction_phi_deg):
        for theta_index, theta_deg in enumerate(direction_theta_deg):
            rows = simulation.GetDirectionalThermalChannels(
                (direction_wavelength_um,),
                Theta=float(theta_deg),
                Phi=float(phi_deg),
                Workers=1,
                Polarizations=("LCP", "RCP"),
            )
            lcp[theta_index, phi_index] = float(
                rows[rows["pol"] == "LCP"]["emissivity"][0]
            )
            rcp[theta_index, phi_index] = float(
                rows[rows["pol"] == "RCP"]["emissivity"][0]
            )
    return {"lcp": lcp, "rcp": rcp}


def resonance_indices(normal: dict[str, np.ndarray | float]) -> tuple[int, int]:
    emissivity_lcp = np.asarray(normal["emissivity_lcp"])
    emissivity_rcp = np.asarray(normal["emissivity_rcp"])
    stronger_channel = np.maximum(emissivity_lcp, emissivity_rcp)
    first_window = (wavelengths_um >= 12.25) & (wavelengths_um <= 12.75)
    second_window = (wavelengths_um >= 12.75) & (wavelengths_um <= 13.25)
    first = np.flatnonzero(first_window)[
        int(np.argmax(stronger_channel[first_window]))
    ]
    second = np.flatnonzero(second_window)[
        int(np.argmax(stronger_channel[second_window]))
    ]
    return int(first), int(second)


def solve_driven_fields(
    normal: dict[str, np.ndarray | float],
) -> list[dict[str, np.ndarray | str | float]]:
    simulation = build_simulation(orders=field_orders)
    results: list[dict[str, np.ndarray | str | float]] = []
    for index in resonance_indices(normal):
        absorption_lcp = float(np.asarray(normal["absorptivity_lcp"])[index])
        absorption_rcp = float(np.asarray(normal["absorptivity_rcp"])[index])
        polarization = "LCP" if absorption_lcp >= absorption_rcp else "RCP"
        wavelength_um = float(wavelengths_um[index])
        field = simulation.GetFieldGrid(
            wavelength_um,
            ("Ex", "Ey"),
            Plane="xy",
            Points=field_points,
            fixed_um=patterned_znse_thickness_um + 0.5 * sin_thickness_um,
            Polarization=polarization,
            Theta=0.0,
            Phi=0.0,
            Workers=workers,
        )
        ex = np.asarray(field["Ex"])
        ey = np.asarray(field["Ey"])
        intensity = np.abs(ex) ** 2 + np.abs(ey) ** 2
        circular_phase = np.angle(ex + 1j * ey)
        results.append(
            {
                "wavelength_um": wavelength_um,
                "polarization": polarization,
                "x_um": np.asarray(field["x_um"], dtype=float),
                "y_um": np.asarray(field["y_um"], dtype=float),
                "ex": ex,
                "ey": ey,
                "intensity": intensity,
                "phase": circular_phase,
            }
        )
    return results


# =============================================================================
# Layer 6 -- numerical reporting, data export and one summary figure
# =============================================================================


def nearest_index(value: float) -> int:
    return int(np.argmin(np.abs(wavelengths_um - value)))


def print_comparison(normal: dict[str, np.ndarray | float]) -> None:
    print(f"normal-spectrum harmonics={int(normal['harmonics'])}")
    for wavelength_um, paper_dcp in zip(
        paper_resonances_um, paper_dcp_at_resonances
    ):
        index = nearest_index(wavelength_um)
        print(
            f"  {wavelengths_um[index]:.3f} um: "
            f"e_LCP={np.asarray(normal['emissivity_lcp'])[index]:.5f}, "
            f"e_RCP={np.asarray(normal['emissivity_rcp'])[index]:.5f}, "
            f"DCP={np.asarray(normal['dcp'])[index]:+.5f}; "
            f"paper DCP={paper_dcp:+.2f}"
        )
    dcp = np.asarray(normal["dcp"])
    for index in resonance_indices(normal):
        print(
            f"  computed circular resonance: {wavelengths_um[index]:.4f} um, "
            f"DCP={dcp[index]:+.5f}"
        )


def draw_unit_cell(axis: plt.Axes) -> None:
    axis.add_patch(
        patches.Rectangle(
            (-0.5 * period_um, -0.5 * period_um),
            period_um,
            period_um,
            facecolor="#b18be4",
            edgecolor="black",
            linewidth=1.0,
        )
    )
    for center, angle_deg in chiral_slots():
        lower_left = (
            center[0] - 0.5 * slot_length_um,
            center[1] - 0.5 * slot_width_um,
        )
        rectangle = patches.Rectangle(
            lower_left,
            slot_length_um,
            slot_width_um,
            angle=angle_deg,
            rotation_point="center",
            facecolor="#62d47b",
            edgecolor="#155f27",
            linewidth=1.2,
        )
        axis.add_patch(rectangle)
    axis.set_xlim(-5.2, 5.2)
    axis.set_ylim(-5.2, 5.2)
    axis.set_aspect("equal")
    axis.set_xlabel(r"$x$ ($\mu$m)")
    axis.set_ylabel(r"$y$ ($\mu$m)")
    axis.set_title("(a) C$_4$ chiral unit cell")
    axis.text(
        0.02,
        0.02,
        "purple: ZnSe\ngreen: etched-slot bottom / Si$_3$N$_4$",
        transform=axis.transAxes,
        fontsize=7,
        va="bottom",
    )


def add_slot_outlines(axis: plt.Axes, color: str = "#38ff39") -> None:
    for center, angle_deg in chiral_slots():
        lower_left = (
            center[0] - 0.5 * slot_length_um,
            center[1] - 0.5 * slot_width_um,
        )
        axis.add_patch(
            patches.Rectangle(
                lower_left,
                slot_length_um,
                slot_width_um,
                angle=angle_deg,
                rotation_point="center",
                fill=False,
                edgecolor=color,
                linewidth=0.8,
            )
        )


def plot_field_pair(
    intensity_axis: plt.Axes,
    phase_axis: plt.Axes,
    field: dict[str, np.ndarray | str | float],
    panel_labels: tuple[str, str],
) -> None:
    x_um = np.asarray(field["x_um"])
    y_um = np.asarray(field["y_um"])
    intensity = np.asarray(field["intensity"])
    normalized = intensity / max(float(np.max(intensity)), 1.0e-30)
    intensity_axis.pcolormesh(
        x_um,
        y_um,
        normalized,
        shading="auto",
        cmap="hot",
        vmin=0.0,
        vmax=1.0,
        rasterized=True,
    )
    add_slot_outlines(intensity_axis)
    intensity_axis.set_title(
        f"({panel_labels[0]}) driven $|E|^2$\n"
        f"{float(field['wavelength_um']):.3f} um, {field['polarization']}"
    )

    phase = np.asarray(field["phase"])
    magnitude = np.sqrt(normalized)
    phase_axis.pcolormesh(
        x_um,
        y_um,
        phase,
        shading="auto",
        cmap="hsv",
        vmin=-np.pi,
        vmax=np.pi,
        rasterized=True,
    )
    ex = np.asarray(field["ex"])
    ey = np.asarray(field["ey"])
    stride = 8
    phase_reference = np.angle(ex.flat[int(np.argmax(intensity))])
    ex_snapshot = np.real(ex * np.exp(-1j * phase_reference))
    ey_snapshot = np.real(ey * np.exp(-1j * phase_reference))
    vector_norm = np.hypot(ex_snapshot, ey_snapshot)
    vector_scale = max(float(np.max(vector_norm)), 1.0e-30)
    phase_axis.quiver(
        x_um[::stride],
        y_um[::stride],
        ex_snapshot[::stride, ::stride] / vector_scale,
        ey_snapshot[::stride, ::stride] / vector_scale,
        magnitude[::stride, ::stride],
        cmap="gray",
        scale=18,
        width=0.004,
        pivot="mid",
    )
    add_slot_outlines(phase_axis, color="black")
    phase_axis.set_title(f"({panel_labels[1]}) polarization phase")
    for axis in (intensity_axis, phase_axis):
        axis.set_xlim(-0.5 * period_um, 0.5 * period_um)
        axis.set_ylim(-0.5 * period_um, 0.5 * period_um)
        axis.set_aspect("equal")
        axis.set_xticks((-5, 0, 5))
        axis.set_yticks((-5, 0, 5))


def plot_summary(
    normal: dict[str, np.ndarray | float],
    momentum: dict[str, np.ndarray],
    thickness_dcp: np.ndarray,
    direction: dict[str, np.ndarray],
    fields: list[dict[str, np.ndarray | str | float]],
) -> None:
    figure = plt.figure(figsize=(17.0, 15.0), layout="constrained")
    grid = figure.add_gridspec(3, 4, height_ratios=(1.0, 1.0, 1.0))

    geometry_axis = figure.add_subplot(grid[0, 0])
    spectrum_axis = figure.add_subplot(grid[0, 1:3])
    momentum_axis = figure.add_subplot(grid[0, 3])
    thickness_axis = figure.add_subplot(grid[1, 0])
    rt_axis = figure.add_subplot(grid[1, 1])
    direction_grid = grid[1, 2:4].subgridspec(1, 2)
    direction_axes = (
        figure.add_subplot(direction_grid[0, 0], projection="polar"),
        figure.add_subplot(direction_grid[0, 1], projection="polar"),
    )
    field_axes = [figure.add_subplot(grid[2, column]) for column in range(4)]

    draw_unit_cell(geometry_axis)

    e_lcp = np.asarray(normal["emissivity_lcp"])
    e_rcp = np.asarray(normal["emissivity_rcp"])
    dcp = np.asarray(normal["dcp"])
    spectrum_axis.plot(wavelengths_um, e_lcp, color="blue", label="LCP emissivity")
    spectrum_axis.plot(wavelengths_um, e_rcp, color="red", label="RCP emissivity")
    spectrum_axis.set_xlim(12.0, 13.5)
    spectrum_axis.set_ylim(0.0, max(0.42, 1.05 * float(max(np.max(e_lcp), np.max(e_rcp)))))
    spectrum_axis.set_xlabel(r"Wavelength ($\mu$m)")
    spectrum_axis.set_ylabel("Emissivity")
    spectrum_axis.grid(True, alpha=0.25)
    dcp_axis = spectrum_axis.twinx()
    dcp_axis.plot(wavelengths_um, dcp, color="green", linewidth=1.4, label="DCP")
    dcp_axis.set_ylim(-1.0, 1.0)
    dcp_axis.set_ylabel("DCP", color="green")
    spectrum_axis.set_title("(b) Fig. 2(a): normal circular emissivity")
    handles, labels = spectrum_axis.get_legend_handles_labels()
    handles2, labels2 = dcp_axis.get_legend_handles_labels()
    spectrum_axis.legend(handles + handles2, labels + labels2, frameon=False, loc="upper left")
    for wavelength_um in paper_resonances_um:
        spectrum_axis.axvline(wavelength_um, color="0.55", linewidth=0.6, linestyle=":")

    momentum_image = momentum_axis.pcolormesh(
        momentum["k_mesh"],
        momentum["q_mesh"],
        momentum["dcp"],
        shading="auto",
        cmap="bwr",
        norm=Normalize(-1.0, 1.0),
        rasterized=True,
    )
    momentum_axis.set_xlim(-0.1, 0.1)
    momentum_axis.set_ylim(0.72, 0.83)
    momentum_axis.set_xlabel(r"$k_{\parallel}a/(2\pi)$")
    momentum_axis.set_ylabel(r"$a/\lambda$")
    momentum_axis.set_title("(c) Fig. 3: $\Gamma$-M / $\Gamma$-X DCP")
    momentum_axis.text(-0.09, 0.723, r"M $\leftarrow$", fontsize=8)
    momentum_axis.text(+0.09, 0.723, r"$\rightarrow$ X", ha="right", fontsize=8)
    figure.colorbar(momentum_image, ax=momentum_axis, label="DCP", shrink=0.82)

    thickness_image = thickness_axis.pcolormesh(
        thickness_h1_values_um,
        thickness_h2_values_um,
        thickness_dcp,
        shading="auto",
        cmap="bwr",
        vmin=-1.0,
        vmax=1.0,
        rasterized=True,
    )
    thickness_axis.plot(
        patterned_znse_thickness_um,
        unmodulated_znse_thickness_um,
        marker="o",
        markerfacecolor="yellow",
        markeredgecolor="black",
        markersize=6,
    )
    thickness_axis.set_xlabel(r"$h_1$ ($\mu$m)")
    thickness_axis.set_ylabel(r"$h_2$ ($\mu$m)")
    thickness_axis.set_title(r"(d) Fig. 5(a): DCP at $\lambda=13\,\mu$m")
    figure.colorbar(thickness_image, ax=thickness_axis, label="DCP", shrink=0.82)

    rt_axis.plot(wavelengths_um, normal["reflection_rcp"], "r--", label=r"$R_{RCP}$")
    rt_axis.plot(wavelengths_um, normal["reflection_lcp"], "b--", label=r"$R_{LCP}$")
    rt_axis.plot(wavelengths_um, normal["transmission_rcp"], "r-", label=r"$T_{RCP}$")
    rt_axis.plot(wavelengths_um, normal["transmission_lcp"], "b-", label=r"$T_{LCP}$")
    rt_axis.set_xlim(12.0, 13.5)
    rt_axis.set_ylim(-0.02, 1.02)
    rt_axis.set_xlabel(r"Wavelength ($\mu$m)")
    rt_axis.set_ylabel("Power fraction")
    rt_axis.set_title("(e) Fig. 6(b): total R/T")
    rt_axis.grid(True, alpha=0.25)
    rt_axis.legend(frameon=False, fontsize=8, ncol=2)

    phi_mesh, theta_mesh = np.meshgrid(
        np.radians(direction_phi_deg), direction_theta_deg
    )
    direction_max = max(
        float(np.max(direction["lcp"])), float(np.max(direction["rcp"])), 1.0e-12
    )
    direction_image = None
    for axis, label, values in zip(
        direction_axes,
        ("RCP", "LCP"),
        (direction["rcp"], direction["lcp"]),
    ):
        direction_image = axis.pcolormesh(
            phi_mesh,
            theta_mesh,
            values / direction_max,
            shading="auto",
            cmap="hot",
            vmin=0.0,
            vmax=1.0,
            rasterized=True,
        )
        axis.set_ylim(0.0, 20.0)
        axis.set_yticks((10.0, 20.0))
        axis.set_title(label, pad=10)
    assert direction_image is not None
    figure.colorbar(
        direction_image,
        ax=list(direction_axes),
        label="normalized emissivity",
        shrink=0.7,
        pad=0.08,
    )
    direction_axes[0].text(
        -0.22,
        1.25,
        r"(f) Fig. 7: angular emission at $13\,\mu$m",
        transform=direction_axes[0].transAxes,
        fontsize=11,
    )

    plot_field_pair(field_axes[0], field_axes[1], fields[0], ("g", "h"))
    plot_field_pair(field_axes[2], field_axes[3], fields[1], ("i", "j"))
    field_axes[0].set_ylabel(r"$y$ ($\mu$m)")
    field_axes[2].set_ylabel(r"$y$ ($\mu$m)")
    for axis in field_axes:
        axis.set_xlabel(r"$x$ ($\mu$m)")

    figure.suptitle(
        "Dyakov et al. (2018): magnetic-field-free circular thermal emission\n"
        "RCWA summary -- spectrum, DCP maps, R/T, directionality and driven fields",
        fontsize=15,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def save_data(
    normal: dict[str, np.ndarray | float],
    momentum: dict[str, np.ndarray],
    thickness_dcp: np.ndarray,
    direction: dict[str, np.ndarray],
    fields: list[dict[str, np.ndarray | str | float]],
) -> None:
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        data_path,
        wavelengths_um=wavelengths_um,
        **{f"normal_{key}": value for key, value in normal.items()},
        momentum_k_mesh=momentum["k_mesh"],
        momentum_q_mesh=momentum["q_mesh"],
        momentum_dcp=momentum["dcp"],
        thickness_h1_um=thickness_h1_values_um,
        thickness_h2_um=thickness_h2_values_um,
        thickness_dcp=thickness_dcp,
        direction_theta_deg=direction_theta_deg,
        direction_phi_deg=direction_phi_deg,
        direction_lcp=direction["lcp"],
        direction_rcp=direction["rcp"],
        field_1_wavelength_um=float(fields[0]["wavelength_um"]),
        field_1_intensity=fields[0]["intensity"],
        field_1_phase=fields[0]["phase"],
        field_2_wavelength_um=float(fields[1]["wavelength_um"]),
        field_2_intensity=fields[1]["intensity"],
        field_2_phase=fields[1]["phase"],
    )
    print(f"Saved {data_path}.")


def main() -> dict[str, object]:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"a={period_um:g} um, b={slot_length_um:g} um, "
        f"c={slot_width_um:g} um, h1={patterned_znse_thickness_um:g} um, "
        f"h2={unmodulated_znse_thickness_um:g} um, t_Si3N4={sin_thickness_um:g} um"
    )
    with asyrcwa.timed_step("layer 3/6: normal spectrum and thermal channels"):
        normal = solve_normal_spectrum()
    print_comparison(normal)
    with asyrcwa.timed_step("layer 4/6: Gamma-M/Gamma-X momentum DCP"):
        momentum = solve_momentum_dcp()
    with asyrcwa.timed_step("layer 4/6: h1-h2 thickness DCP"):
        thickness_dcp = solve_thickness_dcp()
    with asyrcwa.timed_step("layer 5/6: angular emission"):
        direction = solve_directionality()
    with asyrcwa.timed_step("layer 5/6: resonantly driven field maps"):
        fields = solve_driven_fields(normal)
    with asyrcwa.timed_step("layer 6/6: save data and summary figure"):
        save_data(normal, momentum, thickness_dcp, direction, fields)
        plot_summary(normal, momentum, thickness_dcp, direction, fields)
    return {
        "normal": normal,
        "momentum": momentum,
        "thickness_dcp": thickness_dcp,
        "direction": direction,
        "fields": fields,
    }


if __name__ == "__main__":
    main()





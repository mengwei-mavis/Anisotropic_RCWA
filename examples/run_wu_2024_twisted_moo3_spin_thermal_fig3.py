"""Reproduce Wu et al., Int. J. Thermal Sciences 197 (2024), Fig. 3.

Article: "Spin-selective thermal radiation with near-perfect circular
dichroism in twisted hyperbolic materials".
DOI: 10.1016/j.ijthermalsci.2023.108853.

The structure is laterally uniform, so retaining only G=(0, 0) is the exact
zero-order Berreman/TMM problem.  The script calculates the absorption,
circular reflection channels, reflection phases, and six electric-field maps,
then places all nine panels in one output figure.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np

import asyrcwa
from asyrcwa.spectrum import measure_peak


# Wu et al., Fig. 1, Fig. 3, and Section 3. Lengths are in micrometres.
top_moo3_thickness_um = 0.57
sio2_thickness_um = 0.89
bottom_moo3_thickness_um = 0.89
ag_thickness_um = 0.20
sio2_refractive_index = 1.45
paper_twist_angle_deg = 9.0

# Equation (1), in the paper's x=[100], y=[001], z=[010] axis order.
moo3_epsilon_inf = (4.0, 5.2, 2.4)
moo3_omega_lo_rad_s = (1.8322e14, 1.6041e14, 1.8925e14)
moo3_omega_to_rad_s = (1.5457e14, 1.0273e14, 1.8058e14)
moo3_damping_rad_s = (7.5398e11, 7.5398e11, 3.7699e11)

# The backend PhononPolariton model takes spectroscopic wavenumbers.  The
# conversion preserves the paper's angular-frequency Lorentz equation exactly.
speed_of_light_cm_s = 2.99792458e10


def angular_frequency_to_wavenumber_cm_inv(values: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(value / (2.0 * np.pi * speed_of_light_cm_s) for value in values)


moo3_parameters = {
    "epsilon_inf": moo3_epsilon_inf,
    "omega_lo_cm_inv": angular_frequency_to_wavenumber_cm_inv(
        moo3_omega_lo_rad_s
    ),
    "omega_to_cm_inv": angular_frequency_to_wavenumber_cm_inv(
        moo3_omega_to_rad_s
    ),
    "damping_cm_inv": angular_frequency_to_wavenumber_cm_inv(
        moo3_damping_rad_s
    ),
}

# The paper specifies a Drude Ag reflector through Ref. [59] but does not print
# its coefficients.  This is the repository's standard mid-infrared Ag fit.
ag_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

theta_deg = 0.0
phi_deg = 0.0
orders = (0, 0)
lattice_um = (1.0, 1.0)
workers = 8

wavelength_min_um = 10.0
wavelength_max_um = 22.0
wavelength_point_count = 2401
wavelengths_um = np.linspace(
    wavelength_min_um,
    wavelength_max_um,
    wavelength_point_count,
)
field_wavelength_um = 20.0
field_x_points = 17
field_z_points = 421

paper_peak_wavelength_um = 20.0
paper_cd_peak = 0.99
paper_fwhm_um = 0.31
paper_q_factor = 64.10

plot_path = (
    project_root / "images" / "wu_2024_twisted_moo3_spin_thermal_fig3.png"
)
figure_size = (12.2, 8.0)
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object = asyrcwa) -> object:
    """Build the optimized alpha-MoO3/SiO2/alpha-MoO3/Ag stack."""
    simulation = rcwa.New(Lattice=lattice_um, Orders=orders)
    simulation.SetMaterialModel("Air", "Air")
    simulation.SetMaterial("SiO2", sio2_refractive_index**2 + 0.0j)

    # Equation (2) writes eps_xy=(eps_y-eps_x) sin(beta) cos(beta).  The
    # backend's active tensor-rotation convention uses the opposite sign, so
    # -beta represents the same physical top-crystal orientation.
    simulation.SetMaterialModel(
        "alpha_MoO3_top",
        "PhononPolariton",
        {**moo3_parameters, "twist_deg": -paper_twist_angle_deg},
    )
    simulation.SetMaterialModel(
        "alpha_MoO3_bottom",
        "PhononPolariton",
        moo3_parameters,
    )
    simulation.SetMaterialModel("Ag", "Drude", ag_parameters)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("Air")

    simulation.AddLayer(
        "top_alpha_MoO3",
        top_moo3_thickness_um,
        "alpha_MoO3_top",
    )
    simulation.AddLayer("SiO2", sio2_thickness_um, "SiO2")
    simulation.AddLayer(
        "bottom_alpha_MoO3",
        bottom_moo3_thickness_um,
        "alpha_MoO3_bottom",
    )
    simulation.AddLayer("Ag_reflector", ag_thickness_um, "Ag")
    return simulation


def complex_amplitude(
    rows: np.ndarray,
    block: str,
    out_polarization: str,
    in_polarization: str,
) -> np.ndarray:
    selected = rows[
        (rows["block"] == block)
        & (rows["out_pol"] == out_polarization)
        & (rows["in_pol"] == in_polarization)
    ]
    if len(selected) != wavelength_point_count:
        raise RuntimeError(
            f"incomplete {block}_{out_polarization}{in_polarization} amplitude"
        )
    if not np.allclose(
        selected["lambda_um"],
        wavelengths_um,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise RuntimeError("zero-order amplitude wavelengths are misaligned")
    return np.asarray(selected["value_re"]) + 1j * np.asarray(
        selected["value_im"]
    )


def solve_spectrum(simulation: object) -> dict[str, np.ndarray | float]:
    """Calculate the paper's incident:reflected circular channels."""
    rows = simulation.GetZeroOrderAmplitudes(
        wavelengths_um,
        Theta=theta_deg,
        Phi=phi_deg,
        Workers=workers,
    )

    r_te_te = complex_amplitude(rows, "R", "TE", "TE")
    r_te_tm = complex_amplitude(rows, "R", "TE", "TM")
    r_tm_te = complex_amplitude(rows, "R", "TM", "TE")
    r_tm_tm = complex_amplitude(rows, "R", "TM", "TM")

    # At normal incidence with phi=0, TE is Cartesian y.  Reflected TM points
    # along -x, which gives the two signs in the Cartesian reflection matrix.
    r_xx = -r_tm_tm
    r_xy = -r_tm_te
    r_yx = r_te_tm
    r_yy = r_te_te

    # Circular matrix rows are reflected (+,-), columns are incident (+,-).
    # The backend's +/- states at normal incidence correspond to RCP/LCP in
    # the observer-facing convention used in the paper's Fig. 3.
    r_rr = 0.5 * (r_xx + r_yy + 1j * (r_xy - r_yx))
    r_lr = 0.5 * (r_xx - r_yy - 1j * (r_xy + r_yx))
    r_rl = 0.5 * (r_xx - r_yy + 1j * (r_xy + r_yx))
    r_ll = 0.5 * (r_xx + r_yy - 1j * (r_xy - r_yx))

    reflectance_rr = np.abs(r_rr) ** 2
    reflectance_rl = np.abs(r_rl) ** 2
    reflectance_lr = np.abs(r_lr) ** 2
    reflectance_ll = np.abs(r_ll) ** 2
    absorption_rcp = 1.0 - reflectance_rr - reflectance_rl
    absorption_lcp = 1.0 - reflectance_lr - reflectance_ll
    circular_dichroism = np.abs(absorption_lcp - absorption_rcp)

    # Paper Eq. (4)-(5) uses exp(+i*omega*t), whereas the backend uses
    # exp(-i*omega*t).  Complex conjugation changes only the plotted phase.
    phase_rr = np.angle(np.conj(r_rr))
    phase_rl = np.angle(np.conj(r_rl))
    phase_lr = np.angle(np.conj(r_lr))
    phase_ll = np.angle(np.conj(r_ll))

    transmission_rows = rows[rows["block"] == "T"]
    max_transmission_channel = float(
        np.max(transmission_rows["magnitude"] ** 2)
    )
    return {
        "A_RCP": absorption_rcp,
        "A_LCP": absorption_lcp,
        "CD": circular_dichroism,
        "R_RR": reflectance_rr,
        "R_RL": reflectance_rl,
        "R_LR": reflectance_lr,
        "R_LL": reflectance_ll,
        "phase_RR": phase_rr,
        "phase_RL": phase_rl,
        "phase_LR": phase_lr,
        "phase_LL": phase_ll,
        "max_T_channel": max_transmission_channel,
    }


def solve_fields(
    simulation: object,
) -> tuple[np.ndarray, np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Calculate |E|, |Ex|, and |Ey| for LCP and RCP incidence."""
    fields: dict[str, dict[str, np.ndarray]] = {}
    x_um = np.empty(0)
    depth_um = np.empty(0)
    for polarization in ("LCP", "RCP"):
        grid = simulation.GetFieldGrid(
            field_wavelength_um,
            ("E", "Ex", "Ey"),
            Plane="xz",
            Points=(field_x_points, field_z_points),
            Padding=(0.0, 0.0),
            Polarization=polarization,
            Theta=theta_deg,
            Phi=phi_deg,
            Workers=workers,
        )
        x_um = np.asarray(grid["x_um"], dtype=float)
        depth_um = np.asarray(grid["z_um"], dtype=float)
        fields[polarization] = {
            component: np.abs(np.asarray(grid[component]))
            for component in ("E", "Ex", "Ey")
        }
    return x_um, depth_um, fields


def print_comparison(spectrum: dict[str, np.ndarray | float]) -> None:
    cd = np.asarray(spectrum["CD"])
    peak = measure_peak(
        wavelengths_um,
        cd,
        window_um=(19.4, 20.6),
    )
    peak_q = peak.wavelength_um / peak.fwhm_um
    index = int(np.argmin(np.abs(wavelengths_um - paper_peak_wavelength_um)))
    print(
        f"At {wavelengths_um[index]:.3f} um: "
        f"A_RCP={np.asarray(spectrum['A_RCP'])[index]:.6f}, "
        f"A_LCP={np.asarray(spectrum['A_LCP'])[index]:.6f}, "
        f"CD={cd[index]:.6f}; paper CD={paper_cd_peak:.2f}"
    )
    print(
        f"Computed CD peak={peak.value:.6f} at {peak.wavelength_um:.6f} um, "
        f"FWHM={peak.fwhm_um:.6f} um, Q={peak_q:.3f}; paper "
        f"FWHM={paper_fwhm_um:.2f} um, Q={paper_q_factor:.2f}"
    )
    print(
        f"Maximum single zero-order transmission channel="
        f"{float(spectrum['max_T_channel']):.3e}"
    )


def add_layer_boundaries(axis: plt.Axes) -> None:
    interfaces_um = np.cumsum(
        (
            top_moo3_thickness_um,
            sio2_thickness_um,
            bottom_moo3_thickness_um,
        )
    )
    for interface_um in interfaces_um:
        axis.axhline(-interface_um, color="white", linewidth=0.8, alpha=0.9)


def plot_figure(
    spectrum: dict[str, np.ndarray | float],
    x_um: np.ndarray,
    depth_um: np.ndarray,
    fields: dict[str, dict[str, np.ndarray]],
) -> None:
    figure = plt.figure(figsize=figure_size, layout="constrained")
    outer = figure.add_gridspec(
        3,
        2,
        width_ratios=(1.62, 1.0),
        wspace=0.08,
        hspace=0.08,
    )
    spectrum_axes = [figure.add_subplot(outer[index, 0]) for index in range(3)]
    field_grid = outer[:, 1].subgridspec(2, 3, wspace=0.03, hspace=0.08)
    field_axes = np.asarray(
        [
            [figure.add_subplot(field_grid[row, column]) for column in range(3)]
            for row in range(2)
        ]
    )

    colors = {
        "RCP": "#f47c20",
        "LCP": "#14a8df",
        "CD": "#9acd32",
        "RR": "#e6c900",
        "RL": "#f47c20",
        "LR": "#00b9f2",
        "LL": "#1167d8",
    }

    axis_a, axis_b, axis_c = spectrum_axes
    axis_a.plot(
        wavelengths_um,
        spectrum["A_RCP"],
        color=colors["RCP"],
        linewidth=1.35,
        label="RCP",
    )
    axis_a.plot(
        wavelengths_um,
        spectrum["A_LCP"],
        color=colors["LCP"],
        linewidth=1.35,
        label="LCP",
    )
    axis_a.plot(
        wavelengths_um,
        spectrum["CD"],
        color=colors["CD"],
        linewidth=1.25,
        linestyle="--",
        label="CD",
    )
    axis_a.set_ylabel("Absorption / CD")
    axis_a.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)

    reflection_styles = (
        ("R_RL", "RL: RCP$\\to$LCP", colors["RL"], "-"),
        ("R_RR", "RR: RCP$\\to$RCP", colors["RR"], "-"),
        ("R_LR", "LR: LCP$\\to$RCP", colors["LR"], "--"),
        ("R_LL", "LL: LCP$\\to$LCP", colors["LL"], "--"),
    )
    for key, label, color, linestyle in reflection_styles:
        axis_b.plot(
            wavelengths_um,
            spectrum[key],
            color=color,
            linewidth=1.25,
            linestyle=linestyle,
            label=label,
        )
    axis_b.set_ylabel("Reflectance")
    axis_b.legend(frameon=False, fontsize=7.2, loc="lower right", ncol=2)

    phase_styles = (
        ("phase_RL", "Arg(RL)", colors["RL"], "-"),
        ("phase_RR", "Arg(RR)", colors["RR"], "-"),
        ("phase_LR", "Arg(LR)", colors["LR"], "--"),
        ("phase_LL", "Arg(LL)", colors["LL"], "--"),
    )
    for key, label, color, linestyle in phase_styles:
        axis_c.plot(
            wavelengths_um,
            spectrum[key],
            color=color,
            linewidth=1.15,
            linestyle=linestyle,
            label=label,
        )
    axis_c.set_ylabel("Phase (rad)")
    axis_c.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    axis_c.set_ylim(-np.pi, np.pi)
    axis_c.set_yticks((-np.pi, 0.0, np.pi), (r"$-\pi$", "0", r"$\pi$"))
    axis_c.legend(frameon=False, fontsize=7.2, loc="upper center", ncol=2)

    for label, axis in zip(("(a)", "(b)", "(c)"), spectrum_axes):
        axis.set_xlim(wavelength_min_um, wavelength_max_um)
        axis.grid(True, color="#d8d8d8", linewidth=0.55, alpha=0.65)
        axis.tick_params(direction="in", labelsize=8)
        axis.text(
            -0.10,
            1.02,
            label,
            transform=axis.transAxes,
            fontsize=11,
            fontweight="bold",
            va="bottom",
        )
    for axis in (axis_a, axis_b):
        axis.set_ylim(-0.015, 1.02)
        axis.tick_params(labelbottom=False)

    global_field_max = max(
        float(np.max(value))
        for polarization_fields in fields.values()
        for value in polarization_fields.values()
    )
    if global_field_max <= 0.0:
        raise RuntimeError("computed electric field is identically zero")

    paper_vertical_um = -depth_um
    components = ("E", "Ex", "Ey")
    panel_labels = (("d", "e", "f"), ("g", "h", "i"))
    mesh = None
    for row, polarization in enumerate(("LCP", "RCP")):
        for column, component in enumerate(components):
            axis = field_axes[row, column]
            normalized = fields[polarization][component] / global_field_max
            mesh = axis.pcolormesh(
                x_um,
                paper_vertical_um,
                normalized,
                shading="auto",
                cmap="magma",
                vmin=0.0,
                vmax=1.0,
                rasterized=True,
            )
            add_layer_boundaries(axis)
            component_label = "E" if component == "E" else component
            axis.text(
                0.5,
                0.965,
                rf"({panel_labels[row][column]}) $|{component_label}|$",
                transform=axis.transAxes,
                ha="center",
                va="top",
                fontsize=9,
                color="white",
                fontweight="bold",
            )
            axis.set_xlim(float(x_um[0]), float(x_um[-1]))
            axis.set_ylim(float(paper_vertical_um[-1]), float(paper_vertical_um[0]))
            axis.set_xticks([])
            axis.set_yticks([])
            for spine in axis.spines.values():
                spine.set_linewidth(0.8)
        field_axes[row, 1].text(
            0.5,
            1.035,
            polarization,
            transform=field_axes[row, 1].transAxes,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    layer_centers_um = -np.asarray(
        (
            0.5 * top_moo3_thickness_um,
            top_moo3_thickness_um + 0.5 * sio2_thickness_um,
            top_moo3_thickness_um
            + sio2_thickness_um
            + 0.5 * bottom_moo3_thickness_um,
            top_moo3_thickness_um
            + sio2_thickness_um
            + bottom_moo3_thickness_um
            + 0.5 * ag_thickness_um,
        )
    )
    total_thickness_um = (
        top_moo3_thickness_um
        + sio2_thickness_um
        + bottom_moo3_thickness_um
        + ag_thickness_um
    )
    for row in range(2):
        for center_um, layer_label in zip(
            layer_centers_um,
            (r"$\alpha$-MoO$_3$", "SiO$_2$", r"$\alpha$-MoO$_3$", "Ag"),
        ):
            field_axes[row, 0].text(
                -0.08,
                1.0 + center_um / total_thickness_um,
                layer_label,
                transform=field_axes[row, 0].transAxes,
                ha="right",
                va="center",
                rotation=90,
                fontsize=6.6,
            )

    assert mesh is not None
    colorbar = figure.colorbar(
        mesh,
        ax=field_axes.ravel().tolist(),
        orientation="horizontal",
        fraction=0.035,
        pad=0.035,
        aspect=30,
    )
    colorbar.set_ticks((0.0, 1.0))
    colorbar.set_ticklabels(("Min", "Max"))
    colorbar.set_label("Electric-field magnitude (common normalized scale)", fontsize=8)
    colorbar.ax.tick_params(labelsize=7, length=2)

    figure.suptitle(
        r"Wu et al. (2024), Fig. 3: twisted $\alpha$-MoO$_3$/SiO$_2$/"
        r"$\alpha$-MoO$_3$/Ag",
        fontsize=12,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def main() -> dict[str, np.ndarray | float]:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Structure: alpha-MoO3(0.57 um, beta=9 deg) / SiO2(0.89 um) / "
        "alpha-MoO3(0.89 um) / Ag(0.20 um); normal incidence"
    )
    simulation = build_simulation()
    with asyrcwa.timed_step("solve Fig. 3(a-c) spectrum and Jones channels"):
        spectrum = solve_spectrum(simulation)
    print_comparison(spectrum)
    with asyrcwa.timed_step("solve Fig. 3(d-i) electric-field maps"):
        x_um, depth_um, fields = solve_fields(simulation)
    with asyrcwa.timed_step("plot all Fig. 3 results in one figure"):
        plot_figure(spectrum, x_um, depth_um, fields)
    return spectrum


if __name__ == "__main__":
    main()

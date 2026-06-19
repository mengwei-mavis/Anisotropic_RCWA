from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np
from matplotlib import patches


import asyrcwa
from asyrcwa.spectrum import solve_fr, summarize_fr


# Parameters from Wang et al., "Graphene tunable dual-band nonreciprocal
# thermal emitter under TE polarization", Int. J. Thermal Sciences 203 (2024)
# 109124. Target figures: Fig. 2-Fig. 16, TE polarization.
#
# Solver-space model used here:
#   Air superstrate
#   |__ graphene lamellar sheet on top of the Ag ridge footprint
#   |__ Ag lamellar grating
#   |__ magnetized InAs layer
#   |__ Ag reflector
#   |__ Air backing
#
# The 1D lamellar graphene/Ag pattern is represented with AddGratingLayer, so
# the backend uses analytic Fourier coefficients instead of a sampled grid.
period_um = 11.47
ridge_width_um = 7.30
duty_cycle = ridge_width_um / period_um
Ag_grating_height_um = 0.24
InAs_height_um = 1.86
Ag_reflector_height_um = 0.20
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3

theta_deg = 23.0
phi_deg = 59.0
magnetic_field_t = 3.0
graphene_fermi_ev = 0.24
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 1.0
graphene_model = "GrapheneKubo"

Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
InAs_eps_inf = 12.37
InAs_carrier_density_cm3 = 7.8e17
InAs_effective_mass_ratio = 0.033
InAs_damping_rate_rad_s = 1.55e11

orders = (30, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 501
wavelengths_um = np.linspace(13.5, 15.5, wavelength_points)
polarizations = ("TE",)

fermi_sweep_ev = (0.14, 0.34, 0.54, 0.74)
magnetic_comparison_t = (0.0, 3.0)
Ag_grating_height_sweep_um = (0.14, 0.24, 0.34)
InAs_height_sweep_um = (1.81, 1.86, 1.91)
ridge_width_sweep_um = (7.20, 7.30, 7.40)
period_sweep_um = (11.37, 11.47, 11.57)
phi_sweep_deg = (57.0, 58.0, 59.0, 60.0, 61.0)
magnetic_sweep_t = (2.0, 3.0, 4.0)

field_wavelengths_um = (13.845, 14.005, 15.110, 15.320)
field_thetas_deg = (+theta_deg, -theta_deg)
field_x_points = 91
field_z_points = 81
# Fig. 7-Fig. 10 use an upward-positive z axis and include air above the
# grating and below the finite stack. The stack bottom is at z ~= 0.8 um in
# the paper panels, so the top graphene surface is near z ~= 3.1 um.
paper_field_z_min_um = 0.40
paper_field_z_max_um = 4.10
paper_field_stack_bottom_z_um = 0.80

angle_points = 61
angle_scan_deg = np.linspace(-89.0, 89.0, angle_points)
angle_heatmap_wavelength_points = 81
angle_heatmap_wavelengths_um = np.linspace(13.5, 15.5, angle_heatmap_wavelength_points)

spectrum_markers_um = field_wavelengths_um

plot_path = project_root / "images" / "wang_2024_graphene_tunable_te_all_spectra_fields.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Wang 2024 graphene/Ag/InAs TE all-figure reproduction: "
        f"orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"phi={phi_deg:g} deg, B={magnetic_field_t:g} T, "
        f"Ef={graphene_fermi_ev:g} eV, d={period_um:g} um, w={ridge_width_um:g} um."
    )

    with asyrcwa.timed_step("solve Fig. 2 TE spectrum"):
        base_spectrum = solve_case_spectrum(rcwa)
        summarize_fr(base_spectrum, polarizations, include_peak_values=True)
        report_peak_summary(base_spectrum, "Fig. 2 base")

    with asyrcwa.timed_step("solve Fig. 3 zero-order diffraction"):
        zero_orders = solve_zero_order_reflectance(rcwa)

    with asyrcwa.timed_step("solve Fig. 4-Fig. 5 tuning spectra"):
        fermi_spectra = {
            value: solve_case_spectrum(rcwa, graphene_fermi_ev=value)
            for value in fermi_sweep_ev
        }
        magnetic_comparison_spectra = {
            value: solve_case_spectrum(rcwa, magnetic_field_t=value)
            for value in magnetic_comparison_t
        }

    with asyrcwa.timed_step("solve Fig. 11-Fig. 16 geometry and B sweeps"):
        h1_spectra = {
            value: solve_case_spectrum(rcwa, Ag_grating_height_um=value)
            for value in Ag_grating_height_sweep_um
        }
        h2_spectra = {
            value: solve_case_spectrum(rcwa, InAs_height_um=value)
            for value in InAs_height_sweep_um
        }
        width_spectra = {
            value: solve_case_spectrum(rcwa, ridge_width_um=value)
            for value in ridge_width_sweep_um
        }
        period_spectra = {
            value: solve_case_spectrum(
                rcwa,
                period_um=value,
                ridge_width_um=min(ridge_width_um, value * 0.95),
            )
            for value in period_sweep_um
        }
        phi_spectra = {value: solve_case_spectrum(rcwa, phi_deg=value) for value in phi_sweep_deg}
        magnetic_sweep_spectra = {
            value: solve_case_spectrum(rcwa, magnetic_field_t=value)
            for value in magnetic_sweep_t
        }

    with asyrcwa.timed_step("solve Fig. 6 angular spectra"):
        angle_curves = solve_angle_curves(rcwa)
        angle_heatmap = solve_angle_heatmap(rcwa)

    with asyrcwa.timed_step("solve Fig. 7-Fig. 10 |Ey|^2 field maps"):
        field_maps = solve_field_maps(rcwa)

    with asyrcwa.timed_step("plot combined reproduction"):
        plot_combined_figure(
            base_spectrum,
            zero_orders,
            fermi_spectra,
            magnetic_comparison_spectra,
            h1_spectra,
            h2_spectra,
            width_spectra,
            period_spectra,
            phi_spectra,
            magnetic_sweep_spectra,
            angle_curves,
            angle_heatmap,
            field_maps,
        )


def build_simulation(
    rcwa: object,
    *,
    Ag_grating_height_um: float = Ag_grating_height_um,
    InAs_height_um: float = InAs_height_um,
    Ag_reflector_height_um: float = Ag_reflector_height_um,
    period_um: float = period_um,
    ridge_width_um: float = ridge_width_um,
    magnetic_field_t: float = magnetic_field_t,
    graphene_fermi_ev: float = graphene_fermi_ev,
) -> object:
    validate_geometry(period_um, ridge_width_um)
    fill_factor = ridge_width_um / period_um
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    graphene_parameters = {
        "fermi_energy_ev": graphene_fermi_ev,
        "temperature_k": graphene_temperature_k,
        "tau_ps": graphene_relaxation_time_ps,
        "thickness_nm": graphene_thickness_nm,
    }
    InAs_parameters = {
        "magnetic_field_t": magnetic_field_t,
        "eps_inf": InAs_eps_inf,
        "carrier_density_cm3": InAs_carrier_density_cm3,
        "effective_mass_ratio": InAs_effective_mass_ratio,
        "damping_rate_rad_s": InAs_damping_rate_rad_s,
    }
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddGratingLayer(
        "Graphene_grating",
        graphene_height_um,
        "Graphene",
        "Air",
        fill_factor,
        Period=period_um,
        PeriodY=period_um,
    )
    sim.AddGratingLayer(
        "Ag_grating",
        Ag_grating_height_um,
        "Ag",
        "Air",
        fill_factor,
        Period=period_um,
        PeriodY=period_um,
    )
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Ag_reflector", Ag_reflector_height_um, "Ag")
    return sim


def solve_case_spectrum(
    rcwa: object,
    *,
    Ag_grating_height_um: float = Ag_grating_height_um,
    InAs_height_um: float = InAs_height_um,
    Ag_reflector_height_um: float = Ag_reflector_height_um,
    period_um: float = period_um,
    ridge_width_um: float = ridge_width_um,
    magnetic_field_t: float = magnetic_field_t,
    graphene_fermi_ev: float = graphene_fermi_ev,
    phi_deg: float = phi_deg,
    wavelengths: np.ndarray = wavelengths_um,
) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=lambda rcwa_module: build_simulation(
            rcwa_module,
            Ag_grating_height_um=Ag_grating_height_um,
            InAs_height_um=InAs_height_um,
            Ag_reflector_height_um=Ag_reflector_height_um,
            period_um=period_um,
            ridge_width_um=ridge_width_um,
            magnetic_field_t=magnetic_field_t,
            graphene_fermi_ev=graphene_fermi_ev,
        ),
        wavelengths_um=wavelengths,
        polarizations=polarizations,
        angles_deg=spectrum_angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=spectrum_workers_per_angle,
    )


def solve_zero_order_reflectance(rcwa: object) -> dict[float, np.ndarray]:
    sim = build_simulation(rcwa)
    rows = sim.GetDiffractionOrdersForAngles(
        wavelengths_um,
        spectrum_angles_deg,
        ["TE"],
        Phi=phi_deg,
        Workers=workers,
    )
    curves: dict[float, np.ndarray] = {}
    for angle_deg in spectrum_angles_deg:
        selected = rows[
            np.isclose(rows["theta_deg"], angle_deg, atol=1e-10)
            & (rows["pol"] == "TE")
            & (rows["m"] == 0)
            & (rows["n"] == 0)
        ]
        selected = selected[np.argsort(selected["lambda_um"])]
        if len(selected) != len(wavelengths_um):
            raise RuntimeError(f"missing zero-order rows for theta={angle_deg:g} deg")
        curves[float(angle_deg)] = np.asarray(selected["R"], dtype=np.float64)
    return curves


def solve_angle_curves(rcwa: object) -> dict[float, np.ndarray]:
    sim = build_simulation(rcwa)
    rows = sim.GetSpectrumForAngles(
        field_wavelengths_um,
        angle_scan_deg,
        ["TE"],
        Phi=phi_deg,
        Workers=workers,
    )
    curves: dict[float, np.ndarray] = {}
    for wavelength_um in field_wavelengths_um:
        selected = rows[
            np.isclose(rows["lambda_um"], wavelength_um, atol=1e-10)
            & (rows["pol"] == "TE")
        ]
        selected = selected[np.argsort(selected["theta_deg"])]
        if len(selected) != len(angle_scan_deg):
            raise RuntimeError(f"missing angle rows for lambda={wavelength_um:g} um")
        curves[float(wavelength_um)] = np.asarray(selected["A"], dtype=np.float64)
    return curves


def solve_angle_heatmap(rcwa: object) -> np.ndarray:
    sim = build_simulation(rcwa)
    rows = sim.GetSpectrumForAngles(
        angle_heatmap_wavelengths_um,
        angle_scan_deg,
        ["TE"],
        Phi=phi_deg,
        Workers=workers,
    )
    grid = np.empty((len(angle_heatmap_wavelengths_um), len(angle_scan_deg)))
    for i, wavelength_um in enumerate(angle_heatmap_wavelengths_um):
        selected = rows[
            np.isclose(rows["lambda_um"], wavelength_um, atol=1e-10)
            & (rows["pol"] == "TE")
        ]
        selected = selected[np.argsort(selected["theta_deg"])]
        if len(selected) != len(angle_scan_deg):
            raise RuntimeError(f"missing heatmap rows for lambda={wavelength_um:g} um")
        grid[i, :] = np.asarray(selected["A"], dtype=np.float64)
    return grid


def solve_field_maps(rcwa: object) -> dict[tuple[float, float], np.ndarray]:
    sim = build_simulation(rcwa)
    z_min_solver_um = solver_z_from_paper_z(paper_field_z_max_um)
    z_max_solver_um = solver_z_from_paper_z(paper_field_z_min_um)
    maps: dict[tuple[float, float], np.ndarray] = {}
    for wavelength_um in field_wavelengths_um:
        for incidence_theta_deg in field_thetas_deg:
            print(
                f"  |Ey|^2 lambda={wavelength_um:.3f} um, "
                f"theta={incidence_theta_deg:+.0f} deg"
            )
            field = sim.GetFieldPlane(
                wavelength_um,
                "TE",
                incidence_theta_deg,
                phi_deg,
                ["Ey"],
                "xz",
                -0.5 * period_um,
                +0.5 * period_um,
                field_x_points,
                z_min_solver_um,
                z_max_solver_um,
                field_z_points,
                0.0,
                Workers=workers,
            )
            rows = field[field["component"] == "Ey"]
            if len(rows) != field_x_points * field_z_points:
                raise RuntimeError("unexpected Ey field row count")
            order = np.lexsort((rows["iu"], rows["iv"]))
            values = rows["magnitude"][order].reshape(field_z_points, field_x_points)
            maps[(float(wavelength_um), float(incidence_theta_deg))] = values**2
    return maps


def plot_combined_figure(
    base_spectrum: np.ndarray,
    zero_orders: dict[float, np.ndarray],
    fermi_spectra: dict[float, np.ndarray],
    magnetic_comparison_spectra: dict[float, np.ndarray],
    h1_spectra: dict[float, np.ndarray],
    h2_spectra: dict[float, np.ndarray],
    width_spectra: dict[float, np.ndarray],
    period_spectra: dict[float, np.ndarray],
    phi_spectra: dict[float, np.ndarray],
    magnetic_sweep_spectra: dict[float, np.ndarray],
    angle_curves: dict[float, np.ndarray],
    angle_heatmap: np.ndarray,
    field_maps: dict[tuple[float, float], np.ndarray],
) -> None:
    fig = plt.figure(figsize=(22.0, 24.0), constrained_layout=True)
    outer = fig.add_gridspec(5, 1, height_ratios=(1.0, 1.0, 1.0, 1.10, 1.25))

    row0 = outer[0].subgridspec(1, 3)
    row1 = outer[1].subgridspec(1, 4)
    row2 = outer[2].subgridspec(1, 4)
    row3 = outer[3].subgridspec(1, 1)
    field_grid = outer[4].subgridspec(2, 4)

    axes0 = [fig.add_subplot(row0[0, i]) for i in range(3)]
    axes1 = [fig.add_subplot(row1[0, i]) for i in range(4)]
    axes2 = [fig.add_subplot(row2[0, i]) for i in range(4)]
    heatmap_ax = fig.add_subplot(row3[0, 0])
    field_axes = [[fig.add_subplot(field_grid[i, j]) for j in range(4)] for i in range(2)]

    plot_base_spectrum(axes0[0], base_spectrum)
    plot_zero_order(axes0[1], zero_orders)
    plot_sweep(
        axes0[2],
        magnetic_comparison_spectra,
        value_unit="T",
        title="Fig. 5: magnetic-field switch",
        label_format=lambda value: f"B={value:g} T",
    )

    plot_sweep(
        axes1[0],
        fermi_spectra,
        value_unit="eV",
        title="Fig. 4: graphene Fermi level",
        label_format=lambda value: f"Ef={value:g} eV",
    )
    plot_sweep(
        axes1[1],
        h1_spectra,
        value_unit="um",
        title="Fig. 11: Ag grating height h1",
        label_format=lambda value: f"h1={value:.2f} um",
    )
    plot_sweep(
        axes1[2],
        h2_spectra,
        value_unit="um",
        title="Fig. 12: InAs height h2",
        label_format=lambda value: f"h2={value:.2f} um",
    )
    plot_sweep(
        axes1[3],
        width_spectra,
        value_unit="um",
        title="Fig. 13: ridge width w",
        label_format=lambda value: f"w={value:.2f} um",
    )

    plot_sweep(
        axes2[0],
        period_spectra,
        value_unit="um",
        title="Fig. 14: period d",
        label_format=lambda value: f"d={value:.2f} um",
    )
    plot_sweep(
        axes2[1],
        phi_spectra,
        value_unit="deg",
        title="Fig. 15: azimuth phi",
        label_format=lambda value: f"phi={value:g} deg",
    )
    plot_sweep(
        axes2[2],
        magnetic_sweep_spectra,
        value_unit="T",
        title="Fig. 16: magnetic field B",
        label_format=lambda value: f"B={value:g} T",
    )
    plot_angle_curves(axes2[3], angle_curves)

    plot_angle_heatmap(heatmap_ax, angle_heatmap)
    plot_field_maps(field_axes, field_maps, fig)

    fig.suptitle(
        "Wang et al. 2024 graphene/Ag/InAs dual-band nonreciprocal TE emitter: "
        "spectra, parameter sweeps, angle map, and |Ey|^2 fields",
        fontsize=16,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=210)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def plot_base_spectrum(ax: plt.Axes, spectrum: np.ndarray) -> None:
    rows = te_rows(spectrum)
    ax.plot(rows["lambda_um"], rows["A"], color="#174ea6", linewidth=2.0, label="alpha")
    ax.plot(
        rows["lambda_um"],
        rows["emissivity_same_channel"],
        color="#c5221f",
        linewidth=2.0,
        linestyle="--",
        label="e",
    )
    ax.plot(rows["lambda_um"], rows["eta"], color="#188038", linewidth=1.8, linestyle="-.", label="eta")
    for marker in spectrum_markers_um:
        ax.axvline(marker, color="#777777", linewidth=0.8, alpha=0.35)
    style_spectrum_axis(ax, "Fig. 2: alpha, e, and eta")
    ax.legend(frameon=False, fontsize=8, loc="upper left")


def plot_zero_order(ax: plt.Axes, zero_orders: dict[float, np.ndarray]) -> None:
    colors = {theta_deg: "#174ea6", -theta_deg: "#c5221f"}
    for angle_deg, reflectance in zero_orders.items():
        ax.plot(
            wavelengths_um,
            reflectance,
            linewidth=1.9,
            color=colors.get(angle_deg, None),
            label=f"R00 theta={angle_deg:+.0f} deg",
        )
    for marker in spectrum_markers_um:
        ax.axvline(marker, color="#777777", linewidth=0.8, alpha=0.30)
    style_spectrum_axis(ax, "Fig. 3: zero-order reflection")
    ax.set_ylabel("0th-order efficiency")
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def plot_sweep(
    ax: plt.Axes,
    spectra: dict[float, np.ndarray],
    *,
    value_unit: str,
    title: str,
    label_format: object,
) -> None:
    colors = plt.cm.viridis(np.linspace(0.10, 0.90, len(spectra)))
    for color, (value, spectrum) in zip(colors, sorted(spectra.items())):
        rows = te_rows(spectrum)
        label = label_format(value)
        ax.plot(rows["lambda_um"], rows["A"], color=color, linewidth=1.45, label=label)
        ax.plot(
            rows["lambda_um"],
            rows["emissivity_same_channel"],
            color=color,
            linewidth=1.25,
            linestyle="--",
            alpha=0.88,
        )
    for marker in spectrum_markers_um:
        ax.axvline(marker, color="#777777", linewidth=0.65, alpha=0.24)
    style_spectrum_axis(ax, title)
    ax.text(
        0.02,
        0.05,
        f"solid alpha, dashed e ({value_unit})",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#555555",
        ha="left",
        va="bottom",
    )
    ax.legend(frameon=False, fontsize=7.2, loc="upper right")


def plot_angle_curves(ax: plt.Axes, angle_curves: dict[float, np.ndarray]) -> None:
    colors = ("#174ea6", "#c5221f", "#188038", "#f29900")
    for color, (wavelength_um, absorption) in zip(colors, sorted(angle_curves.items())):
        ax.plot(angle_scan_deg, absorption, color=color, linewidth=1.5, label=f"{wavelength_um:.3f} um")
    ax.axvline(theta_deg, color="#777777", linewidth=0.8, alpha=0.42)
    ax.axvline(-theta_deg, color="#777777", linewidth=0.8, alpha=0.42)
    ax.set_xlim(float(angle_scan_deg.min()), float(angle_scan_deg.max()))
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Incident angle theta (deg)")
    ax.set_ylabel("Absorptivity alpha")
    ax.set_title("Fig. 6: angular alpha cuts")
    ax.grid(True, color="#dddddd", linewidth=0.75, alpha=0.8)
    ax.legend(frameon=False, fontsize=7.4, loc="upper right")


def plot_angle_heatmap(ax: plt.Axes, angle_heatmap: np.ndarray) -> None:
    mesh = ax.pcolormesh(
        angle_scan_deg,
        angle_heatmap_wavelengths_um,
        angle_heatmap,
        shading="auto",
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    ax.axvline(theta_deg, color="white", linewidth=0.8, linestyle="--", alpha=0.75)
    ax.axvline(-theta_deg, color="white", linewidth=0.8, linestyle="--", alpha=0.75)
    for marker in spectrum_markers_um:
        ax.axhline(marker, color="white", linewidth=0.65, alpha=0.45)
    ax.set_xlim(float(angle_scan_deg.min()), float(angle_scan_deg.max()))
    ax.set_ylim(float(angle_heatmap_wavelengths_um.min()), float(angle_heatmap_wavelengths_um.max()))
    ax.set_xlabel("Incident angle theta (deg)")
    ax.set_ylabel("Wavelength (um)")
    ax.set_title("Fig. 6: TE absorptivity map alpha(lambda, theta)")
    colorbar = ax.figure.colorbar(mesh, ax=ax, pad=0.01, shrink=0.92)
    colorbar.set_label("alpha")


def plot_field_maps(
    axes: list[list[plt.Axes]],
    field_maps: dict[tuple[float, float], np.ndarray],
    fig: plt.Figure,
) -> None:
    last_image = None
    for row_index, incidence_theta_deg in enumerate(field_thetas_deg):
        for col_index, wavelength_um in enumerate(field_wavelengths_um):
            ax = axes[row_index][col_index]
            raw_values = field_maps[(float(wavelength_um), float(incidence_theta_deg))]
            panel_scale = float(np.nanmax(raw_values))
            if not np.isfinite(panel_scale) or panel_scale <= 0.0:
                panel_scale = 1.0
            values = raw_values / panel_scale
            last_image = ax.imshow(
                values,
                extent=(
                    -0.5 * period_um,
                    +0.5 * period_um,
                    paper_field_z_min_um,
                    paper_field_z_max_um,
                ),
                origin="upper",
                aspect="equal",
                cmap="hot",
                vmin=0.0,
                vmax=1.0,
            )
            annotate_structure(ax)
            ax.set_title(
                f"Fig. {7 + col_index}: lambda={wavelength_um:.3f} um, "
                f"theta={incidence_theta_deg:+.0f} deg",
                fontsize=8.5,
            )
            ax.set_xlim(-0.5 * period_um, 0.5 * period_um)
            ax.set_ylim(paper_field_z_min_um, paper_field_z_max_um)
            ax.set_xlabel("x (um)")
            if col_index == 0:
                ax.set_ylabel("z (um)")
            else:
                ax.set_ylabel("")
    if last_image is not None:
        flat_axes = [ax for row in axes for ax in row]
        colorbar = fig.colorbar(last_image, ax=flat_axes, shrink=0.72, pad=0.01)
        colorbar.set_label("panel-normalized |Ey|^2")


def annotate_structure(ax: plt.Axes) -> None:
    z_graphene_top = paper_stack_top_z_um()
    z_graphene_bottom = z_graphene_top - graphene_height_um
    z_grating_bottom = z_graphene_bottom - Ag_grating_height_um
    z_inas_bottom = z_grating_bottom - InAs_height_um
    z_reflector_bottom = z_inas_bottom - Ag_reflector_height_um
    half_width = 0.5 * ridge_width_um

    ax.add_patch(
        patches.Rectangle(
            (-half_width, z_grating_bottom),
            ridge_width_um,
            z_graphene_top - z_grating_bottom,
            fill=False,
            edgecolor="white",
            linewidth=0.65,
            alpha=0.82,
        )
    )
    for z_um in (z_graphene_top, z_grating_bottom, z_inas_bottom, z_reflector_bottom):
        ax.axhline(z_um, color="white", linestyle="--", linewidth=0.6, alpha=0.74)
    for x_um in (-half_width, half_width):
        ax.plot(
            [x_um, x_um],
            [z_grating_bottom, z_graphene_top],
            color="white",
            linestyle="--",
            linewidth=0.55,
            alpha=0.75,
        )


def style_spectrum_axis(ax: plt.Axes, title: str) -> None:
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel("Spectrum")
    ax.set_title(title)
    ax.grid(True, color="#dddddd", linewidth=0.75, alpha=0.80)


def te_rows(spectrum: np.ndarray) -> np.ndarray:
    rows = spectrum[spectrum["pol"] == "TE"]
    return rows[np.argsort(rows["lambda_um"])]


def report_peak_summary(spectrum: np.ndarray, label: str) -> None:
    rows = te_rows(spectrum)
    print(f"{label} peak summary:")
    for field, name in (
        ("A", "absorptivity"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        idx = int(np.argmax(rows[field]))
        print(
            f"  TE {name}: lambda={float(rows['lambda_um'][idx]):.4f} um, "
            f"{field}={float(rows[field][idx]):.4f}"
        )


def validate_geometry(period_um: float, ridge_width_um: float) -> None:
    if not 0.0 < ridge_width_um < period_um:
        raise ValueError("ridge_width_um must be positive and smaller than period_um")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")
    if angle_points < 2 or angle_heatmap_wavelength_points < 2:
        raise ValueError("angle grids must have at least two points")
    if field_x_points < 2 or field_z_points < 2:
        raise ValueError("field grids must have at least two points")


def total_stack_height_um() -> float:
    return graphene_height_um + Ag_grating_height_um + InAs_height_um + Ag_reflector_height_um


def paper_stack_top_z_um() -> float:
    return paper_field_stack_bottom_z_um + total_stack_height_um()


def solver_z_from_paper_z(paper_z_um: float) -> float:
    return paper_stack_top_z_um() - paper_z_um


if __name__ == "__main__":
    main()

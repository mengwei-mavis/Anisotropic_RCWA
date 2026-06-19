from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np
from matplotlib import patches


import asyrcwa
from asyrcwa.spectrum import solve_fr, summarize_fr


# Parameters from Li and Wang, "Tunable nonreciprocal thermal emitter based on
# graphene/indium arsenide/silver microstructure", Int. Commun. Heat Mass
# Transfer 157 (2024) 107772, Figs. 2-9 and Table 1.
#
# Solver-space stack:
#   Air
#   |__ graphene lamellar grating, period d, ridge width w, thickness h
#   |__ y-magnetized InAs film, thickness h1
#   |__ Ag reflector, thickness 0.2 um from the text below Fig. 1
#   |__ Air backing
period_um = 10.25
graphene_ridge_width_um = 5.89
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3
InAs_height_um = 1.67
Ag_reflector_height_um = 0.20

theta_deg = 27.0
phi_deg = 72.0
magnetic_field_t = 3.0
graphene_fermi_ev = 1.0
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

orders = (35, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 301
wavelengths_um = np.linspace(15.8, 17.0, wavelength_points)
cmt_wavelengths_um = np.linspace(16.2, 17.0, 221)
polarizations = ("TE",)

period_sweep_um = (10.15, 10.35)
ridge_width_sweep_um = (5.79, 5.99)
InAs_height_sweep_um = (1.62, 1.72)
theta_sweep_deg = (27.0, 37.0)
phi_sweep_deg = (72.0, 62.0)
fermi_sweep_ev = (1.0, 0.9, 0.8)
magnetic_comparison_t = (0.0, 3.0)
magnetic_sweep_t = (2.0, 4.0)

field_wavelength_um = 16.6
field_thetas_deg = (+theta_deg, -theta_deg)
field_components = ("Ey", "Hy")
field_x_points = 121
field_z_points = 71
field_paper_z_min_um = 0.0
field_paper_z_max_um = graphene_height_um + InAs_height_um + Ag_reflector_height_um

reference_points = (
    ("absorptivity peak", "A", 16.60, 0.975),
    ("emissivity peak", "emissivity_same_channel", 16.02, 0.975),
    ("nonreciprocity peak", "eta", 16.60, 0.91),
)

plot_path = project_root / "images" / "li_2024_graphene_inas_ag_all_spectra_fields.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Li 2024 graphene/InAs/Ag all-spectra-fields reproduction: "
        f"orders={orders}, workers={workers}, theta=+/-{theta_deg:g} deg, "
        f"phi={phi_deg:g} deg, B={magnetic_field_t:g} T, "
        f"Ef={graphene_fermi_ev:g} eV."
    )

    with asyrcwa.timed_step("solve Fig. 2 base TE spectrum"):
        base_spectrum = solve_case_spectrum(rcwa)
        summarize_fr(base_spectrum, polarizations, include_peak_values=True)
        report_reference_points(base_spectrum)

    with asyrcwa.timed_step("solve Fig. 3 magnetic-field comparison"):
        magnetic_comparison_spectra = {
            value: solve_case_spectrum(rcwa, magnetic_field_t=value)
            for value in magnetic_comparison_t
        }

    with asyrcwa.timed_step("solve Fig. 6 RCWA/CMT comparison"):
        cmt_spectrum = solve_case_spectrum(rcwa, wavelengths=cmt_wavelengths_um)
        cmt_curve = fitted_critical_coupling_curve(te_rows(cmt_spectrum))

    with asyrcwa.timed_step("solve Fig. 7 geometry and angle sweeps"):
        period_spectra = {
            value: solve_case_spectrum(rcwa, period_um=value)
            for value in period_sweep_um
        }
        ridge_width_spectra = {
            value: solve_case_spectrum(rcwa, graphene_ridge_width_um=value)
            for value in ridge_width_sweep_um
        }
        inas_height_spectra = {
            value: solve_case_spectrum(rcwa, InAs_height_um=value)
            for value in InAs_height_sweep_um
        }
        theta_spectra = {
            value: solve_case_spectrum(rcwa, theta_deg=value)
            for value in theta_sweep_deg
        }
        phi_spectra = {
            value: solve_case_spectrum(rcwa, phi_deg=value)
            for value in phi_sweep_deg
        }

    with asyrcwa.timed_step("solve Fig. 8-Fig. 9 tunability spectra"):
        fermi_spectra = {
            value: solve_case_spectrum(rcwa, graphene_fermi_ev=value)
            for value in fermi_sweep_ev
        }
        magnetic_sweep_spectra = {
            value: solve_case_spectrum(rcwa, magnetic_field_t=value)
            for value in magnetic_sweep_t
        }

    with asyrcwa.timed_step("solve Fig. 4-Fig. 5 field maps"):
        field_maps = solve_field_maps(rcwa)

    with asyrcwa.timed_step("plot combined Fig. 2-Fig. 9 reproduction"):
        plot_combined_figure(
            base_spectrum,
            magnetic_comparison_spectra,
            cmt_spectrum,
            cmt_curve,
            period_spectra,
            ridge_width_spectra,
            inas_height_spectra,
            theta_spectra,
            phi_spectra,
            fermi_spectra,
            magnetic_sweep_spectra,
            field_maps,
        )


def build_simulation(
    rcwa: object,
    *,
    period_um: float = period_um,
    graphene_ridge_width_um: float = graphene_ridge_width_um,
    InAs_height_um: float = InAs_height_um,
    magnetic_field_t: float = magnetic_field_t,
    graphene_fermi_ev: float = graphene_fermi_ev,
) -> object:
    validate_geometry(period_um, graphene_ridge_width_um)
    fill_factor = graphene_ridge_width_um / period_um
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
    sim.SetMaterialModel("InAs", "InAsMagneto", InAs_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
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
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Ag_reflector", Ag_reflector_height_um, "Ag")
    return sim


def solve_case_spectrum(
    rcwa: object,
    *,
    period_um: float = period_um,
    graphene_ridge_width_um: float = graphene_ridge_width_um,
    InAs_height_um: float = InAs_height_um,
    magnetic_field_t: float = magnetic_field_t,
    graphene_fermi_ev: float = graphene_fermi_ev,
    theta_deg: float = theta_deg,
    phi_deg: float = phi_deg,
    wavelengths: np.ndarray = wavelengths_um,
) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=lambda rcwa_module: build_simulation(
            rcwa_module,
            period_um=period_um,
            graphene_ridge_width_um=graphene_ridge_width_um,
            InAs_height_um=InAs_height_um,
            magnetic_field_t=magnetic_field_t,
            graphene_fermi_ev=graphene_fermi_ev,
        ),
        wavelengths_um=wavelengths,
        polarizations=polarizations,
        angles_deg=(+theta_deg, -theta_deg),
        phi_deg=phi_deg,
        workers_per_angle=spectrum_workers_per_angle,
    )


def solve_field_maps(rcwa: object) -> dict[tuple[str, float], np.ndarray]:
    sim = build_simulation(rcwa)
    z_min_solver_um = solver_z_from_paper_z(field_paper_z_max_um)
    z_max_solver_um = solver_z_from_paper_z(field_paper_z_min_um)
    maps: dict[tuple[str, float], np.ndarray] = {}
    for component in field_components:
        for incidence_theta_deg in field_thetas_deg:
            print(
                f"  |{component}|^2 lambda={field_wavelength_um:.3f} um, "
                f"theta={incidence_theta_deg:+.0f} deg"
            )
            field = sim.GetFieldPlane(
                field_wavelength_um,
                "TE",
                incidence_theta_deg,
                phi_deg,
                [component],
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
            rows = field[field["component"] == component]
            if len(rows) != field_x_points * field_z_points:
                raise RuntimeError(f"unexpected {component} field row count")
            order = np.lexsort((rows["iu"], rows["iv"]))
            values = rows["magnitude"][order].reshape(field_z_points, field_x_points)
            maps[(component, float(incidence_theta_deg))] = values**2
    return maps


def fitted_critical_coupling_curve(rows: np.ndarray) -> np.ndarray:
    alpha = np.asarray(rows["A"], dtype=np.float64)
    wavelengths = np.asarray(rows["lambda_um"], dtype=np.float64)
    peak_index = int(np.argmax(alpha))
    omega = angular_frequency_rad_s(wavelengths)
    omega0 = omega[peak_index]
    peak = max(float(alpha[peak_index]), 1e-12)
    half_level = 0.5 * peak
    crossings = np.where(alpha >= half_level)[0]
    if len(crossings) >= 2:
        linewidth = abs(float(omega[crossings[0]] - omega[crossings[-1]]))
        gamma_sum = max(0.5 * linewidth, 1.0e10)
    else:
        gamma_sum = 2.5e12
    return peak * gamma_sum**2 / ((omega - omega0) ** 2 + gamma_sum**2)


def angular_frequency_rad_s(wavelengths_um: np.ndarray) -> np.ndarray:
    speed_of_light_um_s = 2.99792458e14
    return 2.0 * np.pi * speed_of_light_um_s / wavelengths_um


def plot_combined_figure(
    base_spectrum: np.ndarray,
    magnetic_comparison_spectra: dict[float, np.ndarray],
    cmt_spectrum: np.ndarray,
    cmt_curve: np.ndarray,
    period_spectra: dict[float, np.ndarray],
    ridge_width_spectra: dict[float, np.ndarray],
    inas_height_spectra: dict[float, np.ndarray],
    theta_spectra: dict[float, np.ndarray],
    phi_spectra: dict[float, np.ndarray],
    fermi_spectra: dict[float, np.ndarray],
    magnetic_sweep_spectra: dict[float, np.ndarray],
    field_maps: dict[tuple[str, float], np.ndarray],
) -> None:
    fig = plt.figure(figsize=(22.0, 16.5), constrained_layout=True)
    outer = fig.add_gridspec(3, 1, height_ratios=(1.0, 1.0, 1.22))
    top = outer[0].subgridspec(1, 4)
    middle = outer[1].subgridspec(1, 6)
    fields = outer[2].subgridspec(2, 2)

    top_axes = [fig.add_subplot(top[0, i]) for i in range(4)]
    middle_axes = [fig.add_subplot(middle[0, i]) for i in range(6)]
    field_axes = [[fig.add_subplot(fields[i, j]) for j in range(2)] for i in range(2)]

    plot_base_spectrum(top_axes[0], base_spectrum)
    plot_magnetic_comparison(top_axes[1], magnetic_comparison_spectra)
    plot_cmt_comparison(top_axes[2], cmt_spectrum, cmt_curve)
    plot_sweep(
        top_axes[3],
        fermi_spectra,
        title="Fig. 8: graphene Fermi level",
        label_format=lambda value: f"Ef={value:g} eV",
    )

    plot_sweep(
        middle_axes[0],
        period_spectra,
        title="Fig. 7a: period d",
        label_format=lambda value: f"d={value:.2f} um",
    )
    plot_sweep(
        middle_axes[1],
        ridge_width_spectra,
        title="Fig. 7b: ridge width w",
        label_format=lambda value: f"w={value:.2f} um",
    )
    plot_sweep(
        middle_axes[2],
        inas_height_spectra,
        title="Fig. 7c: InAs thickness h1",
        label_format=lambda value: f"h1={value:.2f} um",
    )
    plot_sweep(
        middle_axes[3],
        theta_spectra,
        title="Fig. 7d: incident angle theta",
        label_format=lambda value: f"theta={value:g} deg",
    )
    plot_sweep(
        middle_axes[4],
        phi_spectra,
        title="Fig. 7e: azimuth beta",
        label_format=lambda value: f"beta={value:g} deg",
    )
    plot_sweep(
        middle_axes[5],
        magnetic_sweep_spectra,
        title="Fig. 9: magnetic field B",
        label_format=lambda value: f"B={value:g} T",
    )

    plot_field_maps(field_axes, field_maps, fig)

    fig.suptitle(
        "Li and Wang 2024 graphene/InAs/Ag tunable nonreciprocal thermal emitter: "
        "all spectra and field distributions",
        fontsize=15,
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
    ax.plot(rows["lambda_um"], rows["A"], color="#555555", linewidth=2.1, label="alpha")
    ax.plot(
        rows["lambda_um"],
        rows["emissivity_same_channel"],
        color="#e53935",
        linewidth=1.9,
        linestyle=(0, (3, 3)),
        label="e",
    )
    ax.plot(rows["lambda_um"], rows["eta"], color="#1e63d6", linewidth=1.8, linestyle="-.", label="eta")
    style_spectrum_axis(ax, "Fig. 2: alpha, e, eta")
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def plot_magnetic_comparison(ax: plt.Axes, spectra: dict[float, np.ndarray]) -> None:
    colors = {0.0: "#1e63d6", 3.0: "#555555"}
    for value, spectrum in sorted(spectra.items()):
        rows = te_rows(spectrum)
        if value == 0.0:
            ax.plot(
                rows["lambda_um"],
                rows["A"],
                color=colors[value],
                linewidth=1.8,
                linestyle="-.",
                label="B=0 T, alpha and e",
            )
        else:
            ax.plot(rows["lambda_um"], rows["A"], color=colors[value], linewidth=2.0, label="B=3 T, alpha")
            ax.plot(
                rows["lambda_um"],
                rows["emissivity_same_channel"],
                color="#e53935",
                linewidth=1.8,
                linestyle=(0, (3, 3)),
                label="B=3 T, e",
            )
    style_spectrum_axis(ax, "Fig. 3: B=0 and B=3 T")
    ax.legend(frameon=False, fontsize=7.6, loc="upper right")


def plot_cmt_comparison(ax: plt.Axes, spectrum: np.ndarray, cmt_curve: np.ndarray) -> None:
    rows = te_rows(spectrum)
    ax.plot(rows["lambda_um"], rows["A"], color="#555555", linewidth=2.2, label="RCWA alpha")
    ax.plot(rows["lambda_um"], cmt_curve, color="#ff4b42", linewidth=2.0, linestyle=(0, (2, 3)), label="CMT fit")
    ax.set_xlim(float(cmt_wavelengths_um.min()), float(cmt_wavelengths_um.max()))
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel("alpha")
    ax.set_title("Fig. 6: RCWA and CMT")
    ax.grid(True, color="#dddddd", linewidth=0.75, alpha=0.80)
    ax.legend(frameon=False, fontsize=8, loc="upper right")


def plot_sweep(
    ax: plt.Axes,
    spectra: dict[float, np.ndarray],
    *,
    title: str,
    label_format: object,
) -> None:
    colors = plt.cm.viridis(np.linspace(0.12, 0.88, len(spectra)))
    for color, (value, spectrum) in zip(colors, sorted(spectra.items(), reverse=True)):
        rows = te_rows(spectrum)
        ax.plot(rows["lambda_um"], rows["A"], color=color, linewidth=1.65, label=f"{label_format(value)}, alpha")
        ax.plot(
            rows["lambda_um"],
            rows["emissivity_same_channel"],
            color=color,
            linewidth=1.45,
            linestyle=(0, (3, 3)),
            label=f"{label_format(value)}, e",
            alpha=0.90,
        )
    style_spectrum_axis(ax, title)
    ax.legend(frameon=False, fontsize=6.7, loc="upper right")


def plot_field_maps(
    axes: list[list[plt.Axes]],
    field_maps: dict[tuple[str, float], np.ndarray],
    fig: plt.Figure,
) -> None:
    last_image = None
    for row_index, component in enumerate(field_components):
        for col_index, incidence_theta_deg in enumerate(field_thetas_deg):
            ax = axes[row_index][col_index]
            raw_values = field_maps[(component, float(incidence_theta_deg))]
            scale = float(np.nanmax(raw_values))
            if not np.isfinite(scale) or scale <= 0.0:
                scale = 1.0
            values = raw_values / scale
            last_image = ax.imshow(
                values,
                extent=(-0.5 * period_um, +0.5 * period_um, field_paper_z_min_um, field_paper_z_max_um),
                origin="upper",
                aspect="auto",
                cmap="jet",
                vmin=0.0,
                vmax=1.0,
            )
            annotate_stack(ax)
            fig_number = 4 if component == "Ey" else 5
            ax.set_title(
                f"Fig. {fig_number}: |{component}|^2, theta={incidence_theta_deg:+.0f} deg",
                fontsize=9.0,
            )
            ax.set_xlim(-0.5 * period_um, +0.5 * period_um)
            ax.set_ylim(field_paper_z_min_um, field_paper_z_max_um)
            ax.set_xlabel("X (um)")
            ax.set_ylabel("Z (um)")
    if last_image is not None:
        flat_axes = [ax for row in axes for ax in row]
        colorbar = fig.colorbar(last_image, ax=flat_axes, shrink=0.74, pad=0.012)
        colorbar.set_label("panel-normalized field intensity")


def annotate_stack(ax: plt.Axes) -> None:
    z_ag_top = Ag_reflector_height_um
    z_inas_top = Ag_reflector_height_um + InAs_height_um
    z_graphene_top = z_inas_top + graphene_height_um
    half_ridge = 0.5 * graphene_ridge_width_um
    ax.axhline(z_ag_top, color="white", linestyle="--", linewidth=0.8, alpha=0.85)
    ax.axhline(z_inas_top, color="white", linestyle="--", linewidth=0.8, alpha=0.85)
    ax.add_patch(
        patches.Rectangle(
            (-half_ridge, z_inas_top),
            graphene_ridge_width_um,
            max(graphene_height_um, 0.025),
            fill=False,
            edgecolor="white",
            linewidth=0.9,
            alpha=0.95,
        )
    )
    ax.text(-0.48 * period_um, 0.5 * z_ag_top, "Ag", color="white", fontsize=8, va="center")
    ax.text(-0.48 * period_um, 0.5 * (z_ag_top + z_inas_top), "InAs", color="white", fontsize=8, va="center")
    ax.text(-half_ridge, z_graphene_top - 0.03, "Graphene", color="white", fontsize=8, va="top")


def style_spectrum_axis(ax: plt.Axes, title: str) -> None:
    ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("Wavelength (um)")
    ax.set_ylabel("alpha and e")
    ax.set_title(title)
    ax.grid(True, color="#dddddd", linewidth=0.75, alpha=0.80)


def te_rows(spectrum: np.ndarray) -> np.ndarray:
    rows = spectrum[spectrum["pol"] == "TE"]
    return rows[np.argsort(rows["lambda_um"])]


def report_reference_points(spectrum: np.ndarray) -> None:
    rows = te_rows(spectrum)
    print("Paper checkpoints:")
    for label, field, wavelength_um, paper_value in reference_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        print(
            f"  {label}: {field}({wavelength_um:.2f} um)="
            f"{float(rows[field][idx]):.4f}; paper approx. {paper_value:.3f}"
        )


def validate_geometry(period_um: float, graphene_ridge_width_um: float) -> None:
    if not 0.0 < graphene_ridge_width_um < period_um:
        raise ValueError("graphene_ridge_width_um must be positive and smaller than period_um")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")
    if field_x_points < 2 or field_z_points < 2:
        raise ValueError("field grids must have at least two points")


def total_stack_height_um() -> float:
    return graphene_height_um + InAs_height_um + Ag_reflector_height_um


def solver_z_from_paper_z(paper_z_um: float) -> float:
    return total_stack_height_um() - paper_z_um


if __name__ == "__main__":
    main()

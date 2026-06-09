from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib import patches

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step


# Parameters from Wang et al., "Optical bound states in slotted high-contrast
# gratings", JOSA B 33, 2472-2479 (2016), Fig. 3.
period_um = 0.880
grating_thickness_um = 0.500
sio2_buffer_thickness_um = 3.000
duty_cycle = 0.50
slot_width_um = 0.050
slot_offset_um = 0.0

# The paper used Palik dispersion; this constant value is quoted in the paper
# at 1550 nm and keeps the reproduction self-contained.
Si_refractive_index = 3.486 + 0.001j
SiO2_refractive_index = 1.45

phi_deg = 0.0
tm_polarization = "TM"
orders = (40, 0)
workers = 20
field_workers = 20

heatmap_angle_points = 61
heatmap_wavelength_points = 241
heatmap_angles_deg = np.linspace(-15.0, 15.0, heatmap_angle_points)
heatmap_wavelengths_um = np.linspace(1.200, 2.200, heatmap_wavelength_points)

line_angles_deg = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
line_wavelengths_um = np.unique(
    np.concatenate(
        [
            np.linspace(1.380, 1.480, 501),
            np.linspace(1.448, 1.466, 901),
        ]
    )
)

paper_bic_wavelength_um = 1.458
paper_field_wavelength_um = 1.4583
paper_field_theta_deg = 0.01
field_components = ("Ex", "Ez", "Hy")
field_x_points = 181
field_z_points = 111

zoom_box_angles_deg = (-5.0, 5.0)
zoom_box_wavelengths_um = (1.360, 1.525)

plot_path = project_root / "images" / "wang_2016_slotted_hcg_tm_bic_fig3.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        "Wang 2016 Fig. 3 TM sHCG reproduction: "
        f"orders={orders}, workers={workers}, period={period_um:g} um, "
        f"tg={grating_thickness_um:g} um, slot={slot_width_um:g} um."
    )

    with timed_step("solve Fig. 3a TM reflectance map"):
        heatmap = solve_reflectance_map(rcwa)
        report_map_peak(heatmap)

    with timed_step("solve Fig. 3b fine TM spectra"):
        line_spectrum = solve_line_spectra(rcwa)
        report_line_peaks(line_spectrum)

    with timed_step("solve Fig. 3c XZ near fields"):
        fields = solve_near_fields(rcwa)

    with timed_step("plot Fig. 3-style reproduction"):
        plot_figure(heatmap, line_spectrum, fields)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2)
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    sim.AddLayer("Slotted_Si_HCG", grating_thickness_um, "Air")
    add_silicon_slot_halves(sim)
    sim.AddLayer("SiO2_buffer", sio2_buffer_thickness_um, "SiO2")
    return sim


def add_silicon_slot_halves(sim: object) -> None:
    ridge_width_um = duty_cycle * period_um
    silicon_half_width_um = 0.5 * (ridge_width_um - slot_width_um)
    left_center_x_um = slot_offset_um - 0.5 * slot_width_um - 0.5 * silicon_half_width_um
    right_center_x_um = slot_offset_um + 0.5 * slot_width_um + 0.5 * silicon_half_width_um
    for center_x_um in (left_center_x_um, right_center_x_um):
        sim.SetRegionRectangle(
            "Slotted_Si_HCG",
            "Si",
            Center=(center_x_um, 0.0),
            Angle=0.0,
            Halfwidths=(0.5 * silicon_half_width_um, 0.5 * period_um),
        )


def solve_reflectance_map(rcwa: object) -> np.ndarray:
    sim = build_simulation(rcwa)
    rows = sim.GetSpectrumForAngles(
        heatmap_wavelengths_um,
        heatmap_angles_deg,
        [tm_polarization],
        Phi=phi_deg,
        Workers=workers,
    )
    return reflectance_grid(
        rows,
        heatmap_wavelengths_um,
        heatmap_angles_deg,
        tm_polarization,
    )


def solve_line_spectra(rcwa: object) -> dict[float, np.ndarray]:
    sim = build_simulation(rcwa)
    rows = sim.GetSpectrumForAngles(
        line_wavelengths_um,
        line_angles_deg,
        [tm_polarization],
        Phi=phi_deg,
        Workers=workers,
    )
    spectra: dict[float, np.ndarray] = {}
    for angle_deg in line_angles_deg:
        spectra[float(angle_deg)] = reflectance_curve(
            rows,
            line_wavelengths_um,
            float(angle_deg),
            tm_polarization,
        )
    return spectra


def solve_near_fields(rcwa: object) -> dict[str, np.ndarray]:
    sim = build_simulation(rcwa)
    field = sim.GetFieldPlane(
        paper_field_wavelength_um,
        tm_polarization,
        paper_field_theta_deg,
        phi_deg,
        list(field_components),
        "xz",
        -0.5 * period_um,
        +0.5 * period_um,
        field_x_points,
        0.0,
        grating_thickness_um,
        field_z_points,
        0.0,
        Workers=field_workers,
    )
    fields: dict[str, np.ndarray] = {}
    for component in field_components:
        rows = field[field["component"] == component]
        if len(rows) != field_x_points * field_z_points:
            raise RuntimeError(f"unexpected field row count for {component}")
        fields[component] = rows["value_re"].reshape(field_z_points, field_x_points)
    return fields


def reflectance_grid(
    rows: np.ndarray,
    wavelengths_um: np.ndarray,
    angles_deg: np.ndarray,
    polarization: str,
) -> np.ndarray:
    grid = np.empty((len(wavelengths_um), len(angles_deg)))
    for ix, angle_deg in enumerate(angles_deg):
        grid[:, ix] = reflectance_curve(rows, wavelengths_um, float(angle_deg), polarization)
    return grid


def reflectance_curve(
    rows: np.ndarray,
    wavelengths_um: np.ndarray,
    angle_deg: float,
    polarization: str,
) -> np.ndarray:
    selected = rows[
        np.isclose(rows["theta_deg"], angle_deg, atol=1e-10)
        & (rows["pol"] == polarization)
    ]
    order = np.argsort(selected["lambda_um"])
    sorted_rows = selected[order]
    if len(sorted_rows) != len(wavelengths_um):
        raise RuntimeError(
            f"expected {len(wavelengths_um)} rows for theta={angle_deg:g} deg, "
            f"got {len(sorted_rows)}"
        )
    if not np.allclose(sorted_rows["lambda_um"], wavelengths_um):
        raise RuntimeError(f"spectrum rows are not aligned at theta={angle_deg:g} deg")
    return np.asarray(sorted_rows["R"], dtype=np.float64)


def report_map_peak(reflectance: np.ndarray) -> None:
    window = (
        (heatmap_wavelengths_um >= zoom_box_wavelengths_um[0])
        & (heatmap_wavelengths_um <= zoom_box_wavelengths_um[1])
    )
    local = reflectance[window, :]
    row, col = np.unravel_index(int(np.argmax(local)), local.shape)
    wavelength_um = heatmap_wavelengths_um[window][row]
    angle_deg = heatmap_angles_deg[col]
    print(
        "  Fig. 3a box max: "
        f"theta={angle_deg:+.2f} deg, lambda={wavelength_um * 1000.0:.1f} nm, "
        f"R={100.0 * local[row, col]:.1f}%"
    )


def report_line_peaks(spectra: dict[float, np.ndarray]) -> None:
    print("  Fig. 3b line peaks in 1380-1480 nm window:")
    for angle_deg, reflectance in spectra.items():
        idx = int(np.argmax(reflectance))
        wavelength_nm = 1000.0 * line_wavelengths_um[idx]
        print(
            f"    theta={angle_deg:g} deg: "
            f"lambda={wavelength_nm:.2f} nm, R={100.0 * reflectance[idx]:.2f}%"
        )


def plot_figure(
    heatmap: np.ndarray,
    spectra: dict[float, np.ndarray],
    fields: dict[str, np.ndarray],
) -> None:
    fig = plt.figure(figsize=(12.0, 8.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 3, height_ratios=(1.25, 1.0))
    heatmap_ax = fig.add_subplot(grid[0, :2])
    spectrum_ax = fig.add_subplot(grid[0, 2])
    field_axes = [fig.add_subplot(grid[1, i]) for i in range(3)]

    plot_heatmap(heatmap_ax, heatmap)
    plot_line_spectra(spectrum_ax, spectra)
    plot_fields(field_axes, fields)

    fig.suptitle(
        "Wang et al. 2016 slotted HCG TM BIC, Fig. 3-style RCWA reproduction",
        fontsize=13,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def plot_heatmap(ax: plt.Axes, reflectance: np.ndarray) -> None:
    mesh = ax.pcolormesh(
        heatmap_angles_deg,
        1000.0 * heatmap_wavelengths_um,
        100.0 * reflectance,
        shading="auto",
        cmap="hot",
        vmin=0.0,
        vmax=100.0,
    )
    box = patches.Rectangle(
        (
            zoom_box_angles_deg[0],
            1000.0 * zoom_box_wavelengths_um[0],
        ),
        zoom_box_angles_deg[1] - zoom_box_angles_deg[0],
        1000.0 * (zoom_box_wavelengths_um[1] - zoom_box_wavelengths_um[0]),
        fill=False,
        edgecolor="#e41a1c",
        linestyle="--",
        linewidth=1.0,
    )
    ax.add_patch(box)
    ax.set_title("(a) TM reflectance map")
    ax.set_xlabel("Incident angle (deg)")
    ax.set_ylabel("Wavelength (nm)")
    ax.set_xlim(float(heatmap_angles_deg.min()), float(heatmap_angles_deg.max()))
    ax.set_ylim(1200.0, 2200.0)
    ax.grid(False)
    colorbar = ax.figure.colorbar(mesh, ax=ax, pad=0.015)
    colorbar.set_label("R (%)")


def plot_line_spectra(ax: plt.Axes, spectra: dict[float, np.ndarray]) -> None:
    colors = {
        0.0: "#4daf4a",
        0.5: "#984ea3",
        1.0: "#ff7f00",
        2.0: "#377eb8",
        5.0: "#e41a1c",
    }
    for angle_deg in line_angles_deg:
        value = float(angle_deg)
        ax.plot(
            1000.0 * line_wavelengths_um,
            100.0 * spectra[value],
            linewidth=1.1 if value < 5.0 else 1.3,
            color=colors[value],
            label=f"{value:g} deg",
        )
    ax.axvline(1000.0 * paper_bic_wavelength_um, color="#555555", linewidth=0.8, linestyle=":")
    ax.set_title("(b) TM spectra")
    ax.set_xlabel("Wavelength (nm)")
    ax.set_ylabel("Reflectance (%)")
    ax.set_xlim(1380.0, 1480.0)
    ax.set_ylim(0.0, 100.0)
    ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.75)
    ax.legend(title="theta", frameon=False, fontsize=8, title_fontsize=8, loc="upper left")


def plot_fields(axes: list[plt.Axes], fields: dict[str, np.ndarray]) -> None:
    common_scale = max(float(np.max(np.abs(values))) for values in fields.values())
    if common_scale <= 0.0:
        common_scale = 1.0

    image = None
    for ax, component in zip(axes, field_components):
        values = fields[component] / common_scale
        image = ax.imshow(
            values,
            extent=(
                -500.0 * period_um,
                +500.0 * period_um,
                1000.0 * grating_thickness_um,
                0.0,
            ),
            origin="upper",
            aspect="auto",
            cmap="RdYlBu_r",
            vmin=-1.0,
            vmax=1.0,
        )
        annotate_slotted_grating(ax)
        ax.set_title(
            f"(c) Re({component}) at {1000.0 * paper_field_wavelength_um:.1f} nm",
            fontsize=9.5,
        )
        ax.set_xlabel("x (nm)")
        ax.set_xlim(-500.0 * period_um, 500.0 * period_um)
        ax.set_ylim(1000.0 * grating_thickness_um, 0.0)
    axes[0].set_ylabel("z (nm)")
    for ax in axes[1:]:
        ax.set_ylabel("")
    if image is not None:
        axes[-1].figure.colorbar(
            image,
            ax=axes,
            shrink=0.88,
            pad=0.015,
            label="normalized real field",
        )


def annotate_slotted_grating(ax: plt.Axes) -> None:
    ridge_width_nm = 1000.0 * duty_cycle * period_um
    slot_width_nm = 1000.0 * slot_width_um
    bar_width_nm = 0.5 * (ridge_width_nm - slot_width_nm)
    left_start_nm = 1000.0 * slot_offset_um - 0.5 * slot_width_nm - bar_width_nm
    right_start_nm = 1000.0 * slot_offset_um + 0.5 * slot_width_nm
    for start_nm in (left_start_nm, right_start_nm):
        ax.add_patch(
            patches.Rectangle(
                (start_nm, 0.0),
                bar_width_nm,
                1000.0 * grating_thickness_um,
                fill=False,
                edgecolor="#111111",
                linewidth=1.0,
            )
        )
    ax.axhline(0.0, color="#111111", linewidth=0.7, alpha=0.65)
    ax.axhline(1000.0 * grating_thickness_um, color="#111111", linewidth=0.7, alpha=0.65)


def validate_geometry() -> None:
    ridge_width_um = duty_cycle * period_um
    if not 0.0 < duty_cycle < 1.0:
        raise ValueError("duty_cycle must be between 0 and 1")
    if not 0.0 < slot_width_um < ridge_width_um:
        raise ValueError("slot_width_um must fit inside the silicon ridge")
    if abs(slot_offset_um) + 0.5 * slot_width_um >= 0.5 * ridge_width_um:
        raise ValueError("slot_offset_um puts the slot outside the ridge")
    if heatmap_wavelength_points < 2 or heatmap_angle_points < 2:
        raise ValueError("heatmap grids must have at least two points")
    if field_x_points < 2 or field_z_points < 2:
        raise ValueError("field grids must have at least two points")


if __name__ == "__main__":
    main()

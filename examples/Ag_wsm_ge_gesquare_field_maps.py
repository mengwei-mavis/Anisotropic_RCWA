from __future__ import annotations

import argparse
import importlib.util
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
example_dir = Path(__file__).resolve().parent

import asyrcwa
from asyrcwa.spectrum import solve_fr


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


source_path_candidates = (
    example_dir / "Ag-wsm-ge-gesquare.py",
    example_dir / "Ag-wsm-ge-gesquare-未发布.py",
)
source_path = next((path for path in source_path_candidates if path.exists()), source_path_candidates[0])
field_path = project_root / "images" / "Ag-wsm-ge-gesquare-field-maps.png"
structure_path = project_root / "images" / "Ag-wsm-ge-gesquare-structure.png"
field_components = ("E", "H")
peak_metrics = ("A", "emissivity_same_channel", "eta")
air_color = "#edf4fb"
Ge_color = "#3b77b6"
WSM_color = "#9b5bb7"
Ag_color = "#b8bec8"
edge_color = "#172033"


def load_source_module() -> object:
    if not source_path.exists():
        candidates = ", ".join(path.name for path in source_path_candidates)
        raise FileNotFoundError(f"cannot find source spectrum script; tried: {candidates}")
    spec = importlib.util.spec_from_file_location("ag_wsm_ge_gesquare_source", source_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load source script: {source_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


source = load_source_module()

period_um = float(source.period_um)
Ge_patch_width_um = float(source.Ge_patch_width_um)
Ge_patch_height_um = float(source.Ge_patch_height_um)
Ge_height_um = float(source.Ge_height_um)
WSM_height_um = float(source.WSM_height_um)
Ag_height_um = float(source.Ag_height_um)
theta_deg = float(source.theta_deg)
phi_deg = float(source.phi_deg)
orders = source.orders
workers = int(source.workers)
polarizations = tuple(source.polarizations)
wavelengths_um = source.wavelengths_um
spectrum_angles_deg = tuple(source.spectrum_angles_deg)
spectrum_workers_per_angle = int(source.spectrum_workers_per_angle)
source_build_simulation = source.build_simulation

stack_height_um = Ge_patch_height_um + Ge_height_um + WSM_height_um + Ag_height_um
layer_interfaces_um = (
    Ge_patch_height_um,
    Ge_patch_height_um + Ge_height_um,
    Ge_patch_height_um + Ge_height_um + WSM_height_um,
)


@dataclass(frozen=True)
class FieldCase:
    panel: str
    polarization: str
    wavelength_um: float
    theta_deg: float
    metric: str
    peak_value: float


def main() -> None:
    args = parse_args()
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"Source={source_path.name}, orders={orders}, field grid={args.x_points}x{args.z_points}, "
        f"peak metric={args.peak_metric}."
    )

    with asyrcwa.timed_step("plot structure schematic"):
        plot_structure_schematic(args.structure_output, args.dpi)

    wavelengths_um = np.linspace(args.lambda_min, args.lambda_max, args.spectrum_points)
    with asyrcwa.timed_step("solve spectrum for calculated peaks"):
        spectrum = solve_fr(
            rcwa=rcwa,
            build_simulation=source_build_simulation,
            wavelengths_um=wavelengths_um,
            polarizations=polarizations,
            angles_deg=spectrum_angles_deg,
            phi_deg=phi_deg,
            workers_per_angle=args.spectrum_workers_per_angle,
        )
        cases = select_field_cases(
            spectrum,
            args.peak_metric,
            args.peaks_per_polarization,
            args.min_peak_distance_um,
        )

    with asyrcwa.timed_step("solve electric and magnetic field maps"):
        fields = solve_field_maps(rcwa, cases, args.x_points, args.z_points, args.workers)

    with asyrcwa.timed_step("plot field maps"):
        plot_field_maps(fields, cases, args.output, args.dpi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute XZ electric and magnetic field maps for Ag-wsm-ge-gesquare.py "
            "at peak wavelengths found from the calculated spectrum."
        )
    )
    parser.add_argument("--lambda-min", type=float, default=float(wavelengths_um.min()))
    parser.add_argument("--lambda-max", type=float, default=float(wavelengths_um.max()))
    parser.add_argument("--spectrum-points", type=int, default=len(wavelengths_um))
    parser.add_argument(
        "--spectrum-workers-per-angle",
        type=int,
        default=spectrum_workers_per_angle,
        help="worker count per incidence angle for peak search",
    )
    parser.add_argument(
        "--peak-metric",
        choices=peak_metrics,
        default="A",
        help="spectrum quantity used to select peak wavelengths",
    )
    parser.add_argument(
        "--peaks-per-polarization",
        type=int,
        default=2,
        help="number of peak wavelengths to plot for each polarization",
    )
    parser.add_argument(
        "--min-peak-distance-um",
        type=float,
        default=0.08,
        help="minimum spacing between selected peaks in one polarization",
    )
    parser.add_argument("--x-points", type=int, default=81, help="sample count along x")
    parser.add_argument("--z-points", type=int, default=181, help="sample count along z")
    parser.add_argument("--workers", type=int, default=workers, help="field-solve worker count")
    parser.add_argument("--dpi", type=int, default=240, help="output image DPI")
    parser.add_argument("--output", type=Path, default=field_path, help="output PNG path")
    parser.add_argument(
        "--structure-output",
        type=Path,
        default=structure_path,
        help="output PNG path for the structure schematic",
    )
    args = parser.parse_args()
    if args.lambda_max <= args.lambda_min:
        raise ValueError("--lambda-max must be greater than --lambda-min.")
    if args.spectrum_points < 3:
        raise ValueError("--spectrum-points must be at least 3.")
    if args.peaks_per_polarization < 1:
        raise ValueError("--peaks-per-polarization must be at least 1.")
    if args.x_points < 2 or args.z_points < 2:
        raise ValueError("--x-points and --z-points must both be at least 2.")
    if args.min_peak_distance_um < 0.0:
        raise ValueError("--min-peak-distance-um cannot be negative.")
    return args


def select_field_cases(
    spectrum: np.ndarray,
    peak_metric: str,
    peaks_per_polarization: int,
    min_peak_distance_um: float,
) -> tuple[FieldCase, ...]:
    cases: list[FieldCase] = []
    panel_index = 0
    print("Selected calculated peak wavelengths:")
    for polarization in polarizations:
        rows = spectrum[spectrum["pol"] == polarization]
        peak_indices = find_top_local_peaks(
            rows["lambda_um"],
            rows[peak_metric],
            peaks_per_polarization,
            min_peak_distance_um,
        )
        for peak_index in peak_indices:
            wavelength_um = float(rows["lambda_um"][peak_index])
            peak_value = float(rows[peak_metric][peak_index])
            print(
                f"  {polarization}: lambda={wavelength_um:.6f} um, "
                f"{metric_label(peak_metric)}={peak_value:.6f}"
            )
            for incidence_theta_deg in (+theta_deg, -theta_deg):
                cases.append(
                    FieldCase(
                        panel=panel_label(panel_index),
                        polarization=polarization,
                        wavelength_um=wavelength_um,
                        theta_deg=incidence_theta_deg,
                        metric=peak_metric,
                        peak_value=peak_value,
                    )
                )
                panel_index += 1
    return tuple(cases)


def find_top_local_peaks(
    wavelengths_um: np.ndarray,
    values: np.ndarray,
    count: int,
    min_distance_um: float,
) -> list[int]:
    candidates: list[int] = []
    for index in range(len(values)):
        value = float(values[index])
        if not np.isfinite(value):
            continue
        left = float(values[index - 1]) if index > 0 else -np.inf
        right = float(values[index + 1]) if index + 1 < len(values) else -np.inf
        if value >= left and value >= right and (value > left or value > right):
            candidates.append(index)

    if len(candidates) < count:
        candidates = list(np.argsort(values)[::-1])

    selected: list[int] = []
    for index in sorted(candidates, key=lambda i: float(values[i]), reverse=True):
        wavelength_um = float(wavelengths_um[index])
        if all(abs(wavelength_um - float(wavelengths_um[old])) >= min_distance_um for old in selected):
            selected.append(index)
        if len(selected) == count:
            break

    if len(selected) < count:
        raise RuntimeError(f"found only {len(selected)} separated peak(s), requested {count}.")
    return sorted(selected, key=lambda i: float(wavelengths_um[i]))


def plot_structure_schematic(output_path: Path, dpi: int) -> None:
    fig, (ax_top, ax_xz) = plt.subplots(
        1,
        2,
        figsize=(11.4, 5.2),
        gridspec_kw={"width_ratios": [1.0, 1.25]},
        constrained_layout=True,
    )
    draw_top_view(ax_top)
    draw_xz_cross_section(ax_xz)
    fig.suptitle("Ge square patch / Ge / WSM / Ag structure", fontsize=13)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    print(output_path)
    plt.close(fig)


def draw_top_view(ax: plt.Axes) -> None:
    half_period = 0.5 * period_um
    half_patch = 0.5 * Ge_patch_width_um
    ax.set_aspect("equal")
    ax.set_xlim(-half_period - 0.45, half_period + 0.45)
    ax.set_ylim(-half_period - 0.85, half_period + 0.45)
    ax.add_patch(
        Rectangle(
            (-half_period, -half_period),
            period_um,
            period_um,
            facecolor=air_color,
            edgecolor=edge_color,
            linewidth=1.2,
        )
    )
    ax.add_patch(
        Rectangle(
            (-half_patch, -half_patch),
            Ge_patch_width_um,
            Ge_patch_width_um,
            facecolor=Ge_color,
            edgecolor=edge_color,
            linewidth=1.2,
        )
    )
    ax.text(0.0, 0.0, "Ge patch\n2.51 x 2.51 um", ha="center", va="center", color="white", fontsize=9)
    ax.text(0.0, half_period - 0.35, "Air background", ha="center", va="top", fontsize=9)
    y_dim = -half_period - 0.35
    ax.annotate(
        "",
        xy=(-half_period, y_dim),
        xytext=(half_period, y_dim),
        arrowprops={"arrowstyle": "<->", "linewidth": 0.9, "color": edge_color},
    )
    ax.text(0.0, y_dim - 0.18, f"period = {period_um:g} um", ha="center", va="top", fontsize=8)
    ax.set_title("Top view, one period")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("y (um)")
    ax.set_xticks([-half_period, 0.0, half_period])
    ax.set_yticks([-half_period, 0.0, half_period])


def draw_xz_cross_section(ax: plt.Axes) -> None:
    half_period = 0.5 * period_um
    half_patch = 0.5 * Ge_patch_width_um
    z_ge = Ge_patch_height_um
    z_wsm = z_ge + Ge_height_um
    z_ag = z_wsm + WSM_height_um
    ax.set_xlim(-half_period - 0.3, half_period + 1.25)
    ax.set_ylim(stack_height_um + 0.7, -0.65)

    ax.add_patch(
        Rectangle(
            (-half_period, 0.0),
            period_um,
            Ge_patch_height_um,
            facecolor=air_color,
            edgecolor=edge_color,
            linewidth=1.0,
        )
    )
    ax.add_patch(
        Rectangle(
            (-half_patch, 0.0),
            Ge_patch_width_um,
            Ge_patch_height_um,
            facecolor=Ge_color,
            edgecolor=edge_color,
            linewidth=1.0,
        )
    )
    ax.text(half_period + 0.18, 0.5 * z_ge, "Ge patch\nin Air", ha="left", va="center", fontsize=8)
    add_layer_rect(ax, z_ge, z_wsm, Ge_color, "Ge")
    add_layer_rect(ax, z_wsm, z_ag, WSM_color, "WSM")
    add_layer_rect(ax, z_ag, stack_height_um, Ag_color, "Ag")

    for z_um in layer_interfaces_um:
        ax.axhline(z_um, color="white", linestyle="--", linewidth=0.8, alpha=0.9)
    for x_um in (-half_patch, half_patch):
        ax.plot([x_um, x_um], [0.0, Ge_patch_height_um], color="white", linestyle="--", linewidth=0.8)

    ax.text(-half_period, -0.3, "Air superstrate", ha="left", va="center", fontsize=8)
    ax.text(-half_period, stack_height_um + 0.38, "Air substrate", ha="left", va="center", fontsize=8)
    ax.set_title("x-z cross-section through patch center")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("z (um)")
    ax.set_xticks([-half_period, -half_patch, 0.0, half_patch, half_period])
    ax.set_yticks([0.0, z_ge, z_wsm, z_ag, stack_height_um])


def add_layer_rect(ax: plt.Axes, z0: float, z1: float, color: str, label: str) -> None:
    half_period = 0.5 * period_um
    ax.add_patch(
        Rectangle(
            (-half_period, z0),
            period_um,
            z1 - z0,
            facecolor=color,
            edgecolor=edge_color,
            linewidth=1.0,
        )
    )
    ax.text(half_period + 0.18, 0.5 * (z0 + z1), label, ha="left", va="center", fontsize=8)


def solve_field_maps(
    rcwa: object,
    cases: tuple[FieldCase, ...],
    x_points: int,
    z_points: int,
    workers: int,
) -> dict[tuple[FieldCase, str], np.ndarray]:
    sim = source_build_simulation(rcwa)
    fields: dict[tuple[FieldCase, str], np.ndarray] = {}
    for case in cases:
        print(
            f"  ({case.panel}) {case.polarization} "
            f"lambda={case.wavelength_um:.6f} um theta={case.theta_deg:+g} deg "
            f"|E| and |H|"
        )
        field = sim.GetFieldPlane(
            case.wavelength_um,
            case.polarization,
            case.theta_deg,
            phi_deg,
            list(field_components),
            "xz",
            -0.5 * period_um,
            +0.5 * period_um,
            x_points,
            0.0,
            stack_height_um,
            z_points,
            0.0,
            Workers=workers,
        )
        for component in field_components:
            rows = field[field["component"] == component]
            fields[(case, component)] = rows["magnitude"].reshape(z_points, x_points)
    return fields


def plot_field_maps(
    fields: dict[tuple[FieldCase, str], np.ndarray],
    cases: tuple[FieldCase, ...],
    output_path: Path,
    dpi: int,
) -> None:
    rows: list[tuple[str, str, list[FieldCase]]] = []
    for polarization in polarizations:
        pol_cases = [case for case in cases if case.polarization == polarization]
        for component in field_components:
            rows.append((polarization, component, pol_cases))
    row_count = len(rows)
    col_count = max(len(row_cases) for _, _, row_cases in rows)

    fig, axes = plt.subplots(
        row_count,
        col_count,
        figsize=(max(8.0, 3.25 * col_count), max(7.0, 2.75 * row_count)),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    row_images: list[object] = []
    for row_index, (polarization, component, row_cases) in enumerate(rows):
        image = None
        for col_index, case in enumerate(row_cases):
            ax = axes[row_index, col_index]
            values = normalize_panel(fields[(case, component)])
            image = ax.imshow(
                values,
                extent=(-0.5 * period_um, 0.5 * period_um, stack_height_um, 0.0),
                origin="upper",
                aspect="auto",
                cmap="hot",
                vmin=0.0,
                vmax=1.0,
            )
            annotate_structure(ax)
            ax.text(
                0.03,
                0.06,
                f"({panel_label(row_index * col_count + col_index)})",
                transform=ax.transAxes,
                color="white",
                fontsize=9,
                fontweight="bold",
                ha="left",
                va="bottom",
            )
            ax.set_title(
                f"{polarization} lambda={case.wavelength_um:.3f} um\n"
                f"theta={case.theta_deg:+.0f} deg, |{component}|",
                fontsize=8.8,
            )
        for col_index in range(len(row_cases), col_count):
            axes[row_index, col_index].axis("off")
        row_images.append(image)

    for ax in axes[:, 0]:
        ax.set_ylabel("z (um)")
    for ax in axes[-1, :]:
        ax.set_xlabel("x (um)")

    for row_index, (_, component, _) in enumerate(rows):
        fig.colorbar(
            row_images[row_index],
            ax=axes[row_index, :].tolist(),
            label=f"per-panel normalized |{component}|",
            shrink=0.9,
        )
    fig.suptitle(
        f"Ge square patch / Ge / WSM / Ag fields at calculated {metric_label(cases[0].metric)} peaks",
        fontsize=13,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    print(output_path)
    plt.close(fig)


def normalize_panel(values: np.ndarray) -> np.ndarray:
    scale = float(np.nanmax(values))
    if not np.isfinite(scale) or scale <= 0.0:
        return np.zeros_like(values)
    return values / scale


def annotate_structure(ax: plt.Axes) -> None:
    for z_um in layer_interfaces_um:
        ax.axhline(z_um, color="white", linestyle="--", linewidth=0.65, alpha=0.75)

    half_patch = 0.5 * Ge_patch_width_um
    for x_um in (-half_patch, half_patch):
        ax.plot(
            [x_um, x_um],
            [0.0, Ge_patch_height_um],
            color="white",
            linestyle="--",
            linewidth=0.65,
            alpha=0.75,
        )


def panel_label(index: int) -> str:
    if index < 26:
        return chr(ord("a") + index)
    return str(index + 1)


def metric_label(metric: str) -> str:
    if metric == "emissivity_same_channel":
        return "e"
    return metric


if __name__ == "__main__":
    main()

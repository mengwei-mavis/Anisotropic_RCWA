from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
example_dir = Path(__file__).resolve().parent
for path in (project_root, example_dir):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from utils.runtime import cRCWA, module_directory, timed_step
from utils.spectrum import solve_fr

from run_wsm_ag_spectrum import (
    Ag_height_um,
    Ge_height_um,
    hole_width_um,
    orders,
    period_um,
    phi_deg,
    polarizations,
    Si_height_um,
    spectrum_angles_deg,
    spectrum_workers_per_angle,
    theta_deg,
    wavelengths_um,
    workers,
    WSM_height_um,
    build_simulation,
)


field_path = project_root / "images" / "wsm_ag_field_maps.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class FieldCase:
    panel: str
    polarization: str
    component: str
    wavelength_um: float
    theta_deg: float
    metric: str
    peak_value: float


stack_height_um = Si_height_um + Ge_height_um + WSM_height_um + Ag_height_um
layer_interfaces_um = (
    Si_height_um,
    Si_height_um + Ge_height_um,
    Si_height_um + Ge_height_um + WSM_height_um,
)
peak_metrics = ("A", "emissivity_same_channel", "eta")


def main() -> None:
    args = parse_args()
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Field maps: orders={orders}, workers={args.workers}, "
        f"field grid={args.x_points}x{args.z_points}, "
        f"peak metric={args.peak_metric}."
    )

    wavelengths_um = np.linspace(args.lambda_min, args.lambda_max, args.spectrum_points)
    with timed_step("solve WSM/Ag spectrum for calculated peaks"):
        spectrum = solve_fr(
            rcwa=rcwa,
            build_simulation=build_simulation,
            wavelengths_um=wavelengths_um,
            polarizations=polarizations,
            angles_deg=spectrum_angles_deg,
            phi_deg=phi_deg,
            workers_per_angle=args.spectrum_workers_per_angle,
        )
        field_cases = select_field_cases(
            spectrum,
            args.peak_metric,
            args.peaks_per_polarization,
            args.min_peak_distance_um,
        )

    with timed_step("solve WSM/Ag field maps"):
        fields = solve_field_maps(rcwa, field_cases, args.x_points, args.z_points, args.workers)

    with timed_step("plot WSM/Ag field maps"):
        plot_field_maps(fields, field_cases, args.output, args.dpi)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute Fig. 5-style XZ field maps for the WSM/Ag square-hole "
            "structure at peak wavelengths found from this code's spectrum."
        )
    )
    parser.add_argument("--lambda-min", type=float, default=float(wavelengths_um.min()))
    parser.add_argument("--lambda-max", type=float, default=float(wavelengths_um.max()))
    parser.add_argument("--spectrum-points", type=int, default=len(wavelengths_um))
    parser.add_argument(
        "--spectrum-workers-per-angle",
        type=int,
        default=spectrum_workers_per_angle,
        help="worker count per incidence angle for the peak-search spectrum",
    )
    parser.add_argument(
        "--peak-metric",
        choices=peak_metrics,
        default="A",
        help="spectrum quantity used to select calculated peak wavelengths",
    )
    parser.add_argument(
        "--peaks-per-polarization",
        type=int,
        default=2,
        help="number of calculated peak wavelengths to plot for each polarization",
    )
    parser.add_argument(
        "--min-peak-distance-um",
        type=float,
        default=0.12,
        help="minimum spacing between selected peaks in one polarization",
    )
    parser.add_argument("--x-points", type=int, default=81, help="sample count along x")
    parser.add_argument("--z-points", type=int, default=121, help="sample count along z")
    parser.add_argument("--workers", type=int, default=workers, help="field-solve worker count")
    parser.add_argument("--dpi", type=int, default=240, help="output image DPI")
    parser.add_argument("--output", type=Path, default=field_path, help="output PNG path")
    args = parser.parse_args()
    if args.lambda_max <= args.lambda_min:
        raise ValueError("--lambda-max must be greater than --lambda-min.")
    if args.spectrum_points < 3:
        raise ValueError("--spectrum-points must be at least 3.")
    if args.peaks_per_polarization < 1:
        raise ValueError("--peaks-per-polarization must be at least 1.")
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
        component = field_component_for_polarization(polarization)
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
                        component=component,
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


def field_component_for_polarization(polarization: str) -> str:
    if polarization == "TE":
        return "E"
    if polarization == "TM":
        return "H"
    raise ValueError(f"no field component rule for polarization {polarization!r}.")


def panel_label(index: int) -> str:
    if index < 26:
        return chr(ord("a") + index)
    return str(index + 1)


def metric_label(metric: str) -> str:
    if metric == "emissivity_same_channel":
        return "e"
    return metric


def solve_field_maps(
    rcwa: object,
    cases: tuple[FieldCase, ...],
    x_points: int,
    z_points: int,
    workers: int,
) -> dict[FieldCase, np.ndarray]:
    if x_points < 2 or z_points < 2:
        raise ValueError("x_points and z_points must both be at least 2.")

    sim = build_simulation(rcwa)
    fields: dict[FieldCase, np.ndarray] = {}
    for case in cases:
        print(
            f"  ({case.panel}) {case.polarization} "
            f"lambda={case.wavelength_um:.3f} um theta={case.theta_deg:+g} deg "
            f"|{case.component}|"
        )
        field = sim.GetFieldPlane(
            case.wavelength_um,
            case.polarization,
            case.theta_deg,
            phi_deg,
            [case.component],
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
        fields[case] = field["magnitude"].reshape(z_points, x_points)
    return fields


def plot_field_maps(
    fields: dict[FieldCase, np.ndarray],
    cases: tuple[FieldCase, ...],
    output_path: Path,
    dpi: int,
) -> None:
    scale_by_component = field_scales(fields)
    rows_by_polarization = [
        [case for case in cases if case.polarization == polarization]
        for polarization in polarizations
        if any(case.polarization == polarization for case in cases)
    ]
    row_count = len(rows_by_polarization)
    col_count = max(len(row_cases) for row_cases in rows_by_polarization)

    fig, axes = plt.subplots(
        row_count,
        col_count,
        figsize=(max(7.0, 3.45 * col_count), max(4.0, 3.25 * row_count)),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )

    row_images: list[object] = []
    for row_index, row_cases in enumerate(rows_by_polarization):
        row_image = None
        for col_index, case in enumerate(row_cases):
            ax = axes[row_index, col_index]
            scale = scale_by_component[case.component]
            values = fields[case] / scale
            row_image = ax.imshow(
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
                f"({case.panel})",
                transform=ax.transAxes,
                color="white",
                fontsize=10,
                fontweight="bold",
                ha="left",
                va="bottom",
            )
            ax.set_title(
                f"{case.polarization}  lambda={case.wavelength_um:.3f} um\n"
                f"theta={case.theta_deg:+.0f} deg, |{case.component}|",
                fontsize=9,
            )
        for col_index in range(len(row_cases), col_count):
            axes[row_index, col_index].axis("off")
        row_images.append(row_image)

    for ax in axes[:, 0]:
        ax.set_ylabel("z (um)")
    for ax in axes[-1, :]:
        ax.set_xlabel("x (um)")

    for row_index, row_cases in enumerate(rows_by_polarization):
        component = row_cases[0].component
        fig.colorbar(
            row_images[row_index],
            ax=axes[row_index, :].tolist(),
            label=f"normalized |{component}|",
            shrink=0.9,
        )

    fig.suptitle(
        f"WSM/Ag square-hole field maps at calculated {metric_label(cases[0].metric)} peaks",
        fontsize=13,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    print(output_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def field_scales(fields: dict[FieldCase, np.ndarray]) -> dict[str, float]:
    scales: dict[str, float] = {}
    for case, values in fields.items():
        scales[case.component] = max(scales.get(case.component, 0.0), float(np.max(values)))
    for component, scale in list(scales.items()):
        if scale <= 0.0:
            scales[component] = 1.0
    return scales


def annotate_structure(ax: plt.Axes) -> None:
    for z_um in layer_interfaces_um:
        ax.axhline(z_um, color="white", linestyle="--", linewidth=0.65, alpha=0.75)

    half_hole = 0.5 * hole_width_um
    for x_um in (-half_hole, half_hole):
        ax.plot(
            [x_um, x_um],
            [0.0, Si_height_um],
            color="white",
            linestyle="--",
            linewidth=0.65,
            alpha=0.75,
        )


if __name__ == "__main__":
    main()

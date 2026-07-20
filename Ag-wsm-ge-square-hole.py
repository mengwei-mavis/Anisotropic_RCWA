from __future__ import annotations

import csv
import json
from pathlib import Path

project_root = Path(__file__).resolve().parent

import matplotlib
import numpy as np
import asyrcwa
from asyrcwa.spectrum import PeakMetrics, measure_peak, plot_fr_axes, solve_fr


# Air is the incident superstrate at z < 0. Finite layers start at z = 0
# and are stacked in AddLayer order toward +z.
period_um = 7.4
ge_hole_width_um = 3.1
ge_hole_layer_height_um = 7.6
moo3_height_um = 0.39
wsm_height_um = 1.5
ag_height_um = 0.5

theta_deg = 6
phi_deg = 0.0
polarizations = ("TE", "TM")
wavelengths_um = np.linspace(15, 18, 1001)
angles_deg = (+theta_deg, -theta_deg)
convergence_orders = tuple((order, order) for order in range(12, 19))
lattice_truncation = "Parallelogramic"
workers = 14
# Fourier convergence controls. "Default" preserves the original result.
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8
workers_per_angle = max(1, workers // len(angles_deg))

# Publication gate.  Every curve is compared over the full plotted grid, and
# the narrow TM resonance is additionally checked by peak position, height,
# and conventional (zero-background) FWHM.  Two consecutive order increments
# must pass; reaching the final candidate without passing raises RuntimeError.
convergence_polarizations = ("TM",)
convergence_observables = ("A", "emissivity_same_channel", "eta")
critical_peak_window_um = (16.35, 16.65)
required_consecutive_passes = 2
curve_linf_tolerance = 0.015
peak_wavelength_tolerance_um = 0.003
peak_value_tolerance = 0.010
nonreciprocity_peak_tolerance = 0.010
fwhm_tolerance_um = 0.006
energy_balance_tolerance = 1.0e-8

wsm_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
ag_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
moo3_parameters = {
    "epsilon_inf": (4.0, 5.2, 2.4),
    "omega_to_cm_inv": (818.0, 545.0, 962.0),
    "omega_lo_cm_inv": (974.0, 851.0, 1010.0),
    "damping_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0,
}

plot_path = project_root / "Ag-wsm-moo3-ge-square-hole-converged.png"
spectrum_data_path = (
    project_root / "data" / "Ag-wsm-moo3-ge-square-hole-converged.csv"
)
metadata_path = (
    project_root / "data" / "Ag-wsm-moo3-ge-square-hole-converged.json"
)
convergence_data_path = (
    project_root / "data" / "Ag-wsm-moo3-ge-square-hole-convergence.csv"
)
convergence_order_data_dir = (
    project_root / "data" / "Ag-wsm-moo3-ge-square-hole-convergence-orders"
)
figure_size = (12.5, 4.8)
figure_dpi = 220
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(
    rcwa: object,
    harmonic_orders: tuple[int, int],
) -> object:
    if not 0.0 < ge_hole_width_um < period_um:
        raise ValueError("ge_hole_width_um must be positive and smaller than period_um.")

    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=harmonic_orders,
        LatticeTruncation=lattice_truncation,
    )
    sim.SetFourierOptions(
        Formulation=fourier_formulation,
        LanczosSmoothing=lanczos_smoothing,
        LanczosPower=lanczos_power,
        LanczosWidth=lanczos_width,
        Resolution=fourier_resolution,
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", 4.0**2 + 0.0j)
    sim.SetMaterialModel("MoO3", "PhononPolariton", moo3_parameters)
    sim.SetMaterialModel("WSM", "WSM", wsm_parameters)
    sim.SetMaterialModel("Ag", "Drude", ag_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("Ge_square_hole", ge_hole_layer_height_um, "Ge")
    sim.SetRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_hole_width_um, 0.5 * ge_hole_width_um),
    )
    sim.AddLayer("MoO3", moo3_height_um, "MoO3")
    sim.AddLayer("WSM", wsm_height_um, "WSM")
    # sim.AddLayer("Gelayer", h1, "Ge")
    sim.AddLayer("Ag", ag_height_um, "Ag")
    return sim


def solve_spectrum(harmonic_orders: tuple[int, int]) -> np.ndarray:
    return solve_fr(
        rcwa=asyrcwa,
        build_simulation=lambda module: build_simulation(module, harmonic_orders),
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=workers_per_angle,
    )


def rows_for_polarization(
    spectrum: np.ndarray,
    polarization: str,
) -> np.ndarray:
    rows = np.sort(
        spectrum[spectrum["pol"] == polarization],
        order="lambda_um",
    )
    if len(rows) != len(wavelengths_um):
        raise RuntimeError(
            f"incomplete {polarization} spectrum: expected {len(wavelengths_um)} "
            f"rows, received {len(rows)}"
        )
    if not np.allclose(
        rows["lambda_um"],
        wavelengths_um,
        rtol=0.0,
        atol=1.0e-12,
    ):
        raise RuntimeError(f"{polarization} wavelengths are missing or misordered")
    return rows


def validate_spectrum(
    spectrum: np.ndarray,
    harmonic_orders: tuple[int, int],
) -> float:
    if lattice_truncation != "Parallelogramic":
        raise RuntimeError(
            "this convergence proof is defined for the full rectangular harmonic grid"
        )
    expected_harmonics = (
        (2 * harmonic_orders[0] + 1) * (2 * harmonic_orders[1] + 1)
    )
    actual_harmonics = np.unique(spectrum["harmonics"])
    if not np.array_equal(actual_harmonics, np.asarray([expected_harmonics])):
        raise RuntimeError(
            f"orders={harmonic_orders} should retain {expected_harmonics} harmonics, "
            f"backend returned {actual_harmonics.tolist()}"
        )

    power_fields = (
        "R",
        "T",
        "A",
        "R_reverse",
        "T_reverse",
        "A_reverse",
        "emissivity_same_channel",
        "emissivity_reverse_channel",
        "eta",
        "conservation",
        "reverse_conservation",
    )
    for field in power_fields:
        values = np.asarray(spectrum[field], dtype=float)
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"spectrum field {field} contains NaN or infinity")
    for field in power_fields[:9]:
        values = np.asarray(spectrum[field], dtype=float)
        if np.any(values < -energy_balance_tolerance) or np.any(
            values > 1.0 + energy_balance_tolerance
        ):
            raise RuntimeError(f"spectrum field {field} lies outside [0,1]")

    residual = float(
        max(
            np.max(np.abs(spectrum["conservation"] - 1.0)),
            np.max(np.abs(spectrum["reverse_conservation"] - 1.0)),
        )
    )
    if residual > energy_balance_tolerance:
        raise RuntimeError(
            f"energy balance residual {residual:.3e} exceeds "
            f"{energy_balance_tolerance:.3e}"
        )
    for polarization in polarizations:
        rows_for_polarization(spectrum, polarization)
    return residual


def peak_metrics(spectrum: np.ndarray) -> dict[tuple[str, str], PeakMetrics]:
    measured: dict[tuple[str, str], PeakMetrics] = {}
    for polarization in convergence_polarizations:
        rows = rows_for_polarization(spectrum, polarization)
        for observable in convergence_observables:
            measured[(polarization, observable)] = measure_peak(
                rows["lambda_um"],
                rows[observable],
                window_um=critical_peak_window_um,
            )
    return measured


def curve_deltas(
    previous: np.ndarray,
    current: np.ndarray,
) -> dict[tuple[str, str], tuple[float, float]]:
    deltas: dict[tuple[str, str], tuple[float, float]] = {}
    for polarization in polarizations:
        previous_rows = rows_for_polarization(previous, polarization)
        current_rows = rows_for_polarization(current, polarization)
        for observable in convergence_observables:
            absolute_delta = np.abs(
                current_rows[observable] - previous_rows[observable]
            )
            worst_index = int(np.argmax(absolute_delta))
            deltas[(polarization, observable)] = (
                float(absolute_delta[worst_index]),
                float(current_rows["lambda_um"][worst_index]),
            )
    return deltas


def write_spectrum_csv(path: Path, spectrum: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(spectrum.dtype.names or ())
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fieldnames)
        for row in spectrum:
            writer.writerow([row[field] for field in fieldnames])


def save_order_spectrum(
    spectrum: np.ndarray,
    harmonic_orders: tuple[int, int],
) -> Path:
    path = convergence_order_data_dir / (
        f"orders-{harmonic_orders[0]:02d}-{harmonic_orders[1]:02d}.csv"
    )
    write_spectrum_csv(path, spectrum)
    return path


def save_convergence_table(records: list[dict[str, object]]) -> None:
    convergence_data_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = (
        "order_x",
        "order_y",
        "harmonics",
        "polarization",
        "observable",
        "peak_wavelength_um",
        "peak_value",
        "fwhm_um",
        "curve_linf_delta",
        "curve_linf_wavelength_um",
        "peak_wavelength_delta_um",
        "peak_value_delta",
        "fwhm_delta_um",
        "energy_residual",
        "step_passed",
        "consecutive_passes",
    )
    with convergence_data_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def append_convergence_records(
    records: list[dict[str, object]],
    harmonic_orders: tuple[int, int],
    spectrum: np.ndarray,
    metrics: dict[tuple[str, str], PeakMetrics],
    previous_metrics: dict[tuple[str, str], PeakMetrics] | None,
    deltas: dict[tuple[str, str], tuple[float, float]] | None,
    energy_residual: float,
    step_passed: bool,
    consecutive_passes: int,
) -> None:
    harmonics = int(spectrum["harmonics"][0])
    for polarization in polarizations:
        for observable in convergence_observables:
            key = (polarization, observable)
            metric = metrics.get(key)
            previous_metric = (
                None if previous_metrics is None else previous_metrics.get(key)
            )
            records.append(
                {
                    "order_x": harmonic_orders[0],
                    "order_y": harmonic_orders[1],
                    "harmonics": harmonics,
                    "polarization": polarization,
                    "observable": observable,
                    "peak_wavelength_um": (
                        "" if metric is None else f"{metric.wavelength_um:.12g}"
                    ),
                    "peak_value": "" if metric is None else f"{metric.value:.12g}",
                    "fwhm_um": "" if metric is None else f"{metric.fwhm_um:.12g}",
                    "curve_linf_delta": (
                        "" if deltas is None else f"{deltas[key][0]:.12g}"
                    ),
                    "curve_linf_wavelength_um": (
                        "" if deltas is None else f"{deltas[key][1]:.12g}"
                    ),
                    "peak_wavelength_delta_um": (
                        ""
                        if metric is None or previous_metric is None
                        else f"{abs(metric.wavelength_um - previous_metric.wavelength_um):.12g}"
                    ),
                    "peak_value_delta": (
                        ""
                        if metric is None or previous_metric is None
                        else f"{abs(metric.value - previous_metric.value):.12g}"
                    ),
                    "fwhm_delta_um": (
                        ""
                        if metric is None or previous_metric is None
                        else f"{abs(metric.fwhm_um - previous_metric.fwhm_um):.12g}"
                    ),
                    "energy_residual": f"{energy_residual:.12g}",
                    "step_passed": int(step_passed),
                    "consecutive_passes": consecutive_passes,
                }
            )


def convergence_step_passes(
    metrics: dict[tuple[str, str], PeakMetrics],
    previous_metrics: dict[tuple[str, str], PeakMetrics],
    deltas: dict[tuple[str, str], tuple[float, float]],
) -> bool:
    if any(delta[0] > curve_linf_tolerance for delta in deltas.values()):
        return False
    for key, current in metrics.items():
        previous = previous_metrics[key]
        if abs(current.wavelength_um - previous.wavelength_um) > peak_wavelength_tolerance_um:
            return False
        value_tolerance = (
            nonreciprocity_peak_tolerance
            if key[1] == "eta"
            else peak_value_tolerance
        )
        if abs(current.value - previous.value) > value_tolerance:
            return False
        if abs(current.fwhm_um - previous.fwhm_um) > fwhm_tolerance_um:
            return False
    return True


def print_convergence_step(
    harmonic_orders: tuple[int, int],
    metrics: dict[tuple[str, str], PeakMetrics],
    previous_metrics: dict[tuple[str, str], PeakMetrics] | None,
    deltas: dict[tuple[str, str], tuple[float, float]] | None,
    step_passed: bool,
    consecutive_passes: int,
) -> None:
    print(f"orders={harmonic_orders}, harmonics={(2 * harmonic_orders[0] + 1) * (2 * harmonic_orders[1] + 1)}")
    for key, current in metrics.items():
        if previous_metrics is None:
            delta_text = "first order"
        else:
            previous = previous_metrics[key]
            delta_text = (
                f"d_lambda={abs(current.wavelength_um - previous.wavelength_um):.3e} um, "
                f"d_peak={abs(current.value - previous.value):.3e}, "
                f"d_FWHM={abs(current.fwhm_um - previous.fwhm_um):.3e} um"
            )
        print(
            f"  {key[0]} {key[1]}: lambda={current.wavelength_um:.6f} um, "
            f"peak={current.value:.6f}, FWHM={current.fwhm_um:.6f} um; "
            f"{delta_text}"
        )
    if deltas is not None:
        worst_key = max(deltas, key=lambda key: deltas[key][0])
        print(
            f"  worst full-spectrum L_inf={deltas[worst_key][0]:.6e} "
            f"at {deltas[worst_key][1]:.6f} um for "
            f"{worst_key[0]} {worst_key[1]}"
        )
    print(
        f"  step_passed={step_passed}, "
        f"consecutive_passes={consecutive_passes}/{required_consecutive_passes}"
    )


def solve_converged_spectrum() -> tuple[np.ndarray, tuple[int, int]]:
    if len(convergence_orders) < required_consecutive_passes + 1:
        raise ValueError("convergence_orders does not contain enough increments")

    records: list[dict[str, object]] = []
    previous_spectrum: np.ndarray | None = None
    previous_metrics: dict[tuple[str, str], PeakMetrics] | None = None
    consecutive_passes = 0
    last_summary = "no order completed"

    for harmonic_orders in convergence_orders:
        with asyrcwa.timed_step(f"solve orders={harmonic_orders}"):
            spectrum = solve_spectrum(harmonic_orders)
        energy_residual = validate_spectrum(spectrum, harmonic_orders)
        order_data_path = save_order_spectrum(spectrum, harmonic_orders)
        print(f"Saved raw order spectrum to {order_data_path}.")
        metrics = peak_metrics(spectrum)
        deltas = (
            None
            if previous_spectrum is None
            else curve_deltas(previous_spectrum, spectrum)
        )
        step_passed = (
            False
            if previous_metrics is None or deltas is None
            else convergence_step_passes(metrics, previous_metrics, deltas)
        )
        consecutive_passes = consecutive_passes + 1 if step_passed else 0
        append_convergence_records(
            records,
            harmonic_orders,
            spectrum,
            metrics,
            previous_metrics,
            deltas,
            energy_residual,
            step_passed,
            consecutive_passes,
        )
        save_convergence_table(records)
        print_convergence_step(
            harmonic_orders,
            metrics,
            previous_metrics,
            deltas,
            step_passed,
            consecutive_passes,
        )
        last_summary = (
            f"orders={harmonic_orders}, step_passed={step_passed}, "
            f"consecutive={consecutive_passes}"
        )
        if consecutive_passes >= required_consecutive_passes:
            return spectrum, harmonic_orders
        previous_spectrum = spectrum
        previous_metrics = metrics

    raise RuntimeError(
        "publication spectrum did not converge; formal data and plot were not "
        f"written ({last_summary}). Inspect {convergence_data_path} and extend "
        "convergence_orders only after checking the reported deltas."
    )


def save_publication_data(
    spectrum: np.ndarray,
    harmonic_orders: tuple[int, int],
) -> None:
    write_spectrum_csv(spectrum_data_path, spectrum)

    metadata = {
        "backend_directory": str(asyrcwa.module_directory()),
        "geometry_um": {
            "period": period_um,
            "ge_hole_width": ge_hole_width_um,
            "ge_hole_layer_height": ge_hole_layer_height_um,
            "moo3_height": moo3_height_um,
            "wsm_height": wsm_height_um,
            "ag_height": ag_height_um,
        },
        "angles_deg": list(angles_deg),
        "phi_deg": phi_deg,
        "polarizations": list(polarizations),
        "wavelength_grid_um": {
            "minimum": float(wavelengths_um[0]),
            "maximum": float(wavelengths_um[-1]),
            "points": len(wavelengths_um),
        },
        "final_orders": list(harmonic_orders),
        "harmonics": int(spectrum["harmonics"][0]),
        "lattice_truncation": lattice_truncation,
        "fourier_options": {
            "formulation": fourier_formulation,
            "lanczos_smoothing": lanczos_smoothing,
            "lanczos_power": lanczos_power,
            "lanczos_width": lanczos_width,
            "resolution": fourier_resolution,
        },
        "convergence": {
            "orders_tested": [list(value) for value in convergence_orders],
            "critical_peak_window_um": list(critical_peak_window_um),
            "required_consecutive_passes": required_consecutive_passes,
            "curve_linf_tolerance": curve_linf_tolerance,
            "peak_wavelength_tolerance_um": peak_wavelength_tolerance_um,
            "peak_value_tolerance": peak_value_tolerance,
            "nonreciprocity_peak_tolerance": nonreciprocity_peak_tolerance,
            "fwhm_tolerance_um": fwhm_tolerance_um,
            "energy_balance_tolerance": energy_balance_tolerance,
        },
        "materials": {
            "wsm": wsm_parameters,
            "ag": ag_parameters,
            "moo3": moo3_parameters,
            "ge_refractive_index": 4.0,
        },
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(f"Saved {spectrum_data_path} and {metadata_path}.")


def plot_spectrum(
    spectrum: np.ndarray,
    harmonic_orders: tuple[int, int],
) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figure_size,
        sharey=True,
        constrained_layout=True,
    )
    plot_fr_axes(axes, spectrum, polarizations)
    for ax in axes:
        ax.set_xlim(wavelengths_um.min(), wavelengths_um.max())
    fig.suptitle(
        "Ge square-hole / alpha-MoO3 / WSM / Ag spectrum, "
        f"orders={harmonic_orders}, "
        f"alpha-MoO3 twist={moo3_parameters['twist_deg']:g} deg"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(fig)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    spectrum, harmonic_orders = solve_converged_spectrum()
    save_publication_data(spectrum, harmonic_orders)
    plot_spectrum(spectrum, harmonic_orders)
    return spectrum


if __name__ == "__main__":
    main()

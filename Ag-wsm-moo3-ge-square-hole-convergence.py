"""Convergence of TE/TM characteristic peaks for the Ge/MoO3/WSM/Ag stack.

The four requested truncation orders are evaluated on the same 1500-point
wavelength grid.  The resulting forward absorptivity and exact reverse-channel
emissivity curves are overlaid in one figure, while the characteristic peak
height, wavelength, and FWHM are written to a CSV table.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np

import asyrcwa
from asyrcwa.spectrum import measure_peak, solve_fr


project_root = Path(__file__).resolve().parent

# Geometry and material constants are kept explicit to make this convergence
# calculation reproducible and independent of runtime configuration.
period_um = 8.36
ge_hole_width_um = 3.31
ge_hole_layer_height_um = 3.33
moo3_height_um = 0.2
wsm_height_um = 0.48
ag_height_um = 0.5

theta_deg = 8.0
phi_deg = 0.0
angles_deg = (+theta_deg, -theta_deg)
polarizations = ("TE", "TM")
wavelength_min_um = 15.5
wavelength_max_um = 18.3
wavelength_point_count = 1500
wavelengths_um = np.linspace(
    wavelength_min_um,
    wavelength_max_um,
    wavelength_point_count,
)

# Orders=(N,N) with Circular truncation retains the reciprocal-space disk
# implied by the requested order.  These are the four cases requested.
truncation_orders = (5, 6, 7, 8)
lattice_truncation = "Circular"
workers = 14
workers_per_angle = max(1, workers // len(angles_deg))
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8
peak_value_tolerance_percent = 1.0

wsm_parameters = {
    "node_separation_m_inv": 2.0e9,
    "node_separation_direction": (0.0, 1.0, 0.0),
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
    "twist_deg": 0.0,
}

# Windows follow the distinct TE/TM resonances in the spectrum.  A fixed
# window is used for every truncation order so that the table compares the
# same physical peak rather than allowing a peak identity to change.
peak_specs = {
    "TE": (
        ("TE-1", "emissivity_same_channel", (15.52, 15.64)),
        ("TE-2", "A", (15.63, 15.76)),
    ),
    "TM": (
        ("TM-1", "A", (15.98, 16.19)),
        ("TM-2", "emissivity_same_channel", (16.22, 16.49)),
        ("TM-3", "A", (16.50, 16.75)),
        ("TM-4", "emissivity_same_channel", (17.10, 17.34)),
        ("TM-5", "A", (17.31, 17.54)),
        ("TM-6", "emissivity_same_channel", (17.69, 17.90)),
        ("TM-7", "A", (17.84, 18.08)),
    ),
}

plot_path = project_root / "images" / "Ag-wsm-moo3-ge-square-hole-convergence.png"
table_path = project_root / "data" / "Ag-wsm-moo3-ge-square-hole-convergence-orders-5-8.csv"
spectrum_data_dir = project_root / "data" / "Ag-wsm-moo3-ge-square-hole-convergence-spectra"
figure_size = (13.0, 5.2)
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object, order: int) -> object:
    """Build one identical stack with only the truncation order changed."""
    if not 0.0 < ge_hole_width_um < period_um:
        raise ValueError("ge_hole_width_um must be positive and smaller than period_um")
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=(order, order),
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
    sim.AddLayer("Ag", ag_height_um, "Ag")
    return sim


def solve_order(order: int) -> np.ndarray:
    return solve_fr(
        rcwa=asyrcwa,
        build_simulation=lambda rcwa: build_simulation(rcwa, order),
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=workers_per_angle,
    )


def measure_order_peaks(order: int, spectrum: np.ndarray) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for polarization in polarizations:
        rows = np.sort(spectrum[spectrum["pol"] == polarization], order="lambda_um")
        for channel, observable, window_um in peak_specs[polarization]:
            peak = measure_peak(
                rows["lambda_um"],
                rows[observable],
                window_um=window_um,
            )
            results.append(
                {
                    "requested_order": order,
                    "retained_harmonics": int(rows["harmonics"][0]),
                    "polarization": polarization,
                    "channel": channel,
                    "observable": observable,
                    "peak_wavelength_um": peak.wavelength_um,
                    "peak_value": peak.value,
                    "peak_percent": 100.0 * peak.value,
                    "fwhm_um": peak.fwhm_um,
                    "q_factor": peak.wavelength_um / peak.fwhm_um,
                }
            )
    return results


def export_table(results: list[dict[str, object]]) -> None:
    table_path.parent.mkdir(parents=True, exist_ok=True)
    with table_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Saved {table_path}.")


def export_spectra(spectra: dict[int, np.ndarray]) -> None:
    """Write the complete paired TE/TM spectrum for every truncation order."""
    spectrum_data_dir.mkdir(parents=True, exist_ok=True)
    for order in truncation_orders:
        spectrum = spectra[order]
        if spectrum.dtype.names is None:
            raise RuntimeError("spectrum must be a structured array")
        rows = np.sort(spectrum, order=("lambda_um", "pol", "theta_deg"))
        data_path = spectrum_data_dir / f"orders-{order}.csv"
        with data_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(spectrum.dtype.names)
            for row in rows:
                writer.writerow(row[name].item() for name in spectrum.dtype.names)
        print(f"Saved {data_path}.")


def add_convergence_metrics(results: list[dict[str, object]]) -> None:
    """Add adjacent-order peak-height changes and a documented pass/fail flag."""
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for result in results:
        grouped.setdefault(
            (str(result["polarization"]), str(result["channel"])), []
        ).append(result)
    for sequence in grouped.values():
        sequence.sort(key=lambda result: int(result["requested_order"]))
        previous: dict[str, object] | None = None
        for result in sequence:
            if previous is None:
                result["delta_peak_value_vs_previous"] = ""
                result["relative_peak_change_percent"] = ""
                result["delta_peak_wavelength_um"] = ""
                result["converged_step"] = ""
            else:
                value = float(result["peak_value"])
                previous_value = float(previous["peak_value"])
                wavelength = float(result["peak_wavelength_um"])
                previous_wavelength = float(previous["peak_wavelength_um"])
                delta_value = value - previous_value
                relative_change = 100.0 * delta_value / previous_value
                delta_wavelength = wavelength - previous_wavelength
                result["delta_peak_value_vs_previous"] = delta_value
                result["relative_peak_change_percent"] = relative_change
                result["delta_peak_wavelength_um"] = delta_wavelength
                result["converged_step"] = (
                    abs(relative_change) <= peak_value_tolerance_percent
                )
            previous = result


def plot_convergence(spectra: dict[int, np.ndarray]) -> None:
    colors = {5: "#1f77b4", 6: "#ff7f0e", 7: "#2ca02c", 8: "#d62728"}
    fig, axes = plt.subplots(
        1,
        2,
        figsize=figure_size,
        sharey=True,
        constrained_layout=True,
    )
    for ax, polarization in zip(axes, polarizations):
        for order in truncation_orders:
            rows = np.sort(spectra[order][spectra[order]["pol"] == polarization], order="lambda_um")
            color = colors[order]
            ax.plot(
                rows["lambda_um"],
                rows["A"],
                color=color,
                linewidth=1.5,
                label=f"N={order}, A(+{theta_deg:g}°)",
            )
            ax.plot(
                rows["lambda_um"],
                rows["emissivity_same_channel"],
                color=color,
                linewidth=1.1,
                linestyle="--",
                alpha=0.82,
                label=f"N={order}, e(+{theta_deg:g}°)",
            )
        ax.set_title(f"{polarization} polarization")
        ax.set_xlabel("Wavelength (µm)")
        ax.set_xlim(wavelength_min_um, wavelength_max_um)
        ax.set_ylim(-0.02, 1.03)
        ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.8)
    axes[0].set_ylabel("Response")
    axes[-1].legend(loc="lower right", fontsize=7, frameon=False, ncol=2)
    fig.suptitle(
        "TE/TM peak convergence: Ge square-hole / α-MoO3 / WSM / Ag\n"
        f"Circular truncation, 1500 wavelengths, orders N={truncation_orders[0]}–{truncation_orders[-1]}"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def main() -> list[dict[str, object]]:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"Running {wavelength_point_count} wavelengths for orders "
        f"{', '.join(str(order) for order in truncation_orders)} ..."
    )
    spectra: dict[int, np.ndarray] = {}
    all_results: list[dict[str, object]] = []
    for order in truncation_orders:
        spectrum = solve_order(order)
        spectra[order] = spectrum
        results = measure_order_peaks(order, spectrum)
        all_results.extend(results)
        print(
            f"N={order}: retained harmonics={int(np.unique(spectrum['harmonics'])[0])}, "
            f"rows={len(spectrum)}"
        )
    add_convergence_metrics(all_results)
    export_spectra(spectra)
    export_table(all_results)
    plot_convergence(spectra)
    print("\nPeak convergence summary (peak value):")
    for result in all_results:
        print(
            f"N={result['requested_order']} ({result['retained_harmonics']:3d}) "
            f"{result['channel']:5s} {result['observable']:24s} "
            f"lambda={result['peak_wavelength_um']:.6f} um, "
            f"peak={result['peak_value']:.8f} ({result['peak_percent']:.4f}%)"
        )
    return all_results


if __name__ == "__main__":
    main()

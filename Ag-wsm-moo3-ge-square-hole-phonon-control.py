"""Test whether alpha-MoO3 phonons enhance TE/TM nonreciprocity.

The complete Ge square-hole/MoO3/WSM/Ag structure is compared with an
otherwise identical phonon-off reference.  In the reference, the MoO3
Lorentz oscillators are removed while the biaxial high-frequency tensor
diag(epsilon_inf) and the physical MoO3 thickness are retained.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
import numpy as np

import asyrcwa
from asyrcwa.spectrum import measure_peak, solve_fr


project_root = Path(__file__).resolve().parent

# Geometry and material parameters are identical in the two calculations.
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
wavelength_point_count = 1501
wavelengths_um = np.linspace(
    wavelength_min_um,
    wavelength_max_um,
    wavelength_point_count,
)

orders = (7, 7)
lattice_truncation = "Circular"
workers = 14
workers_per_angle = max(1, workers // len(angles_deg))
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8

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

# These fixed windows identify the nine absorption/emission resonances used
# in the Results figures.  Peak labels lambda_1 ... lambda_9 follow increasing
# wavelength, independent of whether the peak belongs to alpha or e.
peak_specs = {
    "TE": (
        ("lambda_1", "TE-1", "emissivity_same_channel", (15.52, 15.64)),
        ("lambda_2", "TE-2", "A", (15.63, 15.76)),
    ),
    "TM": (
        ("lambda_3", "TM-1", "A", (15.98, 16.19)),
        ("lambda_4", "TM-2", "emissivity_same_channel", (16.22, 16.49)),
        ("lambda_5", "TM-3", "A", (16.50, 16.75)),
        ("lambda_6", "TM-4", "emissivity_same_channel", (17.10, 17.34)),
        ("lambda_7", "TM-5", "A", (17.31, 17.54)),
        ("lambda_8", "TM-6", "emissivity_same_channel", (17.69, 17.86)),
        ("lambda_9", "TM-7", "A", (17.84, 18.08)),
    ),
}

# A wider material-only grid displays all three Reststrahlen bands, including
# the x and z bands below the spectral calculation window.
permittivity_wavelengths_um = np.linspace(9.5, 18.5, 2401)

plot_path = (
    project_root
    / "images"
    / "Ag-wsm-moo3-ge-square-hole-phonon-control.png"
)
permittivity_data_path = (
    project_root
    / "data"
    / "Ag-wsm-moo3-ge-square-hole-moo3-permittivity.csv"
)
spectrum_data_paths = {
    polarization: (
        project_root
        / "data"
        / f"Ag-wsm-moo3-ge-square-hole-phonon-control-{polarization.lower()}.csv"
    )
    for polarization in polarizations
}
peak_data_path = (
    project_root
    / "data"
    / "Ag-wsm-moo3-ge-square-hole-phonon-control-peaks.csv"
)
figure_size = (13.0, 12.0)
figure_dpi = 300
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def phonon_off_moo3_tensor() -> np.ndarray:
    """Return the rotated epsilon_inf tensor with every Lorentz pole removed."""
    epsilon_x, epsilon_y, epsilon_z = moo3_parameters["epsilon_inf"]
    angle_rad = np.deg2rad(float(moo3_parameters["twist_deg"]))
    cosine = np.cos(angle_rad)
    sine = np.sin(angle_rad)
    return np.asarray(
        [
            [
                cosine**2 * epsilon_x + sine**2 * epsilon_y,
                cosine * sine * (epsilon_x - epsilon_y),
                0.0,
            ],
            [
                cosine * sine * (epsilon_x - epsilon_y),
                sine**2 * epsilon_x + cosine**2 * epsilon_y,
                0.0,
            ],
            [0.0, 0.0, epsilon_z],
        ],
        dtype=complex,
    )


def build_simulation(rcwa: object, phonons_enabled: bool) -> object:
    if not 0.0 < ge_hole_width_um < period_um:
        raise ValueError("ge_hole_width_um must be positive and smaller than period_um")

    simulation = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation=lattice_truncation,
    )
    simulation.SetFourierOptions(
        Formulation=fourier_formulation,
        LanczosSmoothing=lanczos_smoothing,
        LanczosPower=lanczos_power,
        LanczosWidth=lanczos_width,
        Resolution=fourier_resolution,
    )
    simulation.SetMaterial("Air", 1.0 + 0.0j)
    simulation.SetMaterial("Ge", 4.0**2 + 0.0j)
    if phonons_enabled:
        simulation.SetMaterialModel("MoO3", "PhononPolariton", moo3_parameters)
    else:
        simulation.SetMaterial("MoO3", phonon_off_moo3_tensor())
    simulation.SetMaterialModel("WSM", "WSM", wsm_parameters)
    simulation.SetMaterialModel("Ag", "Drude", ag_parameters)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("Air")

    simulation.AddLayer("Ge_square_hole", ge_hole_layer_height_um, "Ge")
    simulation.SetRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_hole_width_um, 0.5 * ge_hole_width_um),
    )
    simulation.AddLayer("MoO3", moo3_height_um, "MoO3")
    simulation.AddLayer("WSM", wsm_height_um, "WSM")
    simulation.AddLayer("Ag", ag_height_um, "Ag")
    return simulation


def solve_structure(phonons_enabled: bool) -> np.ndarray:
    return solve_fr(
        rcwa=asyrcwa,
        build_simulation=lambda rcwa: build_simulation(rcwa, phonons_enabled),
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=workers_per_angle,
    )


def moo3_permittivity() -> np.ndarray:
    """Evaluate the exact built-in material model used by the RCWA solve."""
    epsilon = np.empty((len(permittivity_wavelengths_um), 3), dtype=complex)
    for index, wavelength_um in enumerate(permittivity_wavelengths_um):
        tensors = asyrcwa.MaterialModelTensors(
            "PhononPolariton",
            float(wavelength_um),
            moo3_parameters,
        )
        tensor = np.asarray(tensors["epsilon"], dtype=complex)
        epsilon[index] = np.diag(tensor)
    return epsilon


def sorted_rows(spectrum: np.ndarray, polarization: str) -> np.ndarray:
    rows = np.sort(spectrum[spectrum["pol"] == polarization], order="lambda_um")
    if len(rows) != len(wavelengths_um):
        raise RuntimeError(f"incomplete {polarization} spectrum")
    if not np.allclose(rows["lambda_um"], wavelengths_um, rtol=0.0, atol=1.0e-12):
        raise RuntimeError(f"incorrect {polarization} wavelength grid")
    return rows


def measure_full_structure_peaks(
    full_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
) -> list[dict[str, object]]:
    results: list[dict[str, object]] = []
    for polarization in polarizations:
        full_rows = sorted_rows(full_spectrum, polarization)
        reference_rows = sorted_rows(reference_spectrum, polarization)
        for label, channel, observable, window_um in peak_specs[polarization]:
            peak = measure_peak(
                full_rows["lambda_um"],
                full_rows[observable],
                window_um=window_um,
            )
            wavelength_um = float(peak.wavelength_um)
            alpha_full = float(np.interp(wavelength_um, full_rows["lambda_um"], full_rows["A"]))
            emissivity_full = float(
                np.interp(
                    wavelength_um,
                    full_rows["lambda_um"],
                    full_rows["emissivity_same_channel"],
                )
            )
            eta_full = float(np.interp(wavelength_um, full_rows["lambda_um"], full_rows["eta"]))
            eta_reference = float(
                np.interp(wavelength_um, reference_rows["lambda_um"], reference_rows["eta"])
            )
            results.append(
                {
                    "label": label,
                    "channel": channel,
                    "polarization": polarization,
                    "observable": observable,
                    "peak_wavelength_um": wavelength_um,
                    "peak_observable_value": float(peak.value),
                    "alpha_full": alpha_full,
                    "emissivity_full": emissivity_full,
                    "eta_full": eta_full,
                    "eta_phonon_off": eta_reference,
                    "delta_eta": eta_full - eta_reference,
                }
            )
    return results


def export_permittivity(epsilon: np.ndarray) -> None:
    permittivity_data_path.parent.mkdir(parents=True, exist_ok=True)
    with permittivity_data_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(
            (
                "lambda_um",
                "re_epsilon_x",
                "im_epsilon_x",
                "re_epsilon_y",
                "im_epsilon_y",
                "re_epsilon_z",
                "im_epsilon_z",
            )
        )
        for wavelength_um, values in zip(permittivity_wavelengths_um, epsilon):
            writer.writerow(
                (
                    wavelength_um,
                    values[0].real,
                    values[0].imag,
                    values[1].real,
                    values[1].imag,
                    values[2].real,
                    values[2].imag,
                )
            )
    print(f"Saved {permittivity_data_path}.")


def export_spectra(
    full_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
) -> None:
    for polarization in polarizations:
        full_rows = sorted_rows(full_spectrum, polarization)
        reference_rows = sorted_rows(reference_spectrum, polarization)
        data_path = spectrum_data_paths[polarization]
        data_path.parent.mkdir(parents=True, exist_ok=True)
        with data_path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(
                (
                    "lambda_um",
                    "alpha_full",
                    "emissivity_full",
                    "eta_full",
                    "alpha_phonon_off",
                    "emissivity_phonon_off",
                    "eta_phonon_off",
                    "delta_eta",
                    "retained_harmonics",
                    "delta_eta_positive",
                    "delta_eta_negative",
                )
            )
            for full_row, reference_row in zip(full_rows, reference_rows):
                delta_eta = float(full_row["eta"] - reference_row["eta"])
                writer.writerow(
                    (
                        full_row["lambda_um"],
                        full_row["A"],
                        full_row["emissivity_same_channel"],
                        full_row["eta"],
                        reference_row["A"],
                        reference_row["emissivity_same_channel"],
                        reference_row["eta"],
                        delta_eta,
                        full_row["harmonics"],
                        max(delta_eta, 0.0),
                        min(delta_eta, 0.0),
                    )
                )
        print(f"Saved {data_path}.")


def export_peaks(peaks: list[dict[str, object]]) -> None:
    peak_data_path.parent.mkdir(parents=True, exist_ok=True)
    with peak_data_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(peaks[0]))
        writer.writeheader()
        writer.writerows(peaks)
    print(f"Saved {peak_data_path}.")


def reststrahlen_bands_um() -> dict[str, tuple[float, float]]:
    bands: dict[str, tuple[float, float]] = {}
    for axis, omega_to, omega_lo in zip(
        ("x", "y", "z"),
        moo3_parameters["omega_to_cm_inv"],
        moo3_parameters["omega_lo_cm_inv"],
    ):
        bands[axis] = (1.0e4 / omega_lo, 1.0e4 / omega_to)
    return bands


def add_reststrahlen_bands(axis: plt.Axes) -> None:
    colors = {"x": "#4c78a8", "y": "#f2a541", "z": "#8f63b8"}
    for component, (lower_um, upper_um) in reststrahlen_bands_um().items():
        axis.axvspan(
            lower_um,
            upper_um,
            color=colors[component],
            alpha=0.12,
            linewidth=0.0,
        )
        axis.text(
            0.5 * (lower_um + upper_um),
            0.04,
            rf"RB$_{{{component}}}$",
            color=colors[component],
            fontsize=9,
            fontweight="bold",
            ha="center",
            va="bottom",
            transform=axis.get_xaxis_transform(),
        )


def latex_peak_label(label: str) -> str:
    return rf"$\lambda_{{{label.split('_')[-1]}}}$"


def add_peak_markers(
    axis: plt.Axes,
    peaks: list[dict[str, object]],
    polarization: str | None = None,
    labels: bool = True,
) -> None:
    selected = [
        peak
        for peak in peaks
        if polarization is None or peak["polarization"] == polarization
    ]
    colors = {"TE": "#d97706", "TM": "#7c3aed"}
    for index, peak in enumerate(selected):
        color = colors[str(peak["polarization"])]
        wavelength_um = float(peak["peak_wavelength_um"])
        axis.axvline(
            wavelength_um,
            color=color,
            linewidth=0.8,
            linestyle=(0, (3, 2)),
            alpha=0.7,
            zorder=0,
        )
        if labels:
            axis.text(
                wavelength_um,
                0.98 - 0.075 * (index % 2),
                latex_peak_label(str(peak["label"])),
                color=color,
                fontsize=8,
                rotation=90,
                ha="right",
                va="top",
                transform=axis.get_xaxis_transform(),
            )


def plot_results(
    epsilon: np.ndarray,
    full_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    peaks: list[dict[str, object]],
) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ("Times New Roman", "DejaVu Serif"),
            "mathtext.fontset": "stix",
            "font.size": 10.5,
            "axes.linewidth": 1.0,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )
    figure, axes = plt.subplots(
        3,
        2,
        figsize=figure_size,
        constrained_layout=True,
    )
    component_colors = ("#0072b2", "#d55e00", "#009e73")
    component_labels = (r"$\epsilon_x$", r"$\epsilon_y$", r"$\epsilon_z$")

    for component, (color, label) in enumerate(
        zip(component_colors, component_labels)
    ):
        axes[0, 0].plot(
            permittivity_wavelengths_um,
            epsilon[:, component].real,
            color=color,
            linewidth=1.7,
            label=label,
        )
        axes[0, 1].plot(
            permittivity_wavelengths_um,
            epsilon[:, component].imag,
            color=color,
            linewidth=1.7,
            label=label,
        )

    for axis in axes[0]:
        add_reststrahlen_bands(axis)
        add_peak_markers(axis, peaks, labels=True)
        axis.set_xlim(permittivity_wavelengths_um[0], permittivity_wavelengths_um[-1])
        axis.set_xlabel(r"Wavelength ($\mu$m)")
        axis.grid(alpha=0.18, linewidth=0.6)
        axis.legend(loc="upper left", ncol=3, frameon=False)
    axes[0, 0].set_yscale("symlog", linthresh=1.0, linscale=0.8)
    axes[0, 0].set_ylabel(r"$\operatorname{Re}(\epsilon)$")
    axes[0, 0].set_title(r"(a) $\alpha$-MoO$_3$ real permittivity")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_ylim(bottom=1.0e-4)
    axes[0, 1].set_ylabel(r"$\operatorname{Im}(\epsilon)$")
    axes[0, 1].set_title(r"(b) $\alpha$-MoO$_3$ loss")

    spectral_limits = {"TE": (15.5, 15.8), "TM": (15.8, 18.1)}
    for column, polarization in enumerate(polarizations):
        full_rows = sorted_rows(full_spectrum, polarization)
        reference_rows = sorted_rows(reference_spectrum, polarization)
        delta_eta = np.asarray(full_rows["eta"] - reference_rows["eta"], dtype=float)

        axes[1, column].plot(
            full_rows["lambda_um"],
            full_rows["eta"],
            color="#c62828",
            linewidth=2.0,
            label=r"Full MoO$_3$ phonon model",
        )
        axes[1, column].plot(
            reference_rows["lambda_um"],
            reference_rows["eta"],
            color="#4d4d4d",
            linewidth=1.6,
            linestyle="--",
            label=r"Phonon off: $\epsilon=\epsilon_\infty$",
        )
        add_peak_markers(axes[1, column], peaks, polarization=polarization)
        axes[1, column].set_xlim(*spectral_limits[polarization])
        axes[1, column].set_ylim(0.0, 1.03)
        axes[1, column].set_xlabel(r"Wavelength ($\mu$m)")
        axes[1, column].set_ylabel(r"$\eta=|\alpha-e|$")
        axes[1, column].grid(alpha=0.2, linewidth=0.6)
        axes[1, column].legend(loc="upper right", frameon=False)
        axes[1, column].set_title(
            f"({chr(ord('c') + column)}) {polarization} phonon-control spectrum"
        )

        axes[2, column].axhline(0.0, color="#3f3f3f", linewidth=0.8)
        axes[2, column].plot(
            full_rows["lambda_um"],
            delta_eta,
            color="#007f5f",
            linewidth=1.8,
        )
        axes[2, column].fill_between(
            full_rows["lambda_um"],
            0.0,
            delta_eta,
            where=delta_eta >= 0.0,
            color="#2a9d8f",
            alpha=0.27,
            interpolate=True,
            label="Phonon enhancement",
        )
        axes[2, column].fill_between(
            full_rows["lambda_um"],
            0.0,
            delta_eta,
            where=delta_eta < 0.0,
            color="#e76f51",
            alpha=0.25,
            interpolate=True,
            label="Phonon suppression",
        )
        add_peak_markers(axes[2, column], peaks, polarization=polarization)
        axes[2, column].set_xlim(*spectral_limits[polarization])
        axes[2, column].set_ylim(-1.0, 1.0)
        axes[2, column].set_xlabel(r"Wavelength ($\mu$m)")
        axes[2, column].set_ylabel(
            r"$\Delta\eta=\eta_{\rm phonon}-\eta_{\rm reference}$"
        )
        axes[2, column].grid(alpha=0.2, linewidth=0.6)
        axes[2, column].legend(loc="upper right", frameon=False)
        axes[2, column].set_title(
            f"({chr(ord('e') + column)}) {polarization} nonreciprocity enhancement"
        )

    figure.suptitle(
        r"Phonon-polariton control: Ge square hole / $\alpha$-MoO$_3$ / WSM / Ag, "
        rf"$\theta=\pm{theta_deg:g}^\circ$, orders={orders}",
        fontsize=13,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi, bbox_inches="tight")
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def print_summary(
    full_spectrum: np.ndarray,
    reference_spectrum: np.ndarray,
    peaks: list[dict[str, object]],
) -> None:
    print("Phonon-control maxima:")
    for polarization in polarizations:
        full_rows = sorted_rows(full_spectrum, polarization)
        reference_rows = sorted_rows(reference_spectrum, polarization)
        delta_eta = np.asarray(full_rows["eta"] - reference_rows["eta"], dtype=float)
        maximum_index = int(np.argmax(delta_eta))
        print(
            f"  {polarization}: max delta_eta={delta_eta[maximum_index]:.6f} "
            f"at lambda={float(full_rows['lambda_um'][maximum_index]):.6f} um; "
            f"eta_full/reference={float(full_rows['eta'][maximum_index]):.6f}/"
            f"{float(reference_rows['eta'][maximum_index]):.6f}"
        )
    print("Full-structure peak wavelengths:")
    for peak in peaks:
        print(
            f"  {peak['label']} ({peak['channel']}): "
            f"lambda={float(peak['peak_wavelength_um']):.6f} um, "
            f"eta_full/reference/delta={float(peak['eta_full']):.6f}/"
            f"{float(peak['eta_phonon_off']):.6f}/"
            f"{float(peak['delta_eta']):+.6f}"
        )


def main() -> None:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print("Solving complete structure with the alpha-MoO3 Lorentz phonons.")
    full_spectrum = solve_structure(phonons_enabled=True)
    print("Solving phonon-off reference with only the MoO3 epsilon_inf tensor.")
    reference_spectrum = solve_structure(phonons_enabled=False)
    epsilon = moo3_permittivity()
    peaks = measure_full_structure_peaks(full_spectrum, reference_spectrum)

    export_permittivity(epsilon)
    export_spectra(full_spectrum, reference_spectrum)
    export_peaks(peaks)
    plot_results(epsilon, full_spectrum, reference_spectrum, peaks)
    print_summary(full_spectrum, reference_spectrum, peaks)


if __name__ == "__main__":
    main()

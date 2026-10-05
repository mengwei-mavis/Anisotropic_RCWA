"""Plot 5/6/7/8 Fourier-truncation spectra for the current square-hole structure."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


project_root = Path(__file__).resolve().parent
structure_path = project_root / "Ag-wsm-ge-square-hole.py"

truncations = (5, 6, 7, 8)
reuse_existing_order7_csv = True

existing_order7_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-tm.csv",
}
combined_csv_path = (
    project_root
    / "data"
    / "Ag-wsm-moo3-ge-square-hole-convergence-spectra.csv"
)
plot_path = (
    project_root
    / "Ag-wsm-moo3-ge-square-hole-convergence-spectra.png"
)

observable_columns = (
    ("A", "A(+theta)"),
    ("emissivity_same_channel", "e(+theta)"),
    ("eta", "|A-e|"),
)
colors = {
    5: "#1f77b4",
    6: "#ff7f0e",
    7: "#2ca02c",
    8: "#d62728",
}


def load_current_structure() -> object:
    spec = importlib.util.spec_from_file_location(
        "current_ag_wsm_moo3_ge_square_hole",
        structure_path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {structure_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def solve_for_truncation(structure: object, truncation: int) -> np.ndarray:
    structure.orders = (truncation, truncation)
    structure.workers_per_angle = max(
        1,
        int(structure.workers) // len(tuple(structure.angles_deg)),
    )
    return structure.solve_spectrum()


def load_existing_order7_spectrum() -> np.ndarray | None:
    if not reuse_existing_order7_csv:
        return None
    if not all(path.exists() for path in existing_order7_paths.values()):
        return None

    spectra = [
        np.genfromtxt(
            path,
            delimiter=",",
            names=True,
            dtype=None,
            encoding="utf-8",
        )
        for path in existing_order7_paths.values()
    ]
    spectrum = np.concatenate(spectra)
    if spectrum.dtype.names is None or "harmonics" not in spectrum.dtype.names:
        return None
    if not np.all(spectrum["harmonics"] == 225):
        return None
    return np.sort(spectrum, order=("pol", "lambda_um"))


def rows_for(
    spectra_by_truncation: dict[int, np.ndarray],
    truncation: int,
    polarization: str,
) -> np.ndarray:
    spectrum = spectra_by_truncation[truncation]
    return np.sort(spectrum[spectrum["pol"] == polarization], order="lambda_um")


def write_combined_csv(spectra_by_truncation: dict[int, np.ndarray]) -> None:
    combined_csv_path.parent.mkdir(parents=True, exist_ok=True)
    sample = next(iter(spectra_by_truncation.values()))
    if sample.dtype.names is None:
        raise RuntimeError("spectrum must be a structured array")
    fields = ("truncation", "orders", *sample.dtype.names)
    with combined_csv_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(fields)
        for truncation in truncations:
            spectrum = np.sort(
                spectra_by_truncation[truncation],
                order=("pol", "lambda_um"),
            )
            for row in spectrum:
                writer.writerow(
                    (
                        truncation,
                        f"({truncation},{truncation})",
                        *(row[name].item() for name in sample.dtype.names),
                    )
                )


def plot_spectra(
    structure: object,
    spectra_by_truncation: dict[int, np.ndarray],
) -> None:
    polarizations = tuple(structure.polarizations)
    fig, axes = plt.subplots(
        len(polarizations),
        len(observable_columns),
        figsize=(13.6, 7.2),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes = np.asarray(axes)

    for row_index, polarization in enumerate(polarizations):
        for column_index, (field_name, title) in enumerate(observable_columns):
            axis = axes[row_index, column_index]
            for truncation in truncations:
                rows = rows_for(spectra_by_truncation, truncation, polarization)
                axis.plot(
                    rows["lambda_um"],
                    rows[field_name],
                    color=colors[truncation],
                    linewidth=1.25 if truncation != 7 else 1.75,
                    alpha=0.86 if truncation != 7 else 1.0,
                    label=f"{truncation}",
                )
            axis.set_title(f"{polarization} {title}")
            axis.set_ylim(-0.03, 1.03)
            axis.grid(True, color="#dddddd", linewidth=0.7, alpha=0.75)
            if row_index == len(polarizations) - 1:
                axis.set_xlabel("Wavelength (um)")
            if column_index == 0:
                axis.set_ylabel("Spectrum")
            if row_index == 0 and column_index == len(observable_columns) - 1:
                axis.legend(
                    title="Orders",
                    frameon=False,
                    fontsize=8,
                    title_fontsize=8,
                    loc="lower right",
                )

    wavelength_values = np.asarray(structure.wavelengths_um, dtype=float)
    axes[-1, 0].set_xlim(float(wavelength_values.min()), float(wavelength_values.max()))
    fig.suptitle("Ge square-hole / alpha-MoO3 / WSM / Ag convergence spectra")
    fig.savefig(plot_path, dpi=240)
    plt.close(fig)


def main() -> dict[int, np.ndarray]:
    structure = load_current_structure()
    print(f"Using structure from {structure_path}.")
    print(f"Using asyrcwa backend from {structure.asyrcwa.module_directory()}.")

    spectra_by_truncation: dict[int, np.ndarray] = {}
    existing_order7 = load_existing_order7_spectrum()
    for truncation in truncations:
        if truncation == 7 and existing_order7 is not None:
            print("Loading existing Orders=(7,7) spectrum CSV...")
            spectra_by_truncation[truncation] = existing_order7
            continue
        print(f"Solving Orders=({truncation},{truncation})...")
        spectra_by_truncation[truncation] = solve_for_truncation(
            structure,
            truncation,
        )

    write_combined_csv(spectra_by_truncation)
    print(f"Saved {combined_csv_path}.")
    plot_spectra(structure, spectra_by_truncation)
    print(f"Saved {plot_path}.")
    return spectra_by_truncation


if __name__ == "__main__":
    main()



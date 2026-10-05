"""Fourier-truncation convergence audit for the current square-hole structure."""

from __future__ import annotations

import csv
import importlib.util
from pathlib import Path

import numpy as np


project_root = Path(__file__).resolve().parent
structure_path = project_root / "Ag-wsm-ge-square-hole.py"

truncations = (5, 6, 7, 8)
reference_truncation = max(truncations)
peak_observables = (
    ("A", "absorptivity"),
    ("emissivity_same_channel", "emissivity"),
    ("eta", "eta"),
)
minimum_peak_value = {
    "A": 0.05,
    "emissivity_same_channel": 0.05,
    "eta": 0.05,
}

output_path = (
    project_root
    / "data"
    / "Ag-wsm-moo3-ge-square-hole-convergence-peaks.csv"
)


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


def rows_for_polarization(spectrum: np.ndarray, polarization: str) -> np.ndarray:
    return np.sort(spectrum[spectrum["pol"] == polarization], order="lambda_um")


def local_peak_indices(values: np.ndarray) -> np.ndarray:
    return (
        np.flatnonzero((values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:]))
        + 1
    )


def build_reference_windows(
    reference_spectrum: np.ndarray,
    polarizations: tuple[str, ...],
) -> list[dict[str, object]]:
    windows: list[dict[str, object]] = []
    for polarization in polarizations:
        rows = rows_for_polarization(reference_spectrum, polarization)
        wavelengths = np.asarray(rows["lambda_um"], dtype=float)
        lower_limit = float(wavelengths[0])
        upper_limit = float(wavelengths[-1])
        for field_name, field_label in peak_observables:
            values = np.asarray(rows[field_name], dtype=float)
            threshold = minimum_peak_value[field_name]
            peaks = [
                int(index)
                for index in local_peak_indices(values)
                if float(values[index]) >= threshold
            ]
            peaks.sort(key=lambda index: float(wavelengths[index]))
            if not peaks:
                continue

            peak_wavelengths = [float(wavelengths[index]) for index in peaks]
            boundaries = [lower_limit]
            boundaries.extend(
                0.5 * (left + right)
                for left, right in zip(peak_wavelengths, peak_wavelengths[1:])
            )
            boundaries.append(upper_limit)

            for peak_number, index in enumerate(peaks, start=1):
                windows.append({
                    "polarization": polarization,
                    "field": field_name,
                    "field_label": field_label,
                    "peak_number": peak_number,
                    "reference_lambda_um": float(wavelengths[index]),
                    "reference_value": float(values[index]),
                    "window_lower_um": float(boundaries[peak_number - 1]),
                    "window_upper_um": float(boundaries[peak_number]),
                })
    return windows


def peak_row_in_window(
    rows: np.ndarray,
    field_name: str,
    lower_um: float,
    upper_um: float,
) -> np.void:
    wavelengths = np.asarray(rows["lambda_um"], dtype=float)
    selected = np.flatnonzero((wavelengths >= lower_um) & (wavelengths <= upper_um))
    if len(selected) == 0:
        raise RuntimeError(
            f"empty peak window {lower_um:.6f}..{upper_um:.6f} um"
        )
    values = np.asarray(rows[field_name], dtype=float)
    return rows[int(selected[np.argmax(values[selected])])]


def summarize_peaks(
    spectra_by_truncation: dict[int, np.ndarray],
    reference_windows: list[dict[str, object]],
) -> list[dict[str, object]]:
    reference_lookup: dict[tuple[str, str, int], dict[str, float]] = {}
    output_rows: list[dict[str, object]] = []
    for truncation in truncations:
        spectrum = spectra_by_truncation[truncation]
        harmonics = int(spectrum["harmonics"][0]) if len(spectrum) else 0
        for window in reference_windows:
            polarization = str(window["polarization"])
            field_name = str(window["field"])
            peak_number = int(window["peak_number"])
            rows = rows_for_polarization(spectrum, polarization)
            peak = peak_row_in_window(
                rows,
                field_name,
                float(window["window_lower_um"]),
                float(window["window_upper_um"]),
            )
            key = (polarization, field_name, peak_number)
            peak_value = float(peak[field_name])
            peak_lambda_um = float(peak["lambda_um"])
            if truncation == reference_truncation:
                reference_lookup[key] = {
                    "lambda_um": peak_lambda_um,
                    "value": peak_value,
                }
            reference = reference_lookup.get(key)
            output_rows.append({
                "truncation": truncation,
                "orders": f"({truncation},{truncation})",
                "harmonics": harmonics,
                "pol": polarization,
                "observable": field_name,
                "observable_label": str(window["field_label"]),
                "peak_number": peak_number,
                "window_lower_um": float(window["window_lower_um"]),
                "window_upper_um": float(window["window_upper_um"]),
                "lambda_um": peak_lambda_um,
                "peak_value": peak_value,
                "A": float(peak["A"]),
                "emissivity_same_channel": float(peak["emissivity_same_channel"]),
                "eta": float(peak["eta"]),
                "delta_lambda_um_vs_order8": np.nan
                if reference is None
                else peak_lambda_um - reference["lambda_um"],
                "delta_peak_value_vs_order8": np.nan
                if reference is None
                else peak_value - reference["value"],
            })
    return output_rows


def attach_reference_deltas(rows: list[dict[str, object]]) -> None:
    references = {
        (row["pol"], row["observable"], row["peak_number"]): row
        for row in rows
        if row["truncation"] == reference_truncation
    }
    for row in rows:
        reference = references[(row["pol"], row["observable"], row["peak_number"])]
        row["delta_lambda_um_vs_order8"] = (
            float(row["lambda_um"]) - float(reference["lambda_um"])
        )
        row["delta_peak_value_vs_order8"] = (
            float(row["peak_value"]) - float(reference["peak_value"])
        )


def write_csv(rows: list[dict[str, object]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "truncation",
        "orders",
        "harmonics",
        "pol",
        "observable",
        "observable_label",
        "peak_number",
        "window_lower_um",
        "window_upper_um",
        "lambda_um",
        "peak_value",
        "A",
        "emissivity_same_channel",
        "eta",
        "delta_lambda_um_vs_order8",
        "delta_peak_value_vs_order8",
    )
    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def print_summary(rows: list[dict[str, object]]) -> None:
    print(f"Saved {output_path}.")
    for polarization in ("TE", "TM"):
        print(f"{polarization}:")
        for field_name, field_label in peak_observables:
            selected = [
                row
                for row in rows
                if row["pol"] == polarization and row["observable"] == field_name
            ]
            peak_numbers = sorted({int(row["peak_number"]) for row in selected})
            for peak_number in peak_numbers:
                values = [
                    row for row in selected if int(row["peak_number"]) == peak_number
                ]
                values.sort(key=lambda row: int(row["truncation"]))
                text = ", ".join(
                    f"{int(row['truncation'])}: "
                    f"{float(row['peak_value']):.6f}@"
                    f"{float(row['lambda_um']):.6f}um"
                    for row in values
                )
                print(f"  {field_label} peak{peak_number}: {text}")


def main() -> list[dict[str, object]]:
    structure = load_current_structure()
    print(f"Using structure from {structure_path}.")
    print(f"Using asyrcwa backend from {structure.asyrcwa.module_directory()}.")

    spectra_by_truncation: dict[int, np.ndarray] = {}
    for truncation in truncations:
        print(f"Solving Orders=({truncation},{truncation})...")
        spectra_by_truncation[truncation] = solve_for_truncation(
            structure,
            truncation,
        )

    reference_windows = build_reference_windows(
        spectra_by_truncation[reference_truncation],
        tuple(structure.polarizations),
    )
    rows = summarize_peaks(spectra_by_truncation, reference_windows)
    attach_reference_deltas(rows)
    write_csv(rows)
    print_summary(rows)
    return rows


if __name__ == "__main__":
    main()



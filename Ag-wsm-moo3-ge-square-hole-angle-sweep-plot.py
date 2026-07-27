"""Plot the horizontal TE/TM angle-sweep CSV tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np


project_root = Path(__file__).resolve().parent
angle_min_deg = 0
angle_max_deg = 89
angle_step_deg = 1
angles_deg = np.arange(
    angle_min_deg,
    angle_max_deg + angle_step_deg,
    angle_step_deg,
    dtype=float,
)
polarizations = ("TE", "TM")
data_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-angle-sweep-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-angle-sweep-tm.csv",
}
plot_path = (
    project_root / "images" / "Ag-wsm-moo3-ge-square-hole-angle-sweep.png"
)
figure_size = (16.0, 8.2)
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def expected_header() -> list[str]:
    angle_header = [str(int(angle_deg)) for angle_deg in angles_deg]
    return [""] + angle_header + angle_header + angle_header


def load_horizontal_table(polarization: str) -> tuple[np.ndarray, np.ndarray]:
    data_path = data_paths[polarization]
    with data_path.open(encoding="utf-8") as source:
        header = source.readline().strip().split(",")
    if header != expected_header():
        raise RuntimeError(f"unexpected column order in {data_path}")
    table = np.loadtxt(data_path, delimiter=",", skiprows=1)
    expected_columns = 1 + 3 * len(angles_deg)
    if table.ndim != 2 or table.shape[1] != expected_columns:
        raise RuntimeError(f"unexpected table shape in {data_path}: {table.shape}")
    wavelengths_um = table[:, 0]
    if len(wavelengths_um) != 1000 or np.any(np.diff(wavelengths_um) <= 0.0):
        raise RuntimeError(f"invalid wavelength axis in {data_path}")
    spectra = table[:, 1:].reshape(len(wavelengths_um), 3, len(angles_deg))
    spectra = np.transpose(spectra, (2, 0, 1))
    if not np.all(np.isfinite(spectra)):
        raise RuntimeError(f"non-finite spectrum in {data_path}")
    return wavelengths_um, spectra


def plot_angle_sweep() -> None:
    loaded = {
        polarization: load_horizontal_table(polarization)
        for polarization in polarizations
    }
    reference_wavelengths = loaded["TE"][0]
    if not np.array_equal(reference_wavelengths, loaded["TM"][0]):
        raise RuntimeError("TE and TM wavelength axes do not match")

    figure, axes = plt.subplots(
        2,
        3,
        figsize=figure_size,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    quantities = (
        ("Absorptivity A", "magma"),
        ("Emissivity e", "magma"),
        ("Nonreciprocity |A-e|", "viridis"),
    )
    panel_labels = (("a", "b", "c"), ("d", "e", "f"))
    meshes: list[list[object]] = [[], []]
    for row_index, polarization in enumerate(polarizations):
        wavelengths_um, spectra = loaded[polarization]
        for column_index, (quantity_label, colormap) in enumerate(quantities):
            axis = axes[row_index, column_index]
            mesh = axis.pcolormesh(
                wavelengths_um,
                angles_deg,
                spectra[:, :, column_index],
                shading="auto",
                cmap=colormap,
                vmin=0.0,
                vmax=1.0,
                rasterized=True,
            )
            meshes[row_index].append(mesh)
            axis.set_title(
                f"({panel_labels[row_index][column_index]}) "
                f"{polarization} {quantity_label}"
            )
            axis.set_xlim(float(wavelengths_um[0]), float(wavelengths_um[-1]))
            axis.set_ylim(float(angles_deg[0]), float(angles_deg[-1]))
            axis.set_yticks(np.arange(0.0, 90.0, 10.0))
    for axis in axes[-1, :]:
        axis.set_xlabel("Wavelength (um)")
    for axis in axes[:, 0]:
        axis.set_ylabel("Incidence angle (deg)")
    for column_index, (quantity_label, _) in enumerate(quantities):
        figure.colorbar(
            meshes[0][column_index],
            ax=axes[:, column_index],
            label=quantity_label,
            pad=0.015,
        )
    figure.suptitle(
        "Ge square-hole / alpha-MoO3 / WSM / Ag angle-resolved spectra, "
        "twist=0 deg, orders=(7, 7)"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


if __name__ == "__main__":
    plot_angle_sweep()

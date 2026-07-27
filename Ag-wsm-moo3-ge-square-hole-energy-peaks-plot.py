"""Plot MoO3 flux fractions at the TE/TM absorption and emission peaks."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

import numpy as np


project_root = Path(__file__).resolve().parent

if not False:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


input_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-energy-peaks-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-energy-peaks-tm.csv",
}
plot_path = (
    project_root / "images" / "Ag-wsm-moo3-ge-square-hole-energy-peaks.png"
)
figure_size = (13.0, 6.0)
figure_dpi = 240


def load_rows(polarization: str) -> list[dict[str, float | str]]:
    with input_paths[polarization].open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    if not rows:
        raise RuntimeError(f"empty energy table for {polarization}")
    required = {
        "channel",
        "observable",
        "peak_wavelength_um",
        "moo3_absorbed_fraction",
        "wsm_absorbed_fraction",
    }
    if not required.issubset(rows[0]):
        raise RuntimeError(f"missing fields in {polarization} energy table")
    return [
        {
            **row,
            "peak_wavelength_um": float(row["peak_wavelength_um"]),
            "moo3_flux_enter_fraction": float(row["moo3_flux_enter_fraction"]),
            "moo3_absorbed_fraction": float(row["moo3_absorbed_fraction"]),
        }
        for row in rows
    ]


def annotate_bars(axis: object, bars: object) -> None:
    for bar in bars:
        height = float(bar.get_height())
        axis.annotate(
            f"{100.0 * height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2.0, height),
            xytext=(0.0, 3.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7,
            rotation=90,
        )


def draw_panel(axis: object, rows: list[dict[str, float | str]], polarization: str) -> None:
    index = np.arange(len(rows), dtype=float)
    width = 0.36
    moo3_absorbed = np.asarray(
        [row["moo3_absorbed_fraction"] for row in rows],
        dtype=float,
    )
    wsm_absorbed = np.asarray(
        [row["wsm_absorbed_fraction"] for row in rows],
        dtype=float,
    )
    bars_moo3 = axis.bar(
        index - width / 2.0,
        moo3_absorbed,
        width,
        color="#2f6ee5",
        label="Absorbed in MoO₃",
    )
    bars_wsm = axis.bar(
        index + width / 2.0,
        wsm_absorbed,
        width,
        color="#e45756",
        label="Absorbed in WSM",
    )
    annotate_bars(axis, bars_moo3)
    annotate_bars(axis, bars_wsm)

    labels = [
        f"{row['channel']}\n{float(row['peak_wavelength_um']):.3f} μm"
        for row in rows
    ]
    axis.set_xticks(index, labels)
    axis.set_ylim(0.0, 1.12)
    axis.set_ylabel("Fraction of incident power")
    axis.set_title(f"{polarization} polarization")
    axis.grid(axis="y", color="#dddddd", linewidth=0.7, alpha=0.8)
    axis.legend(frameon=False, loc="upper right")


def main() -> None:
    figure, axes = plt.subplots(
        1,
        2,
        figsize=figure_size,
        constrained_layout=True,
        sharey=True,
    )
    for axis, polarization in zip(axes, ("TE", "TM")):
        draw_panel(axis, load_rows(polarization), polarization)
        axis.set_xlabel("Peak / wavelength")
    figure.suptitle(
        "Ge/MoO₃/WSM/Ag: dissipated power in MoO₃ and WSM at TE/TM peaks"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    plt.close(figure)
    print(f"Saved {plot_path}.")


if __name__ == "__main__":
    main()

"""Reproduce the MP-enhanced emitter in Wang and Zhang, APL 100 (2012).

This is the red "MP-enhanced [16]" curve compared in Tchoffo et al.,
IJBAS 12 (2023), Fig. 3.  The structure is a one-dimensional tungsten strip
grating on a 60 nm SiO2 spacer and an opaque tungsten film.  Palik optical
constants supplied in the repository are interpolated by the RCWA backend.

The papers report emittance through Kirchhoff's law as epsilon = 1 - R for
the opaque reflector.  In this backend, T is the power entering the
semi-infinite tungsten film and is ultimately absorbed there, so the
reported spectrum should be compared with 1 - R.  The script also exports
the above-substrate absorptance, 1 - R - T, as a diagnostic column.

DOI: 10.1063/1.3684874.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np

import asyrcwa


# Wang and Zhang, Fig. 1(a)-(b). Dimensions are in micrometres.
period_um = 0.600
grating_fill_factor = 0.50
grating_width_um = grating_fill_factor * period_um
grating_height_um = 0.060
sio2_spacer_height_um = 0.060

w_data_path = project_root / "materials" / "W_Palik.txt"
sio2_data_path = project_root / "materials" / "SiO2_Palik.txt"

# The reference curve is for normal-incidence TM waves and reports 101
# diffraction orders, i.e. harmonics from -50 through +50 for this backend.
theta_deg = 0.0
phi_deg = 0.0
polarization = "TM"
orders = (50, 0)
workers = 20

wavelength_min_um = 0.30
wavelength_max_um = 4.00
wavelength_point_count = 1041
wavelengths_um = np.linspace(
    wavelength_min_um,
    wavelength_max_um,
    wavelength_point_count,
)

# Approximate checkpoints stated by Wang and Zhang around Fig. 1(b).
paper_peak_wavelengths_um = np.asarray((0.73, 1.40, 1.83))
paper_peak_emittances = np.asarray((0.90, 0.90, 0.95))
paper_gasb_bandgap_um = 1.78
paper_high_emittance_band_um = (0.62, 1.98)
paper_long_wavelength_cutoff_um = 2.40

data_path = project_root / "data" / "wang_zhang_2012_mp_enhanced_fig1b_tm.csv"
plot_path = project_root / "images" / "wang_zhang_2012_mp_enhanced_fig1b.png"
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def build_simulation(*, diffraction_order: int = orders[0]) -> object:
    """Build the tungsten-strip/SiO2/opaque-tungsten unit cell."""

    simulation = asyrcwa.New(
        Lattice=period_um,
        Orders=(diffraction_order, 0),
    )
    simulation.SetMaterialModel("Air", "Air")
    simulation.SetMaterialNK("W", w_data_path)
    simulation.SetMaterialNK("SiO2", sio2_data_path)
    simulation.SetSuperstrate("Air")

    # A semi-infinite W substrate represents the opaque tungsten film.
    simulation.SetSubstrate("W")
    simulation.AddLayer("W_grating", grating_height_um, "Air")
    simulation.SetRegionRectangle(
        "W_grating",
        "W",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * grating_width_um, 0.5 * period_um),
    )
    simulation.AddLayer("SiO2_spacer", sio2_spacer_height_um, "SiO2")
    simulation.SetExcitationPlanewave((theta_deg, phi_deg))
    return simulation


def solve_spectrum(*, diffraction_order: int = orders[0]) -> np.ndarray:
    rows = build_simulation(diffraction_order=diffraction_order).GetSpectrum(
        wavelengths_um,
        (polarization,),
        Workers=workers,
    )
    if len(rows) != wavelength_point_count:
        raise RuntimeError("incomplete Wang/Zhang MP-enhanced spectrum")
    rows = np.sort(rows, order="lambda_um")
    if not all(
        np.all(np.isfinite(rows[name]))
        for name in ("lambda_um", "R", "T", "A")
    ):
        raise RuntimeError("spectrum contains non-finite values")
    balance_error = float(np.max(np.abs(rows["R"] + rows["T"] + rows["A"] - 1.0)))
    if balance_error > 1.0e-8:
        raise RuntimeError(
            f"RCWA spectrum failed energy conservation: {balance_error:.3e}"
        )
    return rows


def reported_emittance(rows: np.ndarray) -> np.ndarray:
    """Return the opaque-reflector definition, epsilon=1-R."""

    return 1.0 - np.asarray(rows["R"], dtype=float)


def local_maxima(values: np.ndarray) -> np.ndarray:
    indices = np.flatnonzero(
        (values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])
    ) + 1
    return indices[np.argsort(values[indices])[::-1]]


def print_comparison(rows: np.ndarray) -> None:
    emittance = reported_emittance(rows)
    print(
        f"harmonics={int(rows['harmonics'][0])}, "
        f"max T={float(np.max(rows['T'])):.3e}, "
        f"max |(1-R)-A|={float(np.max(np.abs(emittance - rows['A']))):.3e}"
    )
    for wavelength_um, paper_value in zip(
        paper_peak_wavelengths_um,
        paper_peak_emittances,
    ):
        index = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        print(
            f"paper checkpoint {wavelength_um:.2f} um: "
            f"computed epsilon={emittance[index]:.4f}, "
            f"paper epsilon~{paper_value:.2f}"
        )

    maxima = local_maxima(emittance)
    for index in maxima[:6]:
        print(
            f"computed local maximum: lambda={rows['lambda_um'][index]:.4f} um, "
            f"epsilon={emittance[index]:.6f}"
        )
    high_band = (
        (rows["lambda_um"] >= paper_high_emittance_band_um[0])
        & (rows["lambda_um"] <= paper_high_emittance_band_um[1])
    )
    long_wavelength = rows["lambda_um"] >= paper_long_wavelength_cutoff_um
    print(
        "paper band checks: "
        f"min epsilon in {paper_high_emittance_band_um[0]:.2f}-"
        f"{paper_high_emittance_band_um[1]:.2f} um = "
        f"{float(np.min(emittance[high_band])):.4f}; "
        f"max epsilon for lambda>{paper_long_wavelength_cutoff_um:.2f} um = "
        f"{float(np.max(emittance[long_wavelength])):.4f}"
    )


def export_spectrum(rows: np.ndarray) -> None:
    emittance = reported_emittance(rows)
    values = np.column_stack(
        (
            rows["lambda_um"],
            rows["R"],
            rows["T"],
            rows["A"],
            emittance,
            rows["R"] + rows["T"] + rows["A"],
        )
    )
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        data_path,
        values,
        delimiter=",",
        header=(
            "wavelength_um,R,T,above_substrate_absorptance,"
            "opaque_emittance_1_minus_R,R_plus_T_plus_A"
        ),
        comments="",
    )
    print(f"Saved {data_path}.")


def draw_structure(axis: object) -> None:
    pitch_count = 3
    x_min = -0.5 * pitch_count * period_um
    width = pitch_count * period_um
    drawn_backplane_height_um = 0.13
    axis.add_patch(
        Rectangle(
            (x_min, 0.0),
            width,
            drawn_backplane_height_um,
            facecolor="#d9822b",
            edgecolor="0.25",
            linewidth=0.7,
        )
    )
    axis.add_patch(
        Rectangle(
            (x_min, drawn_backplane_height_um),
            width,
            sio2_spacer_height_um,
            facecolor="#5aa6c8",
            edgecolor="0.25",
            linewidth=0.7,
        )
    )
    grating_bottom = drawn_backplane_height_um + sio2_spacer_height_um
    for cell_index in range(pitch_count):
        center = x_min + (cell_index + 0.5) * period_um
        axis.add_patch(
            Rectangle(
                (center - 0.5 * grating_width_um, grating_bottom),
                grating_width_um,
                grating_height_um,
                facecolor="#d9822b",
                edgecolor="#7a3d08",
                linewidth=0.7,
            )
        )
    axis.text(x_min + 0.04, 0.5 * drawn_backplane_height_um, "W", va="center", fontsize=7)
    axis.text(
        x_min + 0.04,
        drawn_backplane_height_um + 0.5 * sio2_spacer_height_um,
        r"SiO$_2$",
        va="center",
        fontsize=7,
    )
    axis.set_xlim(x_min - 0.02, -x_min + 0.02)
    axis.set_ylim(-0.01, grating_bottom + grating_height_um + 0.025)
    axis.set_aspect("auto")
    axis.axis("off")


def plot_spectrum(rows: np.ndarray) -> None:
    emittance = reported_emittance(rows)
    figure, axis = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    axis.plot(
        rows["lambda_um"],
        emittance,
        color="#175a8c",
        linewidth=1.9,
        label=r"RCWA, $\epsilon=1-R$",
    )
    axis.plot(
        rows["lambda_um"],
        rows["A"],
        color="#d04a35",
        linewidth=1.0,
        alpha=0.75,
        linestyle="--",
        label=r"Diagnostic $A_\mathrm{above}=1-R-T$",
    )
    axis.scatter(
        paper_peak_wavelengths_um,
        paper_peak_emittances,
        marker="o",
        facecolors="none",
        edgecolors="black",
        zorder=4,
        label="Approx. paper checkpoints",
    )
    axis.axvline(
        paper_gasb_bandgap_um,
        color="0.45",
        linewidth=0.9,
        linestyle=":",
        label=r"GaSb $\lambda_g=1.78\ \mu$m",
    )
    axis.set_xlim(wavelength_min_um, wavelength_max_um)
    axis.set_ylim(0.0, 1.03)
    axis.set_xlabel(r"Wavelength, $\lambda$ ($\mu$m)")
    axis.set_ylabel("Normal emittance")
    axis.set_title(
        "Wang and Zhang (2012), Fig. 1(b): MP-enhanced W/SiO$_2$/W emitter"
    )
    axis.grid(True, color="#dddddd", linewidth=0.7, alpha=0.65)
    axis.legend(loc="center right", frameon=False, fontsize=8)

    inset = axis.inset_axes((0.56, 0.12, 0.34, 0.18))
    draw_structure(inset)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"Lambda={period_um:g} um, f={grating_fill_factor:g}, "
        f"h/d={grating_height_um:g}/{sio2_spacer_height_um:g} um, "
        f"orders={orders}"
    )
    with asyrcwa.timed_step("solve Wang/Zhang MP-enhanced TM spectrum"):
        rows = solve_spectrum()
        print_comparison(rows)
        export_spectrum(rows)
    with asyrcwa.timed_step("plot Wang/Zhang MP-enhanced spectrum"):
        plot_spectrum(rows)
    return rows


if __name__ == "__main__":
    main()





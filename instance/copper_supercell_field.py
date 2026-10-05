"""RCWA field map for a periodic copper bar on a glass substrate.

The geometry follows the supplied schematic: P=0.4 um, copper thickness
0.04 um, bar length 0.2 um, width 0.05 um, and lambda=0.67 um.  The
repository has no copper optical-constant table, so the complex epsilon from
the schematic (-14.8406 + 1.65j) is used as a constant at this wavelength.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import asyrcwa


OUTPUT_DIR = Path(__file__).resolve().parent

PERIOD_UM = 0.40
GLASS_EPSILON = 2.12001 + 0.0j
AIR_EPSILON = 1.0 + 0.0j
COPPER_EPSILON = -14.8406 + 1.65j
GLASS_SUBSTRATE_HEIGHT_UM = 0.50
BAR_LENGTH_UM = 0.20
BAR_WIDTH_UM = 0.05
COPPER_HEIGHT_UM = 0.04
FIELD_OFFSET_UM = 0.05
WAVELENGTH_UM = 0.67
ORDERS = (7, 7)
GRID_POINTS = (201, 201)


def build_simulation() -> object:
    simulation = asyrcwa.New(
        Lattice=(PERIOD_UM, PERIOD_UM),
        Orders=ORDERS,
    )
    simulation.SetMaterial("air", AIR_EPSILON)
    simulation.SetMaterial("glass", GLASS_EPSILON)
    simulation.SetMaterial("copper", COPPER_EPSILON)
    simulation.SetSuperstrate("air")
    simulation.SetSubstrate("glass")

    # The patterned layer is air except for the finite copper rectangle.  A
    # finite glass slab follows it so that the requested plane is below the
    # copper, but still inside the modeled substrate region.
    simulation.AddLayer("copper_bar", COPPER_HEIGHT_UM, "air")
    simulation.SetRegionRectangle(
        "copper_bar",
        "copper",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(BAR_LENGTH_UM / 2.0, BAR_WIDTH_UM / 2.0),
    )
    simulation.AddLayer("glass_substrate", GLASS_SUBSTRATE_HEIGHT_UM, "glass")
    # The reference image labels the incident electric field along x.  At
    # normal incidence this is the TM/p channel in the backend convention.
    simulation.SetExcitationPlanewave(
        (0.0, 0.0),
        sAmplitude=0.0 + 0.0j,
        pAmplitude=1.0 + 0.0j,
    )
    return simulation


def save_field_plot(field: dict, path: Path) -> None:
    ex_real = np.real(np.asarray(field["Ex"], dtype=complex))
    limit = float(np.max(np.abs(ex_real)))
    if not np.isfinite(limit) or limit <= 0.0:
        raise RuntimeError("field map contains no finite non-zero Ex values")

    figure, axis = plt.subplots(figsize=(6.0, 5.0), constrained_layout=True)
    image = axis.imshow(
        ex_real,
        origin="lower",
        extent=(-200.0, 200.0, -200.0, 200.0),
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        aspect="equal",
    )
    axis.add_patch(
        plt.Rectangle(
            (-100.0, -25.0),
            200.0,
            50.0,
            fill=False,
            edgecolor="black",
            linewidth=0.8,
            linestyle="--",
        )
    )
    axis.set_xlabel("x (nm)")
    axis.set_ylabel("y (nm)")
    axis.set_title(rf"Re($E_x$), $\lambda$={WAVELENGTH_UM:.2f} $\mu$m, z=0.09 $\mu$m")
    figure.colorbar(image, ax=axis, label="Re(Ex)")
    figure.savefig(path, dpi=220)
    plt.close(figure)


def save_field_csv(field: dict, path: Path) -> None:
    x = np.asarray(field["u_um"], dtype=float)
    y = np.asarray(field["v_um"], dtype=float)
    ex_real = np.real(np.asarray(field["Ex"], dtype=complex))
    if ex_real.shape != (len(y), len(x)):
        raise RuntimeError(f"unexpected Ex shape {ex_real.shape}; expected {(len(y), len(x))}")
    rows = np.column_stack(
        (
            np.tile(x, len(y)),
            np.repeat(y, len(x)),
            ex_real.reshape(-1),
        )
    )
    np.savetxt(
        path,
        rows,
        delimiter=",",
        header="x_um,y_um,Ex_real",
        comments="",
    )


def main() -> None:
    simulation = build_simulation()
    spectrum = simulation.GetSpectrum(
        np.array([WAVELENGTH_UM]),
        ("TE",),
        Workers=1,
    )[0]
    power = (float(spectrum["R"]), float(spectrum["T"]), float(spectrum["A"]))
    if not all(np.isfinite(value) for value in power):
        raise RuntimeError(f"non-finite spectrum values: {power}")
    if abs(sum(power) - 1.0) > 2.0e-7:
        raise RuntimeError(f"energy balance failed: R+T+A={sum(power):.12g}")

    field = simulation.GetFieldGrid(
        WAVELENGTH_UM,
        "Ex",
        Plane="xy",
        Bounds=((-PERIOD_UM / 2.0, PERIOD_UM / 2.0), (-PERIOD_UM / 2.0, PERIOD_UM / 2.0)),
        Points=GRID_POINTS,
        fixed_um=COPPER_HEIGHT_UM + FIELD_OFFSET_UM,
        Polarization="TM",
        Theta=0.0,
        Phi=0.0,
        Workers=1,
    )

    plot_path = OUTPUT_DIR / "copper_supercell_field.png"
    
    save_field_plot(field, plot_path)

if __name__ == "__main__":
    main()

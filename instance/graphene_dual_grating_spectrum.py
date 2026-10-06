"""Parameterized dual-grating graphene absorption diagnostic."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import asyrcwa


out = Path(__file__).resolve().parent / "graphene_dual_grating_spectrum.png"
period = 1.018
h = 0.354
t1 = 0.299
t2 = 0.790
# The core currently represents graphene as a finite-thickness Kubo layer.
# This is an effective-layer approximation to the paper's conductive sheet.
t0 = 0.00034
f1, f2 = 0.24, 0.45
orders = (41, 0)
convergence_orders = (21, 31, 41)
peak_tolerance = 2.0e-5
wavelengths = np.linspace(1.40, 1.50, 801)
graphene_parameters = {
    "ef_ev": 0.30,
    "T_K": 300.0,
    # The paper gives Gamma=10 meV; use it directly instead of rounding tau.
    "gamma_ev": 0.010,
    "thickness_nm": 0.34,
}


def build(configuration, order_x=orders[0]):
    sim = asyrcwa.New(Lattice=period, Orders=(order_x, 0))
    sim.SetMaterialModel("Air", "Air")
    sim.SetMaterialModel("Si", "Si")
    sim.SetMaterial("SiO2", 1.48**2 + 0.0j)
    sim.SetMaterialModel(
        "Graphene",
        "GrapheneKubo",
        graphene_parameters,
    )
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("SiO2")

    if configuration in ("top", "both"):
        sim.AddLayer("top_grating", h, "Air")
        sim.SetRegionRectangle(
            "top_grating", "Si", Center=(0.0, 0.0), Angle=0.0,
            Halfwidths=(0.5 * f1 * period, 0.5 * period),
        )
        sim.AddLayer("top_Si", t1, "Si")
        sim.AddLayer("cavity", t2, "SiO2")
    if configuration in ("top", "bottom", "both"):
        sim.AddLayer("graphene", t0, "Graphene")
    if configuration in ("bottom", "both"):
        sim.AddLayer("bottom_grating", h, "Air")
        sim.SetRegionRectangle(
            "bottom_grating", "Si", Center=(0.0, 0.0), Angle=0.0,
            Halfwidths=(0.5 * f2 * period, 0.5 * period),
        )
        sim.AddLayer("bottom_Si", t1, "Si")
    return sim


def main():
    peaks = []
    for order_x in convergence_orders:
        peak = build("both", order_x).FindAbsorptivityPeak(
            (1.40, 1.50), "TE", GridPoints=25, Refinements=4, Workers=1
        )
        peaks.append(peak)
    for previous, current in zip(peaks, peaks[1:]):
        if abs(float(current["A"]) - float(previous["A"])) > peak_tolerance:
            raise RuntimeError(
                "harmonic convergence failed: "
                f"orders {previous['harmonics']} -> {current['harmonics']} "
                f"changed A by {abs(float(current['A']) - float(previous['A'])):.3e}"
            )

    figure, axis = plt.subplots(figsize=(6.2, 4.5), constrained_layout=True)
    compound_peak = None
    for name, label, color in (
        ("top", "top grating + graphene", "C0"),
        ("bottom", "bottom grating + graphene", "C2"),
        ("both", "compound grating + graphene", "C3"),
    ):
        rows = build(name).GetSpectrum(wavelengths, ("TE",), Workers=1)
        rows = np.sort(rows, order="lambda_um")
        residual = float(np.max(np.abs(rows["R"] + rows["T"] + rows["A"] - 1.0)))
        if residual > 1.0e-9:
            raise RuntimeError(f"energy balance failed for {name}: {residual:.3e}")
        axis.plot(rows["lambda_um"], rows["A"], color=color, lw=1.8, label=label)
        if name == "both":
            compound_peak = peaks[-1]
    axis.set(xlim=(1.40, 1.50), ylim=(0.0, 1.02), xlabel=r"Wavelength ($\mu$m)", ylabel="Absorption")
    axis.grid(True, alpha=0.25)
    axis.legend(frameon=False, fontsize=8)
    axis.set_title("Graphene dual-grating absorber, TE, finite-thickness Kubo layer")
    figure.savefig(out, dpi=220)
    plt.close(figure)
    print(f"Saved {out}")
    if compound_peak is not None:
        print(
            "compound peak: "
            f"lambda={compound_peak['wavelength_um']:.9f} um, "
            f"A={compound_peak['A']:.9f}, "
            f"R+T+A={compound_peak['R'] + compound_peak['T'] + compound_peak['A']:.12f}, "
            f"orders={compound_peak['harmonics']}"
        )


if __name__ == "__main__":
    main()

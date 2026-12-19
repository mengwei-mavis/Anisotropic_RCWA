"""Huang et al., Optics Communications 591 (2025) 132198, Figs. 1 and 2(a,b).

TM Mode 1 of the aligned CSE-HCG. For lossless materials the outgoing pole
gives Q_rad = -Re(f)/(2 Im(f)) with the exp(-i omega t) convention.
The horizontal axis uses the solver's reduced wave vector kx P/(2 pi).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

matplotlib.use("Agg")
import matplotlib.pyplot as plt

period_um = 0.820
width_um = 0.250
height_um = 0.800
substrate_um = 0.500
embed_um = 0.150
gap_um = 1.700
n_si, n_sio2, n_channel = 3.48, 1.48, 1.331
n_outer = n_sio2  # Assume both substrates continue into matched half-spaces.
orders = (21, 0)

# Resolve the rapid rise in Q near Gamma without changing the outer grid.
gamma_k = np.geomspace(1e-6, 1e-4, 21)
outer_k = np.r_[0.2, 0.5, 1:12, 11.5, 12:23, 22.5, 22.8,
                23, 23.1, 23.15, 23.25, 23.3, 23.5, 24:33] / 1000
kx_reduced = np.r_[0., gamma_k, outer_k]
plot_path = root / "isotropic_case/images/huang_2025_mode1_q.png"


def build_simulation():
    sim = sRCWA.new(Lattice=period_um, Orders=orders)
    for name, n in (("Si", n_si), ("SiO2", n_sio2), ("channel", n_channel),
                    ("outer", n_outer)):
        sim.setMaterial(name, complex(n**2))
    sim.setSuperstrate("outer")
    sim.setSubstrate("outer")

    # Uniform SiO2 outside the embedded strip merges into a matched port.
    def grating(name, thickness, background):
        sim.addLayer(name, thickness, background)
        sim.setRegionRectangle(name, "Si", Center=(0., 0.), Angle=0.,
                               Halfwidths=(width_um / 2, period_um / 2))

    if n_outer != n_sio2:
        sim.addLayer("top_slab", substrate_um - embed_um, "SiO2")
    grating("top_embedded", embed_um, "SiO2")
    grating("top_exposed", height_um - embed_um, "channel")
    sim.addLayer("gap", gap_um, "channel")
    grating("bottom_exposed", height_um - embed_um, "channel")
    grating("bottom_embedded", embed_um, "SiO2")
    if n_outer != n_sio2:
        sim.addLayer("bottom_slab", substrate_um - embed_um, "SiO2")
    return sim


def solve_mode1():
    # Seed the upper branch where Modes 1 and 2 are well separated.
    bands = sRCWA.metasurfaceBands(
        build_simulation(), (204., 209.), SeedsTHz=207.,
        Path=np.column_stack((kx_reduced, np.zeros_like(kx_reduced))),
        SeedPoint=int(np.argmin(abs(kx_reduced - 0.023))), PointsPerSegment=1,
        StoreModes=True, MinimumOverlap=0.9,
    )
    if not bands.resolved.all():
        bad = ~bands.resolved[:, 0]
        raise RuntimeError(f"Mode tracking failed at {kx_reduced[bad]}: {bands.status[bad, 0]}")

    # The Hy inset in Fig. 2(a) is odd across both mirrors at Gamma.
    cap = 0. if n_outer == n_sio2 else substrate_um - embed_um
    x, z = 0.2 * period_um, cap + 1.4 * embed_um
    depth = 2 * (cap + height_um) + gap_um
    fields = bands.mode(0, 0).fields([(x, 0., z), (-x, 0., z), (x, 0., depth - z)])
    hy = fields[:, 4]
    if abs(hy[0]) < 0.1 * np.linalg.norm(fields[0]) or not np.allclose(
        hy[1:], -hy[0], rtol=1e-5, atol=0.
    ):
        raise RuntimeError("Gamma field does not match TM Mode 1.")
    return bands


def plot_q(kx, q, status):
    # Mirror the finite samples by reciprocity. Gamma is an ideal BIC limit.
    finite_q = np.where(status == "finite", q, np.nan)
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    ax.semilogy(np.r_[-kx[:0:-1], kx], np.r_[finite_q[:0:-1], finite_q],
                ".-", color="#214f9d", lw=1.6, ms=4)
    if status[0] == "bic_candidate":
        ax.axvline(0, color="#bc4d15", lw=1, ls="--", zorder=1)
        ax.text(0.53, 0.96, r"$\Gamma:\ Q_{\rm rad}\to\infty$", transform=ax.transAxes,
                va="top", color="#a83a08")
    ax.set_title("TM Mode 1", loc="left", pad=10)
    ax.set_xlabel(r"Reduced wave vector $k_x P/(2\pi)$")
    ax.set_ylabel(r"Radiative $Q$")
    ax.set_xlim(-kx[-1], kx[-1])
    ax.grid(color="#dfe6ec", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)


def main():
    bands = solve_mode1()
    plot_q(bands.bloch_vectors[:, 0], bands.Qfactor[:, 0], bands.Qstatus[:, 0])


if __name__ == "__main__":
    main()

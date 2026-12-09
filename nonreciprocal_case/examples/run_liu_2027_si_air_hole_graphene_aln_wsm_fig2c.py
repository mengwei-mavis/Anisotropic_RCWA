"""Reproduce Liu et al., IJHMT 274 (2027) 129858, Fig. 2(c).

DOI: 10.1016/j.ijheatmasstransfer.2026.129858 (online 7 November 2026).
Table 1 and Eqs. (5)-(17): Si rectangular air holes / graphene / AlN /
Ge / magnetic WSM / semi-infinite Ag. All geometry lengths below are in um.
The paper does not specify its Fourier truncation; orders is a numerical
setting here, not a reported paper parameter.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sRCWA


period_um = 8.11
hole_width_x_um = 2.37
hole_width_y_um = 2.30
si_height_um = 2.24
graphene_height_um = 0.00034
aln_height_um = 0.010
ge_height_um = 2.38
wsm_height_um = 2.23

theta_deg = 3.79
phi_deg = 0.0
polarizations = ("TE", "TM")
orders = (6, 6)
workers_per_angle = 7
paper_wavelength_um = 16.6155
paper_pi = 0.9226
paper_values = {
    "TE": {"A": 0.9592, "e": 0.0160, "eta": 0.9432},
    "TM": {"A": 0.9816, "e": 0.0591, "eta": 0.9226},
}
# Include the exact Table 2 operating wavelength, in addition to the scan.
wavelengths_um = np.unique(np.append(np.linspace(16.2, 17.5, 1301), paper_wavelength_um))

wsm_parameters = {
    "b_m_inv": 2.0e9,
    # Paper +z points out of the stack, while solver +z points into it.
    # The right-handed mapping (x,y,z)_solver = (x,-y,-z)_paper reverses
    # the y-directed axial vector and epsilon_xz in paper Eq. (7).
    "direction": (0.0, -1.0, 0.0),
    "vf_m_s": 0.83e5,
    "xi": 3.0,
    "eps_b": 6.2,
    "T_K": 300.0,
    "g": 2.0,
    "tau_fs": 1000.0,
    "ef_ev": 0.15,
}
graphene_parameters = {
    "ef_ev": 0.425,
    "tau_ps": 0.5,
    "thickness_nm": 0.34,
    "T_K": 300.0,
}
# At this Ef/T, the built-in intraband thermal correction relative to the
# low-temperature expression in Eq. (14) is below 1e-8. The interband
# logarithm and scalar equivalent-film convention match Eqs. (6), (14).
ag_parameters = {
    "eps_inf": 3.4,
    "wp_rad_s": 1.39e16,
    "gamma_rad_s": 2.7e13,
}

output_stem = "liu_2027_si_air_hole_graphene_aln_wsm_fig2c"
plot_path = sRCWA.configPath("rcwa_images_dir") / f"{output_stem}.png"
data_path = sRCWA.configPath("rcwa_data_dir") / f"{output_stem}.csv"
show_plot = True
if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object) -> object:
    sim = rcwa.new(Lattice=(period_um, period_um), Orders=orders)
    for name, index in (("Air", 1.0), ("Si", 3.48), ("AlN", 2.10), ("Ge", 4.00)):
        sim.setMaterial(name, index**2)
    sim.setMaterialModel("Graphene", "GrapheneKubo", graphene_parameters)
    sim.setMaterialModel("WSM", "WSM", wsm_parameters)
    sim.setMaterialModel("Ag", "Drude", ag_parameters)
    sim.setSuperstrate("Air")
    # h6=0.50 um in Table 1 is only the plotted Ag depth, not a finite film.
    sim.setSubstrate("Ag")
    sim.addLayer("Si_air_holes", si_height_um, "Si")
    sim.setRegionRectangle(
        "Si_air_holes", "Air", Center=(0.0, 0.0), Angle=0.0,
        Halfwidths=(hole_width_x_um / 2, hole_width_y_um / 2),
    )
    sim.addLayer("Graphene", graphene_height_um, "Graphene")
    sim.addLayer("AlN", aln_height_um, "AlN")
    sim.addLayer("Ge", ge_height_um, "Ge")
    sim.addLayer("WSM", wsm_height_um, "WSM")
    return sim


def solve_spectrum() -> np.ndarray:
    # The backend includes absorption in the lossy Ag half-space in A.
    # Its full scattering-row emissivity also applies to this symmetric cell.
    return sRCWA.spectrum.solveFr(
        rcwa=sRCWA, build_simulation=build_simulation,
        wavelengths_um=wavelengths_um, polarizations=polarizations,
        angles_deg=(theta_deg, -theta_deg), phi_deg=phi_deg,
        workers_per_angle=workers_per_angle,
    )


def polarization_rows(spectrum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    te, tm = (np.sort(spectrum[spectrum["pol"] == pol], order="lambda_um")
              for pol in polarizations)
    if not len(te) or not np.array_equal(te["lambda_um"], tm["lambda_um"]):
        raise ValueError("TE and TM spectra must share a nonempty wavelength grid")
    return te, tm


def summarize(spectrum: np.ndarray) -> None:
    te, tm = polarization_rows(spectrum)
    pi = np.minimum(te["eta"], tm["eta"])
    i = int(np.argmin(abs(te["lambda_um"] - paper_wavelength_um)))
    print(f"At lambda={te['lambda_um'][i]:.7f} um (paper {paper_wavelength_um:.4f}):")
    for pol, rows in zip(polarizations, (te, tm)):
        row = rows[i]
        signed = row["A"] - row["emissivity_same_channel"]
        ref = paper_values[pol]
        print(
            f"  {pol}: A={row['A']:.6f}, e={row['emissivity_same_channel']:.6f}, "
            f"C={signed:+.6f}, eta={row['eta']:.6f}; "
            f"paper A/e/eta={ref['A']:.4f}/{ref['e']:.4f}/{ref['eta']:.4f}"
        )
    peak = int(np.argmax(pi))
    print(f"  PI={pi[i]:.6f}; paper {paper_pi:.4f}; difference={pi[i]-paper_pi:+.6f}")
    print(f"Sampled max PI={pi[peak]:.6f} at {te['lambda_um'][peak]:.7f} um")


def export_spectrum(spectrum: np.ndarray) -> None:
    te, tm = polarization_rows(spectrum)
    pi = np.minimum(te["eta"], tm["eta"])
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with data_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("lambda_um", "A_TE", "e_TE", "C_TE", "eta_TE",
                         "A_TM", "e_TM", "C_TM", "eta_TM", "PI"))
        for a, b, shared in zip(te, tm, pi):
            writer.writerow((a["lambda_um"], a["A"], a["emissivity_same_channel"],
                             a["A"]-a["emissivity_same_channel"], a["eta"],
                             b["A"], b["emissivity_same_channel"],
                             b["A"]-b["emissivity_same_channel"], b["eta"], shared))
    print(f"Saved {data_path}.")


def plot_spectrum(spectrum: np.ndarray) -> None:
    te, tm = polarization_rows(spectrum)
    pi = np.minimum(te["eta"], tm["eta"])
    fig, ax = plt.subplots(figsize=(10.0, 3.8), constrained_layout=True)
    ax.plot(te["lambda_um"], te["eta"], color="blue", lw=1.6, label=r"$\eta_{\rm TE}$")
    ax.plot(tm["lambda_um"], tm["eta"], color="red", lw=1.6, ls="--", label=r"$\eta_{\rm TM}$")
    ax.plot(te["lambda_um"], pi, color="black", lw=1.7, ls=":", label="PI")
    ax.set(xlim=(16.2, 17.5), ylim=(0.0, 1.05),
           xlabel="Wavelength (um)", ylabel=r"$\eta_{\rm TE},\ \eta_{\rm TM},\ \mathrm{PI}$")
    ax.set_xticks([16.2, 16.5, 16.8, 17.1, 17.5])
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.tick_params(direction="in", top=True, right=True)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title(f"Liu et al., Fig. 2(c): theta={theta_deg:g} deg, orders={orders}")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(fig)


def main() -> np.ndarray:
    print(f"Using sRCWA backend from {sRCWA.extDir()}.")
    with sRCWA.timer("solve Liu et al. Fig. 2(c)"):
        spectrum = solve_spectrum()
    summarize(spectrum)
    export_spectrum(spectrum)
    plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

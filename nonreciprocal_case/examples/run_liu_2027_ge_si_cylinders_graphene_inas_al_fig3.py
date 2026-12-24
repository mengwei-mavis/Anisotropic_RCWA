"""Liu et al., Colloids Surf. A 753 (2027) 142089, Fig. 3(a,b).

DOI: 10.1016/j.colsurfa.2026.142089. Coaxial Ge/Si cylinders on a
continuous graphene film, magnetized InAs and a semi-infinite Al backing.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA
from sRCWA.spectrum import solveFr


period_um = 10.02
radius_um = 0.60 * period_um / 2
ge_height_um = 10.63
si_height_um = 2.41
graphene_thickness_nm = 0.34
inas_height_um = 3.73

theta_deg = 5.0
bias_t = 2.0
polarizations = ("TE", "TM")
wavelengths_um = np.linspace(16.30, 17.20, 361)
orders = (8, 8)
circle_rectangles = 256
workers_per_angle = 8

# Eqs. (8)-(9) specify omega_p and e/m* directly. MagnetoDrude takes
# density in cm^-3 and effective mass in units of the electron mass.
charge = 1.602176634e-19
mass_kg = charge / 5.322e12
inas_parameters = {
    # Paper (x,y,z_up) -> solver (x,-y,-z_up), so By = -b maps to +b.
    "B_T": bias_t,
    "eps_inf": 12.37,
    "m_eff": mass_kg / 9.1093837015e-31,
    "n_cm3": 8.8541878128e-12 * mass_kg * (2.7396e14 / charge)**2 * 1e-6,
    "gamma_rad_s": 1.55e11,
}
graphene_parameters = {
    "ef_ev": 0.27, "tau_ps": 0.5, "T_K": 300.0, "thickness_nm": graphene_thickness_nm,
}
al_parameters = {"eps_inf": 1.0, "wp_rad_s": 2.24e16, "gamma_rad_s": 1.24e14}

# Table 2: wavelength (um) and signed contrast, used only for comparison.
paper_peaks = {
    "TE": [(16.6375, -0.911056), (16.8350, -0.917064), (16.9750, 0.921213)],
    "TM": [(16.6175, -0.933256), (16.7600, -0.925039), (16.9675, 0.929810)],
}
output_stem = "liu_2027_ge_si_cylinders_graphene_inas_al_fig3"
plot_path = root / f"nonreciprocal_case/images/{output_stem}.png"
data_path = root / f"data/{output_stem}.csv"


def build_simulation(rcwa: object) -> object:
    sim = rcwa.new(Lattice=(period_um, period_um), Orders=orders)
    sim.setMaterial("Air", 1.0)
    sim.setMaterial("Ge", 4.00**2)
    sim.setMaterial("Si", 3.48**2)
    sim.setMaterialModel("Graphene", "GrapheneKubo", graphene_parameters)
    sim.setMaterialModel("InAs", "MagnetoDrude", inas_parameters)
    sim.setMaterialModel("Al", "Drude", al_parameters)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Al")
    for material, height in (("Ge", ge_height_um), ("Si", si_height_um)):
        sim.addLayer(material, height, "Air")
        sim.setRegionCircle(material, material, Center=(0.0, 0.0),
                            Radius=radius_um, Rectangles=circle_rectangles)
    sim.addLayer("Graphene", graphene_thickness_nm * 1e-3, "Graphene")
    sim.addLayer("InAs", inas_height_um, "InAs")
    return sim


def solve_spectrum() -> np.ndarray:
    return solveFr(
        rcwa=sRCWA, build_simulation=build_simulation,
        wavelengths_um=wavelengths_um, polarizations=polarizations,
        angles_deg=(theta_deg, -theta_deg), phi_deg=0.0,
        workers_per_angle=workers_per_angle,
    )


def print_paper_comparison(spectrum: np.ndarray) -> None:
    for pol in polarizations:
        rows = spectrum[spectrum["pol"] == pol]
        eta = rows["eta"]
        peaks = np.flatnonzero((eta[1:-1] > eta[:-2]) & (eta[1:-1] >= eta[2:])) + 1
        strongest = np.sort(peaks[np.argsort(eta[peaks])[-3:]])
        for i, (wavelength, contrast) in zip(strongest, paper_peaks[pol]):
            signed = rows["A"][i] - rows["emissivity_same_channel"][i]
            print(f"{pol} {rows['lambda_um'][i]:.4f} um, C={signed:+.6f}, eta={eta[i]:.6f}"
                  f"  (Table 2: {wavelength:.4f} um, C={contrast:+.6f})")


def plot_spectrum(spectrum: np.ndarray) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3), sharey=True, layout="constrained")
    columns = [wavelengths_um]
    for ax, panel, pol in zip(axes, "ab", polarizations):
        rows = spectrum[spectrum["pol"] == pol]
        alpha, emission, eta = rows["A"], rows["emissivity_same_channel"], rows["eta"]
        columns.extend((alpha, emission, eta))
        ax.plot(wavelengths_um, alpha, color="#1649cb", lw=1.9, label=r"$\alpha$")
        ax.plot(wavelengths_um, emission, color="#dc2424", lw=1.9, ls="--", label=r"$e$")
        ax.plot(wavelengths_um, eta, color="#006561", lw=1.8, label=r"$\eta$")
        ax.set(xlim=wavelengths_um[[0, -1]], ylim=(-0.02, 1.03),
               xlabel=r"Wavelength ($\mu$m)", ylabel=r"$\alpha,\ e,\ \eta$")
        ax.set_xticks([16.3, 16.5, 16.7, 16.9, 17.2])
        ax.set_title(f"({panel}) {pol}", loc="left", weight="bold")
        ax.tick_params(direction="in", top=True, right=True, labelleft=True)
        ax.legend(frameon=False, loc="upper right", fontsize=11)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    plt.close(fig)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(data_path, np.column_stack(columns), delimiter=",", fmt="%.12g",
               header="lambda_um,A_TE,e_TE,eta_TE,A_TM,e_TM,eta_TM", comments="")
    print(f"Saved {plot_path} and {data_path}")


def main() -> np.ndarray:
    with sRCWA.timer("solve Liu et al. Fig. 3(a,b)"):
        spectrum = solve_spectrum()
    print_paper_comparison(spectrum)
    plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()

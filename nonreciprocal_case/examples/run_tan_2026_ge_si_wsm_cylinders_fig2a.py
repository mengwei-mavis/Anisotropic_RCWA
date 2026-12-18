"""Tan et al., Applied Materials Today 53 (2026) 103460, Fig. 2(a).

Lengths are in um. Save and show the figure; no calculation data are saved.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

wavelengths = np.linspace(15.0, 16.0, 501)
orders = (5, 5)


def build_simulation(rcwa):
    sim = rcwa.new(Lattice=(5.748, 5.748), Orders=orders)
    for name, n in [("Air", 1.0), ("Ge", 4.0), ("Si", 3.48), ("SiO2", 1.45)]:
        sim.setMaterial(name, n**2)
    # WSM parameters referenced in Sec. 2; use the existing Wu (2023) model.
    # -y maps Eq. (2) from the paper's upward z to the solver's downward z.
    sim.setMaterialModel("WSM", "WSM", {
        "b_m_inv": 2.0e9, "direction": (0.0, -1.0, 0.0),
        "vf_m_s": 0.83e5, "xi": 3.0, "eps_b": 6.2,
        "T_K": 300.0, "g": 2.0, "tau_fs": 1000.0, "ef_ev": 0.15,
    })
    sim.setMaterialModel("Ag", "Drude", {
        "eps_inf": 3.4, "wp_rad_s": 1.39e16, "gamma_rad_s": 2.7e13,
    })
    sim.setSuperstrate("Air")
    sim.setSubstrate("SiO2")  # Assumed n=1.45, behind the opaque Ag reflector.
    sim.addLayer("Ge_cylinders", 3.239, "Air")
    sim.setRegionCircle("Ge_cylinders", "Ge", Center=(0, 0), Radius=3.970 / 2)
    sim.addLayer("Si", 1.0485, "Si")
    sim.addLayer("WSM", 1.29, "WSM")
    sim.addLayer("Ag", 0.5, "Ag")
    return sim


if __name__ == "__main__":
    spectrum = sRCWA.spectrum.solveFr(
        rcwa=sRCWA, build_simulation=build_simulation,
        wavelengths_um=wavelengths, polarizations=("TE", "TM"),
        angles_deg=(5.0, -5.0), phi_deg=0.0, workers_per_angle=7,
    )
    fig, ax = plt.subplots(figsize=(6.0, 4.8), constrained_layout=True)
    for pol, color_a, color_e, style_a, style_e in [
        ("TE", "#c4b000", "red", "-", ":"),
        ("TM", "blue", "#00bb88", "--", "-"),
    ]:
        rows = spectrum[spectrum["pol"] == pol]
        ax.plot(rows["lambda_um"], rows["A"], style_a, color=color_a,
                label=rf"{pol}, $\alpha$")
        ax.plot(rows["lambda_um"], rows["emissivity_same_channel"], style_e,
                color=color_e, label=rf"{pol}, $e$")
    ax.set(xlim=(15, 16), ylim=(0, 1), xlabel=r"Wavelength ($\mu$m)",
           ylabel=r"$\alpha$ and $e$")
    ax.legend(frameon=False)
    ax.tick_params(direction="in", top=True, right=True)
    image_path = root / "nonreciprocal_case/images/tan_2026_ge_si_wsm_cylinders_fig2a.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=300)
    plt.show()

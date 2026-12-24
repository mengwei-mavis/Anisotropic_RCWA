"""Chen et al., Fig. 2. DOI 10.1016/j.icheatmasstransfer.2026.113074."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA


def main():
    period, width, height = 7.0, 4.2, 0.4  # um
    theta, thickness_nm = 5.8, 0.34
    wavelength = np.linspace(7.5, 8.3, 401)

    sim = sRCWA.new(Lattice=period, Orders=(40, 0))
    sim.setMaterial("Air", 1.0)
    # Solver +z points into the stack, so the paper's +y maps to -y.
    sim.setMaterialModel("WSM", "WSM", {"direction": (0, -1, 0)})
    sim.setMaterialModel("Graphene", "GrapheneKubo", {
        "ef_ev": 0.2, "tau_ps": 0.5, "T_K": 300, "thickness_nm": thickness_nm,
    })
    sim.setSuperstrate("Air")
    sim.setSubstrate("WSM")
    sim.addLayer("Graphene", thickness_nm * 1e-3, "Graphene")
    sim.addLayer("Grating", height, "Air")
    sim.setRegionRectangle("Grating", "WSM", Center=(0, 0), Angle=0,
                           Halfwidths=(width / 2, period / 2))

    rows = sim.spectrumForAngles(wavelength, [theta, -theta], ["TM"], Workers=12)
    # Opaque WSM backing, e(theta) = A(-theta) per Eq. (18).
    alpha, emission = 1 - rows["R"].reshape(2, -1)
    eta = np.abs(alpha - emission)

    stem = "chen_2026_graphene_wsm_grating_fig2_kubo"
    csv = root / "data" / f"{stem}.csv"
    png = root / "nonreciprocal_case/images" / f"{stem}.png"
    csv.parent.mkdir(exist_ok=True)
    png.parent.mkdir(exist_ok=True)
    np.savetxt(csv, np.column_stack((wavelength, alpha, emission, eta)), delimiter=",",
               header="lambda_um,A_TM,e_TM,eta_TM", comments="", fmt=["%.6f"] + ["%.12g"] * 3)

    fig, ax = plt.subplots(figsize=(8.4, 4.9), layout="constrained")
    ax.plot(wavelength, alpha, "C0", label=r"Absorptivity $\alpha$")
    ax.plot(wavelength, emission, "C3", label=r"Emissivity $e$")
    ax.plot(wavelength, eta, "C2--", label=r"$\eta=|\alpha-e|$")
    ax.set(xlabel=r"Wavelength ($\mu$m)", xlim=wavelength[[0, -1]], ylim=(0, 1.04))
    ax.legend(frameon=False)
    top = ax.twiny()
    top.set_xlim(ax.get_xlim())
    ticks = np.linspace(*ax.get_xlim(), 5)
    top.set_xticks(ticks, [f"{2 * np.pi * 299792458e-8 / x:.2f}" for x in ticks])
    top.set_xlabel(r"Angular frequency ($10^{14}$ rad/s)")
    fig.suptitle(rf"GrapheneKubo / WSM grating     TM, $\theta={theta:g}^\circ$")
    fig.savefig(png, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()

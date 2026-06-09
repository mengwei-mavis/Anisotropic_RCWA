import sys
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step


# Parameters from Li et al., "Generation of symmetry-protected bound states in
# the continuum in a graphene plasmonic waveguide system for optical switching",
# Phys. Chem. Chem. Phys. 25 (2023) 14552-14557. Target spectrum: Fig. 2(a,b).
period_um = 69.0
ag_trench_width_um = 15.0
ag_ridge_width_um = period_um - ag_trench_width_um
ag_grating_height_um = 1.0
si_waveguide_height_um = 46.0
graphene_gap_height_um = 10.0
graphene_ribbon_width_um = 54.0
graphene_thickness_nm = 0.34
graphene_height_um = graphene_thickness_nm * 1e-3

si_refractive_index = 3.5
ag_plasma_frequency_rad_s = 1.37e16
ag_damping_rate_rad_s = 1.0e9
graphene_model = "GrapheneKubo"
graphene_fermi_ev = 0.5
graphene_mobility_m2_v_s = 1.0
graphene_fermi_velocity_m_s = 1.0e6
graphene_temperature_k = 300.0
electron_charge_c = 1.602176634e-19

theta_deg = 0.0
phi_deg = 0.0
orders = (41, 0)
workers = 20

frequency_points = 361
frequencies_thz = np.linspace(1.30, 2.20, frequency_points)
speed_of_light_um_thz = 299.792458
wavelengths_um = speed_of_light_um_thz / frequencies_thz
polarizations = ("TM",)

target_resonances_thz = {
    "hybrid": (1.40, 1.53, 1.84, 2.04),
    "without_graphene": (1.58, 2.04),
}

plot_path = project_root / "images" / "li_2023_graphene_plasmonic_bic_waveguide_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, f={frequencies_thz[0]:.2f}-"
        f"{frequencies_thz[-1]:.2f} THz, L={period_um:g} um, a={ag_trench_width_um:g} um, "
        f"d1={si_waveguide_height_um:g} um, d2={graphene_gap_height_um:g} um, "
        f"lg={graphene_ribbon_width_um:g} um."
    )
    print(
        f"Graphene: Ef={graphene_fermi_ev:g} eV, mobility="
        f"{graphene_mobility_m2_v_s:g} m^2/V/s, tau={graphene_relaxation_time_ps():.3f} ps."
    )

    with timed_step("solve Li 2023 hybrid spectrum"):
        hybrid = solve_spectrum(rcwa, include_graphene=True)
        report_resonances("hybrid graphene system", hybrid, target_resonances_thz["hybrid"])

    with timed_step("solve Li 2023 spectrum without graphene"):
        bare = solve_spectrum(rcwa, include_graphene=False)
        report_resonances(
            "Ag/Si waveguide without graphene",
            bare,
            target_resonances_thz["without_graphene"],
        )

    with timed_step("plot spectrum"):
        plot_spectrum(hybrid, bare)


def graphene_relaxation_time_ps() -> float:
    ef_joule = graphene_fermi_ev * electron_charge_c
    tau_s = graphene_mobility_m2_v_s * ef_joule / (
        electron_charge_c * graphene_fermi_velocity_m_s**2
    )
    return tau_s * 1e12


def solve_spectrum(rcwa: object, include_graphene: bool) -> np.ndarray:
    sim = build_simulation(rcwa, include_graphene)
    rows = sim.GetSpectrum(wavelengths_um, polarizations, Workers=workers)
    rows = rows[rows["pol"] == "TM"]
    return rows


def build_simulation(rcwa: object, include_graphene: bool) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", si_refractive_index**2 + 0.0j)
    sim.SetMaterialModel(
        "Ag",
        "Drude",
        {
            "eps_inf": 1.0,
            "plasma_frequency_rad_s": ag_plasma_frequency_rad_s,
            "damping_rate_rad_s": ag_damping_rate_rad_s,
        },
    )
    sim.SetMaterialModel(
        "Graphene",
        graphene_model,
        {
            "fermi_energy_ev": graphene_fermi_ev,
            "temperature_k": graphene_temperature_k,
            "tau_ps": graphene_relaxation_time_ps(),
            "thickness_nm": graphene_thickness_nm,
        },
    )
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")
    sim.SetExcitationPlanewave((theta_deg, phi_deg), 0.0 + 0.0j, 1.0 + 0.0j)

    sim.AddLayer("Ag_grating", ag_grating_height_um, "Air")
    sim.SetRegionRectangle(
        "Ag_grating",
        "Ag",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ag_ridge_width_um, 0.5 * period_um),
    )
    sim.AddLayer("Si_waveguide", si_waveguide_height_um, "Si")
    sim.AddLayer("Graphene_gap", graphene_gap_height_um, "Air")
    if include_graphene:
        sim.AddLayer("Graphene_ribbon", graphene_height_um, "Air")
        sim.SetRegionRectangle(
            "Graphene_ribbon",
            "Graphene",
            Center=(0.0, 0.0),
            Angle=0.0,
            Halfwidths=(0.5 * graphene_ribbon_width_um, 0.5 * period_um),
        )
    return sim


def validate_geometry() -> None:
    if not 0.0 < ag_trench_width_um < period_um:
        raise ValueError("ag_trench_width_um must be positive and smaller than period_um")
    if not 0.0 < graphene_ribbon_width_um < period_um:
        raise ValueError("graphene_ribbon_width_um must be positive and smaller than period_um")
    if frequency_points < 2:
        raise ValueError("frequency_points must be at least 2")


def report_resonances(label: str, rows: np.ndarray, markers_thz: tuple[float, ...]) -> None:
    reflectance = rows["R"]
    print(f"{label}: R range {float(np.min(reflectance)):.4f}-{float(np.max(reflectance)):.4f}")
    for frequency_thz in markers_thz:
        idx = int(np.argmin(np.abs(frequencies_thz - frequency_thz)))
        print(
            f"  R({frequencies_thz[idx]:.3f} THz)="
            f"{float(reflectance[idx]):.4f}"
        )


def plot_spectrum(hybrid: np.ndarray, bare: np.ndarray) -> None:
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(9.0, 3.6),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    axes[0].plot(frequencies_thz, hybrid["R"], color="tomato", lw=1.8, label="RCWA")
    axes[0].set_title("with graphene")
    for f in target_resonances_thz["hybrid"]:
        axes[0].axvline(f, color="0.75", lw=0.8, ls=":")

    axes[1].plot(frequencies_thz, bare["R"], color="royalblue", lw=1.8, label="RCWA")
    axes[1].set_title("without graphene")
    for f in target_resonances_thz["without_graphene"]:
        axes[1].axvline(f, color="0.75", lw=0.8, ls=":")

    for ax in axes:
        ax.set_xlim(float(frequencies_thz.min()), float(frequencies_thz.max()))
        ax.set_ylim(0.0, 1.02)
        ax.set_xlabel("Frequency (THz)")
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Reflectance")
    fig.suptitle("Li et al. 2023 graphene plasmonic waveguide spectrum")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

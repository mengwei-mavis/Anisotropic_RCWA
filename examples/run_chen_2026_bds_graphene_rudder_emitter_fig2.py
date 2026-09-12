"""Reproduce Chen et al. (2026), Fig. 2(a): BDS/graphene THz emitter.

The article uses FDTD for a square lattice of rudder-shaped bulk Dirac
semimetal (BDS) resonators above a continuous graphene/TiO2/Au stack.  The
local backend has the required two-dimensional region primitives, so this
example evaluates the same unit cell with RCWA at normal incidence.

The paper does not provide an nk file for BDS.  Its Kubo-RPA equations are
implemented below and converted to a wavelength-tabulated complex index for
the backend.  The Au optical data are also not available in the repository at
the paper's 20-43 um wavelength range, so the standard mid-IR Drude fit in
``au_drude_parameters`` is used as an explicit replacement for the cited
Palik data.  These two choices are the expected sources of quantitative peak
shifts relative to the FDTD figure.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np

import asyrcwa


# ---------------------------------------------------------------------------
# Geometry from Fig. 1 and Section 2 (all lengths in micrometres)
# ---------------------------------------------------------------------------

period_um = 20.0
square_side_um = 7.0
central_hole_diameter_um = 2.0
ring_inner_radius_um = 8.0
ring_outer_radius_um = 9.0
bridge_width_um = 1.0

bds_height_um = 3.4
graphene_height_um = 0.00034
tio2_height_um = 4.6
au_height_um = 0.2
tio2_refractive_index = 2.84

# The paper gives Palik data but no local 20-43 um Au table.  This Rakic-like
# Drude fit is the same type of approximation used by other repository
# examples and is sufficiently opaque at this thickness.
au_drude_parameters = {
    "eps_inf": 1.53,
    "plasma_frequency_rad_s": 1.37e16,
    "damping_rate_rad_s": 4.05e13,
}

# Kubo-RPA parameters quoted in Section 2.  The equations as typeset in the
# paper contain e^2*k_F/(24*pi*hbar) and do not multiply that prefactor by g.
# The prose states g=40, but never inserts it into Eqs. (1)-(2).  The strict
# paper-formula result therefore uses the printed prefactor (g_formula=1).
# ``paper_reported_degeneracy`` is retained below for traceability.
bds_fermi_energy_ev = 0.5
graphene_fermi_energy_ev = 0.4
paper_reported_degeneracy = 40.0
bds_formula_degeneracy = 1.0
bds_relaxation_time_s = 4.5e-13
graphene_relaxation_time_ps = 1.28
cutoff_epsilon_c = 3.0
fermi_velocity_m_s = 299792458.0 / 300.0

graphene_thickness_m = 0.34e-9

# The paper plots frequency, while the RCWA API takes wavelength.  The
# wavelength array is ascending because tabulated materials require that
# order; the plotted frequency is reconstructed after solving.
speed_of_light_um_thz = 299.792458
frequency_min_thz = 7.0
frequency_max_thz = 15.0
frequency_point_count = 801
frequencies_thz = np.linspace(
    frequency_min_thz,
    frequency_max_thz,
    frequency_point_count,
)
wavelengths_um = np.sort(speed_of_light_um_thz / frequencies_thz)

# Fourier orders are a practical RCWA setting for the 1-um bridge and the
# 2-um central hole.  Increase to (7, 7) or (9, 9) for a convergence check.
orders = (5, 5)
workers = 8

paper_peak_frequencies_thz = (8.31, 10.21, 10.70, 11.88, 12.52, 12.85, 14.05, 14.50)

data_path = project_root / "data" / "chen_2026_bds_graphene_rudder_emitter_fig2.csv"
plot_path = project_root / "images" / "chen_2026_bds_graphene_rudder_emitter_fig2.png"
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def bds_epsilon(
    wavelengths: np.ndarray,
    fermi_energy_ev: float,
) -> np.ndarray:
    """Return BDS epsilon from the paper's Kubo-RPA Eqs. (1)-(3)."""

    hbar = 1.054571817e-34
    elementary_charge = 1.602176634e-19
    epsilon_0 = 8.8541878128e-12
    fermi_energy_j = fermi_energy_ev * elementary_charge
    omega = 2.0 * np.pi * 299792458.0 / (wavelengths * 1.0e-6)
    k_fermi = fermi_energy_j / (hbar * fermi_velocity_m_s)
    # The dimensionless complex frequency follows the paper's definition.
    omega_bar = (
        hbar * omega / fermi_energy_j
        + 1j * hbar / (bds_relaxation_time_s * fermi_energy_j)
    )
    prefactor = (
        bds_formula_degeneracy
        * elementary_charge**2
        * k_fermi
        / (24.0 * np.pi * hbar)
    )

    # The plotted 7-15 THz band lies below the interband threshold for the
    # nominal EF=0.5 eV case.  Keep the Heaviside term for EF sweeps.
    real_sigma = prefactor * np.real(omega_bar) * (
        np.real(omega_bar) >= 2.0
    )
    logarithm = np.log(
        np.abs(
            4.0 * cutoff_epsilon_c**2 / (omega_bar**2 - 4.0)
        )
    )
    # Eq. (2) has 24*pi^2 in the denominator (whereas Eq. (1) has
    # 24*pi); there is no extra factor of two outside the bracket.
    imaginary_sigma = prefactor / np.pi * (
        4.0 / omega_bar - omega_bar * logarithm
    )
    conductivity = real_sigma + 1j * imaginary_sigma
    epsilon = 1.0 + 1j * conductivity / (omega * epsilon_0)
    return np.asarray(epsilon, dtype=complex)


def graphene_epsilon(wavelengths: np.ndarray) -> np.ndarray:
    """Return graphene epsilon from the paper's Eqs. (4)-(5), exactly."""

    hbar = 1.054571817e-34
    elementary_charge = 1.602176634e-19
    epsilon_0 = 8.8541878128e-12
    fermi_energy_j = graphene_fermi_energy_ev * elementary_charge
    omega = 2.0 * np.pi * 299792458.0 / (wavelengths * 1.0e-6)
    relaxation_rate = 1.0 / (graphene_relaxation_time_ps * 1.0e-12)
    conductivity = (
        elementary_charge**2
        * fermi_energy_j
        / (np.pi * hbar**2)
        * 1j
        / (omega + 1j * relaxation_rate)
    )
    return 1.0 + 1j * conductivity / (
        epsilon_0 * graphene_thickness_m * omega
    )


def build_simulation(
    bds_fermi_energy: float = bds_fermi_energy_ev,
    environment_index: float = 1.0,
) -> object:
    """Build the top-to-bottom BDS/graphene/TiO2/Au unit cell."""

    bds_eps = bds_epsilon(wavelengths_um, bds_fermi_energy)
    bds_index = np.sqrt(bds_eps)
    if np.any(np.real(bds_index) < 0.0):
        bds_index = -bds_index
    graphene_index = np.sqrt(graphene_epsilon(wavelengths_um))
    if np.any(np.real(graphene_index) < 0.0):
        graphene_index = -graphene_index

    simulation = asyrcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
    )
    simulation.SetMaterial("Air", environment_index**2 + 0.0j)
    simulation.SetMaterial(
        "BDS",
        {
            "kind": "tabulated_index",
            "wavelength_um": wavelengths_um,
            "n": np.real(bds_index),
            "k": np.maximum(np.imag(bds_index), 0.0),
            "extrapolation": "error",
        },
    )
    simulation.SetMaterial(
        "Graphene",
        {
            "kind": "tabulated_index",
            "wavelength_um": wavelengths_um,
            "n": np.real(graphene_index),
            "k": np.maximum(np.imag(graphene_index), 0.0),
            "extrapolation": "error",
        },
    )
    simulation.SetMaterial(
        "TiO2",
        tio2_refractive_index**2 + 0.0j,
    )
    simulation.SetMaterialModel("Au", "Drude", au_drude_parameters)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("Air")

    # The incident wave arrives from the BDS side.  Region order is deliberate:
    # make the annulus first (outer BDS, inner Air), then write the square and
    # bridges in its opening, and finally carve the central aperture.
    simulation.AddLayer("BDS_rudder", bds_height_um, "Air")
    simulation.SetRegionCircle(
        "BDS_rudder",
        "BDS",
        Center=(0.0, 0.0),
        Radius=ring_outer_radius_um,
    )
    simulation.SetRegionCircle(
        "BDS_rudder",
        "Air",
        Center=(0.0, 0.0),
        Radius=ring_inner_radius_um,
    )
    simulation.SetRegionRectangle(
        "BDS_rudder",
        "BDS",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * square_side_um, 0.5 * square_side_um),
    )
    simulation.SetRegionRectangle(
        "BDS_rudder",
        "BDS",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * period_um, 0.5 * bridge_width_um),
    )
    simulation.SetRegionRectangle(
        "BDS_rudder",
        "BDS",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * bridge_width_um, 0.5 * period_um),
    )
    simulation.SetRegionCircle(
        "BDS_rudder",
        "Air",
        Center=(0.0, 0.0),
        Radius=0.5 * central_hole_diameter_um,
    )
    simulation.AddLayer("Graphene", graphene_height_um, "Graphene")
    simulation.AddLayer("TiO2_spacer", tio2_height_um, "TiO2")
    simulation.AddLayer("Au_back_reflector", au_height_um, "Au")
    return simulation


def solve_spectrum(
    bds_fermi_energy: float = bds_fermi_energy_ev,
    environment_index: float = 1.0,
) -> np.ndarray:
    rows = build_simulation(
        bds_fermi_energy=bds_fermi_energy,
        environment_index=environment_index,
    ).GetSpectrum(
        wavelengths_um,
        ("TE",),
        Workers=workers,
    )
    if len(rows) != frequency_point_count:
        raise RuntimeError("incomplete BDS/graphene spectrum")
    if np.max(np.abs(rows["R"] + rows["T"] + rows["A"] - 1.0)) > 1e-7:
        raise RuntimeError("spectrum failed energy conservation")
    return np.sort(rows, order="lambda_um")


def frequency_ordered(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = np.sort(rows, order="lambda_um")
    frequency = speed_of_light_um_thz / rows["lambda_um"]
    order = np.argsort(frequency)
    return frequency[order], rows[order]


def strongest_peaks(
    frequency: np.ndarray,
    values: np.ndarray,
    count: int = 8,
) -> list[tuple[float, float]]:
    candidates = np.flatnonzero(
        (values[1:-1] > values[:-2]) & (values[1:-1] >= values[2:])
    ) + 1
    ranked = candidates[np.argsort(values[candidates])[::-1]]
    selected = sorted(ranked[:count], key=lambda index: frequency[index])
    return [(float(frequency[index]), float(values[index])) for index in selected]


def export_csv(rows: np.ndarray) -> None:
    frequency, ordered = frequency_ordered(rows)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        data_path,
        np.column_stack((frequency, ordered["lambda_um"], ordered["R"], ordered["T"], ordered["A"])),
        delimiter=",",
        header="frequency_thz,wavelength_um,R,T,A_emissivity",
        comments="",
    )
    print(f"Saved {data_path}.")


def print_summary(rows: np.ndarray) -> None:
    frequency, ordered = frequency_ordered(rows)
    peaks = strongest_peaks(frequency, ordered["A"])
    print(
        f"orders={orders}, period={period_um:g} um, EF_BDS={bds_fermi_energy_ev:g} eV, "
        f"EF_graphene={graphene_fermi_energy_ev:g} eV, "
        f"g_formula={bds_formula_degeneracy:g} (paper prose g={paper_reported_degeneracy:g})"
    )
    print(
        "strongest absorption peaks: "
        + ", ".join(f"{f:.3f} THz ({a:.4f})" for f, a in peaks)
    )
    print(
        "paper checkpoints: "
        + ", ".join(f"{f:.2f} THz" for f in paper_peak_frequencies_thz)
    )
    print(
        f"max T={float(np.max(ordered['T'])):.3e}; "
        f"max |R+T+A-1|={float(np.max(np.abs(ordered['R'] + ordered['T'] + ordered['A'] - 1.0))):.3e}"
    )


def plot_spectrum(rows: np.ndarray) -> None:
    frequency, ordered = frequency_ordered(rows)
    figure, axis = plt.subplots(figsize=(8.2, 4.8), constrained_layout=True)
    axis.plot(
        frequency,
        ordered["A"],
        color="#d62728",
        linewidth=1.7,
        label="RCWA absorptivity/emissivity",
    )
    for marker in paper_peak_frequencies_thz:
        axis.axvline(marker, color="0.5", linewidth=0.6, alpha=0.28)
    axis.set_xlim(frequency_min_thz, frequency_max_thz)
    axis.set_ylim(-0.02, 1.02)
    axis.set_xlabel("Frequency (THz)")
    axis.set_ylabel("Absorptivity / emissivity")
    axis.set_title("Chen et al. (2026), Fig. 2(a): BDS/graphene rudder emitter")
    axis.grid(True, color="#dddddd", linewidth=0.7, alpha=0.75)
    axis.legend(frameon=False)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def main() -> np.ndarray:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    with asyrcwa.timed_step("solve Chen et al. (2026) Fig. 2(a)"):
        rows = solve_spectrum()
    print_summary(rows)
    export_csv(rows)
    plot_spectrum(rows)
    return rows


if __name__ == "__main__":
    main()

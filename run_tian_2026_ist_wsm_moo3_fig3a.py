"""Reproduce a selected panel of Tian et al. (2026) manuscript Fig. 3.

The laterally uniform Air/IST/alpha-MoO3/WSM/Ag/Air stack is evaluated with
the backend's Berreman route.  The IST phase and incident polarization select
one of Fig. 3(a-d), including polarization conversion for the s panels.
"""

from __future__ import annotations

import matplotlib
import numpy as np

import sRCWA
from sRCWA import solveFr


# Manuscript Fig. 1(a), Table 1, and the optimized dimensions before Fig. 3.
# Layers are listed from the incident side to the substrate side.
h_IST = 0.05
h_MoO3 = 1.25
h_WSM = 0.63
h_Ag = 0.20

# Amorphous In3SbTe2 Tauc-Lorentz parameters from manuscript Table 1.
aIST_A = 8.17e17
aIST_w0 = 2.58e16
aIST_wg = 5.65e15
aIST_r = 3.27e16
aIST_epsilon_inf = 2.0

cIST_A = 2.5e17
cIST_w0 = 2.58e16
cIST_wg = 0
cIST_r = 2.58e16
cIST_wp = 4.4e16
cIST_rD = 3.14e15
cIST_epsilon_inf = 1.4

# The alpha-MoO3 Lorentz parameters are those cited from Ref. [47].  Axis
# order is x=[100], y=[001], z=[010], matching the manuscript coordinates.
MoO3_parameters = {
    "eps_inf": (4.0, 5.2, 2.4),
    "wt_cm_inv": (818.0, 545.0, 962.0),
    "wl_cm_inv": (974.0, 851.0, 1010.0),
    "gamma_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0.0,
}

# Manuscript Eqs. (5)-(9) and the parameter paragraph following Eq. (8).
WSM_parameters = {
    "b_m_inv": 2.0e9,
    "direction": (0.0, 1.0, 0.0),
    "eps_b": 6.2,
    "vf_m_s": 0.83e5,
    "g": 2.0,
    "T_K": 300.0,
    "tau_fs": 1000.0,
    "xi": 3.0,
    "ef_ev": 0.15,
}

# Manuscript Eq. (1) and the coefficients printed below it.
Ag_parameters = {
    "eps_inf": 3.4,
    "wp_rad_s": 1.39e16,
    "gamma_rad_s": 2.7e13,
}

theta_deg = 62.0
angles_deg = (+theta_deg, -theta_deg)

# Select one manuscript panel.  Changing only IST_phase switches between the
# amorphous and crystalline result at the selected polarization.
IST_phase = "aIST"  # "aIST" or "cIST"
polarization = "TM"  # "TM" is p; "TE" is s
phi_by_polarization = {"TM": 0.0, "TE": 52.0}
panel_by_case = {
    ("aIST", "TM"): "3(a)",
    ("aIST", "TE"): "3(b)",
    ("cIST", "TM"): "3(c)",
    ("cIST", "TE"): "3(d)",
}

# The laterally uniform stack is exact at zero order (Berreman/TMM),
# including the TE/TM coupling at nonzero azimuth.
orders = (0, 0)
lattice_um = (1.0, 1.0)
workers = 8
workers_per_angle = max(1, workers // len(angles_deg))

wavelength_min_um = 9.5
wavelength_max_um = 11.5
wavelength_point_count = 2001
wavelengths_um = np.linspace(
    wavelength_min_um,
    wavelength_max_um,
    wavelength_point_count,
)

figure_size = (7.2, 4.8)
figure_dpi = 240
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def eps_cIST(wavelength_um: np.ndarray) -> np.ndarray:
    """Evaluate the manuscript's crystalline Tauc-Lorentz-Drude model.

    Table 1 gives omega_g=0 for cIST.  In that limit the Tauc-Lorentz term
    reduces exactly to a Lorentz oscillator, avoiding a numerical principal-
    value integral through the observation frequency.  The Drude term is the
    additional crystalline contribution specified by Eq. (4).
    """

    wavelength = np.asarray(wavelength_um, dtype=float)
    c = 299792458.0
    omega = 2.0 * np.pi * c / (wavelength * 1.0e-6)
    lorentz = (
        cIST_A
        * cIST_w0
        / (cIST_w0**2 - omega**2 - 1j * cIST_r * omega)
    )
    drude = -(cIST_wp**2) / (omega * (omega + 1j * cIST_rD))
    return np.asarray(cIST_epsilon_inf + lorentz + drude, dtype=complex)


def eps_aIST(wavelength_um: np.ndarray) -> np.ndarray:
    """Evaluate the manuscript's Tauc-Lorentz model and KK relation.

    Fig. 3(a) lies below the Tauc gap, so epsilon_2 is zero in the plotted
    band and the Kramers-Kronig integral has no principal-value singularity.
    A fixed Gauss-Legendre rule on [omega_g, infinity) evaluates epsilon_1.
    """

    wavelength = np.asarray(wavelength_um, dtype=float)

    c = 299792458.0
    omega = 2.0 * np.pi * c / (wavelength * 1.0e-6)

    reduced_omega = omega / aIST_w0
    reduced_gap = aIST_wg / aIST_w0
    reduced_damping = aIST_r / aIST_w0
    reduced_strength = aIST_A / aIST_w0

    nodes, weights = np.polynomial.legendre.leggauss(150)
    unit_nodes = 0.5 * (nodes + 1.0)
    unit_weights = 0.5 * weights
    integration_frequency = reduced_gap + unit_nodes / (1.0 - unit_nodes)
    jacobian = 1.0 / (1.0 - unit_nodes) ** 2

    epsilon_2 = (
        reduced_strength
        * reduced_damping
        * (integration_frequency - reduced_gap) ** 2
        / (
            integration_frequency
            * (
                (integration_frequency**2 - 1.0) ** 2
                + reduced_damping**2 * integration_frequency**2
            )
        )
    )
    integrand = (
        integration_frequency[:, None]
        * epsilon_2[:, None]
        * jacobian[:, None]
        / (
            integration_frequency[:, None] ** 2
            - reduced_omega[None, :] ** 2
        )
    )
    epsilon_1 = aIST_epsilon_inf + (2.0 / np.pi) * np.sum(
        unit_weights[:, None] * integrand,
        axis=0,
    )
    return np.asarray(epsilon_1, dtype=complex)


def ist_permittivity(phase: str, wavelength_um: np.ndarray) -> np.ndarray:
    if phase == "aIST":
        return eps_aIST(wavelength_um)
    if phase == "cIST":
        return eps_cIST(wavelength_um)
    raise ValueError("IST_phase must be 'aIST' or 'cIST'")


def build_simulation(
    rcwa: object = sRCWA,
    phase: str = IST_phase,
) -> object:
    ist_epsilon = ist_permittivity(phase, wavelengths_um)
    ist_index = np.sqrt(ist_epsilon)

    simulation = rcwa.new(Lattice=lattice_um, Orders=orders)
    simulation.setMaterial("Air", 1.0 + 0.0j)
    simulation.setMaterial(
        "IST",
        {
            "kind": "tabulated_index",
            "wavelength_um": wavelengths_um,
            "n": np.real(ist_index),
            "k": np.maximum(np.imag(ist_index), 0.0),
            "extrapolation": "error",
        },
    )

    simulation.setMaterialModel("alpha_MoO3", "PhononPolariton", MoO3_parameters)
    simulation.setMaterialModel("WSM", "WSM", WSM_parameters)
    simulation.setMaterialModel("Ag", "Drude", Ag_parameters)
    simulation.setSuperstrate("Air")
    simulation.setSubstrate("Air")

    simulation.addLayer(phase, h_IST, "IST")
    simulation.addLayer("alpha_MoO3", h_MoO3, "alpha_MoO3")
    simulation.addLayer("WSM", h_WSM, "WSM")
    simulation.addLayer("Ag_reflector", h_Ag, "Ag")
    return simulation


def solve_spectrum(
    phase: str = IST_phase,
    incident_polarization: str = polarization,
) -> np.ndarray:
    if incident_polarization not in phi_by_polarization:
        raise ValueError("polarization must be 'TM' or 'TE'")
    rows = solveFr(
        rcwa=sRCWA,
        build_simulation=lambda module: build_simulation(module, phase),
        wavelengths_um=wavelengths_um,
        polarizations=(incident_polarization,),
        angles_deg=angles_deg,
        phi_deg=phi_by_polarization[incident_polarization],
        workers_per_angle=workers_per_angle,
    )
    return rows


def plot_spectrum(
    rows: np.ndarray,
    phase: str = IST_phase,
    incident_polarization: str = polarization,
) -> None:
    panel = panel_by_case[(phase, incident_polarization)]
    polarization_label = "p" if incident_polarization == "TM" else "s"
    phi_deg = phi_by_polarization[incident_polarization]
    figure, axis = plt.subplots(figsize=figure_size, constrained_layout=True)
    axis.plot(
        rows["lambda_um"],
        rows["A"],
        color="#ef5350",
        linewidth=1.8,
        label=r"Absorptivity $\alpha$",
    )
    axis.plot(
        rows["lambda_um"],
        rows["emissivity_same_channel"],
        color="#2f80ed",
        linewidth=1.8,
        label=r"Emissivity $e$",
    )
    axis.plot(
        rows["lambda_um"],
        rows["eta"],
        color="#173f5f",
        linewidth=1.6,
        linestyle="--",
        label=r"Nonreciprocity $\eta=|\alpha-e|$",
    )
    axis.set_xlim(wavelength_min_um, wavelength_max_um)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
    axis.set_ylabel(r"$\alpha$, $e$, $\eta$")
    axis.set_title(
        rf"Tian et al. (2026), Fig. {panel}: {polarization_label}-{phase}, "
        rf"$\theta={theta_deg:g}^\circ$, $\phi={phi_deg:g}^\circ$"
    )
    axis.grid(True, color="#dddddd", linewidth=0.7, alpha=0.7)
    axis.legend(frameon=False, loc="upper left")

    plt.show() if show_plot else plt.close(figure)


def main() -> np.ndarray:
    panel = panel_by_case[(IST_phase, polarization)]
    print(
        f"Calculating Fig. {panel}: phase={IST_phase}, "
        f"polarization={polarization}, "
        f"phi={phi_by_polarization[polarization]:g} deg"
    )
    spectrum = solve_spectrum(IST_phase, polarization)
    peak = spectrum[int(np.argmax(spectrum["eta"]))]
    print(
        f"Maximum eta={float(peak['eta']):.6f} at "
        f"{float(peak['lambda_um']):.3f} um; "
        f"alpha={float(peak['A']):.6f}, "
        f"e={float(peak['emissivity_same_channel']):.6f}"
    )
    plot_spectrum(spectrum, IST_phase, polarization)
    return spectrum


if __name__ == "__main__":
    main()

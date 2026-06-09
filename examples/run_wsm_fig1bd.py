from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step
from utils.spectrum import solve_fr


# Zhao et al., "Axion-Field-Enabled Nonreciprocal Thermal Radiation in
# Weyl Semimetals", Fig. 1(b,d).
ef_ev = 0.15
temperature_k = 300.0
period_um = 7.0
ridge_width_um = 3.5
grating_thickness_um = 0.5
theta_deg = 80.0
phi_deg = 0.0

# The paper's surface normal is y and b is along z. This solver stacks layers
# along z, so the paper coordinates are mapped as x -> x, y -> z, z -> y.
# The built-in WSM model with xz gyrotropy is therefore the mapped tensor.
# This mapping also flips the sign convention for theta used in Fig. 1(d).
# Solver-space convention after this mapping: Air is the incident superstrate
# at solver z < 0. Finite layers start at solver z = 0 and are stacked in
# AddLayer order toward +z; the substrate follows the last finite layer.
# theta is measured from solver +z, and phi is the in-plane azimuth from
# solver +x toward +y.
WSM_model = "WSM"
WSM_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": temperature_k,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": ef_ev,
}

orders = (45, 0)
workers = 20
spectrum_points = 241
spectrum_x = np.linspace(0.55, 0.59, spectrum_points)
material_x = np.linspace(0.02, 2.2, 700)
design_band = (0.55, 0.59)

hc_ev_um = 1.2398419843320026
plot_path = project_root / "images" / "wsm_fig1bd.png"
csv_path = project_root / "images" / "wsm_fig1d_spectrum.csv"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    print("Reproducing Zhao et al. Fig. 1(b,d).")
    print(f"WSM grating: Lambda={period_um:g} um, w={ridge_width_um:g} um, d={grating_thickness_um:g} um.")
    print(f"Orders={orders}, theta=+/-{theta_deg:g} deg, workers={workers}.")

    with timed_step("calculate WSM permittivity"):
        eps_d, eps_a = wsm_permittivity(material_x)

    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    with timed_step("solve Fig. 1(d) spectrum"):
        spectrum = solve_fig1d_spectrum(rcwa)
        summarize_fig1d(spectrum)

    with timed_step("write outputs"):
        save_fig1d_csv(spectrum)
        plot_fig1bd(eps_d, eps_a, spectrum)


def normalized_frequency_to_wavelength_um(x: np.ndarray) -> np.ndarray:
    return hc_ev_um / (ef_ev * x)


def fermi_dirac(energy_joule: np.ndarray | complex, ef_joule: float, temperature_k: float) -> np.ndarray:
    k_b = 1.380649e-23
    return 1.0 / (np.exp((energy_joule - ef_joule) / (k_b * temperature_k)) + 1.0)


def wsm_permittivity(x_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    eps0 = 8.8541878128e-12
    hbar = 1.054571817e-34
    electron_charge = 1.602176634e-19
    k_b = 1.380649e-23
    c0 = 299792458.0

    b = WSM_parameters["node_separation_m_inv"]
    v_f = WSM_parameters["fermi_velocity_m_s"]
    xi_c = WSM_parameters["cutoff_xi"]
    eps_b = WSM_parameters["background_epsilon"]
    g = WSM_parameters["degeneracy"]
    tau = WSM_parameters["tau_fs"] * 1e-15
    ef_joule = ef_ev * electron_charge
    rs = electron_charge**2 / (4.0 * np.pi * eps0 * hbar * v_f)

    xi = np.linspace(0.0, xi_c, 1500)
    weights = np.ones_like(xi)
    weights[[0, -1]] = 0.5
    dx = xi[1] - xi[0]
    g2 = fermi_dirac(-ef_joule * xi, ef_joule, temperature_k) - fermi_dirac(
        ef_joule * xi,
        ef_joule,
        temperature_k,
    )

    eps_d = np.empty_like(x_values, dtype=np.complex128)
    eps_a = np.empty_like(x_values, dtype=np.float64)
    for i, x in enumerate(x_values):
        wavelength_um = normalized_frequency_to_wavelength_um(np.array([x]))[0]
        omega = 2.0 * np.pi * c0 / (wavelength_um * 1e-6)
        omega_bar = hbar * (omega + 1j / tau) / ef_joule
        g1 = fermi_dirac(-ef_joule * omega_bar / 2.0, ef_joule, temperature_k) - fermi_dirac(
            ef_joule * omega_bar / 2.0,
            ef_joule,
            temperature_k,
        )
        f1 = eps0 * rs * g * ef_joule / (6.0 * hbar) * omega_bar * g1
        f2 = 1j * eps0 * rs * g * ef_joule / (6.0 * np.pi * hbar)
        f3 = (1.0 + (np.pi**2 / 3.0) * (k_b * temperature_k / ef_joule) ** 2) * 4.0 / omega_bar
        integral = np.sum(weights * ((g2 - g1) / (omega_bar**2 - 4.0 * xi**2)) * xi) * dx
        sigma = f1 + f2 * (f3 + 8.0 * omega_bar * integral)
        eps_d[i] = eps_b + 1j * sigma / (omega * eps0)
        eps_a[i] = b * electron_charge**2 / (2.0 * np.pi**2 * hbar * eps0 * omega)
    return eps_d, eps_a


def solve_fig1d_spectrum(rcwa: object) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=build_simulation,
        wavelengths_um=normalized_frequency_to_wavelength_um(spectrum_x),
        polarizations=("TM",),
        angles_deg=(+theta_deg, -theta_deg),
        phi_deg=phi_deg,
        workers_per_angle=max(1, workers // 2),
    )


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, 1.0),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterialModel("WSM", WSM_model, WSM_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("WSM")
    sim.AddGratingLayer(
        "WSM_grating",
        grating_thickness_um,
        "WSM",
        "Air",
        ridge_width_um / period_um,
        period_um,
        1.0,
    )
    return sim


def fig1d_rows(spectrum: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = spectrum[spectrum["pol"] == "TM"]
    x_values = hc_ev_um / (ef_ev * rows["lambda_um"])
    # Fig. 1(d) is the paper's +80 degree channel. Under the coordinate
    # remapping above, that channel is the solver's -80 degree channel.
    absorptivity = 1.0 - rows["R_reverse"]
    emissivity = 1.0 - rows["R"]
    return x_values, absorptivity, emissivity


def summarize_fig1d(spectrum: np.ndarray) -> None:
    x_values, absorptivity, emissivity = fig1d_rows(spectrum)
    diff = np.abs(absorptivity - emissivity)
    ia = int(np.argmax(absorptivity))
    ie = int(np.argmax(emissivity))
    idiff = int(np.argmax(diff))
    print(
        f"absorptivity peak={absorptivity[ia]:.4f} at hbar*omega/EF={x_values[ia]:.5f}; "
        f"emissivity peak={emissivity[ie]:.4f} at hbar*omega/EF={x_values[ie]:.5f}; "
        f"max |epsilon-alpha|={diff[idiff]:.4f} at {x_values[idiff]:.5f}"
    )


def save_fig1d_csv(spectrum: np.ndarray) -> None:
    x_values, absorptivity, emissivity = fig1d_rows(spectrum)
    rows = spectrum[spectrum["pol"] == "TM"]
    data = np.column_stack(
        [
            x_values,
            rows["lambda_um"],
            absorptivity,
            emissivity,
            rows["R"],
            rows["R_reverse"],
            rows["T"],
            rows["T_reverse"],
        ]
    )
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        csv_path,
        data,
        delimiter=",",
        header=(
            "hbar_omega_over_EF,lambda_um,absorptivity_paper_plus80,"
            "emissivity_paper_plus80,R_solver_plus80,R_solver_minus80,"
            "T_solver_plus80,T_solver_minus80"
        ),
        comments="",
    )


def plot_fig1bd(eps_d: np.ndarray, eps_a: np.ndarray, spectrum: np.ndarray) -> None:
    x_d, absorptivity, emissivity = fig1d_rows(spectrum)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), constrained_layout=True)
    ax_b, ax_d = axes

    ax_b.axvspan(*design_band, color="#efe6b5", alpha=0.95, zorder=0)
    ax_b.plot(material_x, np.real(eps_d), color="#1f77b4", linewidth=1.6, label=r"$\mathrm{Re}(\varepsilon_d)$")
    ax_b.plot(material_x, eps_a, color="#d62728", linewidth=1.6, label=r"$\varepsilon_a$")
    ax_b.axhline(0.0, color="#777777", linewidth=0.7, alpha=0.55)
    ax_b.set_xlim(0.0, 2.2)
    ax_b.set_ylim(-55.0, 60.0)
    ax_b.set_xlabel(r"$\hbar\omega/E_F$")
    ax_b.set_ylabel(r"$\varepsilon$")
    ax_b.set_title("(b) WSM permittivity")
    ax_b.legend(loc="lower right", frameon=False, fontsize=9)

    ax_d.plot(x_d, emissivity, color="#d62728", linewidth=1.7, label="Emissivity")
    ax_d.plot(x_d, absorptivity, color="#1f77b4", linewidth=1.7, label="Absorptivity")
    ax_d.set_xlim(float(spectrum_x.min()), float(spectrum_x.max()))
    ax_d.set_ylim(0.0, 1.02)
    ax_d.set_xlabel(r"$\hbar\omega/E_F$")
    ax_d.set_ylabel("Emissivity / absorptivity")
    ax_d.set_title(r"(d) paper $\theta=80^\circ$, TM")
    ax_d.legend(loc="upper right", frameon=False, fontsize=9)

    for ax in axes:
        ax.grid(True, color="#dddddd", linewidth=0.7, alpha=0.75)

    fig.suptitle("Axion-field-enabled nonreciprocal thermal radiation in WSMs")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=260)
    print(plot_path)
    print(csv_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

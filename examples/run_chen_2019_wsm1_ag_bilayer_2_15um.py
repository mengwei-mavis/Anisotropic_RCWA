"""Reproduce Tsurimaki et al. (2020), Fig. 4(b), for WSM1.

Despite the historical filename, this script now calculates the paper's
actual structure, not a WSM/Ag bilayer:

    Air / dielectric grating (h) / dielectric film (t) / semi-infinite WSM1

The low-loss dielectric has epsilon=10+i0.01.  For EF=60 meV, Fig. 4(b)
uses period Lambda=20 um, fill width w=Lambda/2, grating height h=1.6 um,
film thickness t=3 um, p polarization, and incidence theta=+/-60 degrees.

The bulk WSM tensor is evaluated from Hamiltonian 2 and the Kubo formula of
Q. Chen et al., Phys. Rev. B 99, 075137 (2019), using the WSM1 parameters
reported by Y. Tsurimaki et al., Phys. Rev. B 101, 165426 (2020).  Figure
4(b) explicitly excludes Fermi-arc surface conductivity.

Paper coordinates have the Weyl-node separation along x, grating periodicity
and propagation along y, and surface normal z.  The project uses incidence in
solver x-z, so the right-handed mapping is

    paper x -> solver +y, paper y -> solver -x, paper z -> solver +z.

Consequently the project-coordinate tensor has epsilon_xz and epsilon_zx.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np
from numpy.polynomial.legendre import leggauss

import asyrcwa


# Physical constants (SI).
speed_of_light_m_s = 299_792_458.0
vacuum_permittivity_f_m = 8.854_187_8128e-12
reduced_planck_j_s = 1.054_571_817e-34
planck_j_s = 2.0 * np.pi * reduced_planck_j_s
electron_charge_c = 1.602_176_634e-19

# WSM1 parameters: Tsurimaki et al., Sec. III and Fig. 2.
fermi_velocity_m_s = 1.0e5
full_node_separation_m_inv = 0.45e10
half_node_separation_b_m_inv = 0.5 * full_node_separation_m_inv
fermi_energy_ev = 0.060
bulk_broadening_ev = 0.0015
cutoff_energy_ev = 2.0
background_epsilon = 10.0
spin_degeneracy = 2.0

# Tsurimaki et al., Fig. 3 and Fig. 4(b).
period_um = 20.0
ridge_width_um = 0.5 * period_um
grating_height_um = 1.6
dielectric_film_thickness_um = 3.0
dielectric_epsilon = 10.0 + 0.01j
paper_angles_deg = (+60.0, -60.0)
polarization = "TM"  # Paper p polarization after the coordinate mapping.

# The displayed paper window.  E means photon energy, not angular frequency.
normalized_energy_min = 0.33
normalized_energy_max = 0.38
normalized_energy_point_count = 501
normalized_energy = np.linspace(
    normalized_energy_min,
    normalized_energy_max,
    normalized_energy_point_count,
)
photon_energy_ev = normalized_energy * fermi_energy_ev
wavelengths_um = 1.239_841_984_332_0026 / photon_energy_ev

# One-dimensional Fourier basis: orders -25...25 along solver x.
harmonic_orders = (25, 0)
workers = 8

# Momentum quadratures for Chen's semi-analytical bulk Kubo response.
cutoff_quadrature_order = 280
intraband_theta_order = 180
intraband_chebyshev_order = 360

data_path = project_root / "data" / "tsurimaki_2020_wsm1_grating_fig4b.csv"
plot_path = project_root / "images" / "tsurimaki_2020_wsm1_grating_fig4b.png"
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class MomentumDomain:
    """Quadrature points for sqrt(Kx^2+ky^2)<=limit, in units of b."""

    limit: float
    x: np.ndarray
    y: np.ndarray
    kx_effective: np.ndarray
    rho_squared: np.ndarray
    root: np.ndarray
    weights: np.ndarray


def _connected_cutoff_domain(limit: float, order: int) -> MomentumDomain:
    """Create a product quadrature for the connected energy-cutoff domain."""
    if limit <= 1.0:
        raise ValueError("connected cutoff mapping requires limit > 1")

    y_node, y_weight = leggauss(order)
    t_node, t_weight = leggauss(order)
    y_max = np.sqrt(2.0 * limit - 1.0)
    y = 0.5 * y_max * (y_node + 1.0)
    y_weight = 0.5 * y_max * y_weight
    t = 0.5 * (t_node + 1.0)
    t_weight = 0.5 * t_weight

    y_grid, t_grid = np.meshgrid(y, t, indexing="ij")
    radial_margin = np.sqrt(np.maximum(limit * limit - y_grid * y_grid, 0.0))
    x_max = np.sqrt(
        np.maximum(1.0 - y_grid * y_grid + 2.0 * radial_margin, 0.0)
    )
    x = x_max * t_grid
    kx_effective = 0.5 * (x * x + y_grid * y_grid - 1.0)
    rho_squared = kx_effective * kx_effective + y_grid * y_grid
    root = np.sqrt(np.maximum(limit * limit - rho_squared, 0.0))

    # Positive x and y are sampled; the integrands have both even symmetries.
    weights = 4.0 * np.outer(y_weight, t_weight) * x_max
    return MomentumDomain(
        limit,
        x.ravel(),
        y_grid.ravel(),
        kx_effective.ravel(),
        rho_squared.ravel(),
        root.ravel(),
        weights.ravel(),
    )


def _intraband_integrals(eta_value: float) -> np.ndarray:
    """Return Chen Appendix-B dimensionless Ixx, Iyy, and Izz."""
    if not 0.0 < eta_value < 0.5:
        raise ValueError("the WSM1 mapping requires kF/b < 1/2")

    theta_node, theta_weight = leggauss(intraband_theta_order)
    theta = 0.5 * np.pi * theta_node
    theta_weight = 0.5 * np.pi * theta_weight

    # Gauss-Chebyshev integrates f(u)/sqrt(1-u^2) on [-1,1].
    index = np.arange(1, intraband_chebyshev_order + 1, dtype=float)
    u = np.cos(
        (2.0 * index - 1.0)
        * np.pi
        / (2.0 * intraband_chebyshev_order)
    )
    chebyshev_weight = np.pi / intraband_chebyshev_order

    theta_grid, u_grid = np.meshgrid(theta, u, indexing="ij")
    y = eta_value * np.sin(theta_grid)
    s = eta_value * np.cos(theta_grid)
    kx_effective = s * u_grid
    x = np.sqrt(1.0 - y * y + 2.0 * kx_effective)
    common = 2.0 * theta_weight[:, None] * chebyshev_weight

    return np.asarray(
        [
            np.sum(common * s * x * kx_effective * kx_effective),
            np.sum(
                common
                * s
                * y
                * y
                * (kx_effective + 1.0) ** 2
                / x
            ),
            np.sum(common * s**3 * (1.0 - u_grid * u_grid) / x),
        ],
        dtype=float,
    )


def _interband_integrals(
    domain: MomentumDomain,
    w: complex,
    eta_value: float,
) -> np.ndarray:
    """Return dimensionless interband Kubo integrals for xx,yy,zz,yz.

    The kz integral is evaluated analytically after substituting t=kz/rho.
    This is equivalent to Chen Appendix B and is numerically stable at the
    Weyl nodes because the occupied and cutoff terms are not subtracted as
    two separately branch-evaluated complex integrals.
    """
    x = domain.x
    y = domain.y
    kx_effective = domain.kx_effective
    rho_squared = domain.rho_squared
    rho = np.sqrt(rho_squared)
    w_squared = w * w
    square_root = np.sqrt(w_squared - 4.0 * rho_squared + 0.0j)

    t_high = domain.root / domain.limit
    t_low = np.zeros_like(t_high)
    projected_inside_fermi_surface = rho < eta_value
    t_low[projected_inside_fermi_surface] = np.sqrt(
        np.maximum(
            1.0
            - rho_squared[projected_inside_fermi_surface] / eta_value**2,
            0.0,
        )
    )

    def primitive(t: np.ndarray) -> np.ndarray:
        return np.arctanh(w * t / square_root) / (w * square_root)

    j0 = 2.0 * (primitive(t_high) - primitive(t_low))
    j2 = (
        2.0 * (t_high - t_low) / (rho_squared * w_squared)
        + 4.0 * j0 / w_squared
    )

    functions = (
        x * x * (j0 - kx_effective * kx_effective * j2),
        (1.0 + y * y) * j0
        - y * y * (1.0 + kx_effective) ** 2 * j2,
        rho_squared * j2,
        (kx_effective - y * y) * j0,
    )
    return np.asarray(
        [np.dot(domain.weights, function) for function in functions],
        dtype=complex,
    )


fermi_energy_j = fermi_energy_ev * electron_charge_c
bulk_broadening_j = bulk_broadening_ev * electron_charge_c
node_energy_j = (
    reduced_planck_j_s
    * fermi_velocity_m_s
    * half_node_separation_b_m_inv
)
eta = fermi_energy_j / node_energy_j
cutoff_ratio = cutoff_energy_ev * electron_charge_c / node_energy_j
cutoff_domain = _connected_cutoff_domain(
    cutoff_ratio,
    cutoff_quadrature_order,
)
intraband_integrals = _intraband_integrals(eta)
conductivity_scale_s_m = (
    electron_charge_c**2
    * half_node_separation_b_m_inv
    / reduced_planck_j_s
)


def chen_local_conductivity(wavelength_um: float) -> np.ndarray:
    """Return Chen's local bulk conductivity tensor in S/m."""
    photon_energy_j = (
        planck_j_s * speed_of_light_m_s / (wavelength_um * 1.0e-6)
    )
    w = (photon_energy_j + 1j * bulk_broadening_j) / node_energy_j

    intra_prefactor = (
        1j
        * spin_degeneracy
        * conductivity_scale_s_m
        / (4.0 * np.pi**3 * eta * w)
    )
    sigma_xx, sigma_yy, sigma_zz = intra_prefactor * intraband_integrals

    interband = _interband_integrals(cutoff_domain, w, eta)
    diagonal_prefactor = (
        1j
        * spin_degeneracy
        * conductivity_scale_s_m
        * w
        / (8.0 * np.pi**3)
    )
    sigma_xx += diagonal_prefactor * interband[0]
    sigma_yy += diagonal_prefactor * interband[1]
    sigma_zz += diagonal_prefactor * interband[2]
    sigma_yz = (
        spin_degeneracy
        * conductivity_scale_s_m
        / (4.0 * np.pi**3)
        * interband[3]
    )

    return np.asarray(
        [
            [sigma_xx, 0.0j, 0.0j],
            [0.0j, sigma_yy, sigma_yz],
            [0.0j, -sigma_yz, sigma_zz],
        ],
        dtype=complex,
    )


def chen_solver_epsilon(wavelength_um: float) -> np.ndarray:
    """Return epsilon with solver xz/zx gyrotropy and node direction +y."""
    omega_rad_s = (
        2.0
        * np.pi
        * speed_of_light_m_s
        / (wavelength_um * 1.0e-6)
    )
    epsilon_local = (
        background_epsilon * np.eye(3, dtype=complex)
        + 1j
        * chen_local_conductivity(wavelength_um)
        / (vacuum_permittivity_f_m * omega_rad_s)
    )

    # Columns: paper/local x,y,z axes in solver x,y,z coordinates.
    rotation = np.asarray(
        [
            [0.0, -1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    return rotation @ epsilon_local @ rotation.T


def _material_loss_minimum(epsilon: np.ndarray) -> float:
    loss_operator = (epsilon - epsilon.conj().T) / (2.0j)
    return float(np.min(np.linalg.eigvalsh(loss_operator)))


def _solver_angle_from_paper_angle(paper_angle_deg: float) -> float:
    """Map paper ky sign to solver kx under paper y -> solver -x."""
    return -paper_angle_deg


def _build_simulation(wsm_epsilon: np.ndarray, paper_angle_deg: float) -> object:
    simulation = asyrcwa.New(
        Lattice=period_um,
        Orders=harmonic_orders,
    )
    simulation.SetMaterial("Air", 1.0 + 0.0j)
    simulation.SetMaterial("Dielectric", dielectric_epsilon)
    simulation.SetMaterial("WSM1", wsm_epsilon)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("WSM1")

    simulation.AddLayer("Dielectric_grating", grating_height_um, "Air")
    simulation.SetRegionRectangle(
        "Dielectric_grating",
        "Dielectric",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ridge_width_um, 0.5 * period_um),
    )
    simulation.AddLayer(
        "Dielectric_film",
        dielectric_film_thickness_um,
        "Dielectric",
    )
    simulation.SetExcitationPlanewave(
        (_solver_angle_from_paper_angle(paper_angle_deg), 0.0)
    )
    return simulation


def _solve_one_wavelength(
    task: tuple[int, float, np.ndarray],
) -> tuple[int, dict[float, tuple[float, float, float, float]]]:
    index, wavelength_um, wsm_epsilon = task
    result: dict[float, tuple[float, float, float, float]] = {}
    for paper_angle_deg in paper_angles_deg:
        row = _build_simulation(wsm_epsilon, paper_angle_deg).GetSpectrum(
            np.asarray([wavelength_um]),
            (polarization,),
            Workers=1,
        )[0]
        reflectance = float(row["R"])
        transmittance_into_wsm = float(row["T"])
        finite_layer_absorptance = float(row["A"])
        # The WSM is an optically thick semi-infinite substrate in the paper.
        total_absorptance = 1.0 - reflectance
        result[paper_angle_deg] = (
            reflectance,
            transmittance_into_wsm,
            finite_layer_absorptance,
            total_absorptance,
        )
    return index, result


def calculate() -> dict[str, np.ndarray]:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Tsurimaki Fig. 4(b): "
        f"Lambda={period_um:g} um, w={ridge_width_um:g} um, "
        f"h={grating_height_um:g} um, t={dielectric_film_thickness_um:g} um, "
        f"orders={harmonic_orders}."
    )
    print(
        "WSM1: "
        f"EF={fermi_energy_ev * 1e3:.1f} meV, "
        f"Gamma={bulk_broadening_ev * 1e3:.1f} meV, "
        f"hbar*vF*b={node_energy_j / electron_charge_c * 1e3:.3f} meV, "
        f"kF/b={eta:.6f}."
    )

    tensors = np.asarray(
        [chen_solver_epsilon(wavelength_um) for wavelength_um in wavelengths_um]
    )
    loss_minimum = np.asarray(
        [_material_loss_minimum(epsilon) for epsilon in tensors]
    )
    if np.min(loss_minimum) < -2.0e-7:
        raise RuntimeError(
            "computed Chen tensor is non-passive: "
            f"minimum loss eigenvalue={np.min(loss_minimum):.6e}"
        )

    spectrum: dict[str, np.ndarray] = {
        "normalized_energy": normalized_energy.copy(),
        "photon_energy_ev": photon_energy_ev.copy(),
        "wavelength_um": wavelengths_um.copy(),
        "epsilon_xx": tensors[:, 0, 0],
        "epsilon_yy": tensors[:, 1, 1],
        "epsilon_zz": tensors[:, 2, 2],
        "epsilon_xz": tensors[:, 0, 2],
        "epsilon_zx": tensors[:, 2, 0],
        "loss_minimum": loss_minimum,
    }
    for paper_angle_deg in paper_angles_deg:
        key = "plus60" if paper_angle_deg > 0.0 else "minus60"
        for quantity in (
            "R",
            "T_into_WSM",
            "A_finite_layers",
            "absorptance",
        ):
            spectrum[f"{quantity}_{key}"] = np.empty(
                normalized_energy_point_count,
                dtype=float,
            )

    tasks = [
        (index, float(wavelength_um), tensors[index])
        for index, wavelength_um in enumerate(wavelengths_um)
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, result in executor.map(_solve_one_wavelength, tasks):
            for paper_angle_deg in paper_angles_deg:
                key = "plus60" if paper_angle_deg > 0.0 else "minus60"
                r, t, a_layer, a_total = result[paper_angle_deg]
                spectrum[f"R_{key}"][index] = r
                spectrum[f"T_into_WSM_{key}"][index] = t
                spectrum[f"A_finite_layers_{key}"][index] = a_layer
                spectrum[f"absorptance_{key}"][index] = a_total

    return spectrum


def export_csv(spectrum: dict[str, np.ndarray]) -> None:
    real_columns = (
        "normalized_energy",
        "photon_energy_ev",
        "wavelength_um",
        "loss_minimum",
        "R_plus60",
        "T_into_WSM_plus60",
        "A_finite_layers_plus60",
        "absorptance_plus60",
        "R_minus60",
        "T_into_WSM_minus60",
        "A_finite_layers_minus60",
        "absorptance_minus60",
    )
    complex_columns = (
        "epsilon_xx",
        "epsilon_yy",
        "epsilon_zz",
        "epsilon_xz",
        "epsilon_zx",
    )

    header = list(real_columns)
    arrays = [np.asarray(spectrum[name], dtype=float) for name in real_columns]
    for name in complex_columns:
        header.extend((f"{name}_real", f"{name}_imag"))
        arrays.extend((np.real(spectrum[name]), np.imag(spectrum[name])))

    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        data_path,
        np.column_stack(arrays),
        delimiter=",",
        header=",".join(header),
        comments="",
        fmt="%.10e",
    )
    print(f"Saved {data_path}.")


def _quadratic_peak(
    x: np.ndarray,
    y: np.ndarray,
) -> tuple[float, float]:
    index = int(np.argmax(y))
    if index == 0 or index == len(y) - 1:
        return float(x[index]), float(y[index])
    coefficients = np.polyfit(x[index - 1 : index + 2], y[index - 1 : index + 2], 2)
    peak_x = -coefficients[1] / (2.0 * coefficients[0])
    peak_y = np.polyval(coefficients, peak_x)
    return float(peak_x), float(peak_y)


def summarize(spectrum: dict[str, np.ndarray]) -> None:
    plus_peak = _quadratic_peak(
        spectrum["normalized_energy"],
        spectrum["absorptance_plus60"],
    )
    minus_peak = _quadratic_peak(
        spectrum["normalized_energy"],
        spectrum["absorptance_minus60"],
    )
    xz_index = int(np.argmin(abs(spectrum["normalized_energy"] - 0.36)))

    print(
        "Project-coordinate tensor at E/EF=0.36: "
        f"epsilon_xz={spectrum['epsilon_xz'][xz_index]:+.6g}, "
        f"epsilon_zx={spectrum['epsilon_zx'][xz_index]:+.6g}."
    )
    print(
        f"theta=+60 deg peak: E/EF={plus_peak[0]:.6f}, "
        f"absorptance={plus_peak[1]:.6f}."
    )
    print(
        f"theta=-60 deg peak: E/EF={minus_peak[0]:.6f}, "
        f"absorptance={minus_peak[1]:.6f}."
    )
    print(
        f"Minimum WSM loss eigenvalue={np.min(spectrum['loss_minimum']):.6e}; "
        "whole-structure absorptance uses 1-R for the semi-infinite WSM."
    )


def plot_spectrum(spectrum: dict[str, np.ndarray]) -> None:
    figure, axis = plt.subplots(figsize=(6.2, 4.6), constrained_layout=True)
    axis.plot(
        spectrum["normalized_energy"],
        spectrum["absorptance_plus60"],
        color="red",
        linewidth=1.9,
        label=r"$\theta=+60^\circ$",
    )
    axis.plot(
        spectrum["normalized_energy"],
        spectrum["absorptance_minus60"],
        color="blue",
        linewidth=1.9,
        label=r"$\theta=-60^\circ$",
    )
    axis.set_xlim(normalized_energy_min, normalized_energy_max)
    axis.set_ylim(0.0, 1.02)
    axis.set_xlabel(r"$E/E_F$")
    axis.set_ylabel("Absorptance")
    axis.grid(True, color="#dddddd", linewidth=0.7, alpha=0.7)
    axis.legend(frameon=False)
    axis.set_title(
        "Tsurimaki et al. (2020), Fig. 4(b): WSM1 without Fermi arcs"
    )

    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def main() -> dict[str, np.ndarray]:
    spectrum = calculate()
    summarize(spectrum)
    export_csv(spectrum)
    plot_spectrum(spectrum)
    return spectrum


if __name__ == "__main__":
    main()


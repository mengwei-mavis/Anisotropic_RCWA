from __future__ import annotations

import shutil
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np


import asyrcwa
from asyrcwa.material_response import inas_magneto_gamma, wsm_gamma
from asyrcwa.spectrum import solve_fr


# Zhang et al., Int. Commun. Heat Mass Transfer 160 (2025) 108365,
# Figs. 2 and 3. Multilayer: (ABC)W(CB)^N W(ACD).
n_A = 3.5
n_B = 1.6
n_C = 2.8
n_D = 4.8
paper_text_d_A_um = 0.04
paper_text_d_B_um = 0.06
paper_text_d_C_um = 0.05
paper_text_d_D_um = 0.06
paper_text_d_W_um = 0.08

# The PDF text prints 0.04/0.06/0.05/0.06/0.08 um, but those values make the
# structure highly transmissive and do not reproduce Fig. 3. The plotted Fig. 3
# resonances and weak-transmission behavior are consistent with a 10x thickness
# scale: 0.4/0.6/0.5/0.6/0.8 um.
fig3_thickness_multiplier = 10.0
d_A_um = paper_text_d_A_um * fig3_thickness_multiplier
d_B_um = paper_text_d_B_um * fig3_thickness_multiplier
d_C_um = paper_text_d_C_um * fig3_thickness_multiplier
d_D_um = paper_text_d_D_um * fig3_thickness_multiplier
d_W_um = paper_text_d_W_um * fig3_thickness_multiplier
period_N = 6

eps_b = 6.2
degeneracy = 2.0
node_separation_m_inv = 8.5e8
fermi_velocity_m_s = 0.85e5
tau_fs = 1000.0
temperature_k = 300.0
fermi_energy_ev = 0.30
cutoff_xi = 3.0

theta_deg = 30.0
phi_deg = 0.0
orders = (0, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))
polarizations = ("TM",)

WSM_parameters = {
    "node_separation_m_inv": node_separation_m_inv,
    "fermi_velocity_m_s": fermi_velocity_m_s,
    "cutoff_xi": cutoff_xi,
    "background_epsilon": eps_b,
    "temperature_k": temperature_k,
    "degeneracy": degeneracy,
    "tau_fs": tau_fs,
    "fermi_energy_ev": fermi_energy_ev,
}

# Fig. 2 caption sends InAs parameters to Ref. [21]. For traceability this
# comparison uses the project's InAsMagneto defaults and B=3 T, matching the
# magnetic-field scale discussed in the paper introduction for InAs systems.
InAs_parameters = {
    "magnetic_field_t": 3.0,
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.8e17,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
}

wavelengths_um = np.linspace(4.62, 6.00, 2761)
paper_forward_markers_um = (5.582, 5.617)
paper_backward_markers_um = (4.666, 4.752)
paper_forward_peak_values = (0.988, 0.9964)
paper_backward_peak_values = (0.9984, 0.9845)

plot_path = project_root / "images" / "zhang_2025_multiscale_weyl_fig2_fig3.png"
article_copy_path = Path(r"D:\文章5") / plot_path.name
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    print("Reproducing Zhang et al. ICHMT 160 (2025) Figs. 2 and 3.")
    print(
        "Structure: (ABC)W(CB)^N W(ACD), "
        f"N={period_N}, dW={d_W_um:g} um, theta=+/-{theta_deg:g} deg."
    )
    print(
        "Fig. 3 thicknesses use 10x the PDF text values: "
        f"dA={d_A_um:g}, dB={d_B_um:g}, dC={d_C_um:g}, "
        f"dD={d_D_um:g}, dW={d_W_um:g} um."
    )
    print(
        f"WSM: b={node_separation_m_inv:.3g} 1/m, eps_b={eps_b:g}, "
        f"vF={fermi_velocity_m_s:.3g} m/s, tau={tau_fs:g} fs, "
        f"EF={fermi_energy_ev:g} eV, T={temperature_k:g} K."
    )

    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    with asyrcwa.timed_step("calculate Fig. 2 material gamma with built-in material models"):
        gamma_wsm = wsm_gamma(rcwa, wavelengths_um, WSM_parameters)
        gamma_inas = inas_magneto_gamma(rcwa, wavelengths_um, InAs_parameters)
        summarize_gamma(gamma_wsm, gamma_inas)

    with asyrcwa.timed_step("calculate Fig. 3 spectra with project RCWA interface"):
        spectra = solve_fig3_spectra(rcwa)
        summarize_spectra(spectra)

    with asyrcwa.timed_step("plot combined Fig. 2/Fig. 3 reproduction"):
        plot_combined(gamma_wsm, gamma_inas, spectra)

def solve_fig3_spectra(rcwa: object) -> dict[str, np.ndarray]:
    forward = solve_side_spectrum(rcwa, "forward")
    backward = solve_side_spectrum(rcwa, "backward")
    f_rows = forward[forward["pol"] == "TM"]
    b_rows = backward[backward["pol"] == "TM"]

    return {
        "forward_solver_plus": 1.0 - f_rows["R"],
        "forward_solver_minus": 1.0 - f_rows["R_reverse"],
        "forward_theta": 1.0 - f_rows["R_reverse"],
        "forward_minus_theta": 1.0 - f_rows["R"],
        "forward_exact_theta": f_rows["emissivity_same_channel"],
        "forward_exact_minus_theta": f_rows["A"],
        "forward_transmission": np.maximum(f_rows["T"], f_rows["T_reverse"]),
        "backward_solver_plus": 1.0 - b_rows["R"],
        "backward_solver_minus": 1.0 - b_rows["R_reverse"],
        "backward_theta": 1.0 - b_rows["R_reverse"],
        "backward_minus_theta": 1.0 - b_rows["R"],
        "backward_exact_theta": b_rows["emissivity_same_channel"],
        "backward_exact_minus_theta": b_rows["A"],
        "backward_transmission": np.maximum(b_rows["T"], b_rows["T_reverse"]),
    }


def solve_side_spectrum(rcwa: object, side: str) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=lambda backend: build_simulation(backend, side),
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=spectrum_angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=spectrum_workers_per_angle,
    )


def build_simulation(rcwa: object, side: str) -> object:
    sim = rcwa.New(
        Lattice=(1.0, 1.0),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("A", n_A**2 + 0.0j)
    sim.SetMaterial("B", n_B**2 + 0.0j)
    sim.SetMaterial("C", n_C**2 + 0.0j)
    sim.SetMaterial("D", n_D**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    layers = forward_layers() if side == "forward" else backward_layers()
    for index, (material, thickness_um) in enumerate(layers):
        sim.AddLayer(f"{side}_{index:02d}_{material}", thickness_um, material)
    return sim


def forward_layers() -> list[tuple[str, float]]:
    layers: list[tuple[str, float]] = [
        ("A", d_A_um),
        ("B", d_B_um),
        ("C", d_C_um),
        ("WSM", d_W_um),
    ]
    for _ in range(period_N):
        layers.extend((("C", d_C_um), ("B", d_B_um)))
    layers.extend(
        (
            ("WSM", d_W_um),
            ("A", d_A_um),
            ("C", d_C_um),
            ("D", d_D_um),
        )
    )
    return layers


def backward_layers() -> list[tuple[str, float]]:
    layers: list[tuple[str, float]] = [
        ("D", d_D_um),
        ("C", d_C_um),
        ("A", d_A_um),
        ("WSM", d_W_um),
    ]
    for _ in range(period_N):
        layers.extend((("B", d_B_um), ("C", d_C_um)))
    layers.extend(
        (
            ("WSM", d_W_um),
            ("C", d_C_um),
            ("B", d_B_um),
            ("A", d_A_um),
        )
    )
    return layers


def summarize_gamma(gamma_wsm: np.ndarray, gamma_inas: np.ndarray) -> None:
    iw = int(np.argmax(gamma_wsm))
    ii = int(np.argmax(gamma_inas))
    print(
        f"Fig. 2 WSM gamma max={gamma_wsm[iw]:.4f} at "
        f"{wavelengths_um[iw]:.4f} um; gamma(6 um)={gamma_wsm[-1]:.4f}."
    )
    print(
        f"Fig. 2 InAs model gamma max={gamma_inas[ii]:.4f} at "
        f"{wavelengths_um[ii]:.4f} um with B={InAs_parameters['magnetic_field_t']:g} T."
    )


def summarize_spectra(spectra: dict[str, np.ndarray]) -> None:
    print(
        "Max forward/backward transmission in sweep: "
        f"{np.max(spectra['forward_transmission']):.3e}/"
        f"{np.max(spectra['backward_transmission']):.3e}."
    )
    print(
        "Max difference between paper 1-R and exact absorption A: "
        f"forward theta {np.max(np.abs(spectra['forward_theta'] - spectra['forward_exact_theta'])):.3e}, "
        f"forward -theta {np.max(np.abs(spectra['forward_minus_theta'] - spectra['forward_exact_minus_theta'])):.3e}, "
        f"backward theta {np.max(np.abs(spectra['backward_theta'] - spectra['backward_exact_theta'])):.3e}, "
        f"backward -theta {np.max(np.abs(spectra['backward_minus_theta'] - spectra['backward_exact_minus_theta'])):.3e}."
    )
    for label, key in (
        ("Forward theta", "forward_theta"),
        ("Forward -theta", "forward_minus_theta"),
        ("Backward theta", "backward_theta"),
        ("Backward -theta", "backward_minus_theta"),
    ):
        peaks = separated_peaks(spectra[key], min_distance_um=0.025, count=4)
        text = ", ".join(
            f"{wavelengths_um[i]:.4f} um ({spectra[key][i]:.4f})" for i in peaks
        )
        print(f"{label}: {text}")
    print("Paper theta is mapped to the solver's -theta channel for this WSM sign convention.")
    print(
        "Paper Fig. 3 markers: forward "
        f"{paper_forward_markers_um[0]:.3f}/{paper_forward_markers_um[1]:.3f} um; "
        f"backward {paper_backward_markers_um[0]:.3f}/{paper_backward_markers_um[1]:.3f} um."
    )


def separated_peaks(values: np.ndarray, min_distance_um: float, count: int) -> list[int]:
    order = np.argsort(values)[::-1]
    peaks: list[int] = []
    for index in order:
        if all(
            abs(wavelengths_um[index] - wavelengths_um[peak]) >= min_distance_um
            for peak in peaks
        ):
            peaks.append(int(index))
        if len(peaks) >= count:
            break
    return peaks


def plot_combined(
    gamma_wsm: np.ndarray,
    gamma_inas: np.ndarray,
    spectra: dict[str, np.ndarray],
) -> None:
    fig = plt.figure(figsize=(11.2, 7.6), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(0.95, 1.15))
    ax_gamma = fig.add_subplot(grid[0, :])
    ax_forward = fig.add_subplot(grid[1, 0])
    ax_backward = fig.add_subplot(grid[1, 1])

    ax_gamma.plot(wavelengths_um, gamma_wsm, color="#d62728", linewidth=2.0, label="Weyl semimetal")
    ax_gamma.plot(
        wavelengths_um,
        gamma_inas,
        color="#1f77b4",
        linewidth=1.8,
        label="InAsMagneto model",
    )
    ax_gamma.set_title(r"Fig. 2: $\gamma=|\varepsilon_{13}|/|\varepsilon_{11}|$")
    ax_gamma.set_xlim(4.62, 6.00)
    ax_gamma.set_ylim(-0.08, 2.70)
    ax_gamma.set_xlabel("Wavelength (um)")
    ax_gamma.set_ylabel(r"$\gamma$")
    ax_gamma.legend(frameon=False, fontsize=9, loc="upper right")

    ax_forward.plot(
        wavelengths_um,
        spectra["forward_theta"],
        color="#0047ff",
        linewidth=1.7,
        label=r"$\theta$",
    )
    ax_forward.plot(
        wavelengths_um,
        spectra["forward_minus_theta"],
        color="#ff2a1a",
        linewidth=1.5,
        label=r"$-\theta$",
    )
    for marker, value in zip(paper_forward_markers_um, paper_forward_peak_values):
        ax_forward.axvline(marker, color="#555555", linewidth=0.7, alpha=0.35)
        ax_forward.annotate(
            f"({marker:.3f},{value:.4g})",
            xy=(marker, min(value, 0.98)),
            xytext=(-78 if marker < 5.60 else -100, -36 if marker < 5.60 else -58),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "linewidth": 0.7, "color": "#444444"},
            fontsize=8,
        )
    ax_forward.set_title("Fig. 3(a): Forward scenario")
    ax_forward.set_xlim(4.62, 6.00)
    ax_forward.set_ylim(-0.02, 1.03)
    ax_forward.set_xlabel("Wavelength (um)")
    ax_forward.set_ylabel("Emission")
    ax_forward.legend(frameon=False, fontsize=9, loc="upper right")

    ax_backward.plot(
        wavelengths_um,
        spectra["backward_theta"],
        color="#0047ff",
        linewidth=1.7,
        label=r"$\theta$",
    )
    ax_backward.plot(
        wavelengths_um,
        spectra["backward_minus_theta"],
        color="#ff2a1a",
        linewidth=1.5,
        label=r"$-\theta$",
    )
    for marker, value in zip(paper_backward_markers_um, paper_backward_peak_values):
        ax_backward.axvline(marker, color="#555555", linewidth=0.7, alpha=0.35)
        ax_backward.annotate(
            f"({marker:.3f},{value:.4g})",
            xy=(marker, min(value, 0.98)),
            xytext=(28 if marker < 4.70 else 42, -68 if marker < 4.70 else -32),
            textcoords="offset points",
            arrowprops={"arrowstyle": "-", "linewidth": 0.7, "color": "#444444"},
            fontsize=8,
        )
    ax_backward.set_title("Fig. 3(b): Backward scenario")
    ax_backward.set_xlim(4.62, 6.00)
    ax_backward.set_ylim(-0.02, 1.03)
    ax_backward.set_xlabel("Wavelength (um)")
    ax_backward.set_ylabel("Emission")
    ax_backward.legend(frameon=False, fontsize=9, loc="upper right")

    for ax in (ax_gamma, ax_forward, ax_backward):
        ax.grid(True, color="#dddddd", linewidth=0.75, alpha=0.75)

    fig.suptitle("Zhang et al. 2025 multiscale WSM multilayer, RCWA backend", fontsize=13)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=260)
    print(plot_path)
    if article_copy_path.parent.exists():
        shutil.copy2(plot_path, article_copy_path)
        print(article_copy_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

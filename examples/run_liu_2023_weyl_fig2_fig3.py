from __future__ import annotations

import shutil
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np


import asyrcwa
from asyrcwa.material_response import wsm_gamma
from asyrcwa.spectrum import solve_fr


# Liu et al., JQSRT 300 (2023) 108528, Figs. 2 and 3.
# The PDF text lists vF=0.85e5 m/s, while the user's original material code
# uses vF=0.83e5 m/s and matches the reported gamma peak height more closely.
eps_b = 6.2
degeneracy = 2.0
node_separation_m_inv = 8.5e8
fermi_velocity_main_m_s = 0.83e5
fermi_velocity_pdf_text_m_s = 0.85e5
tau_fs = 1000.0
temperature_k = 300.0
fermi_energy_ev = 0.30
cutoff_xi = 3.0

n_H = 4.1
n_L = 1.2
d_H_um = 0.2439
d_L_um = 1.25
d_W_um = 1.0
period_N = 4
theta_deg = 45.0
phi_deg = 0.0
orders = (0, 0)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))
polarizations = ("TM",)

WSM_parameters = {
    "node_separation_m_inv": node_separation_m_inv,
    "fermi_velocity_m_s": fermi_velocity_main_m_s,
    "cutoff_xi": cutoff_xi,
    "background_epsilon": eps_b,
    "temperature_k": temperature_k,
    "degeneracy": degeneracy,
    "tau_fs": tau_fs,
    "fermi_energy_ev": fermi_energy_ev,
}
WSM_parameters_pdf_text = {
    **WSM_parameters,
    "fermi_velocity_m_s": fermi_velocity_pdf_text_m_s,
}

gamma_wavelengths_um = np.linspace(3.75, 5.00, 1501)
spectrum_wavelengths_um = np.linspace(3.75, 5.05, 1301)
paper_fig2_peak = (4.432, 40.297)
paper_fig2_min = (3.75, 0.580)
paper_fig2_gamma5_interval = (4.345, 4.521)
paper_fig3_markers = {
    "FS absorption": 4.692,
    "FS emission": 3.890,
    "BS absorption": 3.896,
    "BS emission": 4.692,
    "BS eta extra": 4.832,
}

plot_path = project_root / "images" / "liu_2023_weyl_fig2_fig3.png"
article_copy_path = Path(r"D:\文章5") / plot_path.name
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    print("Reproducing Liu et al. JQSRT 300 (2023) Figs. 2 and 3.")
    print(
        f"Main WSM constants: b={node_separation_m_inv:.3g} 1/m, "
        f"vF={fermi_velocity_main_m_s:.3g} m/s, EF={fermi_energy_ev:g} eV, "
        f"T={temperature_k:g} K."
    )
    print(
        f"WDMS: nH={n_H:g}, nL={n_L:g}, dH={d_H_um:g} um, "
        f"dL={d_L_um:g} um, dW={d_W_um:g} um, N={period_N}, "
        f"theta={theta_deg:g} deg, orders={orders}."
    )

    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    with asyrcwa.timed_step("calculate Fig. 2 material gamma with built-in WSM"):
        gamma = wsm_gamma(rcwa, gamma_wavelengths_um, WSM_parameters)
        gamma_pdf_text = wsm_gamma(rcwa, gamma_wavelengths_um, WSM_parameters_pdf_text)
        summarize_gamma(gamma, gamma_pdf_text)

    with asyrcwa.timed_step("calculate Fig. 3 spectra with project RCWA interface"):
        spectra = solve_fig3_spectra(rcwa)
        summarize_spectra(spectra)

    with asyrcwa.timed_step("plot combined Fig. 2/Fig. 3 reproduction"):
        plot_combined(gamma, gamma_pdf_text, spectra)

def solve_fig3_spectra(rcwa: object) -> dict[str, np.ndarray]:
    fs = solve_side_spectrum(rcwa, "FS")
    bs = solve_side_spectrum(rcwa, "BS")
    fs_rows = fs[fs["pol"] == "TM"]
    bs_rows = bs[bs["pol"] == "TM"]

    # The paper defines alpha_q=1-R_q(theta) and e_q=1-R_q(-theta),
    # after showing that transmission is weak. We keep those paper
    # definitions for Fig. 3, while also reporting the exact T returned
    # by the RCWA backend.
    fs_alpha = 1.0 - fs_rows["R"]
    fs_emissivity = 1.0 - fs_rows["R_reverse"]
    bs_alpha = 1.0 - bs_rows["R"]
    bs_emissivity = 1.0 - bs_rows["R_reverse"]
    fs_transmission = np.maximum(fs_rows["T"], fs_rows["T_reverse"])
    bs_transmission = np.maximum(bs_rows["T"], bs_rows["T_reverse"])

    return {
        "fs_alpha": fs_alpha,
        "fs_emissivity": fs_emissivity,
        "fs_eta": np.abs(fs_alpha - fs_emissivity),
        "fs_exact_absorption": fs_rows["A"],
        "fs_exact_emissivity": fs_rows["emissivity_same_channel"],
        "bs_alpha": bs_alpha,
        "bs_emissivity": bs_emissivity,
        "bs_eta": np.abs(bs_alpha - bs_emissivity),
        "bs_exact_absorption": bs_rows["A"],
        "bs_exact_emissivity": bs_rows["emissivity_same_channel"],
        "fs_transmission": fs_transmission,
        "bs_transmission": bs_transmission,
    }


def solve_side_spectrum(rcwa: object, side: str) -> np.ndarray:
    return solve_fr(
        rcwa=rcwa,
        build_simulation=lambda backend: build_simulation(backend, side),
        wavelengths_um=spectrum_wavelengths_um,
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
    sim.SetMaterial("H", n_H**2 + 0.0j)
    sim.SetMaterial("L", n_L**2 + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    unit = (("H", d_H_um), ("L", d_L_um)) if side == "FS" else (("L", d_L_um), ("H", d_H_um))
    add_unit(sim, unit, 0)
    sim.AddLayer(f"{side}_W_0", d_W_um, "WSM")
    for repeat in range(1, period_N + 1):
        add_unit(sim, unit, repeat)
    sim.AddLayer(f"{side}_W_1", d_W_um, "WSM")
    add_unit(sim, unit, period_N + 1)
    return sim


def add_unit(sim: object, unit: tuple[tuple[str, float], tuple[str, float]], index: int) -> None:
    for material_name, thickness_um in unit:
        sim.AddLayer(f"{material_name}_{index}", thickness_um, material_name)


def summarize_gamma(gamma: np.ndarray, gamma_pdf_text: np.ndarray) -> None:
    imain = int(np.argmax(gamma))
    ipdf = int(np.argmax(gamma_pdf_text))
    print(
        f"Fig. 2 gamma main vF={fermi_velocity_main_m_s:.3g}: "
        f"max={gamma[imain]:.3f} at lambda={gamma_wavelengths_um[imain]:.4f} um; "
        f"gamma(3.75 um)={gamma[0]:.3f}."
    )
    print(
        f"Fig. 2 gamma PDF-text vF={fermi_velocity_pdf_text_m_s:.3g}: "
        f"max={gamma_pdf_text[ipdf]:.3f} at lambda={gamma_wavelengths_um[ipdf]:.4f} um."
    )
    above = gamma > 5.0
    if np.any(above):
        indices = np.where(above)[0]
        print(
            f"Fig. 2 gamma>5 main interval approximately "
            f"{gamma_wavelengths_um[indices[0]]:.4f}-"
            f"{gamma_wavelengths_um[indices[-1]]:.4f} um."
        )
    print(
        "Paper Fig. 2 checkpoints: "
        f"max {paper_fig2_peak[1]:.3f} at {paper_fig2_peak[0]:.3f} um; "
        f"min {paper_fig2_min[1]:.3f} at {paper_fig2_min[0]:.2f} um; "
        f"gamma>5 over {paper_fig2_gamma5_interval[0]:.3f}-"
        f"{paper_fig2_gamma5_interval[1]:.3f} um."
    )


def summarize_spectra(spectra: dict[str, np.ndarray]) -> None:
    print(
        f"Max FS/BS transmission in sweep: {np.max(spectra['fs_transmission']):.3e}/"
        f"{np.max(spectra['bs_transmission']):.3e}."
    )
    print(
        "Max difference between paper alpha=1-R and exact RCWA absorption A: "
        f"FS {np.max(np.abs(spectra['fs_alpha'] - spectra['fs_exact_absorption'])):.3e}, "
        f"BS {np.max(np.abs(spectra['bs_alpha'] - spectra['bs_exact_absorption'])):.3e}."
    )
    summaries = (
        ("FS alpha", "fs_alpha"),
        ("FS emissivity", "fs_emissivity"),
        ("FS eta", "fs_eta"),
        ("BS alpha", "bs_alpha"),
        ("BS emissivity", "bs_emissivity"),
        ("BS eta", "bs_eta"),
    )
    for label, key in summaries:
        peaks = separated_peaks(spectra[key], min_distance_um=0.05, count=3)
        text = ", ".join(
            f"{spectrum_wavelengths_um[i]:.4f} um ({spectra[key][i]:.3f})"
            for i in peaks
        )
        print(f"{label}: {text}")
    print(
        "Paper Fig. 3 markers: "
        + ", ".join(f"{name} {value:.3f} um" for name, value in paper_fig3_markers.items())
    )


def separated_peaks(values: np.ndarray, min_distance_um: float, count: int) -> list[int]:
    order = np.argsort(values)[::-1]
    peaks: list[int] = []
    for index in order:
        if all(
            abs(spectrum_wavelengths_um[index] - spectrum_wavelengths_um[peak])
            >= min_distance_um
            for peak in peaks
        ):
            peaks.append(int(index))
        if len(peaks) >= count:
            break
    return peaks


def plot_combined(
    gamma: np.ndarray,
    gamma_pdf_text: np.ndarray,
    spectra: dict[str, np.ndarray],
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(11.0, 10.8), constrained_layout=True)
    ax_gamma, ax_gamma_zoom = axes[0]
    ax_fs, ax_fs_eta = axes[1]
    ax_bs, ax_bs_eta = axes[2]

    ax_gamma.plot(gamma_wavelengths_um, gamma, color="#1f77b4", linewidth=1.9, label=r"$v_F=0.83\times10^5$")
    ax_gamma.plot(
        gamma_wavelengths_um,
        gamma_pdf_text,
        color="#888888",
        linewidth=1.3,
        linestyle="--",
        label=r"PDF text $v_F=0.85\times10^5$",
    )
    ax_gamma.scatter(*paper_fig2_peak, s=28, color="#d62728", zorder=4, label="paper checkpoint")
    ax_gamma.set_title(r"Fig. 2(a): $\gamma=|\varepsilon_a|/|\varepsilon_d|$")
    ax_gamma.set_xlabel("Wavelength (um)")
    ax_gamma.set_ylabel(r"$\gamma$")
    ax_gamma.set_xlim(3.75, 5.0)
    ax_gamma.set_ylim(0.0, 45.0)
    ax_gamma.legend(frameon=False, fontsize=8, loc="upper right")

    ax_gamma_zoom.plot(gamma_wavelengths_um, gamma, color="#1f77b4", linewidth=1.9)
    ax_gamma_zoom.plot(gamma_wavelengths_um, gamma_pdf_text, color="#888888", linewidth=1.3, linestyle="--")
    ax_gamma_zoom.axhline(5.0, color="#555555", linewidth=0.8, linestyle=":")
    ax_gamma_zoom.axvspan(*paper_fig2_gamma5_interval, color="#efe6b5", alpha=0.75, label="paper gamma>5")
    ax_gamma_zoom.scatter(*paper_fig2_min, s=28, color="#d62728", zorder=4)
    ax_gamma_zoom.set_title("Fig. 2(b): local view")
    ax_gamma_zoom.set_xlabel("Wavelength (um)")
    ax_gamma_zoom.set_ylabel(r"$\gamma$")
    ax_gamma_zoom.set_xlim(3.75, 4.60)
    ax_gamma_zoom.set_ylim(0.0, 5.2)
    ax_gamma_zoom.legend(frameon=False, fontsize=8, loc="upper left")

    ax_fs.plot(spectrum_wavelengths_um, spectra["fs_alpha"], color="#1f77b4", linewidth=1.6, label=r"$\alpha_p$")
    ax_fs.plot(spectrum_wavelengths_um, spectra["fs_emissivity"], color="#d62728", linewidth=1.6, linestyle="--", label=r"$e_p$")
    ax_fs.set_title(r"Fig. 3(a): FS $\alpha_p$ and $e_p$")
    ax_fs.set_ylabel("Spectrum")
    ax_fs.legend(frameon=False, fontsize=8, loc="upper right")

    ax_fs_eta.plot(spectrum_wavelengths_um, spectra["fs_eta"], color="#2ca02c", linewidth=1.7)
    ax_fs_eta.set_title(r"Fig. 3(b): FS $\eta_p$")

    ax_bs.plot(spectrum_wavelengths_um, spectra["bs_alpha"], color="#1f77b4", linewidth=1.6, label=r"$\alpha_n$")
    ax_bs.plot(spectrum_wavelengths_um, spectra["bs_emissivity"], color="#d62728", linewidth=1.6, linestyle="--", label=r"$e_n$")
    ax_bs.set_title(r"Fig. 3(c): BS $\alpha_n$ and $e_n$")
    ax_bs.set_xlabel("Wavelength (um)")
    ax_bs.set_ylabel("Spectrum")
    ax_bs.legend(frameon=False, fontsize=8, loc="upper right")

    ax_bs_eta.plot(spectrum_wavelengths_um, spectra["bs_eta"], color="#2ca02c", linewidth=1.7)
    ax_bs_eta.set_title(r"Fig. 3(d): BS $\eta_n$")
    ax_bs_eta.set_xlabel("Wavelength (um)")

    for ax in (ax_fs, ax_fs_eta, ax_bs, ax_bs_eta):
        for marker in paper_fig3_markers.values():
            ax.axvline(marker, color="#777777", linewidth=0.7, alpha=0.28)
        ax.set_xlim(3.75, 5.05)
        ax.set_ylim(-0.03, 1.03)

    for ax in axes.flat:
        ax.grid(True, color="#dddddd", linewidth=0.75, alpha=0.75)

    fig.suptitle(
        "Liu et al. 2023 Weyl material and WDMS spectra, RCWA backend",
        fontsize=13,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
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

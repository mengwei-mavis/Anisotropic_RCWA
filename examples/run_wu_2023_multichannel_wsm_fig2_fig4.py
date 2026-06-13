from __future__ import annotations

import shutil
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np


import asyrcwa
from asyrcwa.spectrum import solve_fr


# Wu and Qing, Case Studies in Thermal Engineering 48 (2023) 103161,
# Figs. 2 and 4. Structure from the incident side:
# Air / WSM / spacer / (BA)^n(AB)^n / spacer / WSM / Ag mirror.
period_order_n = 2
n_A = 1.45
epsilon_B = 12.1
h_a_um = 7.3
h_b_um = 3.1
h_w1_um = 0.3
h_s1_um = 1.5
h_w2_um = 0.2
h_s2_um = 4.0
# The paper assumes no far-side transmission through the Ag mirror. Its field
# map shows an optically thick Ag region; 10 um gives the same reflectance as a
# semi-infinite mirror over this band while making the backend transmission
# term vanish numerically.
h_Ag_um = 10.0

theta_fig2_deg = 58.0
fig4_wavelengths_um = (10.014, 10.396)
phi_deg = 0.0
orders = (0, 0)
workers = 20
polarizations = ("TM",)

# The paper sends epsilon_d and related WSM parameters to Zhao et al. Ref. [8].
# These are the same constants used in the project's Zhao WSM reproduction.
WSM_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}

wavelengths_um = np.linspace(9.8, 10.6, 1601)
angles_deg = np.linspace(0.0, 89.0, 891)

paper_fig2_markers = {
    10.014: {"alpha": 0.039, "emissivity": 0.994, "eta": 0.955},
    10.396: {"alpha": 0.070, "emissivity": 0.999, "eta": 0.929},
}
paper_fig4_theta_markers = {
    10.014: (31.22, 58.0),
    10.396: (35.1, 58.0),
}

plot_path = project_root / "images" / "wu_2023_multichannel_wsm_fig2_fig4.png"
article_copy_path = Path(r"D:\文章5") / plot_path.name
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


SPECTRUM_DTYPE = np.dtype(
    [
        ("x", "f8"),
        ("alpha", "f8"),
        ("emissivity", "f8"),
        ("eta", "f8"),
        ("R_plus", "f8"),
        ("R_minus", "f8"),
        ("T_plus", "f8"),
        ("T_minus", "f8"),
    ]
)


def main() -> None:
    print("Reproducing Wu and Qing, CSTE 48 (2023) Figs. 2 and 4.")
    print(
        f"Structure: n={period_order_n}, ha={h_a_um:g} um, hb={h_b_um:g} um, "
        f"hw1={h_w1_um:g} um, hs1={h_s1_um:g} um, "
        f"hw2={h_w2_um:g} um, hs2={h_s2_um:g} um, hAg={h_Ag_um:g} um."
    )
    print(
        "WSM from Ref. [8]/project Zhao constants: "
        f"b={WSM_parameters['node_separation_m_inv']:.3g} 1/m, "
        f"EF={WSM_parameters['fermi_energy_ev']:g} eV."
    )

    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    with asyrcwa.timed_step("solve Fig. 2 wavelength spectrum"):
        fig2 = solve_fig2_spectrum(rcwa)
        summarize_wavelength_spectrum(fig2)

    with asyrcwa.timed_step("solve Fig. 4 angular spectra"):
        fig4 = {
            wavelength_um: solve_angle_spectrum(rcwa, wavelength_um)
            for wavelength_um in fig4_wavelengths_um
        }
        summarize_angle_spectra(fig4)

    with asyrcwa.timed_step("plot combined Fig. 2/Fig. 4 reproduction"):
        plot_combined(fig2, fig4)


def photonic_crystal_layers() -> list[tuple[str, float]]:
    layers: list[tuple[str, float]] = []
    for _ in range(period_order_n):
        layers.extend((("B", h_b_um), ("A", h_a_um)))
    for _ in range(period_order_n):
        layers.extend((("A", h_a_um), ("B", h_b_um)))
    return layers


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(1.0, 1.0),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("A", n_A**2 + 0.0j)
    sim.SetMaterial("B", epsilon_B + 0.0j)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("A")

    sim.AddLayer("WSM_top", h_w1_um, "WSM")
    sim.AddLayer("spacer_top", h_s1_um, "A")
    for index, (material, thickness_um) in enumerate(photonic_crystal_layers()):
        sim.AddLayer(f"pc_{index:02d}_{material}", thickness_um, material)
    sim.AddLayer("spacer_bottom", h_s2_um, "A")
    sim.AddLayer("WSM_bottom", h_w2_um, "WSM")
    sim.AddLayer("Ag_mirror", h_Ag_um, "Ag")
    return sim


def solve_fig2_spectrum(rcwa: object) -> np.ndarray:
    rows = solve_fr(
        rcwa=rcwa,
        build_simulation=build_simulation,
        wavelengths_um=wavelengths_um,
        polarizations=polarizations,
        angles_deg=(+theta_fig2_deg, -theta_fig2_deg),
        phi_deg=phi_deg,
        workers_per_angle=max(1, workers // 2),
    )
    tm = rows[rows["pol"] == "TM"]
    return make_spectrum_table(
        x_values=tm["lambda_um"],
        R_plus=tm["R"],
        R_minus=tm["R_reverse"],
        T_plus=tm["T"],
        T_minus=tm["T_reverse"],
    )


def solve_angle_spectrum(rcwa: object, wavelength_um: float) -> np.ndarray:
    sim = build_simulation(rcwa)
    signed_angles = signed_angle_grid(angles_deg)
    raw = sim.GetSpectrumForAngles(
        [wavelength_um],
        signed_angles,
        polarizations,
        Phi=phi_deg,
        Workers=workers,
    )
    by_angle = {
        round(float(row["theta_deg"]), 10): row
        for row in raw
        if str(row["pol"]) == "TM"
    }

    out = np.empty(len(angles_deg), dtype=SPECTRUM_DTYPE)
    for i, angle in enumerate(angles_deg):
        plus = by_angle[round(float(angle), 10)]
        minus = by_angle[round(float(-angle), 10)]
        alpha = 1.0 - float(plus["R"])
        emissivity = 1.0 - float(minus["R"])
        out[i] = (
            float(angle),
            alpha,
            emissivity,
            abs(alpha - emissivity),
            float(plus["R"]),
            float(minus["R"]),
            float(plus["T"]),
            float(minus["T"]),
        )
    return out


def signed_angle_grid(nonnegative_angles: np.ndarray) -> list[float]:
    values = sorted({round(float(angle), 10) for angle in nonnegative_angles} |
                    {round(float(-angle), 10) for angle in nonnegative_angles})
    return values


def make_spectrum_table(
    *,
    x_values: np.ndarray,
    R_plus: np.ndarray,
    R_minus: np.ndarray,
    T_plus: np.ndarray,
    T_minus: np.ndarray,
) -> np.ndarray:
    out = np.empty(len(x_values), dtype=SPECTRUM_DTYPE)
    alpha = 1.0 - R_plus
    emissivity = 1.0 - R_minus
    out["x"] = x_values
    out["alpha"] = alpha
    out["emissivity"] = emissivity
    out["eta"] = np.abs(alpha - emissivity)
    out["R_plus"] = R_plus
    out["R_minus"] = R_minus
    out["T_plus"] = T_plus
    out["T_minus"] = T_minus
    return out


def summarize_wavelength_spectrum(fig2: np.ndarray) -> None:
    print(
        f"Max far-side transmitted power in Fig. 2 sweep: "
        f"T(+theta)={np.max(fig2['T_plus']):.3e}, "
        f"T(-theta)={np.max(fig2['T_minus']):.3e}."
    )
    for label, key in (
        ("alpha", "alpha"),
        ("emissivity", "emissivity"),
        ("eta", "eta"),
    ):
        peaks = separated_peaks(fig2["x"], fig2[key], min_distance=0.05, count=4)
        text = ", ".join(f"{fig2['x'][i]:.4f} um ({fig2[key][i]:.3f})" for i in peaks)
        print(f"Fig. 2 {label} peaks: {text}")
    for wavelength_um, values in paper_fig2_markers.items():
        i = int(np.argmin(np.abs(fig2["x"] - wavelength_um)))
        print(
            f"At paper marker {wavelength_um:.3f} um: "
            f"alpha={fig2['alpha'][i]:.3f} (paper ~{values['alpha']:.3f}), "
            f"e={fig2['emissivity'][i]:.3f} (paper ~{values['emissivity']:.3f}), "
            f"eta={fig2['eta'][i]:.3f} (paper ~{values['eta']:.3f})."
        )


def summarize_angle_spectra(fig4: dict[float, np.ndarray]) -> None:
    for wavelength_um, spectrum in fig4.items():
        print(f"Fig. 4 lambda={wavelength_um:.3f} um:")
        for label, key in (
            ("alpha", "alpha"),
            ("emissivity", "emissivity"),
            ("eta", "eta"),
        ):
            peaks = separated_peaks(spectrum["x"], spectrum[key], min_distance=4.0, count=4)
            text = ", ".join(
                f"{spectrum['x'][i]:.2f} deg ({spectrum[key][i]:.3f})" for i in peaks
            )
            print(f"  {label}: {text}")


def separated_peaks(
    x_values: np.ndarray,
    values: np.ndarray,
    *,
    min_distance: float,
    count: int,
) -> list[int]:
    order = np.argsort(values)[::-1]
    peaks: list[int] = []
    for index in order:
        if all(abs(x_values[index] - x_values[peak]) >= min_distance for peak in peaks):
            peaks.append(int(index))
        if len(peaks) >= count:
            break
    return peaks


def plot_combined(fig2: np.ndarray, fig4: dict[float, np.ndarray]) -> None:
    fig = plt.figure(figsize=(11.4, 8.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, height_ratios=(1.0, 1.0))
    ax2 = fig.add_subplot(grid[0, :])
    ax4a = fig.add_subplot(grid[1, 0])
    ax4b = fig.add_subplot(grid[1, 1], sharey=ax4a)

    plot_triplet(ax2, fig2["x"], fig2)
    ax2.set_title(r"Fig. 2: $\theta=58^\circ$")
    ax2.set_xlabel("Wavelength (um)")
    ax2.set_ylabel(r"$\alpha, e, \eta$")
    ax2.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
    for wavelength_um, values in paper_fig2_markers.items():
        ax2.axvline(wavelength_um, color="#666666", linewidth=0.7, alpha=0.35)
        ax2.annotate(
            f"{wavelength_um:.3f} um",
            xy=(wavelength_um, values["emissivity"]),
            xytext=(6, -26),
            textcoords="offset points",
            fontsize=8,
            arrowprops={"arrowstyle": "-", "linewidth": 0.7, "color": "#555555"},
        )

    for ax, wavelength_um in zip((ax4a, ax4b), fig4_wavelengths_um):
        spectrum = fig4[wavelength_um]
        plot_triplet(ax, spectrum["x"], spectrum)
        ax.set_title(fr"Fig. 4: $\lambda={wavelength_um:.3f}\,\mathrm{{um}}$")
        ax.set_xlabel("Incident angle (deg)")
        ax.set_xlim(0.0, 90.0)
        for marker in paper_fig4_theta_markers[wavelength_um]:
            ax.axvline(marker, color="#666666", linewidth=0.7, alpha=0.32)
    ax4a.set_ylabel(r"$\alpha, e, \eta$")

    for ax in (ax2, ax4a, ax4b):
        ax.set_ylim(-0.02, 1.03)
        ax.grid(True, color="#dddddd", linewidth=0.75, alpha=0.75)

    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.98, 0.965), frameon=False)
    fig.suptitle(
        "Wu and Qing 2023 multichannel WSM emitter, project RCWA backend",
        fontsize=13,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=250)
    print(plot_path)
    if article_copy_path.parent.exists():
        shutil.copy2(plot_path, article_copy_path)
        print(article_copy_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def plot_triplet(ax: object, x_values: np.ndarray, spectrum: np.ndarray) -> None:
    ax.plot(x_values, spectrum["alpha"], color="#0047ff", linewidth=1.6, label=r"$\alpha$")
    ax.plot(x_values, spectrum["emissivity"], color="#ff2a1a", linewidth=1.6, label=r"$e$")
    ax.plot(
        x_values,
        spectrum["eta"],
        color="#148a20",
        linewidth=1.7,
        linestyle=":",
        label=r"$\eta$",
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step


# Parameters from Mutlu, Akosman, and Ozbay, "Broadband circular polarizer
# based on high-contrast gratings", Opt. Lett. 37, 2094-2096 (2012).
period_um = 0.380
Si_ridge_width_um = 0.160
SiO2_groove_width_um = 0.220
grating_height_um = 0.550

Si_refractive_index = 3.48
SiO2_refractive_index = 1.47

theta_deg = 0.0
phi_deg = 0.0
orders = (11, 0)
workers = 20

wavelength_points = 251
wavelengths_um = np.linspace(1.0, 3.5, wavelength_points)
design_wavelength_um = 1.55
paper_efficiency_band_um = (1.36, 2.36)

linear_polarizations = ("TE", "TM")
circular_polarizations = ("LCP", "RCP")

plot_path = project_root / "images" / "mutlu_2012_hcg_circular_polarizer_spectrum.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        f"Orders={orders}, workers={workers}, period={period_um:g} um, "
        f"ridge={Si_ridge_width_um:g} um, groove={SiO2_groove_width_um:g} um, "
        f"height={grating_height_um:g} um."
    )

    with timed_step("solve native TE/TM and LCP/RCP power spectra"):
        sim = build_simulation(rcwa)
        linear_power = sim.GetSpectrum(wavelengths_um, linear_polarizations, Workers=workers)
        circular_input_power = sim.GetSpectrum(
            wavelengths_um,
            circular_polarizations,
            Workers=workers,
        )

    with timed_step("solve zero-order complex transmission coefficients"):
        coefficients = solve_zero_order_coefficients(rcwa)
        report_design_point(coefficients, linear_power, circular_input_power)

    with timed_step("plot spectrum"):
        plot_spectrum(coefficients)


def build_simulation(rcwa: object) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("SiO2", SiO2_refractive_index**2 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)

    sim.SetSuperstrate("SiO2")
    sim.SetSubstrate("SiO2")
    sim.AddGratingLayer(
        "Si_HCG",
        grating_height_um,
        "Si",
        "SiO2",
        Si_ridge_width_um / period_um,
        period_um,
        period_um,
    )
    sim.SetExcitationPlanewave((theta_deg, phi_deg))
    return sim


def validate_geometry() -> None:
    if not np.isclose(Si_ridge_width_um + SiO2_groove_width_um, period_um):
        raise ValueError("ridge + groove must equal the period from the paper")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def solve_zero_order_coefficients(rcwa: object) -> dict[str, np.ndarray]:
    sim = build_simulation(rcwa)
    amplitudes = sim.GetZeroOrderAmplitudes(
        wavelengths_um,
        Theta=theta_deg,
        Phi=phi_deg,
        Workers=workers,
    )
    t_te = zero_order_values(amplitudes, "T", "TE", "TE")
    t_tm = zero_order_values(amplitudes, "T", "TM", "TM")
    te_to_tm = zero_order_values(amplitudes, "T", "TM", "TE")
    tm_to_te = zero_order_values(amplitudes, "T", "TE", "TM")

    phase_diff_deg = np.rad2deg(np.unwrap(np.angle(t_tm / t_te)))
    phase_diff_deg = ((phase_diff_deg + 180.0) % 360.0) - 180.0
    phase_diff_deg = np.abs(phase_diff_deg)

    # Paper convention: C+ is RCP and C- is LCP for a 45-degree linear input.
    c_rcp = 0.5 * (t_tm - 1j * t_te)
    c_lcp = 0.5 * (t_tm + 1j * t_te)
    denominator = np.abs(c_rcp) ** 2 + np.abs(c_lcp) ** 2
    conversion_efficiency = np.divide(
        np.abs(c_rcp) ** 2 - np.abs(c_lcp) ** 2,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0.0,
    )

    return {
        "t_te": t_te,
        "t_tm": t_tm,
        "te_to_tm": te_to_tm,
        "tm_to_te": tm_to_te,
        "phase_diff_deg": phase_diff_deg,
        "c_rcp": c_rcp,
        "c_lcp": c_lcp,
        "conversion_efficiency": conversion_efficiency,
    }


def zero_order_values(amplitudes: np.ndarray, block: str, out_pol: str, in_pol: str) -> np.ndarray:
    rows = amplitudes[
        (amplitudes["block"] == block)
        & (amplitudes["out_pol"] == out_pol)
        & (amplitudes["in_pol"] == in_pol)
    ]
    if len(rows) != len(wavelengths_um):
        raise RuntimeError(
            f"expected {len(wavelengths_um)} {block} rows for {in_pol}->{out_pol}, "
            f"got {len(rows)}"
        )
    order = np.argsort(rows["lambda_um"])
    sorted_rows = rows[order]
    if not np.allclose(sorted_rows["lambda_um"], wavelengths_um):
        raise RuntimeError("zero-order amplitude rows are not aligned with wavelengths_um")
    return sorted_rows["value_re"] + 1j * sorted_rows["value_im"]


def report_design_point(
    coefficients: dict[str, np.ndarray],
    linear_power: np.ndarray,
    circular_input_power: np.ndarray,
) -> None:
    idx = int(np.argmin(np.abs(wavelengths_um - design_wavelength_um)))
    wavelength_um = float(wavelengths_um[idx])
    linear_here = linear_power[np.isclose(linear_power["lambda_um"], wavelength_um)]
    circular_here = circular_input_power[
        np.isclose(circular_input_power["lambda_um"], wavelength_um)
    ]
    print(f"Design-point check at lambda={wavelength_um:.4f} um:")
    print(
        f"  |T_TM|={abs(coefficients['t_tm'][idx]):.3f}, "
        f"|T_TE|={abs(coefficients['t_te'][idx]):.3f}, "
        f"phase(TM)-phase(TE)={coefficients['phase_diff_deg'][idx]:.1f} deg"
    )
    print(
        f"  |C_RCP|={abs(coefficients['c_rcp'][idx]):.3f}, "
        f"|C_LCP|={abs(coefficients['c_lcp'][idx]):.3f}, "
        f"Ceff={coefficients['conversion_efficiency'][idx]:.3f}"
    )
    print(
        "  native power rows: "
        + ", ".join(
            f"{str(row['pol'])}:T={float(row['T']):.3f}"
            for row in np.concatenate([linear_here, circular_here])
        )
    )
    print(
        f"  max cross-polarized zero-order amplitude="
        f"{max(np.max(np.abs(coefficients['te_to_tm'])), np.max(np.abs(coefficients['tm_to_te']))):.2e}"
    )


def plot_spectrum(coefficients: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), constrained_layout=True)
    ax_linear, ax_phase, ax_circular, ax_efficiency = axes.ravel()

    ax_linear.plot(wavelengths_um, np.abs(coefficients["t_tm"]), color="#111111", label="TM")
    ax_linear.plot(
        wavelengths_um,
        np.abs(coefficients["t_te"]),
        color="#d62728",
        linestyle="--",
        label="TE",
    )
    ax_linear.axvline(design_wavelength_um, color="#777777", linewidth=0.8, alpha=0.5)
    ax_linear.set_title("Linear zero-order field transmission")
    ax_linear.set_ylabel("|T|")
    ax_linear.set_ylim(0.0, 1.05)
    ax_linear.legend(frameon=False)

    ax_phase.plot(wavelengths_um, coefficients["phase_diff_deg"], color="#1f77b4")
    ax_phase.axhline(90.0, color="#777777", linewidth=0.8, linestyle=":")
    ax_phase.axvline(design_wavelength_um, color="#777777", linewidth=0.8, alpha=0.5)
    ax_phase.set_title("Linear phase retardance")
    ax_phase.set_ylabel("phase(TM) - phase(TE) (deg)")
    ax_phase.set_ylim(0.0, 180.0)

    ax_circular.plot(
        wavelengths_um,
        np.abs(coefficients["c_rcp"]),
        color="#111111",
        label="RCP output",
    )
    ax_circular.plot(
        wavelengths_um,
        np.abs(coefficients["c_lcp"]),
        color="#d62728",
        linestyle="--",
        label="LCP output",
    )
    ax_circular.axvline(design_wavelength_um, color="#777777", linewidth=0.8, alpha=0.5)
    ax_circular.set_title("Circular conversion from 45-degree linear input")
    ax_circular.set_xlabel("Wavelength (um)")
    ax_circular.set_ylabel("|C|")
    ax_circular.set_ylim(0.0, 1.05)
    ax_circular.legend(frameon=False)

    ax_efficiency.plot(
        wavelengths_um,
        coefficients["conversion_efficiency"],
        color="#2ca02c",
        label="RCWA",
    )
    ax_efficiency.axhline(0.9, color="#777777", linewidth=0.8, linestyle=":")
    ax_efficiency.axvspan(
        paper_efficiency_band_um[0],
        paper_efficiency_band_um[1],
        color="#2ca02c",
        alpha=0.12,
        label="paper >0.9 band",
    )
    ax_efficiency.axvline(design_wavelength_um, color="#777777", linewidth=0.8, alpha=0.5)
    ax_efficiency.set_title("Circular conversion efficiency")
    ax_efficiency.set_xlabel("Wavelength (um)")
    ax_efficiency.set_ylabel("Ceff")
    ax_efficiency.set_ylim(0.0, 1.05)
    ax_efficiency.legend(frameon=False)

    for ax in axes.ravel():
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
        ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.8)

    fig.suptitle(
        "Mutlu et al. 2012 Si/SiO2 HCG circular polarizer "
        f"(orders={orders})"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

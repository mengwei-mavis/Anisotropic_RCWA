from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np


FORWARD_REVERSE_DTYPE = np.dtype([
    ("lambda_um", "f8"),
    ("pol", "U4"),
    ("theta_deg", "f8"),
    ("phi_deg", "f8"),
    ("harmonics", "i4"),
    ("R", "f8"),
    ("T", "f8"),
    ("A", "f8"),
    ("R_reverse", "f8"),
    ("T_reverse", "f8"),
    ("emissivity_same_channel", "f8"),
    ("eta", "f8"),
    ("conservation", "f8"),
    ("reverse_conservation", "f8"),
])


def solve_forward_reverse_spectrum(
    *,
    rcwa: object,
    build_simulation: Callable[[object], object],
    wavelengths_um: Sequence[float],
    polarizations: Sequence[str],
    angles_deg: Sequence[float],
    phi_deg: float,
    workers_per_angle: int = 1,
) -> np.ndarray:
    """Solve +theta/-theta spectra and return one paired nonreciprocity table."""
    if len(angles_deg) != 2:
        raise ValueError("angles_deg must contain the forward and reverse angles")
    if not (angles_deg[0] > 0.0 and angles_deg[1] < 0.0):
        raise ValueError("angles_deg must be ordered as (+theta, -theta)")

    sim = build_simulation(rcwa)
    if not hasattr(sim, "GetSpectrumForAngles"):
        raise RuntimeError(
            "rcwa backend must expose Simulation.GetSpectrumForAngles; "
            "legacy Python angle scheduling has been removed"
        )

    workers = max(1, workers_per_angle * len(angles_deg))
    raw = sim.GetSpectrumForAngles(
        wavelengths_um,
        angles_deg,
        polarizations,
        Phi=phi_deg,
        Workers=workers,
    )
    return combine_forward_reverse_spectrum(raw)


def combine_forward_reverse_spectrum(raw: np.ndarray) -> np.ndarray:
    grouped: dict[tuple[float, str], dict[str, np.void]] = {}
    for row in raw:
        key = (round(float(row["lambda_um"]), 12), str(row["pol"]))
        side = "theta_plus" if float(row["theta_deg"]) >= 0.0 else "theta_minus"
        pair = grouped.setdefault(key, {})
        if side in pair:
            raise ValueError(
                f"duplicate {side} spectrum row for lambda={key[0]:.12g} um, pol={key[1]}"
            )
        pair[side] = row

    out = np.empty(len(grouped), dtype=FORWARD_REVERSE_DTYPE)
    for i, ((wavelength_um, polarization), pair) in enumerate(sorted(grouped.items())):
        if "theta_plus" not in pair or "theta_minus" not in pair:
            missing = "theta_plus" if "theta_plus" not in pair else "theta_minus"
            raise ValueError(
                f"missing {missing} spectrum row for lambda={wavelength_um:.12g} um, "
                f"pol={polarization}"
            )
        plus = pair["theta_plus"]
        minus = pair["theta_minus"]
        absorption = float(plus["A"])
        emissivity = float(minus["A"])
        out[i] = (
            float(plus["lambda_um"]),
            polarization,
            float(plus["theta_deg"]),
            float(plus["phi_deg"]),
            int(plus["harmonics"]),
            float(plus["R"]),
            float(plus["T"]),
            absorption,
            float(minus["R"]),
            float(minus["T"]),
            emissivity,
            abs(absorption - emissivity),
            float(plus["conservation"]),
            float(minus["conservation"]),
        )
    return out


def summarize_forward_reverse_spectrum(
    spectrum: np.ndarray,
    polarizations: Sequence[str],
    *,
    include_peak_values: bool = False,
) -> None:
    for polarization in polarizations:
        rows = spectrum[spectrum["pol"] == polarization]
        if len(rows) == 0:
            print(f"{polarization}: no rows")
            continue
        worst = rows[int(np.argmax(rows["eta"]))]
        message = (
            f"{polarization}: max |A-e|={float(worst['eta']):.6f} "
            f"at lambda={float(worst['lambda_um']):.6f} um"
        )
        if include_peak_values:
            message += (
                f"; max A/e="
                f"{float(np.nanmax(rows['A'])):.3f}/"
                f"{float(np.nanmax(rows['emissivity_same_channel'])):.3f}"
            )
        print(message)


def plot_forward_reverse_axes(
    axes: np.ndarray,
    spectrum: np.ndarray,
    polarizations: Sequence[str],
    *,
    markers: dict[str, Sequence[float]] | None = None,
) -> None:
    colors = {"A": "#1f77b4", "emissivity": "#d62728", "eta": "#2ca02c"}
    marker_map = markers or {}
    for ax, polarization in zip(axes, polarizations):
        rows = spectrum[spectrum["pol"] == polarization]
        ax.plot(rows["lambda_um"], rows["A"], color=colors["A"], linewidth=2.2, label="A(+theta)")
        ax.plot(
            rows["lambda_um"],
            rows["emissivity_same_channel"],
            color=colors["emissivity"],
            linewidth=1.9,
            linestyle="--",
            label="e(+theta)=A(-theta)",
        )
        ax.plot(rows["lambda_um"], rows["eta"], color=colors["eta"], linewidth=1.8, linestyle="-.", label="|A-e|")
        for wavelength_um in marker_map.get(polarization, ()):
            ax.axvline(wavelength_um, color="#777777", linewidth=0.8, alpha=0.28)
        ax.set_title(f"{polarization} polarization")
        ax.set_xlabel("Wavelength (um)")
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.8)
    axes[0].set_ylabel("Spectrum")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)


solve_fr = solve_forward_reverse_spectrum
summarize_fr = summarize_forward_reverse_spectrum
plot_fr_axes = plot_forward_reverse_axes

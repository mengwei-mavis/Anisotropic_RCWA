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
    ("A_reverse", "f8"),
    ("emissivity_same_channel", "f8"),
    ("emissivity_reverse_channel", "f8"),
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
    """Solve an ordered forward/reverse angle pair and return one paired table."""
    if len(angles_deg) != 2:
        raise ValueError("angles_deg must contain the forward and reverse angles")
    forward_angle_deg = float(angles_deg[0])
    reverse_angle_deg = float(angles_deg[1])
    if (
        forward_angle_deg * reverse_angle_deg >= 0.0
        or not np.isclose(
            abs(forward_angle_deg),
            abs(reverse_angle_deg),
            rtol=0.0,
            atol=1e-12,
        )
    ):
        raise ValueError(
            "angles_deg must be an ordered pair of nonzero opposite angles"
        )

    sim = build_simulation(rcwa)
    if not hasattr(sim, "GetSpectrumAndDirectionalThermalChannelsForAngles"):
        raise RuntimeError(
            "rcwa backend must expose the combined exact spectrum/thermal API"
        )

    workers = max(1, workers_per_angle * len(angles_deg))
    raw, thermal_channels = (
        sim.GetSpectrumAndDirectionalThermalChannelsForAngles(
        wavelengths_um,
        angles_deg,
        polarizations,
        Phi=phi_deg,
        Workers=workers,
        )
    )
    forward_channels = thermal_channels[np.isclose(
        thermal_channels["theta_deg"],
        forward_angle_deg,
        rtol=0.0,
        atol=1e-10,
    )]
    reverse_channels = thermal_channels[np.isclose(
        thermal_channels["theta_deg"],
        reverse_angle_deg,
        rtol=0.0,
        atol=1e-10,
    )]
    return combine_forward_reverse_spectrum(
        raw,
        forward_channels,
        reverse_channels,
        forward_angle_deg=forward_angle_deg,
        reverse_angle_deg=reverse_angle_deg,
    )


def combine_forward_reverse_spectrum(
    raw: np.ndarray,
    forward_channels: np.ndarray,
    reverse_channels: np.ndarray,
    *,
    forward_angle_deg: float,
    reverse_angle_deg: float,
) -> np.ndarray:
    def channel_map(rows: np.ndarray, side: str) -> dict[tuple[float, str], np.void]:
        mapped: dict[tuple[float, str], np.void] = {}
        for row in rows:
            key = (round(float(row["lambda_um"]), 12), str(row["pol"]))
            if key in mapped:
                raise ValueError(
                    f"duplicate {side} thermal-channel row for "
                    f"lambda={key[0]:.12g} um, pol={key[1]}"
                )
            mapped[key] = row
        return mapped

    absorption_by_channel = channel_map(forward_channels, "forward")
    emissivity_by_channel = channel_map(reverse_channels, "reverse")

    def radiative_transmission(
        channel_row: np.void,
        spectrum_row: np.void,
        side: str,
    ) -> float:
        value = (
            float(channel_row["incident_scattering"])
            - float(spectrum_row["R"])
        )
        if value < -1e-6:
            raise ValueError(
                f"{side} radiative transmission is negative ({value:.6g}); "
                "thermal-channel and spectrum power normalizations disagree"
            )
        return max(0.0, value)

    def angle_side(angle_deg: float) -> str:
        if np.isclose(angle_deg, forward_angle_deg, rtol=0.0, atol=1e-10):
            return "forward"
        if np.isclose(angle_deg, reverse_angle_deg, rtol=0.0, atol=1e-10):
            return "reverse"
        raise ValueError(
            f"unexpected spectrum angle {angle_deg:.12g} deg; expected "
            f"{forward_angle_deg:.12g} or {reverse_angle_deg:.12g} deg"
        )

    grouped: dict[tuple[float, str], dict[str, np.void]] = {}
    for row in raw:
        key = (round(float(row["lambda_um"]), 12), str(row["pol"]))
        side = angle_side(float(row["theta_deg"]))
        pair = grouped.setdefault(key, {})
        if side in pair:
            raise ValueError(
                f"duplicate {side} spectrum row for lambda={key[0]:.12g} um, pol={key[1]}"
            )
        pair[side] = row

    out = np.empty(len(grouped), dtype=FORWARD_REVERSE_DTYPE)
    for i, ((wavelength_um, polarization), pair) in enumerate(sorted(grouped.items())):
        if "forward" not in pair or "reverse" not in pair:
            missing = "forward" if "forward" not in pair else "reverse"
            raise ValueError(
                f"missing {missing} spectrum row for lambda={wavelength_um:.12g} um, "
                f"pol={polarization}"
            )
        forward = pair["forward"]
        reverse = pair["reverse"]
        channel_key = (wavelength_um, polarization)
        absorption_row = absorption_by_channel.get(channel_key)
        emissivity_row = emissivity_by_channel.get(channel_key)
        if absorption_row is None or emissivity_row is None:
            raise ValueError(
                f"missing directional thermal-channel row for "
                f"lambda={wavelength_um:.12g} um, "
                f"pol={polarization}"
            )
        absorption = float(absorption_row["absorptivity"])
        emissivity = float(emissivity_row["emissivity"])
        transmission = radiative_transmission(
            absorption_row,
            forward,
            "forward",
        )
        reverse_absorption = float(emissivity_row["absorptivity"])
        reverse_emissivity = float(absorption_row["emissivity"])
        reverse_transmission = radiative_transmission(
            emissivity_row,
            reverse,
            "reverse",
        )
        out[i] = (
            float(forward["lambda_um"]),
            polarization,
            float(forward["theta_deg"]),
            float(forward["phi_deg"]),
            int(forward["harmonics"]),
            float(forward["R"]),
            transmission,
            absorption,
            float(reverse["R"]),
            reverse_transmission,
            reverse_absorption,
            emissivity,
            reverse_emissivity,
            abs(absorption - emissivity),
            float(forward["R"]) + transmission + absorption,
            float(reverse["R"]) + reverse_transmission + reverse_absorption,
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
            label="e(+theta), scattering-row deficit",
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

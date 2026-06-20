from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np
from matplotlib import patches


import asyrcwa


# Parameters from Lao et al., "Synergistic guided-mode resonance and
# magneto-optical effect for tunable emitters with sustained TE
# nonreciprocity", International Journal of Heat and Mass Transfer 267
# (2026) 128918. Target spectrum: Fig. 2.
#
# Solver coordinates follow the paper axes: finite layers stack along z, the
# periodic square-ring array lies in x-y, and the magnetic field is along y.
# The paper structure is:
#   Air superstrate
#   continuous monolayer graphene sheet, effective thickness hg
#   Si layer h1 with a square-ring air groove; central Si width w1, groove width w2
#   magneto-optical InAs layer h2
#   Al reflector h3
#   Air backing
period_um = 5.04
central_si_width_um = 2.94
square_ring_groove_width_um = 0.49
outer_groove_width_um = central_si_width_um + 2.0 * square_ring_groove_width_um
Si_patterned_height_um = 4.8
InAs_height_um = 2.2
Al_reflector_height_um = 0.5
graphene_height_um = 0.00034
graphene_thickness_nm = graphene_height_um * 1000.0

theta_deg = 36.0
phi_deg = 0.0
paper_polarization = "TE"
magnetic_field_backend_sign = -1.0

Si_refractive_index = 3.48
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 0.5
graphene_model = "GrapheneKubo"
Al_Drude_parameters = {
    "eps_inf": 1.0,
    "plasma_frequency_rad_s": 2.24e16,
    "damping_rate_rad_s": 1.24e14,
}
InAs_base_parameters = {
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.8e17,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
}

orders = (5, 5)
sample_count = 129
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)

wavelength_points = 501
wavelengths_um = np.linspace(13.0, 13.8, wavelength_points)

plot_path = project_root / "images" / "lao_2026_graphene_si_square_ring_inas_al_fig2.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class SpectrumCase:
    panel: str
    paper_magnetic_field_t: float
    graphene_fermi_ev: float
    targets: tuple[tuple[str, str, float, float, float], ...]

    @property
    def backend_magnetic_field_t(self) -> float:
        return magnetic_field_backend_sign * self.paper_magnetic_field_t


cases = (
    SpectrumCase(
        panel="a",
        paper_magnetic_field_t=4.0,
        graphene_fermi_ev=1.0,
        targets=(
            ("emissivity peak", "emissivity", 13.452, 0.99, 0.98),
            ("absorptivity peak", "absorptivity", 13.587, 0.98, 0.93),
        ),
    ),
    SpectrumCase(
        panel="b",
        paper_magnetic_field_t=0.8,
        graphene_fermi_ev=0.1,
        targets=(
            ("emissivity peak", "emissivity", 13.560, 0.98, 0.86),
            ("absorptivity peak", "absorptivity", 13.589, 0.97, 0.79),
        ),
    ),
)

reference_search_half_width_um = 0.030
reference_markers_um = {
    "a": (13.452, 13.587),
    "b": (13.560, 13.589),
}


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Lao 2026 graphene/Si square-ring/InAs/Al Fig. 2 reproduction: "
        f"orders={orders}, sample={sample_count}, workers={workers}, "
        f"theta=+/-{theta_deg:g} deg, phi={phi_deg:g} deg, "
        f"d={period_um:g} um, w1={central_si_width_um:g} um, "
        f"w2={square_ring_groove_width_um:g} um."
    )

    solved: dict[SpectrumCase, np.ndarray] = {}
    for case in cases:
        print(
            f"Solving Fig. 2({case.panel}): paper B={case.paper_magnetic_field_t:g} T, "
            f"backend B={case.backend_magnetic_field_t:g} T, "
            f"Ef={case.graphene_fermi_ev:g} eV."
        )
        raw = solve_raw_spectrum(rcwa, case)
        spectrum = combine_forward_reverse(raw)
        report_reference_points(case, spectrum)
        report_peak_summary(case, spectrum)
        solved[case] = spectrum

    plot_figure(solved)


def graphene_parameters(case: SpectrumCase) -> dict[str, float]:
    return {
        "fermi_energy_ev": case.graphene_fermi_ev,
        "temperature_k": graphene_temperature_k,
        "tau_ps": graphene_relaxation_time_ps,
        "thickness_um": graphene_height_um,
    }


def inas_parameters(case: SpectrumCase) -> dict[str, float]:
    parameters = dict(InAs_base_parameters)
    parameters["magnetic_field_t"] = case.backend_magnetic_field_t
    return parameters


def build_simulation(rcwa: object, case: SpectrumCase) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)
    sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters(case))
    sim.SetMaterialModel("InAs", "InAsMagneto", inas_parameters(case))
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    sim.AddLayer("Graphene_sheet", graphene_height_um, "Graphene")
    sim.AddLayer("Si_square_ring_groove", Si_patterned_height_um, "Si")
    sim.SetRegionRectangle(
        "Si_square_ring_groove",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * outer_groove_width_um, 0.5 * outer_groove_width_um),
    )
    sim.SetRegionRectangle(
        "Si_square_ring_groove",
        "Si",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * central_si_width_um, 0.5 * central_si_width_um),
    )
    sim.SetLayerSampleGrid("Si_square_ring_groove", sample_count, sample_count)
    sim.AddLayer("InAs_magneto_optical", InAs_height_um, "InAs")
    sim.AddLayer("Al_reflector", Al_reflector_height_um, "Al")
    return sim


def solve_raw_spectrum(rcwa: object, case: SpectrumCase) -> np.ndarray:
    sim = build_simulation(rcwa, case)
    return sim.GetSpectrumForAngles(
        wavelengths_um,
        spectrum_angles_deg,
        [paper_polarization],
        Phi=phi_deg,
        Workers=workers,
    )


paired_dtype = np.dtype([
    ("lambda_um", "f8"),
    ("theta_deg", "f8"),
    ("pol", "U4"),
    ("R_plus", "f8"),
    ("R_minus", "f8"),
    ("absorptivity", "f8"),
    ("emissivity", "f8"),
    ("eta", "f8"),
    ("conservation_plus", "f8"),
    ("conservation_minus", "f8"),
])


def combine_forward_reverse(raw: np.ndarray) -> np.ndarray:
    grouped: dict[float, dict[str, np.void]] = {}
    for row in raw:
        key = round(float(row["lambda_um"]), 12)
        side = "plus" if float(row["theta_deg"]) >= 0.0 else "minus"
        grouped.setdefault(key, {})[side] = row

    out = np.empty(len(grouped), dtype=paired_dtype)
    for index, wavelength_um in enumerate(sorted(grouped)):
        pair = grouped[wavelength_um]
        if "plus" not in pair or "minus" not in pair:
            raise RuntimeError(f"missing +/- theta rows at lambda={wavelength_um:g} um")
        plus = pair["plus"]
        minus = pair["minus"]
        absorption = float(plus["A"])
        emission = float(minus["A"])
        out[index] = (
            float(plus["lambda_um"]),
            float(plus["theta_deg"]),
            str(plus["pol"]),
            float(plus["R"]),
            float(minus["R"]),
            absorption,
            emission,
            abs(absorption - emission),
            float(plus["conservation"]),
            float(minus["conservation"]),
        )
    return out


def validate_geometry() -> None:
    if not 0.0 < central_si_width_um < outer_groove_width_um < period_um:
        raise ValueError("geometry must satisfy 0 < w1 < w1 + 2*w2 < d")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")
    if sample_count < 4 * max(orders) + 1:
        raise ValueError("sample_count is too small for the retained harmonic orders")


def report_reference_points(case: SpectrumCase, spectrum: np.ndarray) -> None:
    print(f"Fig. 2({case.panel}) reference-point check:")
    for label, field, wavelength_um, paper_value, paper_eta in case.targets:
        idx = int(np.argmin(np.abs(spectrum["lambda_um"] - wavelength_um)))
        row = spectrum[idx]
        window = spectrum[
            np.abs(spectrum["lambda_um"] - wavelength_um) <= reference_search_half_width_um
        ]
        peak = window[int(np.argmax(window[field]))] if len(window) else row
        print(
            f"  {label}: {field}({wavelength_um:.3f} um)="
            f"{float(row[field]):.4f}; eta={float(row['eta']):.4f}; "
            f"paper {field}={paper_value:.4f}, paper eta={paper_eta:.4f}"
        )
        print(
            f"    local {field} peak: lambda={float(peak['lambda_um']):.4f} um, "
            f"alpha={float(peak['absorptivity']):.4f}, "
            f"e={float(peak['emissivity']):.4f}, eta={float(peak['eta']):.4f}"
        )


def report_peak_summary(case: SpectrumCase, spectrum: np.ndarray) -> None:
    print(f"Calculated local peaks for Fig. 2({case.panel}):")
    for field, label in (
        ("absorptivity", "absorptivity"),
        ("emissivity", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        peaks = top_local_peak_indices(spectrum[field], count=4)
        text = ", ".join(
            f"{float(spectrum['lambda_um'][idx]):.4f} um ({float(spectrum[field][idx]):.3f})"
            for idx in peaks
        )
        print(f"  TE {label}: {text}")


def top_local_peak_indices(values: np.ndarray, *, count: int) -> list[int]:
    candidates = [
        index
        for index in range(1, len(values) - 1)
        if values[index] > values[index - 1] and values[index] > values[index + 1]
    ]
    if len(candidates) < count:
        candidates = list(np.argsort(values)[::-1])
    return sorted(candidates, key=lambda index: float(values[index]), reverse=True)[:count]


def plot_figure(solved: dict[SpectrumCase, np.ndarray]) -> None:
    fig = plt.figure(figsize=(13.0, 7.2), constrained_layout=True)
    gridspec = fig.add_gridspec(2, 2, height_ratios=(0.70, 1.0))
    structure_ax = fig.add_subplot(gridspec[0, :])
    axes = [fig.add_subplot(gridspec[1, i]) for i in range(2)]
    draw_structure(structure_ax)

    for ax, case in zip(axes, cases):
        spectrum = solved[case]
        ax.plot(
            spectrum["lambda_um"],
            spectrum["absorptivity"],
            color="#d62728",
            linewidth=2.0,
            label=r"$\alpha$",
        )
        ax.plot(
            spectrum["lambda_um"],
            spectrum["emissivity"],
            color="#5dade2",
            linewidth=2.0,
            label=r"$e$",
        )
        ax.plot(
            spectrum["lambda_um"],
            spectrum["eta"],
            color="#111111",
            linewidth=1.7,
            linestyle="--",
            label=r"$\eta$",
        )
        for marker in reference_markers_um[case.panel]:
            ax.axvline(marker, color="#777777", linewidth=0.8, alpha=0.28)
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("Wavelength (um)")
        ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.8)
        ax.set_title(
            f"Fig. 2({case.panel}): B={case.paper_magnetic_field_t:g} T, "
            f"Ef={case.graphene_fermi_ev:g} eV"
        )
        ax.legend(frameon=False, loc="upper right")
    axes[0].set_ylabel("Intensity")
    fig.suptitle("Lao et al. 2026 graphene/Si square-ring/InAs/Al TE spectra")
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=240)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def draw_structure(ax: plt.Axes) -> None:
    ax.set_aspect("equal")
    total_height = graphene_height_um + Si_patterned_height_um + InAs_height_um + Al_reflector_height_um
    x0 = -0.5 * period_um
    layer_width = period_um
    z = 0.0
    ax.add_patch(patches.Rectangle((x0, z), layer_width, Al_reflector_height_um, color="#f28c28"))
    ax.text(0.0, z + 0.5 * Al_reflector_height_um, "Al", ha="center", va="center", fontsize=9)
    z += Al_reflector_height_um
    ax.add_patch(patches.Rectangle((x0, z), layer_width, InAs_height_um, color="#2f80d1"))
    ax.text(0.0, z + 0.5 * InAs_height_um, "InAs", ha="center", va="center", fontsize=9, color="white")
    z += InAs_height_um
    ax.add_patch(patches.Rectangle((x0, z), layer_width, Si_patterned_height_um, color="#f4c542"))
    groove_z = z + 0.5 * Si_patterned_height_um
    ax.add_patch(
        patches.Rectangle(
            (-0.5 * outer_groove_width_um, groove_z - 0.18),
            outer_groove_width_um,
            0.36,
            fill=False,
            edgecolor="#333333",
            linewidth=1.4,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (-0.5 * central_si_width_um, groove_z - 0.12),
            central_si_width_um,
            0.24,
            color="#f4c542",
            ec="#333333",
            linewidth=1.1,
        )
    )
    ax.text(0.0, z + 0.70 * Si_patterned_height_um, "Si square-ring groove", ha="center", va="center", fontsize=9)
    z += Si_patterned_height_um
    ax.add_patch(patches.Rectangle((x0, z), layer_width, 0.055, color="#555555"))
    ax.text(0.0, z + 0.23, "graphene sheet", ha="center", va="bottom", fontsize=9)
    ax.annotate(
        "incident TE, theta=36 deg",
        xy=(0.55 * period_um, z + 0.25),
        xytext=(0.95 * period_um, z + 1.0),
        arrowprops={"arrowstyle": "->", "linewidth": 1.0},
        fontsize=9,
        ha="left",
    )
    ax.annotate(
        "B along y",
        xy=(-0.40 * period_um, Al_reflector_height_um + 0.5 * InAs_height_um),
        xytext=(-0.95 * period_um, Al_reflector_height_um + 0.9 * InAs_height_um),
        arrowprops={"arrowstyle": "->", "linewidth": 1.0, "color": "#1f4aff"},
        fontsize=9,
        color="#1f4aff",
        ha="right",
    )
    ax.set_xlim(-1.15 * period_um, 1.35 * period_um)
    ax.set_ylim(-0.15, total_height + 1.25)
    ax.axis("off")
    ax.set_title("Fig. 1 structure reproduced in the RCWA model", fontsize=10)


if __name__ == "__main__":
    main()

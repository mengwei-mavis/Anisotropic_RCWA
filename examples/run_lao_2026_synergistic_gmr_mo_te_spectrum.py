from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np


import asyrcwa
from asyrcwa.spectrum import (
    solve_fr,
    summarize_fr,
)


# Parameters from Lao et al., "Synergistic guided-mode resonance and
# magneto-optical effect for tunable emitters with sustained TE
# nonreciprocity", Int. J. Heat Mass Transfer 267 (2026) 128918.
#
# Target spectrum: Fig. 2, TE polarization, theta = 36 deg, phi = 0 deg.
# Solver-space convention for this reproduction: Air is the incident
# superstrate at z < 0. Finite layers start at z = 0 and are stacked in
# AddLayer order toward +z; the substrate begins after the Al reflector.
# The paper applies B along +y and uses eps_xz = -eps_zx = +i... .
# This backend's InAsMagneto positive-B tensor has the opposite xz sign, so
# paper B is mapped to backend B by magnetic_field_backend_sign = -1.
#
# Symbolic structure for this no-graphene diagnostic run:
#
# Top view, one period:
#   +-------------------------- d --------------------------+
#   |                         Si                            |
#   |        +----------- square-ring air groove --------+   |
#   |        |          +------ Si center w1 ------+      |   |
#   |        |          |                          |      |   |
#   |        |          +--------------------------+      |   |
#   |        +------------------ groove w2 ----------------+   |
#   +-------------------------------------------------------+
#
# x-z stack:
#   Air superstrate
#   Si layer h1 with square-ring air groove
#   InAs h2
#   Al reflector h3
#   Air backing
period_um = 5.04
ring_groove_width_um = 0.49
central_si_width_um = 2.94
outer_groove_width_um = central_si_width_um + 2.0 * ring_groove_width_um
Si_height_um = 4.8
InAs_height_um = 2.2
Al_height_um = 0.5
graphene_thickness_um = 0.00034
graphene_thickness_nm = graphene_thickness_um * 1000.0
include_graphene_layer = False

Si_refractive_index = 3.48
magnetic_field_backend_sign = -1.0
graphene_model = "GrapheneKubo"
graphene_temperature_k = 300.0
graphene_relaxation_time_ps = 0.5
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

theta_deg = 36.0
phi_deg = 0.0
orders = (5, 5)
workers = 20
spectrum_angles_deg = (+theta_deg, -theta_deg)
spectrum_workers_per_angle = max(1, workers // len(spectrum_angles_deg))

wavelength_points = 801
wavelengths_um = np.linspace(13.0, 13.8, wavelength_points)
polarizations = ("TE",)


@dataclass(frozen=True)
class SpectrumCase:
    panel: str
    paper_magnetic_field_t: float
    graphene_fermi_ev: float
    target_points: tuple[tuple[str, str, float, float, float], ...]

    @property
    def backend_magnetic_field_t(self) -> float:
        return magnetic_field_backend_sign * self.paper_magnetic_field_t


cases = (
    SpectrumCase(
        panel="a",
        paper_magnetic_field_t=4.0,
        graphene_fermi_ev=1.0,
        target_points=(
            ("emissivity resonance", "emissivity_same_channel", 13.452, 0.99, 0.98),
            ("absorptivity resonance", "A", 13.587, 0.98, 0.93),
        ),
    ),
    SpectrumCase(
        panel="b",
        paper_magnetic_field_t=0.8,
        graphene_fermi_ev=0.1,
        target_points=(
            ("emissivity resonance", "emissivity_same_channel", 13.560, 0.98, 0.86),
            ("absorptivity resonance", "A", 13.589, 0.97, 0.79),
        ),
    ),
)

spectrum_markers_um = {
    "a": (13.452, 13.587),
    "b": (13.560, 13.589),
}
reference_search_half_width_um = 0.035

spectrum_plot_path = project_root / "images" / "lao_2026_synergistic_gmr_mo_te_no_graphene_spectrum.png"
show_plot = True

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    rcwa = asyrcwa
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"Lao 2026 Fig. 2: orders={orders}, workers={workers}, "
        f"theta=+/-{theta_deg:g} deg, phi={phi_deg:g} deg, "
        f"d={period_um:g} um, w1={central_si_width_um:g} um, "
        f"w2={ring_groove_width_um:g} um."
    )
    print(
        "Stack: Air -> Si layer with square-ring air groove -> InAs -> "
        "Al reflector -> Air backing. Graphene sheet is omitted for this diagnostic run."
    )

    solved: dict[SpectrumCase, np.ndarray] = {}
    with asyrcwa.timed_step("solve Lao 2026 Fig. 2 TE spectra"):
        for case in cases:
            print(
                f"Case ({case.panel}): paper B={case.paper_magnetic_field_t:g} T, "
                f"backend B={case.backend_magnetic_field_t:g} T, "
                f"paper Ef={case.graphene_fermi_ev:g} eV (unused; graphene omitted)."
            )
            spectrum = solve_fr(
                rcwa=rcwa,
                build_simulation=lambda backend, active_case=case: build_simulation(
                    backend,
                    active_case,
                ),
                wavelengths_um=wavelengths_um,
                polarizations=polarizations,
                angles_deg=spectrum_angles_deg,
                phi_deg=phi_deg,
                workers_per_angle=spectrum_workers_per_angle,
            )
            summarize_fr(spectrum, polarizations, include_peak_values=True)
            report_reference_points(case, spectrum)
            report_peak_summary(case, spectrum)
            solved[case] = spectrum

    with asyrcwa.timed_step("plot Lao 2026 Fig. 2 spectra"):
        plot_spectra(solved)


def graphene_parameters(case: SpectrumCase) -> dict[str, float]:
    return {
        "fermi_energy_ev": case.graphene_fermi_ev,
        "temperature_k": graphene_temperature_k,
        "tau_ps": graphene_relaxation_time_ps,
        "thickness_nm": graphene_thickness_nm,
    }


def inas_parameters(case: SpectrumCase) -> dict[str, float]:
    out = dict(InAs_base_parameters)
    out["magnetic_field_t"] = case.backend_magnetic_field_t
    return out


def build_simulation(rcwa: object, case: SpectrumCase) -> object:
    validate_geometry()
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Si", Si_refractive_index**2 + 0.0j)
    if include_graphene_layer:
        sim.SetMaterialModel("Graphene", graphene_model, graphene_parameters(case))
    sim.SetMaterialModel("InAs", "InAsMagneto", inas_parameters(case))
    sim.SetMaterialModel("Al", "Drude", Al_Drude_parameters)

    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")

    if include_graphene_layer:
        sim.AddLayer("Graphene_sheet", graphene_thickness_um, "Graphene")
    sim.AddLayer("Si_square_ring_groove", Si_height_um, "Si")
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
    sim.AddLayer("InAs", InAs_height_um, "InAs")
    sim.AddLayer("Al_reflector", Al_height_um, "Al")
    return sim


def validate_geometry() -> None:
    if not 0.0 < central_si_width_um < outer_groove_width_um < period_um:
        raise ValueError("square-ring groove widths must satisfy 0 < w1 < w1+2*w2 < d")
    if wavelength_points < 2:
        raise ValueError("wavelength_points must be at least 2")


def report_reference_points(case: SpectrumCase, spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print(f"Paper checkpoints for case ({case.panel}):")
    for label, field, wavelength_um, paper_value, paper_eta in case.target_points:
        idx = int(np.argmin(np.abs(rows["lambda_um"] - wavelength_um)))
        row = rows[idx]
        window = rows[
            np.abs(rows["lambda_um"] - wavelength_um) <= reference_search_half_width_um
        ]
        peak = window[int(np.argmax(window[field]))] if len(window) else row
        print(
            f"  {label}: {field}({wavelength_um:.3f} um)="
            f"{float(row[field]):.4f}; paper {paper_value:.4f}; "
            f"eta={float(row['eta']):.4f}; paper eta {paper_eta:.4f}"
        )
        print(
            f"    nearest calculated {field} peak in "
            f"+/-{reference_search_half_width_um:.3f} um: "
            f"lambda={float(peak['lambda_um']):.4f} um, "
            f"A={float(peak['A']):.4f}, "
            f"e={float(peak['emissivity_same_channel']):.4f}, "
            f"eta={float(peak['eta']):.4f}"
        )


def report_peak_summary(case: SpectrumCase, spectrum: np.ndarray) -> None:
    rows = spectrum[spectrum["pol"] == "TE"]
    print(f"Calculated local peaks for case ({case.panel}):")
    for field, label in (
        ("A", "absorptivity"),
        ("emissivity_same_channel", "emissivity"),
        ("eta", "nonreciprocity"),
    ):
        peaks = local_peak_indices(rows[field])
        text = ", ".join(
            f"{float(rows['lambda_um'][idx]):.4f} um ({float(rows[field][idx]):.3f})"
            for idx in peaks[:4]
        )
        print(f"  TE {label}: {text}")


def local_peak_indices(values: np.ndarray) -> list[int]:
    peaks = [
        idx
        for idx in range(1, len(values) - 1)
        if values[idx] > values[idx - 1] and values[idx] > values[idx + 1]
    ]
    if not peaks:
        peaks = list(np.argsort(values)[::-1][:4])
    return sorted(peaks, key=lambda idx: values[idx], reverse=True)


def plot_spectra(solved: dict[SpectrumCase, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.8), sharey=True, constrained_layout=True)
    for ax, case in zip(axes, cases):
        rows = solved[case][solved[case]["pol"] == "TE"]
        ax.plot(rows["lambda_um"], rows["A"], color="#e41a1c", linewidth=2.0, label=r"$\alpha$")
        ax.plot(
            rows["lambda_um"],
            rows["emissivity_same_channel"],
            color="#377eb8",
            linewidth=2.0,
            label=r"$e$",
        )
        ax.plot(
            rows["lambda_um"],
            rows["eta"],
            color="#111111",
            linewidth=1.6,
            linestyle="--",
            label=r"$\eta$",
        )
        for marker in spectrum_markers_um[case.panel]:
            ax.axvline(marker, color="#777777", linewidth=0.8, alpha=0.32)
        ax.set_xlim(float(wavelengths_um.min()), float(wavelengths_um.max()))
        ax.set_ylim(-0.03, 1.03)
        ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.75)
        ax.set_xlabel("Wavelength (um)")
        title = f"({case.panel}) B={case.paper_magnetic_field_t:g} T"
        if include_graphene_layer:
            title += f", Ef={case.graphene_fermi_ev:g} eV"
        else:
            title += ", no graphene"
        ax.set_title(title, fontsize=10)
        ax.legend(loc="upper right", frameon=False, fontsize=9)
    axes[0].set_ylabel("Intensity")
    fig.suptitle(
        f"Lao 2026 TE spectra without graphene, theta={theta_deg:g} deg, orders={orders}"
    )
    spectrum_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(spectrum_plot_path, dpi=240)
    print(spectrum_plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()

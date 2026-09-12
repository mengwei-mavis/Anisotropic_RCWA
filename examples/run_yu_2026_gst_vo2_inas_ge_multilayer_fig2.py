"""Reproduce Yu et al. (2026), Figs. 1-2 and Table 2.

The paper studies a laterally uniform GST/(InAs/Ge) multilayer with a
Ge/VO2/Ge phase-change spacer, a (Ge/InAs) multilayer, and an Al back
reflector.  This example evaluates all four GST/VO2 combinations for TE and
TM incidence using the exact uniform-stack route in the local backend.

The GST optical constants are read from the repository's local tables.  The
paper refers to tabulated insulating-VO2 constants but does not print them;
the small constant tensor below is therefore an explicit, replaceable
approximation.  Metallic VO2 and Al use the Drude parameters printed in the
paper.  Replace ``insulating_vo2_tensor`` with a wavelength-dependent tensor
from the cited reference when a quantitative Q-factor match is required.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np

import asyrcwa
from asyrcwa.spectrum import solve_fr


# ---------------------------------------------------------------------------
# Paper geometry and material parameters
# ---------------------------------------------------------------------------

gst_amorphous_path = project_root / "materials" / "GST_A.txt"
gst_crystalline_path = project_root / "materials" / "GST_C.txt"

inas_parameters = {
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.78e17,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
    "magnetic_field_t": 3.0,
}
al_parameters = {
    "eps_inf": 1.0,
    "plasma_frequency_rad_s": 2.24e16,
    "damping_rate_rad_s": 1.24e14,
}

# The backend Drude model uses eps_inf - wp^2/[omega(omega+i*gamma)].
# The paper's Eq. (9) has epsilon_inf multiplying the plasma term, so its
# quoted omega_p is folded into the backend parameter as sqrt(eps_inf)*omega_p.
vo2_paper_eps_inf = 9.0
vo2_paper_plasma_frequency_rad_s = 1.51e15
vo2_parameters_metallic = {
    "eps_inf": 0.0,
    "plasma_frequency_rad_s": (
        np.sqrt(vo2_paper_eps_inf) * vo2_paper_plasma_frequency_rad_s
    ),
    "damping_rate_rad_s": 1.88e15,
}

# Representative LWIR insulating-VO2 tensor.  See the module docstring.
vo2_epsilon_o = 9.0 + 0.10j
vo2_epsilon_e = 9.0 + 0.10j
insulating_vo2_tensor = np.diag(
    (vo2_epsilon_o, vo2_epsilon_o, vo2_epsilon_e)
).astype(complex)

# The paper does not give a dispersive Ge table.  n=4 is the usual mid-IR
# lossless Ge approximation used for this class of photonic-crystal designs.
ge_refractive_index = 4.0

state_materials = {
    "State 1 (aGST-iVO2)": ("amorphous", "insulating"),
    "State 2 (aGST-mVO2)": ("amorphous", "metallic"),
    "State 3 (cGST-iVO2)": ("crystalline", "insulating"),
    "State 4 (cGST-mVO2)": ("crystalline", "metallic"),
}

geometry_by_polarization = {
    "TE": {
        "theta_deg": 62.40,
        "phi_deg": 49.80,
        "N1": 3,
        "N2": 6,
        "h3_um": 1.88,
        "h4_um": 1.26,
        "h7_um": 3.64,
        "h8_um": 19.75,
    },
    "TM": {
        "theta_deg": 62.55,
        "phi_deg": 49.50,
        "N1": 5,
        "N2": 6,
        "h3_um": 8.42,
        "h4_um": 1.58,
        "h7_um": 3.60,
        "h8_um": 19.80,
    },
}

h1_um = 3.00
h2_um = 1.00
h5_um = 0.10
h6_um = 1.12
h_al_um = 0.20

polarizations = ("TE", "TM")
workers_per_angle = 4
wavelengths_um = np.linspace(13.80, 14.60, 801)
angles_by_polarization = {
    polarization: (
        geometry_by_polarization[polarization]["theta_deg"],
        -geometry_by_polarization[polarization]["theta_deg"],
    )
    for polarization in polarizations
}

paper_peak_markers_um = {
    "TE": (14.319, 14.479),
    "TM": (14.131, 14.132),
}

data_path = project_root / "data" / "yu_2026_gst_vo2_inas_ge_multilayer_fig2.csv"
plot_path = project_root / "images" / "yu_2026_gst_vo2_inas_ge_multilayer_fig2.png"
figure_dpi = 240
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def build_simulation(rcwa: object, state: str, polarization: str) -> object:
    """Build the uniform top-to-bottom stack shown in Fig. 1."""

    if state not in state_materials:
        raise ValueError(f"unknown state: {state}")
    if polarization not in geometry_by_polarization:
        raise ValueError(f"unknown polarization: {polarization}")

    gst_phase, vo2_phase = state_materials[state]
    geometry = geometry_by_polarization[polarization]
    simulation = rcwa.New()
    simulation.SetMaterialModel("Air", "Air")
    simulation.SetMaterialNK(
        "GST",
        gst_amorphous_path if gst_phase == "amorphous" else gst_crystalline_path,
    )
    simulation.SetMaterial("Ge", ge_refractive_index**2 + 0.0j)
    simulation.SetMaterialModel("InAs", "InAsMagneto", inas_parameters)
    simulation.SetMaterialModel(
        "VO2",
        "Drude",
        vo2_parameters_metallic,
    )
    # Keep a second material name so the two VO2 states can be selected
    # without mutating the model dictionary between worker processes.
    simulation.SetMaterial("VO2_i", insulating_vo2_tensor)
    simulation.SetMaterialModel("Al", "Drude", al_parameters)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("Air")

    # Top part: GST + (InAs/Ge)^N1.
    simulation.AddLayer("GST", h1_um, "GST")
    for index in range(geometry["N1"]):
        simulation.AddLayer(f"InAs_top_{index + 1}", h2_um, "InAs")
        simulation.AddLayer(
            f"Ge_top_{index + 1}",
            geometry["h3_um"],
            "Ge",
        )

    # Middle phase-change spacer: Ge/VO2/Ge.
    simulation.AddLayer("Ge_middle_top", geometry["h4_um"], "Ge")
    simulation.AddLayer(
        "VO2_middle",
        h5_um,
        "VO2" if vo2_phase == "metallic" else "VO2_i",
    )
    simulation.AddLayer("Ge_middle_bottom", h6_um, "Ge")

    # Bottom part: (Ge/InAs)^N2 + Al back reflector.
    for index in range(geometry["N2"]):
        simulation.AddLayer(
            f"Ge_bottom_{index + 1}",
            geometry["h7_um"],
            "Ge",
        )
        simulation.AddLayer(
            f"InAs_bottom_{index + 1}",
            geometry["h8_um"],
            "InAs",
        )
    simulation.AddLayer("Al_back_reflector", h_al_um, "Al")
    return simulation


def solve_state(state: str, polarization: str) -> np.ndarray:
    geometry = geometry_by_polarization[polarization]
    return solve_fr(
        rcwa=asyrcwa,
        build_simulation=lambda module: build_simulation(
            module,
            state,
            polarization,
        ),
        wavelengths_um=wavelengths_um,
        polarizations=(polarization,),
        angles_deg=angles_by_polarization[polarization],
        phi_deg=geometry["phi_deg"],
        workers_per_angle=workers_per_angle,
    )


def print_summary(spectra: dict[str, dict[str, np.ndarray]]) -> None:
    print("Paper checkpoints (maximum eta):")
    for state in state_materials:
        for polarization in polarizations:
            rows = spectra[state][polarization]
            index = int(np.argmax(rows["eta"]))
            peak = rows[index]
            conservation_error = max(
                float(np.max(np.abs(rows["conservation"] - 1.0))),
                float(np.max(np.abs(rows["reverse_conservation"] - 1.0))),
            )
            max_transmission = max(
                float(np.max(rows["T"])),
                float(np.max(rows["T_reverse"])),
            )
            print(
                f"  {state}, {polarization}: eta={peak['eta']:.6f} "
                f"at {peak['lambda_um']:.5f} um; "
                f"max T={max_transmission:.3e}; "
                f"max |R+T+A-1|={conservation_error:.3e}"
            )


def export_csv(spectra: dict[str, dict[str, np.ndarray]]) -> None:
    columns = [wavelengths_um]
    names = ["wavelength_um"]
    for state in state_materials:
        state_key = state.split(" ")[1].lower()
        for polarization in polarizations:
            rows = spectra[state][polarization]
            prefix = f"{state_key}_{polarization.lower()}"
            for field, name in (
                ("R", "R_forward"),
                ("T", "T_forward"),
                ("A", "A_forward"),
                ("R_reverse", "R_reverse"),
                ("T_reverse", "T_reverse"),
                ("A_reverse", "A_reverse"),
                ("emissivity_same_channel", "emissivity"),
                ("eta", "eta"),
            ):
                columns.append(np.asarray(rows[field], dtype=float))
                names.append(f"{prefix}_{name}")
    data_path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        data_path,
        np.column_stack(columns),
        delimiter=",",
        header=",".join(names),
        comments="",
    )
    print(f"Saved {data_path}.")


def plot_spectra(spectra: dict[str, dict[str, np.ndarray]]) -> None:
    figure, axes = plt.subplots(
        2,
        4,
        figsize=(14.0, 6.5),
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    state_names = tuple(state_materials)
    for row_index, polarization in enumerate(polarizations):
        for column_index, state in enumerate(state_names):
            axis = axes[row_index, column_index]
            rows = spectra[state][polarization]
            axis.plot(
                rows["lambda_um"],
                rows["A"],
                color="#1976d2",
                linewidth=1.4,
                label=r"$\alpha$",
            )
            axis.plot(
                rows["lambda_um"],
                rows["emissivity_same_channel"],
                color="#e53935",
                linestyle="--",
                linewidth=1.4,
                label=r"$e$",
            )
            axis.plot(
                rows["lambda_um"],
                rows["eta"],
                color="#2e9d61",
                linestyle="-.",
                linewidth=1.25,
                label=r"$\eta$",
            )
            for marker in paper_peak_markers_um[polarization]:
                axis.axvline(marker, color="0.55", linewidth=0.6, alpha=0.25)
            axis.set_xlim(13.8, 14.6)
            axis.set_ylim(-0.01, 1.02)
            axis.grid(True, color="#dddddd", linewidth=0.6, alpha=0.75)
            axis.set_title(state, fontsize=9)
            if row_index == len(polarizations) - 1:
                axis.set_xlabel(r"Wavelength $\lambda$ ($\mu$m)")
            if column_index == 0:
                axis.set_ylabel(f"{polarization}\n$\\alpha$, $e$, $\\eta$")
            if row_index == 0 and column_index == 0:
                axis.legend(frameon=False, fontsize=8, loc="upper left")
    figure.suptitle(
        "Yu et al. (2026): GST/VO$_2$-reconfigurable InAs/Ge radiator "
        "(local GST tables)",
        fontsize=13,
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(figure)


def main() -> dict[str, dict[str, np.ndarray]]:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        "Top-to-bottom: GST/[InAs(h2)/Ge(h3)]^N1/"
        "Ge(h4)/VO2(h5)/Ge(h6)/[Ge(h7)/InAs(h8)]^N2/Al"
    )
    spectra: dict[str, dict[str, np.ndarray]] = {
        state: {}
        for state in state_materials
    }
    for state in state_materials:
        for polarization in polarizations:
            with asyrcwa.timed_step(f"solve {state}, {polarization}"):
                spectra[state][polarization] = solve_state(state, polarization)
    print_summary(spectra)
    export_csv(spectra)
    plot_spectra(spectra)
    return spectra


if __name__ == "__main__":
    main()

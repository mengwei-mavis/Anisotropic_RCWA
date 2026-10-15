"""Compare 50-nm IST/VO2/GST caps on the fixed Tian multilayer.

Run: .venv/Scripts/python.exe run_tian_2026_pcm_comparison.py --no-show
Uses run_tian_2026_ist_wsm_moo3_fig3a.py for geometry, IST models and angles.
This is a fixed-geometry substitution study, not an optimization of each PCM.
VO2_I is a scalar Voigt approximation; GST tables have no verified citation
in this repository. VO2 switching does not change the WSM temperature.
Data export: one root CSV per polarization for bare/cIST/mVO2/cGST (A, e, eta).
TM and TE use different azimuths; this is not common-direction polarization independence.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np


ROOT = Path(__file__).resolve().parent
STATES = ("bare", "aIST", "cIST", "iVO2", "mVO2", "aGST", "cGST")
# Fixed phase labels: do not relabel pointwise to force positive modulation.
PAIRS = {"IST": ("aIST", "cIST"), "VO2": ("iVO2", "mVO2"), "GST": ("aGST", "cGST")}
TABLES = {
    "iVO2": ROOT / "materials" / "VO2_I.txt",
    "mVO2": ROOT / "materials" / "VO2_M.txt",
    "aGST": ROOT / "materials" / "GST_A.txt",
    "cGST": ROOT / "materials" / "GST_C.txt",
}
# All materials are compared at these identical manuscript wavelengths.
REFERENCE_WAVELENGTHS = {"TM": (10.37, 10.99), "TE": (10.58,)}


def build_simulation(rcwa, base, state):
    sim = rcwa.new(Lattice=base.lattice_um, Orders=base.orders)
    sim.setMaterial("Air", 1.0)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")
    sim.setMaterialModel("alpha_MoO3", "PhononPolariton", base.MoO3_parameters)
    sim.setMaterialModel("WSM", "WSM", base.WSM_parameters)
    sim.setMaterialModel("Ag", "Drude", base.Ag_parameters)
    if state in ("aIST", "cIST"):
        index = np.sqrt(base.ist_permittivity(state, base.wavelengths_um))
        sim.setMaterial(state, {
            "kind": "tabulated_index", "wavelength_um": base.wavelengths_um,
            "n": index.real, "k": index.imag, "extrapolation": "error",
        })
    elif state in TABLES:
        sim.setMaterialNK(state, TABLES[state], WavelengthUnit="um", Extrapolation="error")
    elif state != "bare":
        raise ValueError(f"Unknown state: {state}")
    if state != "bare":
        sim.addLayer(state, base.h_IST, state)
    sim.addLayer("alpha_MoO3", base.h_MoO3, "alpha_MoO3")
    sim.addLayer("WSM", base.h_WSM, "WSM")
    sim.addLayer("Ag_reflector", base.h_Ag, "Ag")
    return sim


def validate_spectrum(rows, wavelengths):
    np.testing.assert_allclose(rows["lambda_um"], wavelengths, rtol=0, atol=1e-12)
    for field in ("R", "T", "A", "R_reverse", "T_reverse", "A_reverse",
                  "emissivity_same_channel", "emissivity_reverse_channel", "eta"):
        values = rows[field]
        if not np.all(np.isfinite(values)) or np.any(values < -1e-8) or np.any(values > 1 + 1e-8):
            raise ValueError(f"Invalid passive spectrum: {field}")
    for field in ("conservation", "reverse_conservation"):
        np.testing.assert_allclose(rows[field], 1.0, rtol=0, atol=1e-8)


def write_column_data(pol, spectra):
    """Export the four cases in the right-hand comparison panels."""
    if pol not in ("TM", "TE"):
        raise ValueError(f"Unknown polarization: {pol}")
    output_table = ROOT / f"tian_2026_pcm_comparison_{pol}_crystalline.csv"
    states = ("bare", "cIST", "mVO2", "cGST")
    wavelengths = spectra["bare"]["lambda_um"]
    columns = [wavelengths]
    headers = ["wavelength_um"]
    for label, field in (("A", "A"), ("e", "emissivity_same_channel"), ("eta", "eta")):
        for state in states:
            np.testing.assert_array_equal(spectra[state]["lambda_um"], wavelengths)
            headers.append(f"{label}_{state}")
            columns.append(spectra[state][field])
    np.savetxt(output_table, np.column_stack(columns), delimiter=",",
               header=",".join(headers), comments="", fmt="%.17g")
    print(f"Saved column data: {output_table.name}")
    return output_table


def comparison_rows(base, pol, spectra):
    rows = []
    waves = base.wavelengths_um
    bare = spectra["bare"]["eta"]
    for material, (on_state, off_state) in PAIRS.items():
        on, off = spectra[on_state]["eta"], spectra[off_state]["eta"]
        delta = on - off
        selections = [("common_reference", wavelength) for wavelength in REFERENCE_WAVELENGTHS[pol]
                      if waves[0] <= wavelength <= waves[-1]]
        selections += [
            ("material_max_delta", float(waves[np.argmax(delta)])),
            ("material_on_peak", float(waves[np.argmax(on)])),
        ]
        for selection, wavelength in selections:
            eta_on = float(np.interp(wavelength, waves, on))
            eta_off = float(np.interp(wavelength, waves, off))
            rows.append(dict(
                polarization=pol, theta_deg=base.theta_deg,
                phi_deg=base.phi_by_polarization[pol], material=material,
                cap_thickness_um=base.h_IST, selection=selection,
                lambda_um=wavelength, on_state=on_state, off_state=off_state,
                eta_on=eta_on, eta_off=eta_off, delta_eta=eta_on - eta_off,
                eta_bare=float(np.interp(wavelength, waves, bare)),
            ))
    return rows


def draw_comparison(base, pol, spectra, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharex=True, constrained_layout=True)
    waves = base.wavelengths_um
    fields = ("A", "emissivity_same_channel", "eta")
    labels = (r"Absorptivity $\alpha$", r"Emissivity $e$", r"Nonreciprocity $\eta$")
    groups = (("bare", "aIST", "iVO2", "aGST"), ("bare", "cIST", "mVO2", "cGST"))
    colors = ("#333333", "#d95f02", "#1b6ca8", "#238b45")
    styles = (":", "-", "--", "-.")
    for column, states in enumerate(groups):
        for row, (field, label) in enumerate(zip(fields, labels)):
            ax = axes[row, column]
            for state, color, style in zip(states, colors, styles):
                ax.plot(waves, spectra[state][field], color=color, ls=style,
                        lw=1.7, label="No cap" if state == "bare" else state)
            ax.set_ylim(-0.02, 1.02)
            ax.set_ylabel(label)
            ax.grid(alpha=0.2)
            ax.set_xlim(waves[0], waves[-1])
            if row == 0:
                ax.set_title("Amorphous IST/GST; insulating VO2" if column == 0
                             else "Crystalline IST/GST; metallic VO2")
                ax.legend(frameon=False, fontsize=9)
            if row == 2:
                ax.set_xlabel(r"Wavelength ($\mu$m)")
    title = (f"{pol}, theta={base.theta_deg:g} deg, phi={base.phi_by_polarization[pol]:g} deg; "
             f"cap thickness = {base.h_IST * 1000:g} nm")
    fig.suptitle(title, fontsize=13)
    fig.savefig(path, dpi=base.figure_dpi)

    modulation, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    ax.plot(waves, np.zeros_like(waves), color=colors[0], ls=styles[0], label="No cap (unchanged)")
    for (material, (on_state, off_state)), color, style in zip(PAIRS.items(), colors[1:], styles[1:]):
        ax.plot(waves, spectra[on_state]["eta"] - spectra[off_state]["eta"],
                color=color, ls=style, label=f"{material}: {on_state} - {off_state}")
    ax.set(xlim=(waves[0], waves[-1]), ylim=(-1.02, 1.02),
           xlabel=r"Wavelength ($\mu$m)", ylabel=r"$\Delta\eta=\eta_{on}-\eta_{off}$", title=title)
    ax.grid(alpha=0.2)
    ax.legend(frameon=False, fontsize=9)
    modulation.savefig(ROOT / f"tian_2026_pcm_modulation_{pol}.png", dpi=base.figure_dpi)
    return fig, modulation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-show", action="store_true", help="Save plots without opening windows")
    parser.add_argument("--polarization", choices=("both", "TM", "TE"), default="both")
    args = parser.parse_args()
    if args.no_show:
        matplotlib.use("Agg")
    # Import after selecting the plotting backend; importing does not run main().
    import run_tian_2026_ist_wsm_moo3_fig3a as base
    import sRCWA
    import matplotlib.pyplot as plt

    pols = ("TM", "TE") if args.polarization == "both" else (args.polarization,)
    summary = []
    all_spectra = {}
    for pol in pols:
        spectra = {}
        for state in STATES:
            print(f"Solving {pol}: {state}", flush=True)
            rows = sRCWA.solveFr(
                rcwa=sRCWA, build_simulation=lambda module, state=state: build_simulation(module, base, state),
                wavelengths_um=base.wavelengths_um, polarizations=(pol,),
                angles_deg=base.angles_deg, phi_deg=base.phi_by_polarization[pol],
                workers_per_angle=base.workers_per_angle,
            )
            validate_spectrum(rows, base.wavelengths_um)
            spectra[state] = rows
        write_column_data(pol, spectra)
        summary.extend(comparison_rows(base, pol, spectra))
        figures = draw_comparison(base, pol, spectra, ROOT / f"tian_2026_pcm_comparison_{pol}.png")
        if args.no_show:
            for fig in figures:
                plt.close(fig)
        all_spectra[pol] = spectra
    print("\nCommon-wavelength comparison (fixed nominal on/off labels):")
    for row in summary:
        if row["selection"] == "common_reference":
            print(f"{row['polarization']} {row['lambda_um']:.3f} um {row['material']:3s}: "
                  f"eta_on={row['eta_on']:.6f}, eta_off={row['eta_off']:.6f}, "
                  f"delta={row['delta_eta']:.6f}, bare={row['eta_bare']:.6f}")
    print(f"Saved PNG figures to {ROOT}")
    if not args.no_show:
        plt.show()
    return all_spectra, summary


if __name__ == "__main__":
    main()

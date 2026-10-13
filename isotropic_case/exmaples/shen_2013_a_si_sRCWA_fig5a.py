"""Compute Shen et al. Fig. 5(a) with the existing sRCWA project."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import sRCWA


material_path = sRCWA.configPath("rcwa_materials_dir") / "a-Si_Shen2013_digitized.txt"
default_output = sRCWA.configPath("rcwa_isotropic_images_dir") / "shen_2013_a_si_sRCWA_fig5a.png"

period_um = 1.0
active_thickness_um = 2.0
grating_height_um = 0.480
grating_slices = 8


def a_si_index(wavelength_um: float) -> complex:
    table = np.loadtxt(material_path)
    n = np.interp(wavelength_um, table[:, 0], table[:, 1])
    k = np.interp(wavelength_um, table[:, 0], table[:, 2])
    return complex(n, k)


def sio2_index(wavelength_um: float) -> complex:
    n = 1.491 + 0.00686 / wavelength_um**2 - 0.0007648 / wavelength_um**4
    return complex(n, 0.0)


def tio2_index(wavelength_um: float) -> complex:
    n_squared = 5.913 + 0.2441 * wavelength_um**2 / (wavelength_um**2 - 0.0803)
    return complex(np.sqrt(n_squared), 0.0)


def epsilon(index: complex) -> complex:
    return index * index


def build_simulation(
    wavelength_um: float,
    ar_coating: bool,
    back_reflector: bool,
    harmonic_order: int,
) -> object:
    simulation = sRCWA.new(
        Lattice=period_um,
        Orders=(harmonic_order, 0),
    )
    simulation.setMaterial("Air", 1.0 + 0.0j)
    simulation.setMaterial("a-Si", epsilon(a_si_index(wavelength_um)))
    simulation.setMaterial("Si", epsilon(3.5 + 0.0j))
    simulation.setSuperstrate("Air")
    simulation.setSubstrate("Air")
    simulation.setExcitationPlanewave(
        (0.0, 0.0),
        sAmplitude=0.0 + 0.0j,
        pAmplitude=1.0 + 0.0j,
    )

    if ar_coating:
        simulation.setMaterial("SiO2", epsilon(sio2_index(wavelength_um)))
        simulation.setMaterial("ITO", epsilon(1.9 + 0.0j))
        simulation.setMaterial("TiO2", epsilon(tio2_index(wavelength_um)))
        simulation.addLayer("SiO2-front", 0.120, "SiO2")
        simulation.addLayer("ITO-front", 0.080, "ITO")
        simulation.addLayer("TiO2-front", 0.050, "TiO2")
        simulation.addLayer("Si-front", 0.020, "Si")

    simulation.addLayer("a-Si-active", active_thickness_um, "a-Si")

    if back_reflector:
        for slice_index in range(grating_slices):
            layer_name = f"triangular-grating-{slice_index}"
            simulation.addLayer(layer_name, grating_height_um / grating_slices, "a-Si")
            ridge_width = (slice_index + 0.5) / grating_slices * period_um
            simulation.setRegionRectangle(
                layer_name,
                "Si",
                (0.0, 0.0),
                0.0,
                (0.5 * ridge_width, 0.5 * period_um),
            )
        simulation.setMaterial("SiO2", epsilon(sio2_index(wavelength_um)))
        for pair_index in range(5):
            simulation.addLayer(f"Si-back-{pair_index}", 0.050, "Si")
            simulation.addLayer(f"SiO2-back-{pair_index}", 0.112, "SiO2")

    return simulation


def solve_absorptance(
    wavelength_um: float,
    ar_coating: bool,
    back_reflector: bool,
    harmonic_order: int,
) -> float:
    simulation = build_simulation(
        wavelength_um,
        ar_coating,
        back_reflector,
        harmonic_order,
    )
    row = simulation.spectrum(
        np.asarray([wavelength_um]),
        ("TM",),
        Workers=1,
    )[0]
    absorptance = float(row["A"])
    if not np.isfinite(absorptance):
        raise RuntimeError(f"non-finite absorptance at {wavelength_um:g} um")
    return absorptance


def calculate_fig5a(wavelengths_um: np.ndarray, harmonic_order: int) -> dict[str, np.ndarray]:
    cases = {
        "Optimization": (True, True),
        "No reflector": (True, False),
        "No AR coating and reflector": (False, False),
    }
    spectra = {name: [] for name in cases}
    for wavelength_um in wavelengths_um:
        for name, (ar_coating, back_reflector) in cases.items():
            spectra[name].append(
                solve_absorptance(
                    float(wavelength_um),
                    ar_coating,
                    back_reflector,
                    harmonic_order,
                )
            )
    return {name: np.asarray(values) for name, values in spectra.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", type=int, default=501)
    parser.add_argument("--orders", type=int, default=7)
    parser.add_argument("--output", type=Path, default=default_output)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.points < 2 or args.orders < 0:
        raise ValueError("--points must be at least 2 and --orders must be non-negative")

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wavelengths_um = np.linspace(0.30, 0.85, args.points)
    spectra = calculate_fig5a(wavelengths_um, args.orders)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    figure, axis = plt.subplots(figsize=(6.0, 4.2), constrained_layout=True)
    styles = {
        "Optimization": "g-",
        "No reflector": "r--",
        "No AR coating and reflector": "b-",
    }
    for name, values in spectra.items():
        axis.plot(wavelengths_um, values, styles[name], linewidth=1.5, label=name)
        print(f"{name}: min={values.min():.6f}, max={values.max():.6f}")
    axis.set(
        xlim=(0.30, 0.85),
        ylim=(0.2, 1.0),
        xlabel="Wavelength (um)",
        ylabel="Absorption",
    )
    axis.grid(alpha=0.2)
    axis.legend(fontsize=8)
    figure.savefig(args.output, dpi=220)
    print(f"saved {args.output}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()

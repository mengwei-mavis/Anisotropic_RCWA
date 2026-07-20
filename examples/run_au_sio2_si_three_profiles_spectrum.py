"""Calculate spectra for the three Au/SiO2/Si profiles shown by the user.

The unit cell is one-dimensional along solver x and invariant along solver y:
an Au film sits on a SiO2 substrate, a 10 nm SiO2 lamellar relief is above
the Au, and the upper Si profile is flat, triangular, or half-elliptical.
Material data are read from the normalized files in ``materials/``.
"""

from __future__ import annotations

from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np

import asyrcwa


# Geometry read from the supplied diagram.
period_um = 0.500
au_thickness_um = 0.100
sio2_relief_thickness_um = 0.010
sio2_ridge_width_um = 0.200
si_profile_width_um = 0.200
si_profile_height_um = 0.050
ridge_fill_factor = sio2_ridge_width_um / period_um

# A normal-incidence spectrum is requested; TE and TM are both retained so
# the result also shows the polarization response of the one-dimensional cell.
theta_deg = 0.0
phi_deg = 0.0
polarizations = ("TE", "TM")
orders = (20, 0)
lattice_truncation = "Parallelogramic"
workers = 20

wavelength_min_um = 0.300
wavelength_max_um = 1.500
wavelength_point_count = 601
wavelengths_um = np.linspace(
    wavelength_min_um,
    wavelength_max_um,
    wavelength_point_count,
)

materials_dir = project_root / "materials"
au_data_path = materials_dir / "Au_nk.txt"
sio2_data_path = materials_dir / "SiO2_nk.txt"
si_data_path = materials_dir / "Si_nk.txt"
plot_path = project_root / "images" / "au_sio2_si_three_profiles_spectrum.png"
figure_size = (15.0, 7.0)
figure_dpi = 220
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_tabulated_material(path: Path) -> dict[str, object]:
    """Load one normalized n/k table for the native tabulated-index route."""

    data = np.loadtxt(path, comments="#", dtype=float)
    if data.ndim != 2 or data.shape[1] != 3 or len(data) < 2:
        raise ValueError(f"{path} must contain at least two rows of wavelength, n, k")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"{path} contains non-finite material data")
    if np.any(np.diff(data[:, 0]) <= 0.0):
        raise ValueError(f"{path} wavelengths must be strictly increasing")
    if np.any(data[:, 1:] < 0.0):
        raise ValueError(f"{path} contains negative n or k values")
    if wavelengths_um[0] < data[0, 0] or wavelengths_um[-1] > data[-1, 0]:
        raise ValueError(
            f"{path} does not cover the requested wavelength range "
            f"{wavelength_min_um:g}-{wavelength_max_um:g} um"
        )
    return {
        "kind": "tabulated_index",
        "wavelength_um": data[:, 0],
        "n": data[:, 1],
        "k": data[:, 2],
        "extrapolation": "error",
    }


au_material = load_tabulated_material(au_data_path)
sio2_material = load_tabulated_material(sio2_data_path)
si_material = load_tabulated_material(si_data_path)


def half_ellipse_fill_profile(point_count: int = 33) -> tuple[tuple[float, float], ...]:
    """Return the top-to-bottom fill profile of a half ellipse."""

    z_fraction = np.linspace(0.0, 1.0, point_count)
    # At the top the half ellipse has zero width; at the bottom it reaches
    # the same 200 nm width as the SiO2 ridge below it.
    normalized_half_width = np.sqrt(np.maximum(0.0, 1.0 - (1.0 - z_fraction) ** 2))
    fill = ridge_fill_factor * normalized_half_width
    return tuple((float(z), float(f)) for z, f in zip(z_fraction, fill))


half_ellipse_profile = half_ellipse_fill_profile()


def build_simulation(shape: str, rcwa: object) -> object:
    if shape not in {"flat", "triangle", "half_ellipse"}:
        raise ValueError(f"unknown Si profile: {shape}")

    simulation = rcwa.Grating(
        Lattice=period_um,
        Orders=orders,
        LatticeTruncation=lattice_truncation,
    )
    simulation.SetMaterialModel("Air", "Air")
    simulation.SetMaterial("Au", au_material)
    simulation.SetMaterial("SiO2", sio2_material)
    simulation.SetMaterial("Si", si_material)
    simulation.SetSuperstrate("Air")
    simulation.SetSubstrate("SiO2")

    if shape == "flat":
        simulation.AddGratingLayer(
            "Si_flat",
            Thickness=si_profile_height_um,
            RidgeMaterial="Si",
            GrooveMaterial="Air",
            FillFactor=ridge_fill_factor,
            Period=period_um,
        )
    elif shape == "triangle":
        simulation.AddAdaptiveTaperedGratingLayer(
            "Si_triangle",
            Thickness=si_profile_height_um,
            RidgeMaterial="Si",
            GrooveMaterial="Air",
            TopFillFactor=0.0,
            BottomFillFactor=ridge_fill_factor,
            Period=period_um,
            FillStepTolerance=0.025,
            MinSlices=16,
            MaxSlices=64,
        )
    else:
        simulation.AddAdaptiveProfiledGratingLayer(
            "Si_half_ellipse",
            Thickness=si_profile_height_um,
            RidgeMaterial="Si",
            GrooveMaterial="Air",
            FillProfile=half_ellipse_profile,
            Period=period_um,
            FillStepTolerance=0.025,
            MinSlices=1,
            MaxSlices=128,
        )

    simulation.AddGratingLayer(
        "SiO2_relief",
        Thickness=sio2_relief_thickness_um,
        RidgeMaterial="SiO2",
        GrooveMaterial="Air",
        FillFactor=ridge_fill_factor,
        Period=period_um,
    )
    simulation.AddLayer("Au_film", au_thickness_um, "Au")
    return simulation


def solve_shape(shape: str) -> np.ndarray:
    simulation = build_simulation(shape, asyrcwa)
    return simulation.GetSpectrum(
        wavelengths_um,
        polarizations,
        Workers=workers,
    )


def print_summary(shape: str, spectrum: np.ndarray) -> None:
    for polarization in polarizations:
        rows = spectrum[spectrum["pol"] == polarization]
        index = int(np.argmax(rows["A"]))
        row = rows[index]
        print(
            f"{shape:>12s} {polarization}: max A={row['A']:.6f} "
            f"at {row['lambda_um']:.6f} um, "
            f"R={row['R']:.6f}, T={row['T']:.6f}"
        )


def plot_spectra(spectra: dict[str, np.ndarray]) -> None:
    shape_labels = {
        "flat": "Flat Si ridge",
        "triangle": "Triangular Si ridge",
        "half_ellipse": "Half-elliptical Si ridge",
    }
    colors = {"R": "tab:blue", "T": "tab:orange", "A": "tab:green"}
    labels = {"R": "Reflectance", "T": "Transmittance", "A": "Absorptance"}
    fig, axes = plt.subplots(
        2,
        3,
        figsize=figure_size,
        sharex=True,
        sharey=True,
        constrained_layout=True,
    )
    for row_index, polarization in enumerate(polarizations):
        for column_index, shape in enumerate(("flat", "triangle", "half_ellipse")):
            axis = axes[row_index, column_index]
            rows = spectra[shape]
            rows = rows[rows["pol"] == polarization]
            for field in ("R", "T", "A"):
                axis.plot(
                    rows["lambda_um"],
                    rows[field],
                    color=colors[field],
                    label=labels[field],
                    linewidth=1.1,
                )
            axis.set_title(f"{shape_labels[shape]} / {polarization}")
            axis.set_xlim(wavelength_min_um, wavelength_max_um)
            axis.set_ylim(0.0, 1.05)
            axis.grid(alpha=0.25)
            if row_index == 1:
                axis.set_xlabel("Wavelength (um)")
            if column_index == 0:
                axis.set_ylabel("Power fraction")
            if row_index == 0 and column_index == 0:
                axis.legend(loc="best", fontsize=8)
    fig.suptitle(
        "Au / SiO2 relief / Si profiles, period=500 nm, "
        "Au=100 nm, SiO2 relief=10 nm, Si height=50 nm"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=figure_dpi)
    print(f"Saved {plot_path}.")
    plt.show() if show_plot else plt.close(fig)


def main() -> dict[str, np.ndarray]:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"wavelength range: {wavelength_min_um:g}-{wavelength_max_um:g} um, "
        f"period: {period_um:g} um, orders: {orders}"
    )
    spectra: dict[str, np.ndarray] = {}
    for shape in ("flat", "triangle", "half_ellipse"):
        with asyrcwa.timed_step(f"solve {shape} Si profile spectrum"):
            spectra[shape] = solve_shape(shape)
            print_summary(shape, spectra[shape])
    with asyrcwa.timed_step("plot three Si profile spectra"):
        plot_spectra(spectra)
    return spectra


if __name__ == "__main__":
    main()

"""Audit/recalculate Yan et al., Opt. Laser Technol. 161 (2023) 109193, Fig. 3.

Paper: https://doi.org/10.1016/j.optlastec.2023.109193
Air / Au rings (20 nm) / BIG (200 nm) / GGG (100 nm) / air; x-polarized
normal incidence. Lengths are in um, with exp(-i omega t) in the solver.

Reproducibility limits in the published input:
* Fig. 1(c) draws R and r as radii although the prose calls them diameters.
  R=300 nm, r=225 nm and H=600 nm reproduce ALL Table 2 open-area fractions.
* Eq. (10) prints 103 exp(-0.011 lambda_nm), NOT 10**3 and NOT a 0.01 floor.
  Thus g is only 8.01e-18 at 4 um and decreases across Fig. 3. Large rotation
  in an anisotropic split ring cannot automatically be called Faraday rotation.
* Johnson-Christy Au ends at 1.937 um. The paper's FDTD fit/extrapolation at
  4-15 um is unpublished. Here Au uses measured infrared Ordal (1987) nk,
  explicitly a substitute, not a claimed recovery of the original FDTD model.

The figure reports this specified RCWA model, NOT a fitted reproduction of
the published curves. The script checks passivity, a Fresnel reference for
the bare film, and zero/reversed magnetization controls. It overwrites the
previous example's figure without keeping a second legacy script or image.
"""

from concurrent.futures import ThreadPoolExecutor
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
import numpy as np

import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

plot_path = root / "nonreciprocal_case/images/yan_2023_big_au_fig3.png"
period_um = 0.600
ring_outer_radius_um = 0.300
ring_inner_radius_um = 0.225
opening_angle_deg = 20.0
opening_centers_deg = {"bare": (), "closed": (), "single": (-90.0,),
                       "double": (-45.0, 135.0)}
structure_names = tuple(opening_centers_deg)
big_thickness_um = 0.200
ggg_thickness_um = 0.100
au_thickness_um = 0.020
ggg_index = 2.0
orders = (7, 7)
workers = min(8, os.cpu_count() or 1)
wavelengths_um = np.linspace(4.0, 15.0, 221)
control_wavelengths_um = np.array([4.0, 5.5, 8.3, 11.0, 15.0])

# Ordal et al., Applied Optics 26, 744-752 (1987), doi:10.1364/AO.26.000744.
# Relevant measured rows, including both bracketing points. No extrapolation.
# CC0 transcription: refractiveindex.info-database/database/data/main/Au/nk/Ordal.yml
au_nk = np.array([
    [3.64, 1.81, 26.3], [4.00, 2.20, 28.9], [4.44, 2.74, 32.1],
    [5.00, 3.50, 36.0], [5.71, 4.54, 41.0], [6.67, 6.03, 47.4],
    [8.00, 8.29, 56.2], [10.0, 12.1, 69.2], [11.1, 14.7, 76.3],
    [12.5, 18.2, 84.7], [14.3, 23.0, 94.9], [16.7, 29.8, 108.0],
])


def big_tensor(wavelength_um: float, magnetization: float = 1.0) -> np.ndarray:
    """Published Eqs. (6)-(10); nm inside the empirical dispersion formulas."""
    if not 0.530 <= wavelength_um <= 15.0:
        raise ValueError("this BIG branch requires 0.530 <= wavelength_um <= 15")
    return sRCWA.catalog.bigEps(
        wavelength_um, gyration_prefactor=103.0, gyration_floor=0.0,
        magnetization_sign=magnetization,
    )


def ring_sectors(structure: str) -> tuple[tuple[float, float], ...]:
    centers = sorted(angle % 360 for angle in opening_centers_deg[structure])
    if not centers:
        return () if structure == "bare" else ((0.0, 360.0),)
    half = opening_angle_deg / 2
    return tuple((angle + half, centers[(i + 1) % len(centers)] +
                  (360 if i + 1 == len(centers) else 0) - half)
                 for i, angle in enumerate(centers))


def build_simulation(structure: str, harmonic_orders: tuple[int, int] = orders) -> object:
    if structure not in structure_names:
        raise ValueError(f"unknown structure: {structure}")
    sim = sRCWA.new(Lattice=(period_um, period_um),
                      Orders=(0, 0) if structure == "bare" else harmonic_orders)
    sim.setMaterial("Air", 1.0)
    sim.setMaterial("GGG", ggg_index**2)
    sim.setMaterial("BIG", big_tensor(4.0))
    sim.setMaterial("Au", {"kind": "tabulated_index", "wavelength_um": au_nk[:, 0],
                            "n": au_nk[:, 1], "k": au_nk[:, 2], "extrapolation": "error"})
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")
    if structure != "bare":
        sim.addLayer("Au_pattern", au_thickness_um, "Air")
        sim.setRegionRing("Au_pattern", "Au", "Air", Center=(0.0, 0.0),
                          OuterRadius=ring_outer_radius_um, InnerRadius=ring_inner_radius_um)
        # Remove exact angular wedges from the circular ring. Triangle chord
        # lies outside R; no polygonal approximation of either circular arc.
        for center in opening_centers_deg[structure]:
            angles = np.deg2rad([center - opening_angle_deg / 2,
                                center + opening_angle_deg / 2])
            radius = ring_outer_radius_um / np.cos(np.deg2rad(opening_angle_deg / 2))
            ends = radius * np.column_stack((np.cos(angles), np.sin(angles)))
            sim.setRegionPolygon("Au_pattern", "Air", Center=(0.0, 0.0), Angle=0.0,
                                 Vertices=((0.0, 0.0), tuple(ends[0]), tuple(ends[1])))
    sim.addLayer("BIG", big_thickness_um, "BIG")
    sim.addLayer("GGG", ggg_thickness_um, "GGG")
    return sim


def solve_point(sim: object, wavelength_um: float, magnetization: float = 1.0) -> np.ndarray:
    sim.setMaterial("BIG", big_tensor(wavelength_um, magnetization))
    # In air, normal-incidence transmitted modal TE/TM amplitudes are physical
    # Ey/Ex. All nonzero orders are evanescent throughout 4-15 um (lambda > H).
    rows = sim.zeroOrderAmplitudes([wavelength_um], Theta=0.0, Phi=0.0, Workers=1)
    def column(block: str) -> np.ndarray:
        return np.array([complex(row["value_re"], row["value_im"]) for pol in ("TE", "TM")
                         for row in rows[(rows["block"] == block) &
                                         (rows["in_pol"] == "TM") & (rows["out_pol"] == pol)]])
    reflected, transmitted = column("R"), column("T")
    if reflected.size != 2 or transmitted.size != 2:
        raise RuntimeError("missing or duplicated Jones amplitude")
    ey, ex = transmitted
    s1 = abs(ex)**2 - abs(ey)**2
    s2 = 2 * np.real(ex * np.conj(ey))
    # Equals Re[atan(-Ey/Ex)] modulo 180 deg, without division by Ex.
    rotation = np.degrees(0.5 * np.arctan2(-s2, s1))
    r, t = np.vdot(reflected, reflected).real, np.vdot(transmitted, transmitted).real
    if not np.isfinite([rotation, r, t]).all() or r + t > 1 + 1e-7:
        raise RuntimeError(f"invalid passive spectrum at {wavelength_um:g} um: R={r}, T={t}")
    return np.array([rotation, r, t, 1 - r - t])


def solve_structure(structure: str, wavelengths: np.ndarray = wavelengths_um,
                    harmonic_orders: tuple[int, int] = orders,
                    magnetization: float = 1.0) -> np.ndarray:
    """Each worker owns a simulation and reuses its geometry across wavelengths."""
    chunks = [chunk for chunk in np.array_split(wavelengths, min(workers, len(wavelengths))) if len(chunk)]
    def solve_chunk(chunk: np.ndarray) -> np.ndarray:
        sim = build_simulation(structure, harmonic_orders)
        return np.array([solve_point(sim, float(w), magnetization) for w in chunk])
    with ThreadPoolExecutor(max_workers=len(chunks)) as pool:
        return np.concatenate(list(pool.map(solve_chunk, chunks)))


def bare_fresnel(wavelength_um: float) -> tuple[complex, complex]:
    """Independent normal-incidence transfer-matrix reference at g=0."""
    n_big = np.sqrt(big_tensor(wavelength_um, 0.0)[0, 0])
    matrix = np.eye(2, dtype=complex)
    for n, height in ((n_big, big_thickness_um), (ggg_index, ggg_thickness_um)):
        phase = 2 * np.pi * n * height / wavelength_um
        matrix = matrix @ np.array([[np.cos(phase), -1j * np.sin(phase) / n],
                                    [-1j * n * np.sin(phase), np.cos(phase)]])
    denominator = matrix.sum()
    return (matrix[0].sum() - matrix[1].sum()) / denominator, 2 / denominator


def check_model() -> None:
    # Fig. 1 radii, H=2R reproduce Table 2, including the angle dependence.
    for angle, expected in ((10, .6755), (20, .6946), (30, .7137), (40, .7327)):
        area = np.pi * (ring_outer_radius_um**2 - ring_inner_radius_um**2)
        actual = 1 - area * (1 - 2 * angle / 360) / period_um**2
        np.testing.assert_allclose(actual, expected, atol=5e-5, rtol=0)
    sim = build_simulation("bare")
    for wavelength in control_wavelengths_um:
        tensor = big_tensor(wavelength)
        if np.linalg.eigvalsh((tensor - tensor.conj().T) / (2j)).min() < -1e-12:
            raise RuntimeError("non-passive BIG tensor")
        row = solve_point(sim, wavelength, 0.0)
        r, t = bare_fresnel(wavelength)
        np.testing.assert_allclose(row[1:3], [abs(r)**2, abs(t)**2], atol=1e-11, rtol=1e-10)
    print("Geometry duty fractions, BIG passivity and bare-film Fresnel reference: passed.", flush=True)


def plot_figure(spectra: dict[str, np.ndarray], controls: dict[str, np.ndarray]) -> None:
    titles = ("(a) Bare BIG/GGG", "(b) Closed Au ring", "(c) Single opening", "(d) Double opening")
    figure, axes = plt.subplots(2, 2, figsize=(12, 8.2), layout="constrained")
    for axis, structure, title in zip(axes.flat, structure_names, titles):
        row, control = spectra[structure], controls[structure]
        right = axis.twinx()
        axis.plot(wavelengths_um, row[:, 0], color="#b42318", lw=1.8, label="Total rotation, Eq. (4)")
        axis.plot(control_wavelengths_um, control[:, 0, 0], "o", color="#222222", ms=4,
                  fillstyle="none", label="Rotation at g = 0")
        right.plot(wavelengths_um, row[:, 2], color="#175cd3", lw=1.8, ls="--", label="Transmittance")
        axis.set(title=title, xlabel="Wavelength (um)", ylabel="Rotation (deg)", xlim=(4, 15))
        right.set(ylabel="Transmittance", ylim=(0, 1))
        axis.tick_params(axis="y", colors="#b42318")
        right.tick_params(axis="y", colors="#175cd3")
        axis.grid(alpha=.2)
        if np.max(np.abs(row[:, 0])) < 1e-6:
            axis.set_ylim(-.01, .01)
        lines = axis.get_lines() + right.get_lines()
        axis.legend(lines, [line.get_label() for line in lines], fontsize=8, loc="upper right")
        inset = axis.inset_axes([.05, .09, .24, .24])
        inset.set_facecolor("#8f342d")
        for start, end in ring_sectors(structure):
            inset.add_patch(Wedge((0, 0), ring_outer_radius_um, start, end,
                                  width=ring_outer_radius_um-ring_inner_radius_um, color="#e4b344"))
        inset.set(xlim=(-period_um/2, period_um/2), ylim=(-period_um/2, period_um/2),
                  xticks=[], yticks=[], aspect="equal")
    figure.suptitle("Yan (2023) Fig. 3 geometry: recalculation with published BIG equations\n"
                   "Au: Ordal infrared nk substitute; no artificial magneto-optic floor", fontsize=13)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_path, dpi=220)
    plt.close(figure)


def main() -> dict[str, np.ndarray]:
    print(f"Backend: {sRCWA.extDir()}; orders={orders}; workers={workers}", flush=True)
    print("Au: Ordal (1987), interpolated nk. Original FDTD Au fit is unavailable.", flush=True)
    print("BIG g(4,8.3,15 um):", [float(big_tensor(w)[1, 0].imag) for w in (4., 8.3, 15.)], flush=True)
    check_model()
    spectra, controls = {}, {}
    for structure in structure_names:
        with sRCWA.timer(f"Yan Fig. 3 {structure}"):
            row = spectra[structure] = solve_structure(structure)
            controls[structure] = np.stack([
                solve_structure(structure, control_wavelengths_um, magnetization=sign)
                for sign in (0.0, 1.0, -1.0)], axis=1)
        odd = (controls[structure][:, 1, 0] - controls[structure][:, 2, 0] + 90) % 180 - 90
        print(f"{structure}: max |total rotation|={np.max(np.abs(row[:, 0])):.6g} deg; "
              f"T max/mean={row[:, 2].max():.6f}/{row[:, 2].mean():.6f}; "
              f"max |M-odd rotation| at controls={np.max(np.abs(odd / 2)):.3g} deg", flush=True)
    plot_figure(spectra, controls)
    print(f"Saved {plot_path}", flush=True)
    return spectra


if __name__ == "__main__":
    main()

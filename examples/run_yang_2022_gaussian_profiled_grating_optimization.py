from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step


# Method reference:
# Yang et al., "Absorption performance of nonplanar periodic structures solved
# by layered rigorous coupled-wave analysis", MSSP 168, 108702 (2022).
#
# This is an optical RCWA example that ports the paper's engineering idea:
# a free surface defined by five Gaussians is converted into a z-sliced fill
# profile and optimized with fast layered RCWA.  It is not an acoustic-material
# reproduction of the paper.
paper_gaussian_domain = (-2.5, 2.5)
paper_gaussian_a = np.array([0.3168, 0.7706, 0.0703, 0.1242, 0.4786])
paper_gaussian_b = np.array([-1.2453, 1.6993, 0.1294, -0.4320, -1.7344])
paper_gaussian_c = np.array([0.7335, 0.9426, 0.3073, 0.5543, 0.6673])
paper_optimized_air_gap_fraction = 0.255

period_um = 0.80
profile_height_um = 0.42
air_gap_candidates_um = np.array([0.00, 0.06, 0.12])

absorber_refractive_index = 3.45 + 0.28j
mirror_epsilon = -90.0 + 8.0j
planar_reference_fill_factor = 0.99

theta_deg = 0.0
phi_deg = 0.0
orders = (5, 0)
workers = 8

wavelength_points = 31
wavelengths_um = np.linspace(0.82, 1.42, wavelength_points)
target_band_um = (0.98, 1.24)
polarizations = ("TE",)

profile_points = 33
surface_samples = 2048
fill_step_tolerance = 0.035
min_slices = 8
max_slices = 96

random_seed = 108702
random_candidates = 10
mutation_sigma_a = 0.22
mutation_sigma_b = 0.24
mutation_sigma_c = 0.18

plot_path = project_root / "images" / "yang_2022_gaussian_profiled_grating_optimization.png"
show_plot = False

if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


@dataclass(frozen=True)
class GaussianShape:
    label: str
    a: np.ndarray
    b: np.ndarray
    c: np.ndarray
    air_gap_um: float


@dataclass(frozen=True)
class EvaluatedDesign:
    label: str
    fill_profile: list[tuple[float, float]]
    air_gap_um: float
    absorption: np.ndarray
    minimum_absorption: float
    mean_absorption: float


def main() -> None:
    rcwa = cRCWA()
    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        "Gaussian-profiled optical RCWA optimization: "
        f"orders={orders}, wavelengths={wavelength_points}, workers={workers}."
    )

    with timed_step("evaluate Gaussian candidates"):
        gaussian_results = evaluate_gaussian_candidates(rcwa)
        best_gaussian = max(gaussian_results, key=lambda row: row.minimum_absorption)
        print_leaderboard(gaussian_results)

    with timed_step("solve comparison designs"):
        paper_fill = gaussian_fill_profile(
            paper_gaussian_a,
            paper_gaussian_b,
            paper_gaussian_c,
        )
        triangular_fill = [(0.0, 0.0), (1.0, 1.0)]
        planar = evaluate_planar_design(rcwa)
        triangular = evaluate_profiled_design(
            rcwa,
            "linear-wedge",
            triangular_fill,
            best_gaussian.air_gap_um,
        )
        paper_seed = evaluate_profiled_design(
            rcwa,
            "paper-table3",
            paper_fill,
            paper_optimized_air_gap_fraction * period_um,
        )

    with timed_step("plot Gaussian-profiled result"):
        plot_results(
            paper_seed,
            triangular,
            planar,
            best_gaussian,
            gaussian_results,
        )


def evaluate_gaussian_candidates(rcwa: object) -> list[EvaluatedDesign]:
    results: list[EvaluatedDesign] = []
    for shape in gaussian_candidate_shapes():
        fill_profile = gaussian_fill_profile(shape.a, shape.b, shape.c)
        result = evaluate_profiled_design(
            rcwa,
            shape.label,
            fill_profile,
            shape.air_gap_um,
        )
        results.append(result)
    return results


def gaussian_candidate_shapes() -> list[GaussianShape]:
    shapes: list[GaussianShape] = []
    for air_gap_um in air_gap_candidates_um:
        shapes.append(
            GaussianShape(
                f"paper-table3-gap-{air_gap_um:.2f}",
                paper_gaussian_a,
                paper_gaussian_b,
                paper_gaussian_c,
                float(air_gap_um),
            )
        )

    rng = np.random.default_rng(random_seed)
    for index in range(random_candidates):
        a = np.clip(
            paper_gaussian_a * np.exp(rng.normal(0.0, mutation_sigma_a, paper_gaussian_a.size)),
            0.02,
            1.25,
        )
        b = np.clip(
            paper_gaussian_b + rng.normal(0.0, mutation_sigma_b, paper_gaussian_b.size),
            paper_gaussian_domain[0] + 0.25,
            paper_gaussian_domain[1] - 0.25,
        )
        c = np.clip(
            paper_gaussian_c * np.exp(rng.normal(0.0, mutation_sigma_c, paper_gaussian_c.size)),
            0.18,
            1.35,
        )
        for air_gap_um in air_gap_candidates_um:
            shapes.append(
                GaussianShape(
                    f"mut-{index:02d}-gap-{air_gap_um:.2f}",
                    a,
                    b,
                    c,
                    float(air_gap_um),
                )
            )
    return shapes


def gaussian_fill_profile(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> list[tuple[float, float]]:
    x = np.linspace(paper_gaussian_domain[0], paper_gaussian_domain[1], surface_samples)
    y = gaussian_surface(x, a, b, c)
    y = (y - y.min()) / (y.max() - y.min())

    z_values = np.linspace(0.0, 1.0, profile_points)
    fill_values = np.empty_like(z_values)
    for i, z_fraction in enumerate(z_values):
        height_threshold = 1.0 - z_fraction
        fill_values[i] = np.count_nonzero(y >= height_threshold) / y.size

    fill_values[0] = 0.0
    fill_values[-1] = 1.0
    fill_values = np.maximum.accumulate(fill_values)
    return [(float(z), float(f)) for z, f in zip(z_values, fill_values)]


def gaussian_surface(x: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    y = np.zeros_like(x, dtype=np.float64)
    for ai, bi, ci in zip(a, b, c):
        y += ai * np.exp(-((x - bi) ** 2) / (2.0 * ci**2))
    return y


def evaluate_profiled_design(
    rcwa: object,
    label: str,
    fill_profile: list[tuple[float, float]],
    air_gap_um: float,
) -> EvaluatedDesign:
    sim = base_simulation(rcwa)
    sim.AddAdaptiveProfiledGratingLayer(
        "Gaussian_profile",
        profile_height_um,
        "Absorber",
        "Air",
        fill_profile,
        Period=period_um,
        PeriodY=period_um,
        FillStepTolerance=fill_step_tolerance,
        MinSlices=min_slices,
        MaxSlices=max_slices,
    )
    if air_gap_um > 0.0:
        sim.AddLayer("Air_gap", air_gap_um, "Air")
    absorption = solve_absorption(sim)
    return evaluated_result(label, fill_profile, air_gap_um, absorption)


def evaluate_planar_design(rcwa: object) -> EvaluatedDesign:
    sim = base_simulation(rcwa)
    sim.AddGratingLayer(
        "Planar_like_absorber",
        profile_height_um,
        "Absorber",
        "Air",
        planar_reference_fill_factor,
        Period=period_um,
        PeriodY=period_um,
    )
    absorption = solve_absorption(sim)
    return evaluated_result(
        "planar-like",
        [(0.0, planar_reference_fill_factor), (1.0, planar_reference_fill_factor)],
        0.0,
        absorption,
    )


def base_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Absorber", absorber_refractive_index**2)
    sim.SetMaterial("Mirror", mirror_epsilon)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Mirror")
    sim.SetExcitationPlanewave((theta_deg, phi_deg))
    return sim


def solve_absorption(sim: object) -> np.ndarray:
    rows = sim.GetSpectrum(wavelengths_um, polarizations, Workers=workers)
    rows = rows[np.argsort(rows["lambda_um"])]
    if not np.allclose(rows["lambda_um"], wavelengths_um):
        raise RuntimeError("spectrum rows are not aligned with wavelengths_um")
    return np.asarray(rows["A"], dtype=np.float64)


def evaluated_result(
    label: str,
    fill_profile: list[tuple[float, float]],
    air_gap_um: float,
    absorption: np.ndarray,
) -> EvaluatedDesign:
    band = (wavelengths_um >= target_band_um[0]) & (wavelengths_um <= target_band_um[1])
    if not np.any(band):
        raise RuntimeError("target_band_um does not overlap wavelengths_um")
    return EvaluatedDesign(
        label=label,
        fill_profile=fill_profile,
        air_gap_um=air_gap_um,
        absorption=absorption,
        minimum_absorption=float(np.min(absorption[band])),
        mean_absorption=float(np.mean(absorption[band])),
    )


def print_leaderboard(results: list[EvaluatedDesign]) -> None:
    ranked = sorted(results, key=lambda row: row.minimum_absorption, reverse=True)
    print("Top Gaussian candidates by minimum absorption in the target band:")
    for row in ranked[:5]:
        print(
            f"  {row.label}: minA={row.minimum_absorption:.4f}, "
            f"meanA={row.mean_absorption:.4f}, air_gap={row.air_gap_um:.3f} um"
        )


def plot_results(
    paper_seed: EvaluatedDesign,
    triangular: EvaluatedDesign,
    planar: EvaluatedDesign,
    best: EvaluatedDesign,
    gaussian_results: list[EvaluatedDesign],
) -> None:
    x = np.linspace(paper_gaussian_domain[0], paper_gaussian_domain[1], surface_samples)
    paper_y = normalized_surface(x, paper_gaussian_a, paper_gaussian_b, paper_gaussian_c)
    best_shape = next(row for row in gaussian_candidate_shapes() if row.label == best.label)
    best_y = normalized_surface(x, best_shape.a, best_shape.b, best_shape.c)

    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.0), constrained_layout=True)
    ax_surface, ax_fill, ax_absorption, ax_objective = axes.ravel()

    ax_surface.plot(x, paper_y, color="#555555", linestyle="--", label="paper Table 3 seed")
    ax_surface.plot(x, best_y, color="#006d77", label="best mutated Gaussian")
    ax_surface.set_title("Normalized five-Gaussian surface")
    ax_surface.set_xlabel("normalized x")
    ax_surface.set_ylabel("height")
    ax_surface.set_ylim(-0.05, 1.05)
    ax_surface.legend(frameon=False)

    plot_fill_profile(ax_fill, paper_seed, "#555555", "--")
    plot_fill_profile(ax_fill, triangular, "#d95f02", ":")
    plot_fill_profile(ax_fill, best, "#006d77", "-")
    ax_fill.set_title("Layered fill profile")
    ax_fill.set_xlabel("z fraction from top")
    ax_fill.set_ylabel("fill factor")
    ax_fill.set_ylim(-0.05, 1.05)
    ax_fill.legend(frameon=False)

    ax_absorption.plot(wavelengths_um, planar.absorption, color="#777777", label="planar")
    ax_absorption.plot(wavelengths_um, triangular.absorption, color="#d95f02", label="linear wedge")
    ax_absorption.plot(wavelengths_um, paper_seed.absorption, color="#555555", linestyle="--", label="paper seed")
    ax_absorption.plot(wavelengths_um, best.absorption, color="#006d77", linewidth=2.0, label="optimized Gaussian")
    ax_absorption.axvspan(target_band_um[0], target_band_um[1], color="#006d77", alpha=0.10)
    ax_absorption.set_title("Absorption spectrum")
    ax_absorption.set_xlabel("Wavelength (um)")
    ax_absorption.set_ylabel("A")
    ax_absorption.set_ylim(0.0, 1.02)
    ax_absorption.legend(frameon=False)

    ranked = sorted(gaussian_results, key=lambda row: row.minimum_absorption, reverse=True)
    bars = ranked[:8]
    ax_objective.bar(
        np.arange(len(bars)),
        [row.minimum_absorption for row in bars],
        color="#83c5be",
        edgecolor="#006d77",
    )
    ax_objective.set_xticks(np.arange(len(bars)))
    ax_objective.set_xticklabels([row.label for row in bars], rotation=40, ha="right", fontsize=8)
    ax_objective.set_title("Optimization objective")
    ax_objective.set_ylabel("minimum A in target band")
    ax_objective.set_ylim(0.0, 1.02)

    for ax in axes.ravel():
        ax.grid(True, color="#dddddd", linewidth=0.8, alpha=0.8)

    fig.suptitle(
        "Yang et al. 2022 Gaussian-surface idea mapped to AddAdaptiveProfiledGratingLayer"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=230)
    print(plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def normalized_surface(x: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    y = gaussian_surface(x, a, b, c)
    return (y - y.min()) / (y.max() - y.min())


def plot_fill_profile(
    ax: plt.Axes,
    design: EvaluatedDesign,
    color: str,
    linestyle: str,
) -> None:
    z = np.array([point[0] for point in design.fill_profile])
    fill = np.array([point[1] for point in design.fill_profile])
    ax.plot(z, fill, color=color, linestyle=linestyle, label=design.label)


if __name__ == "__main__":
    main()

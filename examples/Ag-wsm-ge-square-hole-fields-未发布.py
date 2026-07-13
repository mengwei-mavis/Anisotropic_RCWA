from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

project_root = Path(__file__).resolve().parents[1]

import matplotlib
import numpy as np

show_plot = False
if not show_plot:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

import asyrcwa


# This field script is self-contained and does not import or run the spectrum
# example. The peak wavelengths were refined at orders=(15, 15).
period_um = 6.9
Ge_hole_width_um = 2.95
Ge_hole_layer_height_um = 7.78
MoO3_height_um = 0.235
WSM_height_um = 0.455
Ag_height_um = 0.2

theta_deg = 5.0
phi_deg = 0.0
orders = (9, 9)
workers = 14
field_x_points = 61
field_z_points = 81
field_fixed_y_um = 0.25 * Ge_hole_width_um
field_incidence_angles_deg = (+theta_deg, -theta_deg)
field_component_by_polarization = {"TE": "Ex", "TM": "Hy"}
field_dpi = 240

# Each tuple is (peak channel, wavelength_um, directional A(+theta), e(+theta)).
field_peak_specs = {
    "TE": (
        ("A", 15.667333, 0.992667090, 0.096368749),
        ("e", 15.747000, 0.113297320, 0.879103070),
        ("A", 16.162667, 0.996957947, 0.041415169),
        ("e", 16.377000, 0.033108755, 0.925671050),
    ),
    "TM": (
        ("A", 15.900000, 0.987761646, 0.625275318),
        ("e", 15.919000, 0.782683052, 0.997004042),
        ("A", 16.413000, 0.984543387, 0.694827366),
        ("e", 16.420000, 0.707807416, 0.969154915),
    ),
}

WSM_parameters = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
Ag_Drude_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
MoO3_parameters = {
    "epsilon_inf": (4.0, 5.2, 2.4),
    "omega_to_cm_inv": (818.0, 545.0, 962.0),
    "omega_lo_cm_inv": (974.0, 851.0, 1010.0),
    "damping_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0.0,
}

field_plot_path = project_root / "images" / "Ag-wsm-moo3-ge-square-hole-all-fields.png"

ge_bottom_um = Ge_hole_layer_height_um
moo3_bottom_um = ge_bottom_um + MoO3_height_um
wsm_bottom_um = moo3_bottom_um + WSM_height_um
stack_height_um = wsm_bottom_um + Ag_height_um
layer_interfaces_um = (ge_bottom_um, moo3_bottom_um, wsm_bottom_um, stack_height_um)
polarizations = ("TE", "TM")
peaks_per_polarization = 4


@dataclass(frozen=True)
class FieldCase:
    peak_number: int
    polarization: str
    peak_channel: str
    wavelength_um: float
    absorption: float
    emissivity: float

    @property
    def peak_theta_deg(self) -> float:
        return +theta_deg if self.peak_channel == "A" else -theta_deg


def field_cases() -> tuple[FieldCase, ...]:
    return tuple(
        FieldCase(
            peak_number=peak_number,
            polarization=polarization,
            peak_channel=peak_channel,
            wavelength_um=wavelength_um,
            absorption=absorption,
            emissivity=emissivity,
        )
        for polarization in polarizations
        for peak_number, (peak_channel, wavelength_um, absorption, emissivity) in enumerate(
            field_peak_specs[polarization], start=1
        )
    )


def build_simulation(rcwa: object) -> object:
    if not 0.0 < Ge_hole_width_um < period_um:
        raise ValueError("Ge_hole_width_um must be positive and smaller than period_um.")
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation="Circular",
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", 4.0**2 + 0.0j)
    sim.SetMaterialModel("MoO3", "PhononPolariton", MoO3_parameters)
    sim.SetMaterialModel("WSM", "WSM", WSM_parameters)
    sim.SetMaterialModel("Ag", "Drude", Ag_Drude_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")
    sim.AddLayer("Ge_square_hole", Ge_hole_layer_height_um, "Ge")
    sim.SetRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * Ge_hole_width_um, 0.5 * Ge_hole_width_um),
    )
    sim.AddLayer("MoO3", MoO3_height_um, "MoO3")
    sim.AddLayer("WSM", WSM_height_um, "WSM")
    sim.AddLayer("Ag", Ag_height_um, "Ag")
    return sim


def solve_field_maps(
    rcwa: object,
    cases: tuple[FieldCase, ...],
) -> dict[tuple[FieldCase, float], np.ndarray]:
    sim = build_simulation(rcwa)
    fields: dict[tuple[FieldCase, float], np.ndarray] = {}
    expected_rows = field_x_points * field_z_points
    for case in cases:
        component = field_component_by_polarization[case.polarization]
        for incidence_theta_deg in field_incidence_angles_deg:
            print(
                f"{case.polarization} P{case.peak_number}: "
                f"lambda={case.wavelength_um:.6f} um, "
                f"theta={incidence_theta_deg:+g} deg, |{component}|^2"
            )
            field = sim.GetFieldPlane(
                case.wavelength_um,
                case.polarization,
                incidence_theta_deg,
                phi_deg,
                [component],
                "xz",
                -0.5 * period_um,
                +0.5 * period_um,
                field_x_points,
                0.0,
                stack_height_um,
                field_z_points,
                field_fixed_y_um,
                Workers=workers,
            )
            if len(field) != expected_rows:
                raise RuntimeError(f"unexpected field row count for {case}")
            fields[(case, incidence_theta_deg)] = np.square(
                field["magnitude"].reshape(field_z_points, field_x_points)
            )
    return fields


def plot_field_maps(
    fields: dict[tuple[FieldCase, float], np.ndarray],
    cases: tuple[FieldCase, ...],
) -> None:
    row_specs = [
        (polarization, incidence_theta_deg)
        for polarization in polarizations
        for incidence_theta_deg in field_incidence_angles_deg
    ]
    fig, axes = plt.subplots(
        len(row_specs),
        peaks_per_polarization,
        figsize=(15.4, 12.6),
        sharex=True,
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    row_images: list[object] = []
    for row_index, (polarization, incidence_theta_deg) in enumerate(row_specs):
        component = field_component_by_polarization[polarization]
        polarization_cases = [case for case in cases if case.polarization == polarization]
        row_image = None
        for col_index, case in enumerate(polarization_cases):
            ax = axes[row_index, col_index]
            values = normalize_panel(fields[(case, incidence_theta_deg)])
            row_image = ax.imshow(
                values,
                extent=(-0.5 * period_um, +0.5 * period_um, stack_height_um, 0.0),
                origin="upper",
                aspect="auto",
                cmap="inferno",
                vmin=0.0,
                vmax=1.0,
                interpolation="bilinear",
            )
            annotate_structure(ax)
            ax.text(
                0.025,
                0.035,
                panel_label(row_index * peaks_per_polarization + col_index),
                transform=ax.transAxes,
                color="white",
                fontsize=8,
                fontweight="bold",
                ha="left",
                va="bottom",
            )
            is_peak_direction = incidence_theta_deg == case.peak_theta_deg
            direction_text = "peak direction" if is_peak_direction else "opposite direction"
            ax.set_title(
                f"{polarization} P{case.peak_number} |{component}|^2, "
                f"lambda={case.wavelength_um:.3f} um\n"
                f"theta={incidence_theta_deg:+.0f} deg ({direction_text})\n"
                f"A/e={case.absorption:.3f}/{case.emissivity:.3f}",
                fontsize=8.1,
                color="#9b1c1c" if is_peak_direction else "black",
            )
        row_images.append(row_image)

    for row_index, (polarization, incidence_theta_deg) in enumerate(row_specs):
        component = field_component_by_polarization[polarization]
        axes[row_index, 0].set_ylabel(
            f"{polarization} |{component}|^2\n"
            f"theta={incidence_theta_deg:+.0f} deg\nz (um)"
        )
        fig.colorbar(
            row_images[row_index],
            ax=axes[row_index, :].tolist(),
            label=f"individually normalized |{component}|^2",
            shrink=0.88,
            pad=0.012,
        )
    for ax in axes[-1, :]:
        ax.set_xlabel("x (um)")
    fig.suptitle(
        f"TE |Ex|^2 and TM |Hy|^2 at theta=+/-{theta_deg:g} deg; "
        f"orders={orders}\n"
        f"XZ y={field_fixed_y_um:.4f} um; every panel normalized independently",
        fontsize=14,
    )
    field_plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(field_plot_path, dpi=field_dpi)
    print(field_plot_path)
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def normalize_panel(values: np.ndarray) -> np.ndarray:
    scale = float(np.nanmax(values))
    if not np.isfinite(scale) or scale <= 0.0:
        return np.zeros_like(values)
    return values / scale


def annotate_structure(ax: plt.Axes) -> None:
    for z_um in layer_interfaces_um:
        ax.axhline(z_um, color="white", linestyle="--", linewidth=0.55, alpha=0.72)
    half_hole = 0.5 * Ge_hole_width_um
    for x_um in (-half_hole, +half_hole):
        ax.plot(
            [x_um, x_um],
            [0.0, ge_bottom_um],
            color="white",
            linestyle="--",
            linewidth=0.55,
            alpha=0.72,
        )


def panel_label(index: int) -> str:
    return f"({chr(ord('a') + index)})" if index < 26 else f"({index + 1})"


def main() -> None:
    cases = field_cases()
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    print(
        f"field-only solve: orders={orders}, grid={field_x_points}x{field_z_points}, "
        f"fixed y={field_fixed_y_um:.4f} um, workers={workers}"
    )
    with asyrcwa.timed_step("solve TE Ex and TM Hy at both incidence angles"):
        fields = solve_field_maps(asyrcwa, cases)
    with asyrcwa.timed_step("plot all field maps in one figure"):
        plot_field_maps(fields, cases)


if __name__ == "__main__":
    main()

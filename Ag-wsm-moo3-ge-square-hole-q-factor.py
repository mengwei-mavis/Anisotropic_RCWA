"""Calculate TE/TM resonance Q factors for the Ge/MoO3/WSM/Ag structure."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import asyrcwa
from asyrcwa.spectrum import measure_peak, solve_fr


project_root = Path(__file__).resolve().parent

period_um = 8.36
ge_hole_width_um = 3.31
ge_hole_layer_height_um = 3.33
moo3_height_um = 0.2
wsm_height_um = 0.48
ag_height_um = 0.5

theta_deg = 8.0
phi_deg = 0.0
angles_deg = (+theta_deg, -theta_deg)
orders = (7, 7)
lattice_truncation = "Circular"
workers = 14
workers_per_angle = max(1, workers // len(angles_deg))
fourier_formulation = "Default"
lanczos_smoothing = False
lanczos_power = 1
lanczos_width = 1.0
fourier_resolution = 8
wavelength_step_um = 0.00075

# The finite-stack coordinate starts at z=0 on the superstrate side.  The
# Ge layer is lossless, so the net flux just inside MoO3 is the power entering
# MoO3.  Sample slightly inside the layer rather than exactly on an interface.
moo3_top_um = ge_hole_layer_height_um
moo3_bottom_um = moo3_top_um + moo3_height_um
wsm_top_um = moo3_bottom_um
wsm_bottom_um = wsm_top_um + wsm_height_um
field_boundary_offset_um = 1.0e-4
field_grid_points = 41
energy_data_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-energy-peaks-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-energy-peaks-tm.csv",
}

wsm_parameters = {
    "node_separation_m_inv": 2.0e9,
    "node_separation_direction": (0.0, 1.0, 0.0),
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
ag_parameters = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
moo3_parameters = {
    "epsilon_inf": (4.0, 5.2, 2.4),
    "omega_to_cm_inv": (818.0, 545.0, 962.0),
    "omega_lo_cm_inv": (974.0, 851.0, 1010.0),
    "damping_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0.0,
}

peak_specs = {
    "TE": (
        ("TE-1", "emissivity_same_channel", (15.52, 15.64)),
        ("TE-2", "A", (15.63, 15.76)),
    ),
    "TM": (
        ("TM-1", "A", (15.98, 16.19)),
        ("TM-2", "emissivity_same_channel", (16.22, 16.49)),
        ("TM-3", "A", (16.50, 16.75)),
        ("TM-4", "emissivity_same_channel", (17.10, 17.34)),
        ("TM-5", "A", (17.31, 17.54)),
        ("TM-6", "emissivity_same_channel", (17.69, 17.86)),
        ("TM-7", "A", (17.84, 18.08)),
    ),
}

q_data_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-q-factor-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-q-factor-tm.csv",
}
line_shape_paths = {
    "TE": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-q-lineshape-te.csv",
    "TM": project_root / "data" / "Ag-wsm-moo3-ge-square-hole-q-lineshape-tm.csv",
}


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(period_um, period_um),
        Orders=orders,
        LatticeTruncation=lattice_truncation,
    )
    sim.SetFourierOptions(
        Formulation=fourier_formulation,
        LanczosSmoothing=lanczos_smoothing,
        LanczosPower=lanczos_power,
        LanczosWidth=lanczos_width,
        Resolution=fourier_resolution,
    )
    sim.SetMaterial("Air", 1.0 + 0.0j)
    sim.SetMaterial("Ge", 4.0**2 + 0.0j)
    sim.SetMaterialModel("MoO3", "PhononPolariton", moo3_parameters)
    sim.SetMaterialModel("WSM", "WSM", wsm_parameters)
    sim.SetMaterialModel("Ag", "Drude", ag_parameters)
    sim.SetSuperstrate("Air")
    sim.SetSubstrate("Air")
    sim.AddLayer("Ge_square_hole", ge_hole_layer_height_um, "Ge")
    sim.SetRegionRectangle(
        "Ge_square_hole",
        "Air",
        Center=(0.0, 0.0),
        Angle=0.0,
        Halfwidths=(0.5 * ge_hole_width_um, 0.5 * ge_hole_width_um),
    )
    sim.AddLayer("MoO3", moo3_height_um, "MoO3")
    sim.AddLayer("WSM", wsm_height_um, "WSM")
    sim.AddLayer("Ag", ag_height_um, "Ag")
    return sim


def wavelength_grid(polarization: str) -> np.ndarray:
    grids = []
    for _, _, (lower_um, upper_um) in peak_specs[polarization]:
        intervals = int(np.ceil((upper_um - lower_um) / wavelength_step_um))
        grids.append(np.linspace(lower_um, upper_um, intervals + 1))
    return np.unique(np.concatenate(grids))


def solve_polarization(polarization: str) -> np.ndarray:
    wavelengths_um = wavelength_grid(polarization)
    return solve_fr(
        rcwa=asyrcwa,
        build_simulation=build_simulation,
        wavelengths_um=wavelengths_um,
        polarizations=(polarization,),
        angles_deg=angles_deg,
        phi_deg=phi_deg,
        workers_per_angle=workers_per_angle,
    )


def measure_q_factors(polarization: str, spectrum: np.ndarray) -> list[dict[str, object]]:
    rows = np.sort(spectrum[spectrum["pol"] == polarization], order="lambda_um")
    results: list[dict[str, object]] = []
    for channel, observable, window_um in peak_specs[polarization]:
        peak = measure_peak(
            rows["lambda_um"],
            rows[observable],
            window_um=window_um,
        )
        quantity = "absorptivity_A_plus_8deg" if observable == "A" else "emissivity_e_plus_8deg"
        results.append({
            "channel": channel,
            "polarization": polarization,
            "observable": observable,
            "quantity": quantity,
            "peak_wavelength_um": peak.wavelength_um,
            "peak_value": peak.value,
            "peak_percent": 100.0 * peak.value,
            "left_half_max_um": peak.left_half_max_um,
            "right_half_max_um": peak.right_half_max_um,
            "fwhm_um": peak.fwhm_um,
            "q_factor": peak.wavelength_um / peak.fwhm_um,
            "theta_deg": theta_deg,
            "twist_deg": moo3_parameters["twist_deg"],
            "harmonic_order_x": orders[0],
            "harmonic_order_y": orders[1],
        })
    return results


def _complex_component(rows: np.ndarray, name: str) -> np.ndarray:
    selected = rows[rows["component"] == name]
    selected = np.sort(selected, order=["iv", "iu"])
    return (
        np.asarray(selected["value_re"], dtype=float)
        + 1j * np.asarray(selected["value_im"], dtype=float)
    )


def mean_normal_flux(
    simulation: object,
    wavelength_um: float,
    polarization: str,
    theta_deg: float,
    z_um: float,
) -> float:
    """Return unit-cell averaged +z Poynting flux at one z plane.

    The field backend uses a physical unit-amplitude incident wave.  For the
    Air superstrate used here, its incident flux is 0.5*cos(theta), in the
    same normalized E/H units as the reconstructed field.
    """
    rows = simulation.GetFieldPlane(
        float(wavelength_um),
        polarization,
        float(theta_deg),
        phi_deg,
        ["Ex", "Ey", "Hx", "Hy"],
        "xy",
        -0.5 * period_um,
        0.5 * period_um,
        field_grid_points,
        -0.5 * period_um,
        0.5 * period_um,
        field_grid_points,
        float(z_um),
        Workers=workers,
    )
    ex = _complex_component(rows, "Ex")
    ey = _complex_component(rows, "Ey")
    hx = _complex_component(rows, "Hx")
    hy = _complex_component(rows, "Hy")
    if not all(len(value) == field_grid_points * field_grid_points for value in (ex, ey, hx, hy)):
        raise RuntimeError("incomplete MoO3 field plane")
    sz = 0.5 * np.real(ex * np.conj(hy) - ey * np.conj(hx))
    sz = sz.reshape(field_grid_points, field_grid_points)
    cell_axis = np.linspace(-0.5 * period_um, 0.5 * period_um, field_grid_points)
    integrate = getattr(np, "trapezoid", np.trapz)
    cell_integral = integrate(
        integrate(sz, cell_axis, axis=1),
        cell_axis,
        axis=0,
    )
    incident_flux = 0.5 * np.cos(np.deg2rad(theta_deg))
    return float(cell_integral / (period_um * period_um) / incident_flux)


def measure_layer_flux(
    polarization: str,
    peak: dict[str, object],
) -> dict[str, object]:
    """Measure entering, exiting, and absorbed MoO3/WSM power at one peak.

    For an emission peak labelled at +theta, the exact time-reversed channel
    is solved at -theta.  This is the same channel pairing used by solve_fr.
    """
    analysis_theta_deg = (
        theta_deg if peak["observable"] == "A" else -theta_deg
    )
    simulation = build_simulation(asyrcwa)
    moo3_top_flux = mean_normal_flux(
        simulation,
        float(peak["peak_wavelength_um"]),
        polarization,
        analysis_theta_deg,
        moo3_top_um + field_boundary_offset_um,
    )
    moo3_bottom_flux = mean_normal_flux(
        simulation,
        float(peak["peak_wavelength_um"]),
        polarization,
        analysis_theta_deg,
        moo3_bottom_um - field_boundary_offset_um,
    )
    wsm_bottom_flux = mean_normal_flux(
        simulation,
        float(peak["peak_wavelength_um"]),
        polarization,
        analysis_theta_deg,
        wsm_bottom_um - field_boundary_offset_um,
    )
    peak["analysis_theta_deg"] = analysis_theta_deg
    peak["moo3_flux_enter_fraction"] = moo3_top_flux
    peak["moo3_flux_exit_fraction"] = moo3_bottom_flux
    peak["moo3_absorbed_fraction"] = moo3_top_flux - moo3_bottom_flux
    peak["wsm_flux_enter_fraction"] = moo3_bottom_flux
    peak["wsm_flux_exit_fraction"] = wsm_bottom_flux
    peak["wsm_absorbed_fraction"] = moo3_bottom_flux - wsm_bottom_flux
    return peak


def export_results(
    polarization: str,
    spectrum: np.ndarray,
    results: list[dict[str, object]],
) -> None:
    q_path = q_data_paths[polarization]
    q_path.parent.mkdir(parents=True, exist_ok=True)
    with q_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=tuple(results[0]))
        writer.writeheader()
        writer.writerows(results)

    line_shape_path = line_shape_paths[polarization]
    rows = np.sort(spectrum[spectrum["pol"] == polarization], order="lambda_um")
    with line_shape_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow((
            "lambda_um",
            "absorptivity_A_plus_8deg",
            "emissivity_e_plus_8deg",
            "nonreciprocity_abs_A_minus_e",
        ))
        for row in rows:
            writer.writerow((
                float(row["lambda_um"]),
                float(row["A"]),
                float(row["emissivity_same_channel"]),
                float(row["eta"]),
            ))
    print(f"Saved {q_path}.")
    print(f"Saved {line_shape_path}.")

    energy_path = energy_data_paths[polarization]
    with energy_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output,
            fieldnames=(
                "channel",
                "polarization",
                "observable",
                "peak_wavelength_um",
                "peak_value",
                "analysis_theta_deg",
                "moo3_flux_enter_fraction",
                "moo3_flux_exit_fraction",
                "moo3_absorbed_fraction",
                "wsm_flux_enter_fraction",
                "wsm_flux_exit_fraction",
                "wsm_absorbed_fraction",
            ),
        )
        writer.writeheader()
        for result in results:
            writer.writerow({
                key: result[key]
                for key in writer.fieldnames
            })
    print(f"Saved {energy_path}.")


def main() -> dict[str, list[dict[str, object]]]:
    print(f"Using asyrcwa backend from {asyrcwa.module_directory()}.")
    all_results: dict[str, list[dict[str, object]]] = {}
    for polarization in ("TE", "TM"):
        spectrum = solve_polarization(polarization)
        results = measure_q_factors(polarization, spectrum)
        for result in results:
            measure_layer_flux(polarization, result)
        export_results(polarization, spectrum, results)
        all_results[polarization] = results
        for result in results:
            print(
                f"{result['channel']}: lambda0={result['peak_wavelength_um']:.8f} um, "
                f"FWHM={result['fwhm_um']:.8f} um, Q={result['q_factor']:.4f}, "
                f"theta_field={result['analysis_theta_deg']:+g} deg, "
                f"MoO3 in/abs={result['moo3_flux_enter_fraction']:.6f}/"
                f"{result['moo3_absorbed_fraction']:.6f}, "
                f"WSM abs={result['wsm_absorbed_fraction']:.6f}"
            )
    return all_results


if __name__ == "__main__":
    main()

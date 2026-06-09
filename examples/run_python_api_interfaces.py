from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.runtime import cRCWA, module_directory, timed_step


wavelengths_um = np.array([0.90, 1.00, 1.10])
angles_deg = np.array([0.0, 8.0, 16.0])
angle_polarizations = ["TE", "TM", "TE"]
orders = (1, 1)
workers = 2


def main() -> None:
    rcwa = cRCWA()
    sim = build_simulation(rcwa)
    harmonic_count = (2 * orders[0] + 1) * (2 * orders[1] + 1)
    channel_count = 2 * harmonic_count

    print(f"Using rcwa_cpp from {module_directory()}.")
    print(
        "Python API interface example: "
        f"orders={orders}, harmonics={harmonic_count}, workers={workers}."
    )

    with timed_step("solve spectrum totals"):
        totals = sim.GetSpectrum(wavelengths_um, ["TE", "TM"], Workers=workers)

    with timed_step("solve diffraction orders"):
        orders_te = sim.GetDiffractionOrders(wavelengths_um, ["TE"], Workers=workers)
        angle_orders = sim.GetDiffractionOrdersForAngles(
            wavelengths_um,
            angles_deg,
            ["TE"],
            Workers=workers,
        )
        pair_orders = sim.GetDiffractionOrdersForAnglePolarizationPairs(
            wavelengths_um,
            angles_deg,
            angle_polarizations,
            Workers=workers,
        )

    with timed_step("solve S-parameters and zero-order amplitudes"):
        sparams = sim.GetSParameters(1.0, Theta=5.0, Phi=0.0)
        zero = sim.GetZeroOrderAmplitudes(
            wavelengths_um,
            Theta=5.0,
            Phi=0.0,
            Workers=workers,
        )

    with timed_step("solve tensor-mu grating"):
        tensor_mu_totals = build_tensor_mu_simulation(rcwa).GetSpectrum(
            np.array([1.0]),
            ["TE"],
            Workers=workers,
        )

    assert len(totals) == len(wavelengths_um) * 2
    assert len(orders_te) == len(wavelengths_um) * harmonic_count
    assert len(angle_orders) == len(wavelengths_um) * len(angles_deg) * harmonic_count
    assert len(pair_orders) == len(wavelengths_um) * len(angles_deg) * harmonic_count
    assert len(sparams) == 4 * channel_count * channel_count
    assert len(zero) == len(wavelengths_um) * 8
    assert len(tensor_mu_totals) == 1
    assert np.isfinite(float(tensor_mu_totals["conservation"][0]))

    report_totals(totals)
    report_tensor_mu(tensor_mu_totals)
    report_diffraction_orders(orders_te, angle_orders, pair_orders)
    report_sparameters(sparams)
    report_zero_order(zero)


def build_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(1.0, 1.0),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    sim.SetMaterial("air", 1.0 + 0.0j)
    sim.SetMaterial("film", 2.25 + 0.0j)
    sim.SetSuperstrate("air")
    sim.SetSubstrate("air")
    sim.AddLayer("film", 0.20, "film")
    sim.SetExcitationPlanewave((5.0, 0.0), 1.0 + 0.0j, 0.0 + 0.0j)
    return sim


def build_tensor_mu_simulation(rcwa: object) -> object:
    sim = rcwa.New(
        Lattice=(1.0, 1.0),
        Orders=orders,
        LatticeTruncation="Parallelogramic",
    )
    eps = np.diag([2.25 + 0.0j, 2.56 + 0.0j, 2.89 + 0.0j])
    eps[0, 2] = eps[2, 0] = 0.05 + 0.0j
    mu = np.diag([1.05 + 0.0j, 1.12 + 0.0j, 0.97 + 0.0j])
    mu[0, 2] = mu[2, 0] = 0.02 + 0.0j
    sim.SetMaterial("air", 1.0 + 0.0j)
    sim.SetMaterial("magnetic", eps, Mu=mu)
    sim.SetSuperstrate("air")
    sim.SetSubstrate("air")
    sim.AddGratingLayer("tensor_mu_grating", 0.16, "magnetic", "air", 0.45)
    sim.SetExcitationPlanewave((7.0, 0.0), 1.0 + 0.0j, 0.0 + 0.0j)
    return sim


def report_totals(rows: np.ndarray) -> None:
    center = rows[np.isclose(rows["lambda_um"], 1.0)]
    print("Total spectra at lambda=1.0 um:")
    for row in center:
        print(
            f"  {str(row['pol'])}: R={float(row['R']):.6f}, "
            f"T={float(row['T']):.6f}, conservation={float(row['conservation']):.6f}"
        )


def report_tensor_mu(rows: np.ndarray) -> None:
    row = rows[0]
    print(
        "Tensor-mu grating at lambda=1.0 um: "
        f"R={float(row['R']):.6f}, T={float(row['T']):.6f}, "
        f"conservation={float(row['conservation']):.6f}"
    )


def report_diffraction_orders(
    orders_te: np.ndarray,
    angle_orders: np.ndarray,
    pair_orders: np.ndarray,
) -> None:
    print(
        "Diffraction-order rows: "
        f"single={len(orders_te)}, angles={len(angle_orders)}, pairs={len(pair_orders)}"
    )
    zero_order = orders_te[
        (orders_te["m"] == 0)
        & (orders_te["n"] == 0)
        & np.isclose(orders_te["lambda_um"], 1.0)
    ]
    if len(zero_order):
        row = zero_order[0]
        print(
            f"  TE zero order at lambda=1.0 um: "
            f"R={float(row['R']):.6f}, T={float(row['T']):.6f}"
        )


def report_sparameters(rows: np.ndarray) -> None:
    s21_te = rows[
        (rows["block"] == "S21")
        & (rows["out_m"] == 0)
        & (rows["out_n"] == 0)
        & (rows["in_m"] == 0)
        & (rows["in_n"] == 0)
        & (rows["out_pol"] == "TE")
        & (rows["in_pol"] == "TE")
    ]
    if len(s21_te) != 1:
        raise RuntimeError(f"expected one zero-order TE->TE S21 row, got {len(s21_te)}")
    row = s21_te[0]
    value = complex(float(row["value_re"]), float(row["value_im"]))
    print(f"S21 TE->TE zero-order amplitude at lambda=1.0 um: {value:.6g}")


def report_zero_order(rows: np.ndarray) -> None:
    t_te = rows[
        (rows["block"] == "T")
        & (rows["out_pol"] == "TE")
        & (rows["in_pol"] == "TE")
    ]
    if len(t_te) != len(wavelengths_um):
        raise RuntimeError(f"expected {len(wavelengths_um)} T TE->TE rows, got {len(t_te)}")
    order = np.argsort(t_te["lambda_um"])
    magnitudes = t_te["magnitude"][order]
    print("Zero-order |T_TE,TE|:", np.array2string(magnitudes, precision=6))


if __name__ == "__main__":
    main()

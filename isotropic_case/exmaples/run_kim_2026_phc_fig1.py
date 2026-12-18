"""Reproduce Kim et al., Photonics and Nanostructures 72 (2026), Fig. 1.

The paper omits the hole radius. The 0.25 um default is an explicit assumption
from fancompute/rcwa4d's example1-scattering-matrix.ipynb, not a paper parameter.
All lengths are micrometres. The 0.3 um silica layer is finite, with air below.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

reference_data = root / "data/kim_2026_phc_fig1_paper_vector_curves.npz"
reference_image = root / "isotropic_case/images/kim_2026_phc_fig1_paper.png"


def build_simulation(order=1, bilayer=False, radius=0.25, formulation="analytic", rectangles=80):
    sim = sRCWA.new(Lattice=(1.0, 1.0), Orders=(order, order))
    for name, epsilon in (("Air", 1.0), ("Slab", 4.0), ("Silica", 1.45**2)):
        sim.setMaterial(name, epsilon)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")
    sim.addLayer("phc", 0.2, "Slab")
    sim.setRegionCircle("phc", "Air", Center=(0.0, 0.0), Radius=radius, Rectangles=rectangles)
    if formulation == "analytic":
        sim.setFourierConvergenceOptions(AnalyticCircularGeometry=True)
    elif formulation == "auto":
        sim.setFourierConvergenceOptions(LiOrder="Auto")
    elif formulation != "ordered":
        raise ValueError(formulation)
    if bilayer:
        sim.addLayer("silica", 0.3, "Silica")
    sim.setExcitationPlanewave((0.0, 0.0))
    return sim


def extract_reference(pdf_path):
    """Extract vector line vertices, not original author simulation arrays."""
    import pymupdf

    doc = pymupdf.open(pdf_path)
    page = doc[2]
    drawings = page.get_drawings()
    panels = {
        "a": (21, 331.9171753, 429.3551636, 123.7530060, 61.8470039),
        "b": (134, 331.9172363, 429.3552246, 209.1839752, 147.2789764),
        "c": (85, 448.8431396, 546.2831421, 123.7529907, 61.8469887),
        "d": (198, 448.8432007, 546.2832031, 209.1839447, 147.2789459),
    }
    arrays = {}
    for panel, (start, xmin, xmax, yzero, yone) in panels.items():
        for offset, method in enumerate(("FDTD", "FEM", "RCWA")):
            drawing = drawings[start + offset]
            assert len(drawing["items"]) > 100
            vertices = []
            for item in drawing["items"]:
                if item[0] != "l":
                    raise ValueError("Unexpected non-linear reference path")
                vertices.extend([(point.x, point.y) for point in item[1:]])
            points = np.unique(np.asarray(vertices), axis=0)
            points[:, 0] = 1.0 + (points[:, 0] - xmin) / (xmax - xmin)
            points[:, 1] = (yzero - points[:, 1]) / (yzero - yone)
            arrays[f"{panel}_{method}"] = points
    reference_data.parent.mkdir(parents=True, exist_ok=True)
    reference_image.parent.mkdir(parents=True, exist_ok=True)
    np.savez(reference_data, **arrays)
    page.get_pixmap(matrix=pymupdf.Matrix(3, 3), clip=pymupdf.Rect(305, 52, 551, 234)).save(
        reference_image)
    return arrays


def solve(wavelengths, **kwargs):
    rows = build_simulation(**kwargs).spectrum(wavelengths, ("TE", "TM"), Workers=4)
    return {pol: rows[rows["pol"] == pol] for pol in ("TE", "TM")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path)
    parser.add_argument("--orders", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--points", type=int, default=1001)
    parser.add_argument("--radius", type=float, default=0.25)
    parser.add_argument("--formulation", choices=["analytic", "auto", "ordered"], default="analytic")
    parser.add_argument("--rectangles", type=int, default=80)
    args = parser.parse_args()
    spectra = root / f"data/kim_2026_phc_fig1_spectra_{args.formulation}.npz"
    report = root / f"data/kim_2026_phc_fig1_summary_{args.formulation}.json"
    spectra.parent.mkdir(parents=True, exist_ok=True)
    if args.pdf:
        extract_reference(args.pdf)
    wavelengths = np.linspace(1, 2, args.points)
    # The exterior Rayleigh threshold at exactly lambda=a is singular.
    wavelengths[0] = 1.000001
    # At lambda=n_silica*a the uniform silica layer has an exact grazing mode.
    # Evaluate the nearby limit; this is a wavelength shift, not artificial loss.
    wavelengths[np.isclose(wavelengths, 1.45, rtol=0, atol=1e-12)] += 1e-8
    arrays = {}
    summary = {"radius_um_assumed": args.radius, "formulation": args.formulation,
               "backend": str(sRCWA.extDir()), "runs": []}
    for order in args.orders:
        for bilayer in (False, True):
            start = time.perf_counter()
            result = solve(wavelengths, order=order, bilayer=bilayer, radius=args.radius,
                           formulation=args.formulation, rectangles=args.rectangles)
            key = f"{'bilayer' if bilayer else 'single'}_N{order}"
            for pol, rows in result.items():
                arrays[f"{key}_{pol}"] = rows
            entry = {"key": key, "seconds": time.perf_counter() - start,
                     "energy_error": float(max(np.max(abs(v['R'] + v['T'] - 1)) for v in result.values())),
                     "TE_TM_max_difference": float(np.max(abs(result['TE']['R'] - result['TM']['R'])))}
            summary["runs"].append(entry)
            print(entry, flush=True)
            np.savez(spectra, **arrays)
            report.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

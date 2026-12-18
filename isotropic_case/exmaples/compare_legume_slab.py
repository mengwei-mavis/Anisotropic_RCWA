"""Open square-hole slab benchmark against Legume 1.0.3 (optional legume-gme).

GME predicts the seeds at nonzero k. RCWA then solves the outgoing problem
independently at each point, including Gamma. Lengths are in micrometres.
"""

import csv
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

THICKNESS = 0.35
WIDTH = 0.32
EPSILON = 4.0
KX = np.array([0.002, 0.004])


def legume_poles(gmax):
    import legume

    slab = legume.PhotCryst(legume.Lattice("square"))
    slab.add_layer(d=THICKNESS, eps_b=EPSILON)
    slab.add_shape(legume.Square(eps=1.0, a=WIDTH))
    gme = legume.GuidedModeExp(slab, gmax=gmax)
    gme.run(kpoints=2*np.pi*np.vstack((KX, np.zeros_like(KX))),
            gmode_inds=[0, 1, 2, 3], numeig=10, gmode_step=1e-3, verbose=False)
    # Legume reports a positive decay in a/lambda. RCWA uses exp(-i omega t).
    poles = 2*np.pi*(gme.freqs - 1j*gme.freqs_im)
    rows = []
    for row in poles:
        pair = row[(row.real > 3.9) & (row.real < 4.05)]
        if pair.size != 2 or np.any(pair.imag >= 0):
            raise RuntimeError("Expected two radiating GME modes in the comparison window")
        rows.append(pair[np.argsort(pair.real)])
    return np.asarray(rows)


def rcwa_bands(order, seeds):
    sim = sRCWA.new(Lattice=(1., 1.), Orders=(order, order))
    sim.setMaterial("core", EPSILON)
    sim.setMaterial("air", 1.)
    sim.addLayer("film", THICKNESS, "core")
    sim.setRegionRectangle("film", "air", Center=(0., 0.), Angle=0,
                           Halfwidths=(WIDTH/2, WIDTH/2))
    thz = 299.792458/(2*np.pi)
    return sRCWA.metasurfaceBands(sim, (3.9*thz, 4.05*thz), SeedsTHz=seeds*thz,
                                  Path=[(0., 0.), (KX[-1], 0.)], PointsPerSegment=2,
                                  SeedPoint=1, StoreModes=True)


def main():
    reference = legume_poles(7.1)
    output = root / "data/compare_legume_slab.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["order", "kx_reduced", "band", "k0_gme", "k0_rcwa",
                         "Q_gme", "Q_rcwa", "relative_frequency_error", "relative_Q_error",
                         "te_flux", "tm_flux", "quality_status", "residual"])
        for order in (2, 3, 4, 5):
            bands = rcwa_bands(order, reference[0])
            if not bands.resolved.all() or not np.all(bands.quality_status[0] == "bic_candidate"):
                raise RuntimeError((order, bands.status, bands.quality_status))
            for i, kx in enumerate(bands.bloch_vectors[:, 0]):
                for j in range(2):
                    mode = bands.mode(i, j)
                    channels = mode.radiationChannels()
                    te = sum(c["te_flux"] for c in channels)
                    tm = sum(c["tm_flux"] for c in channels)
                    k0, q = mode.k0.real, mode.quality_factor
                    freq_ref = q_ref = df = dq = np.nan
                    if i:
                        pole = reference[i-1, j]
                        freq_ref = pole.real
                        q_ref = -freq_ref/(2*pole.imag)
                        df, dq = k0/freq_ref-1, q/q_ref-1
                        if not (te > 0 and abs(tm) < 1e-10*te and np.isfinite(dq)):
                            raise RuntimeError("Unexpected radiation channels or linewidth")
                    writer.writerow([order, kx, j, freq_ref, k0, q_ref, q, df, dq,
                                     te, tm, mode.quality_status, mode.residual])
            print(order, bands.frequency_thz[1], bands.quality_factor[1])
    print(output)


if __name__ == "__main__":
    main()

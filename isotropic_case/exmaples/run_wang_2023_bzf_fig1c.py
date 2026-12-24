"""Wang et al., Nat. Commun. 14, 2811 (2023), Fig. 1(c), sRCWA open slab.
https://doi.org/10.1038/s41467-023-38367-y
"""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

stem = "wang_2023_bzf_fig1c"
plot_path = root / f"isotropic_case/images/{stem}.png"
data_path = root / f"data/{stem}.csv"
check_path = root / f"data/{stem}_upper_modes.csv"

ax_um, ay_um = 140., 120.
thickness_um, radius_um = 200., 40.
delta_um = 1.
c_um_thz = 299.792458
workers = 8


def membrane(doubled, gap_change=delta_um, order=2):
    factor = 2 if doubled else 1
    sim = sRCWA.new(Lattice=(factor*ax_um, ay_um), Orders=(factor*order, order))
    sim.setMaterial("Air", 1.0)
    sim.setMaterial("Si", 11.9)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")
    sim.addLayer("slab", thickness_um, "Si")
    offset = (ax_um - gap_change)/2
    for x in (-offset, offset) if doubled else (0.,):
        sim.setRegionCircle("slab", "Air", Center=(x, 0.), Radius=radius_um, Rectangles=160)
    sim.setFourierConvergenceOptions(LiOrder="Auto")
    return sim


# Starting estimates (THz) for the even-z poles. Each tuple gives the band,
# path endpoints, seed location (in hundredths of kx*ax/(2*pi)), and seed.
# Paths crossing a radiation threshold are split at the change of sheet.
primitive = [
    ("TE1", 1, 50, 50, .3717), ("TE2", 26, 50, 50, .5575),
    ("TE3", 19, 50, 50, .5993), ("TE4", 0, 50, 50, .6254),
    ("TE5", 0, 50, 50, .63555),
    ("leaky_y", 0, 25, 0, .529-.056j), ("leaky_x", 0, 25, 0, .542-.059j),
]
perturbed = [
    ("TE11", 0, 25, 0, .37185-.000003j), ("TE21", 0, 25, 0, .55875),
    ("TE31", 0, 25, 0, .60087-.00002j), ("TE41", 0, 25, 0, .6256-.00002j),
    ("TE51", 0, 25, 0, .63737), ("TE10", 1, 25, 15, .172),
    ("TE30", 19, 25, 19, .39948), ("TE40", 0, 25, 0, .7711),
    ("TE50", 0, 25, 0, .84355-.0011j),
    ("leaky_y", 0, 25, 0, .529-.056j), ("leaky_x", 0, 25, 0, .542-.059j),
]


def track(job):
    doubled, (name, first, last, at, seed) = job
    factor = 2 if doubled else 1
    path = [(factor * i/100, 0.) for i in (first, last)]
    density = 2 if name == "TE30" else 1
    b = sRCWA.metasurfaceBands(
        membrane(doubled), (.001, .87), SeedsTHz=[seed], SeedPoint=density*(at-first),
        Path=path, PointsPerSegment=density*(last-first), MaxDecayTHz=.12)
    k = b.bloch_vectors[:, 0] / factor
    f = b.frequency_thz[:, 0]
    valid = b.resolved[:, 0] & (b.residual[:, 0] < 1e-8)
    print(f"{factor*ax_um:g} um {name}  {valid.sum()}/{len(k)}", flush=True)
    return (doubled, name, k, np.where(valid, f, np.nan), b.k0[:, 0].imag,
            b.residual[:, 0], b.overlap[:, 0], b.status[:, 0])


def save_data(results):
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with data_path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["period_x_um", "delta_L_um", "band", "kx_ax_over_2pi",
                    "frequency_THz", "imag_k0_rad_per_um", "residual", "overlap", "status"])
        for doubled, name, *arrays in results:
            for row in zip(*arrays):
                w.writerow([ax_um*(1+doubled), delta_um*doubled, name, *row])


def parity(mode):
    # Polar-vector reflection flips the component normal to the mirror.
    p = np.array([[44., 25., 77.], [47., -18., 44.], [22., 42., 63.]])
    y, z = p.copy(), p.copy()
    y[:, 1] *= -1
    z[:, 2] = thickness_um - z[:, 2]
    field = mode.fields(np.vstack((p, y, z)))[:, :3]
    e, ey, ez = np.split(field, 3)

    def overlap(reflected):
        return np.vdot(e, reflected).real / (np.linalg.norm(e)*np.linalg.norm(reflected))

    return overlap(ey*[1, -1, 1]), overlap(ez*[1, 1, -1])


def check_upper():
    """Enumerate nearby poles, then refine the lowest even-y, even-z Gamma pole."""
    records = []
    seed = None
    for order in (2, 3, 4):
        # At higher orders the second path point is only a local continuation check.
        b = sRCWA.metasurfaceBands(
            membrane(False, order=order), (.68, .872), SeedsTHz=seed,
            Path=[(0., 0.), (.14 if seed is None else .001, 0.)],
            PointsPerSegment=1, MaxDecayTHz=.10, Quadrature=6, StoreModes=True)
        candidates = []
        for i, j in zip(*np.nonzero(np.isfinite(b.k0))):
            if not b.resolved[i, j] or b.residual[i, j] > 1e-8:
                continue
            f = b.k0[i, j]*c_um_thz/(2*np.pi)
            py, pz = parity(b.mode(i, j))
            records.append([order, b.bloch_vectors[i, 0], f.real, f.imag,
                            py, pz, b.residual[i, j], b.search_status[i]])
            if i == 0 and py > .99 and pz > .99:
                candidates.append(f)
        if not candidates:
            raise RuntimeError(f"Even Gamma mode unresolved at order {order}")
        seed = min(candidates, key=lambda f: f.real)
        print(f"Order {order}: even-y, even-z Gamma pole {seed:.8f} THz", flush=True)
    check_path.parent.mkdir(parents=True, exist_ok=True)
    with check_path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["order", "kx_ax_over_2pi", "frequency_THz", "imag_f_THz",
                    "mirror_y_E", "mirror_z_E", "residual", "search_status"])
        w.writerows(records)


def plot(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    fig, ax = plt.subplots(figsize=(7.2, 6.8), layout="constrained")
    light = c_um_thz / ax_um
    ymax = .87  # Include TE5 near Gamma, above the 0.8 THz limit of Fig. 1(c).
    k = np.linspace(0., .5, 501)
    x = k[:251]
    ax.fill_between(x, light*x, np.minimum(ymax, light*(.5-x)), color="#f1f2f4")
    ax.fill_between(x, np.minimum(ymax, light*(.5-x)), ymax, color="#eadcd1")
    right = k[250:]
    ax.fill_between(right, np.minimum(ymax, light*right), ymax, hatch="///",
                    facecolor="#f5f5f5", edgecolor="#c5c5c5", linewidth=0)
    ax.plot(k, light*k, color="#ba3134", lw=1)
    ax.plot(x, light*(.5-x), color="#777777", lw=.9)
    ax.axvline(.25, color="#727980", ls="--", lw=.9)
    for doubled, name, q, f, *_ in results:
        if doubled:
            ax.plot(q, f, color="#de6c13", lw=1.6, label=r"280 $\mu$m  ($\Delta L=1\ \mu$m)"
                    if name == "TE11" else None)
        else:
            ax.scatter(q, f, s=15, facecolors="none", edgecolors="#154d79", lw=1.1,
                       zorder=3, label=r"140 $\mu$m  (unperturbed)" if name == "TE1" else None)
    colors = ["#ce4841", "#1388ac", "#399255", "#e69423", "#754697"]
    for doubled in (False, True):
        xpos = 0 if doubled else .5
        by_name = {name: f for is_double, name, _, f, *_ in results if is_double == doubled}
        names = [f"TE{m}1" if doubled else f"TE{m}" for m in range(1, 6)]
        freq = [by_name[name][0 if doubled else -1] for name in names]
        if not np.isfinite(freq).all() or not np.all(np.diff(freq) > 0):
            raise RuntimeError("Five distinct endpoint poles were not resolved")
        print("Gamma" if doubled else "X", np.round(freq, 6))
        ax.scatter(np.full(5, xpos), freq, color=colors, s=24, edgecolors="black",
                   linewidths=.7, clip_on=False, zorder=5)
        for name, f, dy in zip(names, freq, (8, 5, -9, -1, 10)):
            ax.annotate(r"$\mathrm{TE}_{" + name[2:] + "}$", xy=(xpos, f),
                        xytext=(20 if doubled else -21, dy), textcoords="offset points",
                        ha="center", va="center", fontsize=8, zorder=6,
                        bbox=dict(fc="white", ec="none", alpha=.9, pad=.3))
    q11, f11 = next((q, f) for d, name, q, f, *_ in results if d and name == "TE11")
    ax.annotate("Band folding", xy=(.19, np.interp(.19, q11, f11)),
                xytext=(.30, .36), ha="center",
                arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=.25"))
    ax.text(.081, .226, "Light line", rotation=58, color="#983636", fontsize=9)
    ax.text(.02, .854, r"$\mathrm{TE}_{50}$", fontsize=9, va="center")
    ax.set(xlim=(0, .5), ylim=(0, ymax), ylabel="Frequency (THz)",
           xticks=[0, .25, .5], xticklabels=[r"$\Gamma$", r"$X^\prime$", r"$X$"])
    ax.set_xlabel(r"Bloch wave vector along $\Gamma$–$X$")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=2, frameon=False)
    inset = ax.inset_axes([.665, .053, .287, .24])
    inset.set_aspect("equal")
    inset.set_axis_off()
    h = ax_um / ay_um
    inset.set(xlim=(-.63, .75), ylim=(-.72, .78))
    for left in (-.5, .25):
        inset.add_patch(Rectangle((left, -h/2), .25, h, color="#d6e3ef"))
    for w, ls in [(1, "-"), (.5, "--")]:
        inset.add_patch(Rectangle((-w/2, -h/2), w, h, fill=False, ls=ls, lw=1.1))
    inset.axhline(0, color="#8a939b", lw=.7, ls=":")
    inset.axvline(0, color="#8a939b", lw=.7, ls=":")
    for u, v, name in [(0, 0, r"\Gamma"), (.25, 0, "X'"), (.5, 0, "X"),
                       (.25, h/2, "M'"), (.5, h/2, "M")]:
        inset.plot(u, v, "ko", ms=3)
        inset.annotate(f"$ {name}$", (u, v), xytext=(1, 4 if v else -12),
                       textcoords="offset points", fontsize=9)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    plt.close(fig)


def main():
    jobs = [(False, spec) for spec in primitive] + [(True, spec) for spec in perturbed]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(track, jobs))
    save_data(results)
    plot(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-upper", action="store_true",
                        help="Check upper-mode parity and convergence instead of plotting")
    if parser.parse_args().check_upper:
        check_upper()
    else:
        main()

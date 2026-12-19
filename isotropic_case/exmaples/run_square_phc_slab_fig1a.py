"""Fig. 1(a): square-lattice perforated membrane, near Gamma along M-Gamma-X.

The caption specifies air holes. A separate comparison uses holes filled
with the same dielectric as the two half-spaces. All lengths are in um.
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

period = 0.550
thickness = 0.170
diameter = 0.250
n_slab, n_env = 1.975, 1.45
unit_thz = 299.792458 / period
orders = (2, 2)
workers = 8
q = np.linspace(-.12, .12, 49)
stem = "square_phc_slab_fig1a"
data_path = root / f"data/{stem}.csv"
plot_path = root / f"isotropic_case/images/{stem}.png"
field_path = root / f"isotropic_case/images/{stem}_hz.png"


def membrane(n_hole):
    sim = sRCWA.new(Lattice=(period, period), Orders=orders)
    sim.setMaterial("slab", n_slab**2)
    sim.setMaterial("environment", n_env**2)
    sim.setMaterial("hole", n_hole**2)
    sim.setSuperstrate("environment")
    sim.setSubstrate("environment")
    sim.addLayer("membrane", thickness, "slab")
    sim.setRegionCircle("membrane", "hole", Center=(0., 0.),
                        Radius=diameter/2, Rectangles=160)
    sim.setFourierConvergenceOptions(LiOrder="Auto")
    return sim


def kpoint(x):
    # Signed plot coordinate, in units of 2*pi/period per Cartesian component.
    return (abs(x), max(0., -x))


def mirror_parity(mode):
    # For a polar vector the normal component flips under z reflection.
    points = period * np.array([[.31, .17, .06], [.08, .36, .09], [.26, -.21, .04]])
    mirrored = points.copy()
    mirrored[:, 2] = thickness - points[:, 2]
    e, em = np.split(mode.fields(np.vstack((points, mirrored)))[:, :3], 2)
    return np.vdot(e, em * [1, 1, -1]).real / (np.linalg.norm(e) * np.linalg.norm(em))


def solve_segment(job):
    n_hole, start, stop = job
    sim = membrane(n_hole)
    path = [kpoint(q[start]), kpoint(q[stop])]
    for quadrature in (6, 12):
        b = sRCWA.metasurfaceBands(
            sim, (.50*unit_thz, .75*unit_thz), Path=path, PointsPerSegment=stop-start,
            StoreModes=True, MaxDecayTHz=.021*unit_thz, Quadrature=quadrature)
        if np.all(b.search_status == "stable") and np.all(b.root_counts == 8):
            break
    else:
        raise RuntimeError(f"Check {n_hole=}, {path=}: {b.search_status}, {b.root_counts}")

    rows = []
    hz = None
    # Adjacent segments share their boundary point.
    for i in range(stop-start + int(stop == len(q)-1)):
        modes = {"TE": [], "TM": []}
        for j in np.flatnonzero(np.isfinite(b.k0[i])):
            parity = mirror_parity(b.mode(i, j))
            if not abs(parity) > .99 or not b.residual[i, j] < 1e-8:
                raise RuntimeError(f"Unresolved parity or root at {b.bloch_vectors[i]}")
            f = b.k0[i, j] * period / (2*np.pi)
            pol = "TE" if parity > 0 else "TM"
            if i == 0 and start == len(q)//2 and pol == "TE":
                if not modes["TE"] or f.real < min(r[0] for r in modes["TE"]):
                    hz = gamma_field(b.mode(i, j))
            modes[pol].append(
                (f.real, f.imag, b.frequency_thz[i, j], parity, b.residual[i, j],
                 b.quality_factor[i, j], b.quality_status[i, j]))
        for pol, roots in modes.items():
            if len(roots) != 4:
                raise RuntimeError(f"Unexpected {pol} count at {b.bloch_vectors[i]}")
            for rank, values in enumerate(sorted(roots), 1):
                rows.append((n_hole, q[start+i], *b.bloch_vectors[i], pol, rank, *values))
    return n_hole, rows, hz


def gamma_field(mode):
    """Set the phase at the hole center and normalize by the cell maximum."""
    u = np.linspace(-period/2, period/2, 101)
    x, y = np.meshgrid(u, u)
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, thickness/2)))
    hz = mode.fields(points)[:, 5].reshape(x.shape)
    peak = np.max(abs(hz))
    center = hz[len(u)//2, len(u)//2]
    if abs(center) <= 1e-10 * peak:
        raise ValueError("Cannot use a field node as the phase reference")
    return hz * np.exp(-1j * np.angle(center)) / peak


def solve():
    jobs = [(index, i, i+4) for index in (1., n_env) for i in range(0, len(q)-1, 4)]
    rows, fields = [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, batch, hz in pool.map(solve_segment, jobs):
            rows.extend(batch)
            if hz is not None:
                fields[index] = hz
    data_path.parent.mkdir(parents=True, exist_ok=True)
    with data_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("n_hole", "q", "kx_p_over_2pi", "ky_p_over_2pi", "polarization",
                         "frequency_rank", "p_over_lambda", "imag_f_p_over_c", "frequency_THz",
                         "mirror_z_E", "residual", "Q", "quality_status"))
        writer.writerows(rows)
    print(data_path)
    return rows, fields


def plot(rows, fields):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    from matplotlib.ticker import AutoMinorLocator

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.9), sharey=True, layout="constrained")
    for ax, index, title in zip(axes, (1., n_env), ("Air holes", "Cladding-filled holes")):
        for pol, style in (("TE", "-"), ("TM", "--")):
            f = np.array([r[6] for r in rows if r[0] == index and r[4] == pol]).reshape(len(q), 4)
            ax.plot(q, f, style, color="#182634", lw=1.25)
            if pol == "TE":
                center = f[len(q)//2, 0]
                part = abs(q) <= .032
                ax.plot(q[part], f[part, 0], color="#ca262c", lw=2.1)
                ax.scatter(0, center, s=30, c="#ca262c", zorder=4)
                print(f"{title}, Gamma TE1: p/lambda={center:.7f}, {center*unit_thz:.4f} THz")
        ax.set(xlim=(-.12, .12), ylim=(.50, .75), xticks=[-.12, 0, .12],
               xticklabels=["0.12", "0.00", "0.12"], xlabel=r"$k p\,/\,2\pi$")
        ax.set_title(rf"{title}   $n_{{\rm hole}}={index:g}$", fontsize=12, pad=10)
        ax.xaxis.set_minor_locator(AutoMinorLocator(4))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.text(.5, .048, r"$\mathrm{M}\ \leftarrow\ \Gamma\ \rightarrow\ \mathrm{X}$",
                ha="center", transform=ax.transAxes, fontsize=12)
        # Top view and the midplane field use the same cell and origin.
        cell = ax.inset_axes([.42, .839, .16, .15])
        cell.set(xlim=(-.5, .5), ylim=(-.5, .5), aspect="equal", xticks=[], yticks=[])
        cell.set_facecolor("#94c3cb")
        cell.add_patch(Circle((0, 0), diameter/(2*period), fc="white", ec="#285164", lw=.8))
        field = ax.inset_axes([.399, .118, .202, .202])
        im = field.imshow(fields[index].real, origin="lower", cmap="RdBu_r", vmin=-1, vmax=1,
                          extent=(-.5, .5, -.5, .5))
        field.add_patch(Circle((0, 0), diameter/(2*period), fc="none", ec="white", lw=.7))
        field.set_axis_off()
        bar = fig.colorbar(im, cax=ax.inset_axes([.621, .135, .014, .168]), ticks=[-1, 0, 1])
        bar.ax.tick_params(labelsize=8, length=2)
        bar.set_label(r"$\mathrm{Re}\,H_z$", rotation=0, labelpad=17)
    axes[0].set_ylabel(r"$\omega p\,/\,2\pi c$", fontsize=13)
    fig.suptitle("Square-lattice slab     |     TE solid, TM dashed     |     "
                 "p = 550 nm, t = 170 nm, d = 250 nm", fontsize=12)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    plt.close(fig)
    print(plot_path)

    fig, axes = plt.subplots(2, 2, figsize=(6.4, 6.3), layout="constrained")
    fig.suptitle(r"$\Gamma$   TE$_1$   |   Slab midplane, normalized by $\max |H_z|$")
    for row, index in zip(axes, (1., n_env)):
        hz = fields[index]
        mid = len(hz)//2
        row[0].set_ylabel(rf"$n_{{\rm hole}}={index:g}$", fontsize=12)
        for ax, values, cmap, lo in zip(row, (hz.real, abs(hz)), ("RdBu_r", "inferno"), (-1, 0)):
            im = ax.imshow(values, origin="lower", extent=(-.5, .5, -.5, .5),
                           cmap=cmap, vmin=lo, vmax=1)
            ax.add_patch(Circle((0, 0), diameter/(2*period), fill=False, ec="white", lw=1))
            ax.set(xticks=[], yticks=[])
            ax.text(0, 0, f"{values[mid, mid]:.3f}", ha="center", va="center",
                    color="white", bbox=dict(fc="black", ec="none", alpha=.65))
            fig.colorbar(im, ax=ax, shrink=.9)
    axes[0, 0].set_title(r"$\mathrm{Re}\,H_z$")
    axes[0, 1].set_title(r"$|H_z|$")
    fig.savefig(field_path, dpi=180)
    plt.close(fig)
    print(field_path)


if __name__ == "__main__":
    plot(*solve())

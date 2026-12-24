"""Wang et al., Nature Photonics 14, 623–628 (2020), Fig. 2a.
https://doi.org/10.1038/s41566-020-0658-1

Open Si3N4 membrane. Follow four even-z poles from the Gamma-X axis
along each row and display their real frequencies in ascending order.
The lowest of these is the paper's second TE-like band. The two middle
surfaces coincide at Gamma, where no individual mode identity is implied.
Run without arguments to solve and draw, or use --plot-only to read the CSV.
The CSV contains independent k points and the solver diagnostics. The NPZ
contains the expanded frequency_THz[surface, ky, kx] and 532 nm contour.
Increase --order and --steps separately for convergence studies.
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

stem = "wang_2020_sin_phc_fig2a"
image = root / f"isotropic_case/images/{stem}.png"
table = root / f"data/{stem}.csv"
grid = root / f"data/{stem}.npz"
a, radius, thickness, index = .380, .140, .120, 2.02  # lengths in um
c = 299.792458  # um THz
working = c / .532
limit = .15  # k a / (2 pi)
window = (490., 700.)
columns = ("order", "steps", "ix", "iy", "kx_a_2pi", "ky_a_2pi", "TE_surface",
           "frequency_THz", "imag_f_THz", "Q", "Qstatus", "mirror_z_E", "residual",
           "search_status", "branch_status", "overlap", "poles_in_window", "row_branch")


def membrane(order):
    sim = sRCWA.new(Lattice=(a, a), Orders=(order, order))
    sim.setMaterial("Air", 1.)
    sim.setMaterial("Si3N4", index**2)
    sim.setSuperstrate("Air")
    sim.setSubstrate("Air")
    sim.addLayer("slab", thickness, "Si3N4")
    sim.setRegionCircle("slab", "Air", Center=(0., 0.), Radius=radius, Rectangles=160)
    sim.setFourierConvergenceOptions(AnalyticCircularGeometry=True,
                                     PolarizationDecomposition=True, Resolution=16)
    return sim


def parity(mode):
    """Reflection about the midplane reverses the normal electric component."""
    p = a * np.array([[.31, .17, .06], [.08, .36, .09], [.26, -.21, .04]])
    q = p.copy()
    q[:, 2] = thickness - p[:, 2]
    e, reflected = np.split(mode.fields(np.vstack((p, q)))[:, :3], 2)
    return np.vdot(e, reflected * [1, 1, -1]).real / (np.linalg.norm(e) * np.linalg.norm(reflected))


def scan_row(ix, steps, order):
    # A C4v irreducible triangle. Include Gamma once on the first row.
    x = ix * limit / steps
    path = [(x, 0.), (x, x)]
    if ix == 1:
        path.insert(0, (0., 0.))
    sim = membrane(order)
    for quad in (6, 12):
        b = sRCWA.metasurfaceBands(sim, window, Path=path, PointsPerSegment=ix,
                                   StoreModes=True, MaxDecayTHz=30., Quadrature=quad)
        if np.all(b.search_status == "stable"):
            break
    else:
        raise RuntimeError(f"Unstable contour at {x=}: {b.search_status}")

    # New poles can enter near Rayleigh thresholds. Follow the solver's
    # field-overlap labels from ky=0, not the four lowest roots at each k.
    branches = None
    rows = []
    for i, k in enumerate(b.bloch_vectors):
        modes = []
        for j in np.flatnonzero(np.isfinite(b.k0[i])):
            if branches is not None and j not in branches:
                continue
            pz = parity(b.mode(i, j))
            if not (abs(pz) > .99 and b.residual[i, j] < 1e-8):
                raise RuntimeError(f"Unresolved mirror parity or pole at {k}")
            if pz > 0:
                if not b.resolved[i, j] and b.status[i, j] != "degenerate_subspace":
                    raise RuntimeError(f"Check mode assignment at {k}: {b.status[i, j]}")
                modes.append((b.frequency_thz[i, j], b.k0[i, j].imag*c/(2*np.pi),
                              b.Qfactor[i, j], b.Qstatus[i, j], pz, b.residual[i, j],
                              b.search_status[i], b.status[i, j], b.overlap[i, j], b.root_counts[i], j))
        modes.sort(key=lambda m: m[0])
        if branches is None:
            modes = modes[:4]
            branches = {mode[-1] for mode in modes}
        if len(modes) != 4:
            raise RuntimeError(f"Expected 4 TE-like poles at {k}, found {len(modes)}: {modes}")
        u, v = np.rint(k*steps/limit).astype(int)
        for rank, mode in enumerate(modes, 1):
            rows.append((order, steps, u, v, *k, rank, *mode))
    return rows


def solve(steps, order, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(scan_row, i, steps, order) for i in range(steps, 0, -1)]
        for job in as_completed(jobs):
            batch = job.result()
            rows.extend(batch)
            print(f"ix={batch[-1][2]:2d}  {len(rows)//4} independent k points", flush=True)
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(sorted(rows))
    print(table)


def load_surfaces():
    """Expand real frequencies by C4v. Keep only directly computed points in the CSV."""
    data = np.genfromtxt(table, names=True, delimiter=",", dtype=None, encoding="utf8")
    n = int(data["steps"][0])
    if (not np.all(data["order"] == data["order"][0]) or not np.all(data["steps"] == n)
            or not np.allclose(data["kx_a_2pi"], data["ix"] * limit / n)
            or not np.allclose(data["ky_a_2pi"], data["iy"] * limit / n)
            or len(data) != 2*(n+1)*(n+2) or np.any(data["search_status"] != "stable")
            or not np.all(data["mirror_z_E"] > .99) or not np.all(data["residual"] < 1e-8)):
        raise ValueError("Incomplete or invalid TE-like pole table")
    wedge = np.full((4, n+1, n+1), np.nan)
    wedge[data["TE_surface"]-1, data["ix"], data["iy"]] = data["frequency_THz"]
    i, j = np.abs(np.mgrid[-n:n+1, -n:n+1])
    f = wedge[:, np.maximum(i, j), np.minimum(i, j)]
    if not np.all(np.isfinite(f)) or not np.all(np.diff(f, axis=0) >= 0):
        raise ValueError("Missing or unordered frequencies")
    if not (f[0, n, n] > working > np.max(f[0, [0, -1]])):
        raise ValueError("No closed 532 nm contour around Gamma for this truncation")
    print(f"Order {data['order'][0]}  Gamma (THz): {f[:, n, n].round(5)}")
    print(f"532 nm: {working:.5f} THz; maximum residual: {max(data['residual']):.2e}")
    return np.linspace(-limit, limit, 2*n+1), f, int(data["order"][0])


def slab_inset(ax):
    """Orthographic view of a 2 x 2 patch with through holes."""
    from matplotlib.path import Path as MplPath
    from matplotlib.patches import PathPatch
    from matplotlib.collections import PolyCollection

    def xy(u, v, h=0.):
        return np.stack((1.53 + .148*(u-v), 1.50 + .083*(u+v) + .19*h), axis=-1)

    depth = thickness/a
    for end, color in [((1, -1), "#858e98"), ((-1, 1), "#adb6bf")]:
        ax.fill(*np.array([xy(-1,-1), xy(*end), xy(*end, -depth), xy(-1,-1,-depth)]).T,
                color=color, lw=0)
    outline = MplPath(xy(np.array([-1,1,1,-1,-1]), np.array([-1,-1,1,1,-1])))
    angle = np.linspace(0., -2*np.pi, 161)
    for u in (-.5, .5):
        for v in (-.5, .5):
            top = xy(u + radius/a*np.cos(angle), v + radius/a*np.sin(angle))
            hole = MplPath(top)
            outline = MplPath.make_compound_path(outline, hole)
            # Only the rear semicircle is visible through the aperture.
            t = np.linspace(-1., 1., 81)
            mid = xy(u,v)
            xx = mid[0]+.148*np.sqrt(2)*radius/a*t
            yy = mid[1]+.083*np.sqrt(2)*radius/a*np.sqrt(1-t*t)
            wall = np.column_stack((xx, yy))
            foot = wall - [0., .19*depth]
            faces = np.stack((wall[:-1], wall[1:], foot[1:], foot[:-1]), axis=1)
            gray = (.77+.16*t[:-1,None])*np.array([.58,.63,.68])
            sides = PolyCollection(faces, facecolors=gray, edgecolors="face", linewidths=.2)
            sides.set_clip_path(hole, ax.transData)
            ax.add_collection(sides)
    ax.add_patch(PathPatch(outline, facecolor="#d6dce1", edgecolor="#a2adb8", lw=.45))

    def mark(p, q, label, shift):
        vec = (q-p)/np.linalg.norm(q-p)
        tick = .011*np.array([-vec[1], vec[0]])
        ax.plot(*np.array([p,q]).T, color="#263643", lw=1.)
        for pt in (p, q):
            ax.plot(*np.array([pt-tick, pt+tick]).T, color="#263643", lw=1.)
        ax.text(*((p+q)/2+shift), label, ha="center", va="center", fontsize=12)

    mark(xy(-1.,-1.,-depth), xy(-1.,0.,-depth), r"$a$", (-.015,-.052))
    mark(xy(.17,-1.,-depth), xy(.17+2*radius/a,-1.,-depth), r"$2r$", (.042,-.038))
    mark(xy(1.,-1.)+[.03,0], xy(1.,-1.,-depth)+[.03,0], r"$t$", (.04,.0))


def plot(k, f, order):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import LinearSegmentedColormap

    # Orthographic projection from (-x,-y,+z). Removing the front sector
    # exposes the two radial cuts, including the full height of each band.
    base = 500.

    def project(x, y, z):
        return np.stack(np.broadcast_arrays((x-y)/(2*limit),
                        .54*(x+y)/(2*limit) + .0117*(z-base)), axis=-1)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12,
                         "mathtext.fontset": "dejavusans", "text.color": "#192934"})
    fig, ax = plt.subplots(figsize=(9., 9.))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set(xlim=(-1.58,2.03), ylim=(-.85,2.84), aspect="equal")
    ax.set_axis_off()
    ink = "#263745"

    def line(points, color=ink, lw=1., **kw):
        ax.plot(*np.asarray(points).T, color=color, lw=lw, **kw)

    def text(x, y, s, size=12, **kw):
        ax.text(x, y, s, fontsize=size, ha="center", va="center", **kw)

    line([(-1,2.24),(-1,0),(0,-.54),(1,0)])
    for hz in (500,550,600,650):
        y = .0117*(hz-base)
        line([(-1.043,y+.023),(-1,y)])
        text(-1.155,y+.019,str(hz),13)
    text(-1.391,1.045,"Frequency (THz)",16,rotation=90)
    for sign, label in [(-1, r"$k_y a / 2\pi$"), (1, r"$k_x a / 2\pi$")]:
        for q in (-.10,0.,.10):
            u = (q/limit+1)/2
            x, y = sign*u, .54*(u-1)
            line([(x,y),(x+sign*.04,y-.026)])
            text(x+sign*.094,y-.084,"0" if q == 0 else r"$%.1f$" % q,rotation=sign*28)
        text(sign*.696,-.55,label,16,rotation=sign*28)
    line([(-.5,-.27),(0,0),(1,0)],ls=(0,(4,4)),lw=.9)
    text(-.006,-.082,r"$\Gamma$",13)
    text(-.33,-.061,r"$\Gamma$–X",13,rotation=28)
    text(.48,.082,r"$\Gamma$–M",13)

    X, Y = np.meshgrid(k,k)
    n = len(k)//2
    # Keep exactly half of every grid square bisected by the Gamma-M cut.
    cells = []
    for j in range(2*n):
        for i in range(2*n):
            corners = [(j,i),(j,i+1),(j+1,i+1),(j+1,i)]
            keep = [(v,u) for v,u in corners if v >= n or u+v >= 2*n]
            if len(keep) >= 3:
                cells.append(tuple(np.transpose(keep)))
    square = np.array([[-1.,0.],[0.,-.54],[1.,0.],[0.,.54]])
    plane_y = .0117*(working-base)
    ax.fill(*(square+[0.,plane_y]).T, color="#e3e6e9", lw=0, zorder=1)
    styles = [("#16c5ac", "#28a9c7", "#009c93"),
              ("#6bbeff", "#98d6ff", "#228beb"),
              ("#4460ee", "#819dff", "#2846da"),
              ("#7d57ee", "#baaaff", "#7043d7")]
    for r, (z, (light, dark, edge)) in enumerate(zip(f, styles)):
        points = project(X,Y,z)
        # The rear of the opaque surface must not cover its front slope.
        polygons = [points[cell] for cell in cells]
        avg = np.array([z[cell].mean() for cell in cells])
        colors = LinearSegmentedColormap.from_list("band", [light,dark])(
            (avg-avg.min())/np.ptp(avg))
        colors[:,3] = 1. if r == 0 else .16
        borders = matplotlib.colors.to_rgba(edge,.69 if r == 0 else .24)
        ax.add_collection(PolyCollection(polygons[::-1], facecolors=colors[::-1], edgecolors=borders,
                                         linewidths=.57, zorder=2+r))
        line(points[n,:n+1],edge,1.8,zorder=6)
        line(points[n-np.arange(n+1),n+np.arange(n+1)],edge,1.8,zorder=6)

    # Extract the intersection before projection, including the cutaway sector.
    temp = ax.contour(X,Y,f[0],levels=[working])
    loops = temp.allsegs[0]
    temp.remove()
    if len(loops) != 1 or not np.allclose(loops[0][0],loops[0][-1]):
        raise RuntimeError("Expected a single closed contour at 532 nm")
    ring = loops[0]
    line(project(*ring.T,working),"#e53341",1.55,ls=(0,(2.4,1.6)),zorder=8)
    np.savez_compressed(grid, kx_a_2pi=k, ky_a_2pi=k, frequency_THz=f, order=order,
                        contour_532nm=ring, working_THz=working)
    print(grid)
    radii = np.linalg.norm(ring,axis=1)
    print(f"532 nm contour radius (k a / 2pi): {radii.min():.6f} to {radii.max():.6f}")
    ax.annotate(r"$\lambda=532\ \mathrm{nm}$", xy=(.93,plane_y-.039), xytext=(1.4,.31),
                ha="center", va="center", fontsize=15,
                arrowprops={"arrowstyle":"->","lw":1.15,"color":ink})
    slab_inset(ax)
    text(1.53,1.855,r"$\mathrm{Si_3N_4}$",14)
    text(1.53,1.068,r"$a=380$ nm    $r=140$ nm",11)
    text(1.53,.963,r"$t=120$ nm    $n=2.02$",11)
    image.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image,dpi=320,bbox_inches="tight",pad_inches=.02)
    plt.close(fig)
    print(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=15, help="Intervals from 0 to 0.15 on each axis")
    parser.add_argument("--order", type=int, default=3, help="Fourier order on both axes")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true", help="Redraw the saved CSV without solving")
    args = parser.parse_args()
    if not args.plot_only:
        if args.steps < 4 or args.order < 2 or args.workers < 1:
            parser.error("Need steps >= 4, order >= 2 and workers >= 1")
        solve(args.steps, args.order, args.workers)
    plot(*load_surfaces())


if __name__ == "__main__":
    main()

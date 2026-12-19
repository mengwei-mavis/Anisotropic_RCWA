"""Radiative Q of the TE-like moire bands in Qin et al., Fig. 1(e).

Nature Communications 15, 9080 (2024), https://doi.org/10.1038/s41467-024-53433-9
Use the real-frequency ordering at Gamma of the companion Fig. 1(b) example.
The grey background uses that scan. Re-solve the four highlighted bands
with higher Fourier orders and tighter k sampling, using outgoing poles.
"""

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from isotropic_case.exmaples import run_qin_2024_moire_fig1b as fig1b
import sRCWA

stem = "qin_2024_moire_fig1e"
data_path = root / f"data/{stem}.csv"
check_path = root / f"data/{stem}_gamma.csv"
plot_path = root / f"isotropic_case/images/{stem}.png"
colors = {8: "#de2331", 9: "#2268dc", 10: "#309848", 15: "#ed8809"}
orders = {8: 49, 9: 25, 10: 25, 15: 25}
columns = ("rank_at_gamma", "order_x", "kx_A_over_2pi", "omega_A_over_2pi_c",
           "imag_omega_A_over_2pi_c", "frequency_THz", "Q", "residual", "quality_status")


def reference_scan():
    if not fig1b.data_path.exists():
        with ProcessPoolExecutor(max_workers=fig1b.workers) as pool:
            rows = [r for batch in pool.map(fig1b.solve_segment, range(0, fig1b.intervals, 4))
                    for r in batch]
        fig1b.save_and_plot(rows)
    return np.genfromtxt(fig1b.data_path, delimiter=",", names=True, dtype=None, encoding="utf-8")


def grid(rank):
    k = np.linspace(0, .5, 81)
    if rank == 8:
        k = np.r_[k, np.geomspace(.00025, .005, 8), np.arange(.16, .19, .001)]
    if rank == 10:
        k = np.r_[k, np.arange(.395, .421, .001)]
    return np.unique(k.round(10))


def solve(job):
    rank, order, k, seed = job
    bands = sRCWA.metasurfaceBands(
        fig1b.model(order), np.array(fig1b.window)*fig1b.unit_thz,
        Path=[(x, 0.) for x in k], PointsPerSegment=1, StoreModes=True,
        MaxDecayTHz=.09*fig1b.unit_thz, SeedsTHz=[seed*fig1b.unit_thz])
    rows = []
    for i, x in enumerate(k):
        if not bands.resolved[i, 0] or not bands.residual[i, 0] < 1e-8:
            raise RuntimeError(f"Band {rank}, k={x}: {bands.search_status[i]}")
        if not fig1b.te_fraction(bands.mode(i, 0)) > .99:
            raise RuntimeError(f"Lost TE polarization for band {rank} at k={x}")
        pole = bands.k0[i, 0]*fig1b.A/(2*np.pi)
        quality = bands.quality_factor[i, 0]
        if bands.quality_status[i, 0] == "finite":
            np.testing.assert_allclose(quality, -pole.real/(2*pole.imag), rtol=1e-9)
        rows.append((rank, order, x, pole.real, pole.imag, bands.frequency_thz[i, 0],
                     quality, bands.residual[i, 0], bands.quality_status[i, 0]))
    print(f"Band {rank}, order {order}, k = {k[0]:.5f} to {k[-1]:.5f}", flush=True)
    return rows


def jobs_for_band(scan, rank):
    band = scan[scan["rank_at_gamma"] == rank]
    k = grid(rank)
    # Split at points from the previous scan so every chunk has a nearby seed.
    edges = np.linspace(0, .5, 9 if rank == 8 else 5)
    for start, end in zip(edges, edges[1:]):
        segment = k[(k >= start) & (k <= end)]
        row = band[np.argmin(abs(band["kx_A_over_2pi"] - start))]
        seed = complex(row["omega_A_over_2pi_c"], row["imag_omega_A_over_2pi_c"])
        yield rank, orders[rank], segment, seed


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    print(path)


def calculate():
    scan = reference_scan()
    jobs = [job for rank in colors for job in jobs_for_band(scan, rank)]
    seed = jobs[0][-1]
    jobs.sort(key=lambda job: job[1]**3*len(job[2]), reverse=True)
    checks = [(8, n, [0., .001], seed) for n in (17, 25, 33, 41, 65)]
    with ProcessPoolExecutor(max_workers=fig1b.workers) as pool:
        futures = [pool.submit(solve, job) for job in jobs]
        gamma_futures = [pool.submit(solve, job) for job in checks]
        solved, differences = {}, []
        for future in futures:
            for row in future.result():
                key = (row[0], row[2])
                if key in solved:
                    previous = solved[key]
                    differences.append((abs(row[3]/previous[3]-1), abs(row[6]/previous[6]-1)))
                    if previous[7] < row[7]:
                        continue
                solved[key] = row
        gamma = [f.result()[0] for f in gamma_futures] + [solved[8, 0.]]
    df, dq = np.max(differences, axis=0)
    print(f"Maximum relative mismatch at shared points: frequency={df:.3g}, Q={dq:.3g}")
    if not (df < 1e-6 and dq < 1e-4):
        raise RuntimeError("Inconsistent mode continuation at a shared point")
    save(check_path, sorted(gamma))
    rows = list(solved.values())
    for r in scan:
        rank = r["rank_at_gamma"]
        if rank not in colors:
            rows.append((rank, fig1b.order, r["kx_A_over_2pi"], r["omega_A_over_2pi_c"],
                         r["imag_omega_A_over_2pi_c"], r["frequency_THz"], r["Q"],
                         r["residual"], r["quality_status"]))
    save(data_path, sorted(rows))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = np.genfromtxt(data_path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    fig, ax = plt.subplots(figsize=(4.6, 6.1), layout="constrained")
    for rank in np.unique(data["rank_at_gamma"]):
        band = data[data["rank_at_gamma"] == rank]
        x = band["kx_A_over_2pi"]
        q = np.where(band["quality_status"] == "finite", band["Q"], np.nan)
        highlighted = rank in colors
        ax.plot(x, q, color=colors.get(rank, "#c8ccd0"), lw=2.0 if highlighted else .9,
                zorder=4 if highlighted else 1)
        if highlighted:
            print(f"TE band {rank}: Q(Gamma)={q[0]:.6g}, Q(X)={q[-1]:.6g}")
    ax.set_yscale("log")
    ax.set(xlim=(0, .5), ylim=(1e1, 1e10), ylabel="Radiative Q factor",
           xlabel=r"$k_x A/(2\pi)$", xticks=[0, .5], xticklabels=[r"$\Gamma$", r"$X$"])
    ax.set_xticks(np.arange(.1, .5, .1), minor=True)
    ax.set_yticks(10.**np.arange(1, 11))
    ax.tick_params(which="both", direction="in", right=True, top=True, labelsize=11)
    ax.grid(axis="y", lw=.55, color="#edf0f2")
    ax.set_axisbelow(True)
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=220)
    plt.close(fig)
    print(plot_path)


if __name__ == "__main__":
    calculate()
    plot()

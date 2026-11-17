"""Huang 2020 图 1B 的有限厚度能带，只保存 PNG。

暂用 n=2.47；材料色散和横轴归一化尚待核实，当前不是论文的定量复现。
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

# 参数：长度单位 um；q 暂定义为 |k_parallel| p/pi。
period, thickness, radius = .280, .220, .105
index = 2.47
order, points, subdivisions = 3, 20, 4
qmax = .15
# Gamma 初值：TE 板中面电场沿面内，TM 以 Ez 为主；均为全矢量本征模。
seeds = {
    "TE": 2*np.pi/np.array([.50282, .52149, .52149, .55290])-1j*np.array([1e-5, .08062, .08062, 1e-5]),
    "TM": 2*np.pi/np.array([.51655, .54197, .54197, .55944])-1j*np.array([1e-5, .01609, .01609, 1e-5]),
}
output = root / "pwem_case/images/huang_2020_science_fig1b.png"

# 建模：PMMA 填孔及上包层，玻璃衬底，z 方向开放。
sim = sRCWA.new(Lattice=(period, period), Orders=(order, order))
sim.setMaterial("perovskite", index**2)
sim.setMaterial("pmma", 1.49**2)
sim.setMaterial("glass", 1.5**2)
sim.setSuperstrate("pmma")
sim.setSubstrate("glass")
sim.addLayer("slab", thickness, "perovskite")
sim.setRegionCircle("slab", "pmma", Center=(0, 0), Radius=radius)
sim.setFourierConvergenceOptions(LiOrder="Auto", Resolution=128)

# 求解并绘图：两侧分别从 Gamma 出发，结果仅保留在内存。
results = {}
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True, layout="constrained")
q = np.linspace(0, qmax, points+1)
colors = ["#6faadc", "#f5801f", "#ed1d22", "#694aa2"]
for ax, (polarization, initial) in zip(axes, seeds.items()):
    for direction, endpoint in [("M", (qmax/(2*np.sqrt(2)),)*2), ("X", (qmax/2, 0))]:
        bands = sRCWA.modes.resonanceBands(
            sim,
            initial, Path=[(0, 0), endpoint], PointsPerSegment=points,
            ReferenceWavelength=.55, Subdivisions=subdivisions,
            MinimumOverlap=.25, AdaptiveReference=True,
        )
        results[polarization, direction] = bands
        first = next(i for i in range(1, len(q)) if bands.resolved[i].all())
        columns = [0, *(1+np.argsort(bands.wavelength_um[first, 1:3])), 3]
        valid = bands.resolved.copy()
        valid[0] |= bands.status[0] == "degenerate_subspace"
        # 简并 Gamma 频率有效；其他未解析点断开，不补线。
        wavelength = np.where(valid, 1000*bands.wavelength_um, np.nan)
        for j, column in enumerate(columns):
            ax.plot(-q if direction == "M" else q, wavelength[:, column],
                    color=colors[j], label=f"Mode {j+1}" if direction == "X" else None)
    ax.set(xlim=(-qmax, qmax), title=f"{polarization}-like",
           xlabel=r"Assumed $|k_\parallel|p/\pi$")
    ax.set_xticks([-qmax, -qmax/2, 0, qmax/2, qmax],
                 [f"{qmax:g}", r"$M\rightarrow\Gamma$", r"$\Gamma$", r"$\Gamma\rightarrow X$", f"{qmax:g}"])
    ax.legend(frameon=False, ncol=2)
axes[0].set_ylabel("Wavelength (nm)")
fig.suptitle(f"Finite-thickness slab bands (n = {index:g})")
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=240)
plt.close(fig)

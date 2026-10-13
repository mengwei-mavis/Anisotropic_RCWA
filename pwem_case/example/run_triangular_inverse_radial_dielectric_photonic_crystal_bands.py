"""本地 C++ PWEM：三角晶格反比例径向介电柱，左 TE、右 TM，保存 PNG。

图 6 参数：epsilon(r)=k/(r+d)+b，k=7e-6 m，d=2e-6 m，b=11，R=0.3a。
截图没有 a 的实际长度，暂用 a=1 um、空气背景；不能视为已完整复现。
柱轴 z 无限长；直接采样介电数组，交给本地 C++ PWEM 后端。
"""

from pathlib import Path
import sys

import matplotlib
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from sRCWA import PWEM

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 几何单位为 um；材料函数中的 k、d 按 SI 长度解释，计算时将 r 换算为 m。
period = 1.0  # um，截图未给出，暂定；需用原文实际晶格常数替换
radius = .3 * period
profile_k = 7e-6  # m
offset_d = 2e-6   # m
b = 11.0
background = 1.0
grid_size = 768
order = 13
samples = 61  # 每段含端点的点数，连接点只保留一次
num_bands = 20
tm_inverse_rule = "fourier"
polarizations = ("TE", "TM")  # 本地 / Zao 命名：TE=Ez，TM=Hz
colors = {"TE": "#1b60b5", "TM": "#f32732"}
titles = {"TE": r"TE ($E_z$; local convention)", "TM": r"TM ($H_z$; local convention)"}

# 与上一例相同：将文中 X 解释为六角 BZ 边中点，M 为顶点。
# 通常称为 Gamma-M-K-Gamma；坐标是倒格矢分数，不能套用方晶格路径。
kpoints = [(0., 0.), (.5, 0.), (2/3, 1/3), (0., 0.)]
labels = [r"$\Gamma$", "X", "M", r"$\Gamma$"]
ylim = (0., 1.)
figsize = (11., 6.)
dpi = 240
show_path_gaps = True  # 阴影只表示采样路径上的空白，不认证完整布里渊区带隙
gap_min_width = 5e-3   # 无量纲；过滤有限阶简并劈裂造成的极窄空白
output = root / "pwem_case/images/triangular_inverse_radial_dielectric_photonic_crystal_bands.png"
geometry_output = root / "pwem_case/images/triangular_inverse_radial_dielectric_unit_cell.png"


# 三角原胞网格；r 为到最近周期柱心的距离，单位 um。
lattice = period * np.array([[1, 0], [.5, np.sqrt(3)/2]])
t = (np.arange(grid_size) + .5) / grid_size - .5
u, v = np.meshgrid(t, t, indexing="ij")
x, y = period*(u + v/2), period*np.sqrt(3)/2*v
r = np.full_like(x, np.inf)
for i, j in np.ndindex(3, 3):
    r = np.minimum(r, np.hypot(x-period*(i-1+(j-1)/2), y-period*np.sqrt(3)/2*(j-1)))
epsilon = np.where(r < radius, profile_k/(r*1e-6 + offset_d) + b, background)
crystal = PWEM(epsilon, lattice_vectors=lattice, orders=order, normalization_length=period)
results = {}
# results["TE"/"TM"].normalized_frequency: (181,20)，omega*a/(2*pi*c)。
figure, axes = plt.subplots(1, 2, figsize=figsize, sharey=True, constrained_layout=True)
figure.suptitle(
    rf"Triangular radial dielectric: $\epsilon(r)=k/(r+d)+{b:g}$, $R={radius/period:g}a$"
    + "\n" + rf"$a={period:g}\,\mu m$ (assumed), $k={profile_k/1e-6:g}\,\mu m$, $d={offset_d/1e-6:g}\,\mu m$")
for axis, polarization in zip(axes, polarizations):
    bands = crystal.bands(kpoints, points_per_segment=samples-1, polarization=polarization,
                          num_bands=num_bands, labels=labels, tm_inverse_rule=tm_inverse_rule)
    results[polarization] = bands
    frequency = bands.normalized_frequency
    bands.plot(ax=axis, x_axis="segments", ylim=ylim,
               color=colors[polarization], marker=".", linestyle="none",
               markersize=1.8, title=titles[polarization])
    if show_path_gaps:
        for band in range(num_bands-1):
            lower = np.max(frequency[:, band])
            upper = np.min(frequency[:, band+1])
            if (upper-lower > gap_min_width and lower >= ylim[0] and upper <= ylim[1]):
                axis.axhspan(lower, upper, facecolor="0.94", edgecolor="0.7",
                             hatch="////", linewidth=.4, zorder=0)
        axis.text(.5, .02, "Hatching: sampled-path gaps", transform=axis.transAxes,
                  ha="center", fontsize=8)
axes[1].set_ylabel("")
axes[1].tick_params(axis="y", labelleft=True)
output.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(output, dpi=dpi)
plt.close(figure)
figure, axis = plt.subplots(figsize=(5.5, 5), constrained_layout=True)
mesh = axis.pcolormesh(x, y, epsilon, shading="nearest", cmap="viridis")
figure.colorbar(mesh, ax=axis, label=r"Relative permittivity $\epsilon_r$")
axis.set(xlabel=r"$x\ (\mu m)$", ylabel=r"$y\ (\mu m)$",
         title="Inverse radial permittivity: triangular cell", aspect="equal")
figure.savefig(geometry_output, dpi=dpi)
plt.close(figure)

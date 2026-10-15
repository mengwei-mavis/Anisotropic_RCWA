"""本地 C++ PWEM：三角晶格径向介电柱，左 TM、右 TE，只保存 PNG。

截图参数：epsilon(r)=k*r^2+b，k=3e12，b=8，R=0.4a，空气背景。
截图未给出 a 的实际长度：暂取 a=1 um、k 单位 m^-2，不能视为已完整复现。
柱轴 z 无限延伸；这是空间梯度介质，不是频率色散材料。
"""

from pathlib import Path
import sys

import matplotlib

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from sRCWA import UnitCell2D

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 参数：几何长度单位为 um；k 的单位为 m^-2，因此计算 r^2 前要换算为 m。
period = 1.0  # um，截图未给出，暂定；需用原文实际晶格常数替换
radius = .4 * period
quadratic_k = 3e12  # m^-2，不能直接与以 um 表示的半径相乘
b = 8.0
background = 1.0
grid_size = 768
order = 13
samples = 61  # 每段含端点的采样数，拼接处只保留一次
num_bands = 16
inverse_rule = "fourier"
polarizations = ("TM", "TE")  # TM = Ez，TE = Hz
colors = {"TM": "#1b60b5", "TE": "#f32732"}
legends = {"TM": r"TM ($E_z$)", "TE": r"TE ($H_z$)"}

# 图中使用 Gamma-X-M-Gamma；这里将 X 解释为六角 BZ 边中点，M 为顶点。
# 常见三角晶格命名为 Gamma-M-K-Gamma；不是方晶格的 (.5,.5) 路径。
# kpoint 是倒格矢分数坐标，a1=(a,0)、a2=(a/2,sqrt(3)*a/2)。
kpoints = [(0., 0.), (.5, 0.), (2/3, 1/3), (0., 0.)]
labels = [r"$\Gamma$", "X", "M", r"$\Gamma$"]
ylim = (0., 1.)
figsize = (11., 6.)
dpi = 240
output = root / "pwem_case/images/triangular_radial_dielectric_photonic_crystal_bands.png"
geometry_output = root / "pwem_case/images/triangular_radial_dielectric_unit_cell.png"


cell = UnitCell2D(((period, 0), (period / 2, 3**0.5 * period / 2)), background=background, resolution=grid_size)
cell.add_circle(radius=radius, epsilon=lambda x, y: b + quadratic_k*1e-12*(x*x+y*y))
crystal = cell.pwem(orders=order)
results = {}
# results["TM"/"TE"].frequencies(): (181,16)，omega*a/(2*pi*c)。
figure, axes = plt.subplots(1, 2, figsize=figsize, sharey=True, constrained_layout=True)
figure.suptitle(
    rf"Triangular radial dielectric: $\epsilon(r)=kr^2+{b:g}$, $R={radius/period:g}a$"
    + "\n" + rf"$a={period:g}\,\mu m$ (assumed), $k={quadratic_k/1e12:g}\times10^{{12}}\,m^{{-2}}$")
for axis, polarization in zip(axes, polarizations):
    bands = crystal.bands(kpoints, points_per_segment=samples-1, polarization=polarization,
                          num_bands=num_bands, labels=labels, inverse_rule=inverse_rule)
    results[polarization] = bands
    bands.plot(ax=axis, x_axis="segments", ylim=ylim, color=colors[polarization],
               marker=".", linestyle="none", markersize=1.8, title=legends[polarization])
axes[1].set_ylabel("")
axes[1].tick_params(axis="y", labelleft=True)
output.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(output, dpi=dpi)
plt.close(figure)
axis = cell.plot(title="Radial permittivity in one triangular cell", cmap="viridis")
axis.set(xlabel=r"$x\ (\mu m)$", ylabel=r"$y\ (\mu m)$")
axis.figure.savefig(geometry_output, dpi=dpi)
plt.close(axis.figure)

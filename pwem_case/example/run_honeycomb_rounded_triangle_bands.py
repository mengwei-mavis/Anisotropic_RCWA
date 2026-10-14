"""蜂窝圆角三角孔原始晶胞：二维 TE（Hz）能带，只保存 PNG。

未指定板厚，按 z 向均匀的二维模型计算；d 为倒圆角前的三角形边长。
两个等大、反向的三角孔保持空间反演对称性，不引入 VPC1/VPC2 扰动。
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from sRCWA import PWEM

# 参数（um）；文献 TE = Hz，对应本地 PWEM 的 polarization="TE"。
a, d, radius, index = .810, .566, .100, 3.7
resolution, order, points = 768, 13, 40
output = root / "pwem_case/images/honeycomb_rounded_triangle_bands.png"
lattice = a*np.array([[1, 0], [.5, np.sqrt(3)/2]])
u, v = np.meshgrid((np.arange(resolution)+.5)/resolution-.5,
                   (np.arange(resolution)+.5)/resolution-.5, indexing="ij")
x, y = u*lattice[0, 0]+v*lattice[1, 0], v*lattice[1, 1]

# 圆角三角形 = 向内偏移 radius 的三角形与半径 radius 圆盘的 Minkowski 和。
# 左图原胞：六个孔中心位于六边形顶点，孔尖端朝内；每孔由三个原胞共享。
# 等价平行四边形原胞含两个完整孔，用于 FFT；未采用 VPC1/VPC2 的扰动。
angles = np.deg2rad([-90, 30, 150])
vertices = (d/np.sqrt(3)-2*radius)*np.column_stack((np.cos(angles), np.sin(angles)))
air = np.zeros(x.shape, dtype=bool)
for i in [-1, 0, 1]:
    for j in [-1, 0, 1]:
        shift = i*lattice[0]+j*lattice[1]
        for sign in [-1, 1]:
            px, py = sign*(x-shift[0]), sign*(y-shift[1])-a/np.sqrt(3)
            inside, distance = np.ones(x.shape, dtype=bool), np.full(x.shape, np.inf)
            for start, end in zip(vertices, np.roll(vertices, -1, axis=0)):
                edge = end-start
                dx, dy = px-start[0], py-start[1]
                inside &= edge[0]*dy-edge[1]*dx >= 0
                t = np.clip((dx*edge[0]+dy*edge[1])/np.dot(edge, edge), 0, 1)
                distance = np.minimum(distance, np.hypot(dx-t*edge[0], dy-t*edge[1]))
            air |= inside | (distance <= radius)
epsilon = np.where(air, 1., index**2)

# 三角原胞倒空间坐标，路径三段等宽显示以对应参考图。
crystal = PWEM(epsilon, lattice_vectors=lattice, orders=order, normalization_length=a)
bands = crystal.bands([(0, 0), (.5, 0), (2/3, 1/3), (0, 0)],
                      points_per_segment=points, polarization="TE", num_bands=4)
frequency = bands.k0*299.792458/(2*np.pi)  # THz

fig, (cell_ax, ax) = plt.subplots(1, 2, figsize=(10, 4.8), layout="constrained")
# 直接周期映射求解用的介电网格，显示左图六边形原胞及周围六个完整孔。
view = np.linspace(-.9, .9, resolution)
xx, yy = np.meshgrid(view, view)
uv = np.stack((xx*a, yy*a), axis=-1)@np.linalg.inv(lattice)
ij = np.floor((uv+.5)%1*resolution).astype(int)
cell_ax.imshow(epsilon[ij[..., 0], ij[..., 1]], origin="lower", extent=(-.9, .9, -.9, .9),
               cmap=ListedColormap(["white", "#2468db"]), interpolation="nearest")
angles = np.deg2rad(np.arange(90, 451, 60))
cell_ax.plot(np.cos(angles)/np.sqrt(3), np.sin(angles)/np.sqrt(3), color="black", linewidth=1.2)
cell_ax.annotate("", xy=(.5, 0), xytext=(-.5, 0), arrowprops=dict(arrowstyle="<->", color="black"))
cell_ax.text(0, -.09, "a", ha="center")
cell_ax.set(aspect="equal", xlabel="x / a", ylabel="y / a", title="Original hexagonal primitive cell")
ax.plot(np.linspace(0, 3, len(frequency)), frequency, color="black", linewidth=1.5)
ax.set(xlim=(0, 3), ylim=(0, 140), ylabel="Frequency (THz)", title="TE (Hz), 2D")
ax.set_xticks([0, 1, 2, 3], [r"$\Gamma$", "M", "K", r"$\Gamma$"])
right = ax.twinx()
right.set(ylim=ax.get_ylim(), ylabel=r"Wavelength ($\mu$m)")
right.set_yticks(np.arange(20, 141, 20), [f"{299.792458/f:.1f}" for f in range(20, 141, 20)])
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=240)
plt.close(fig)

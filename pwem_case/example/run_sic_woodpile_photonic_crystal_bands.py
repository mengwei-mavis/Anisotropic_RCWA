"""本地 C++ PWEM：SiC Woodpile 三维矢量能带，只保存 PNG。

用户提供图 4/5：epsilon=9.72，a=1 um，w=.4a，h=sqrt(2)*a/4。
Woodpile 仅在本示例中用四个通用周期长方体组合，底层无专用结构算法。
FCC 原胞在柱坐标中表示；c=4h，计算 X-U-L-Gamma-X-W-K。
"""

from pathlib import Path
import sys

import matplotlib
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from sRCWA import UnitCell3D

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 参数（长度单位 um）
period = 1.0
width = .4 * period
height = np.sqrt(2) * period / 4
epsilon = 9.72
background = 1.0
grid_size = 160
order = 5
samples = 17  # 每段含端点的点数
num_bands = 8
tm_inverse_rule = "matrix"  # 逆卷积规则；需独立检查 Fourier 阶数收敛
output = root / "pwem_case/images/sic_woodpile_photonic_crystal_bands.png"
geometry_output = root / "pwem_case/images/sic_woodpile_unit_cell.png"
figsize = (8.0, 5.5)
dpi = 240

# 通用晶格 + 通用长方体。原胞体积为 a*a*c/2；常规四层胞为 a*a*c。
c = 4 * height
lattice_vectors = np.array([
    [period/2, period/2, c/2],
    [period/2, -period/2, c/2],
    [period, 0.0, 0.0],
])
cell = UnitCell3D(lattice_vectors, background=background, resolution=grid_size)
# 每层：(完整长宽高, 中心)。第 3/4 层分别相对第 1/2 层错位 a/2。
layers = [
    ((period, width, height), (0, 0, -1.5*height)),
    ((width, period, height), (0, 0, -.5*height)),
    ((period, width, height), (0, period/2, .5*height)),
    ((width, period, height), (period/2, 0, 1.5*height)),
]
for size, center in layers:
    cell.add_box(size=size, center=center, epsilon=epsilon)

# FCC 标准路径，以下顶点是原胞倒格矢的分数坐标。
# 立方 FCC 常规胞边长 sqrt(2)*a，坐标旋转 45 度后得到上面的柱坐标。
kpoints = [(.5, 0, .5), (.625, .25, .625), (.5, .5, .5),
           (0, 0, 0), (.5, 0, .5), (.5, .25, .75), (.375, .375, .75)]
labels = ["X", "U", "L", r"$\Gamma$", "X", "W", "K"]

# 返回 BandResult；normalized_frequency 形状为 (路径点数, num_bands)。
crystal = cell.pwem(orders=order, normalization_length=period)
bands = crystal.bands(
    kpoints, points_per_segment=samples-1, labels=labels,
    polarization="vector", num_bands=num_bands, tm_inverse_rule=tm_inverse_rule,
)
frequency = bands.normalized_frequency
# 三维保留两条声学分支；候选带隙位于第 2/3 个矢量本征频率之间。
gap_lower = np.max(frequency[:, 1])
gap_upper = np.min(frequency[:, 2])

# 图形采用真实路径长度；高对称线上的候选带隙不等同于已认证的完全带隙。
axis = bands.plot(ylim=(0, .6), figsize=figsize, marker="D", linestyle="none",
                  color="black", markersize=2.0,
                  title="SiC woodpile: 3D vector bands (local C++ PWEM)")
if gap_upper > gap_lower:
    axis.axhspan(gap_lower, gap_upper, facecolor="0.9", hatch="...", edgecolor="0.6",
                 label=f"Sampled path gap: {gap_lower:.4f} - {gap_upper:.4f}")
    axis.legend(loc="lower left", frameon=False, fontsize=9)
output.parent.mkdir(parents=True, exist_ok=True)
axis.figure.savefig(output, dpi=dpi)
plt.close(axis.figure)

# 通用体素预览：单独用四层常规胞显示，避免斜原胞截面遮挡结构。
preview = UnitCell3D.orthorhombic((3*period, 3*period, c), background=background, resolution=36)
for size, center in layers:
    direction = 0 if size[0] == period else 1
    extended_size = list(size)
    extended_size[direction] = 3*period
    for offset in (-period, 0, period):
        position = list(center)
        position[1-direction] += offset
        preview.add_box(size=extended_size, center=position, epsilon=epsilon)
axis = preview.plot(resolution=(36, 36, 24), output=geometry_output,
                    title="SiC woodpile: 3 x 3 cells, four layers", dpi=180,
                    edgecolor="none")
plt.close(axis.figure)

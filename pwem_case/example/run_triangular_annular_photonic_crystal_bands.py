"""本地 C++ PWEM：三角晶格空心介质柱，二维 Ez 能带，只保存 PNG。

参数来自用户提供的图 3：a=0.500 um，r=0.266a，R=0.450a，epsilon=12。
柱轴 z 方向无限长；有限阵列的 26 层不参与原胞 Bloch 本征问题。
"""

from pathlib import Path
import sys

import matplotlib

root = Path(__file__).resolve().parents[2]
output = root / "pwem_case/images/triangular_annular_photonic_crystal_bands.png"
sys.path.insert(0, str(root))

from sRCWA import UnitCell2D


matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 参数
period = 0.500  # um，最近邻柱心间距
inner_radius = 0.266 * period
outer_radius = 0.450 * period
epsilon = 12.0
background = 1.0
grid_size = 2048
order = 13
samples = 101  # 每段含端点的采样数
num_bands = 8
polarization = "TM"  # TM = Ez，电场沿柱轴
# k = k1*b1 + k2*b2，a_i dot b_j = 2*pi*delta_ij。
kpoints = [(0.5, 0.0), (0.0, 0.0), (2/3, 1/3), (0.5, 0.0)]
labels = ["M", r"$\Gamma$", "K", "M"]
ylim = (0.0, 0.5)
figsize = (7.0, 5.5)
dpi = 240


# 单胞：所有半径和中心位置使用实际长度，周期边界由建模接口处理。
cell = UnitCell2D(((period, 0), (period / 2, 3**0.5 * period / 2)), background=background, resolution=grid_size)
cell.add_ring(inner_radius=inner_radius, outer_radius=outer_radius, epsilon=epsilon)
# 可选预览：cell.plot(output=root / "pwem_case/images/triangular_annular_cell.png")

# 能带：返回 BandResult；默认 k0 和 frequencies() 均为 (301, 8) 数组。
crystal = cell.pwem(orders=order, normalization_length=period)
bands = crystal.bands(
    kpoints, points_per_segment=samples - 1, polarization=polarization,
    num_bands=num_bands, labels=labels,
)

# 只保存图；plot 返回 Matplotlib Axes，可继续修改。
axis = bands.plot(
    x_axis="segments", ylim=ylim, figsize=figsize, dpi=dpi, output=output,
    marker=".", linestyle="none", color="#3030ff", markersize=1.6,
    title=r"Triangular annular crystal: $E_z$ bands (local C++ PWEM)",
)
plt.close(axis.figure)

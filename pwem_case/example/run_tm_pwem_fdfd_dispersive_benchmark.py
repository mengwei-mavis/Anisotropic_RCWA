"""本地 C++ PWEM：TE (Hz) 圆柱光子晶体能带，只保存 PNG。

历史脚本名保留；本例不计算 FDFD，也不支持频率色散。"""

from pathlib import Path
import sys

import matplotlib

root = Path(__file__).resolve().parents[2]
output = root / "pwem_case/images/te_pwem_circle_benchmark.png"
sys.path.insert(0, str(root))

from sRCWA import UnitCell2D


matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 参数
period = 1.0
radius = 0.2 * period
epsilon = 8.9
background = 1.0
grid_size = 512
order = 3
samples = 500
num_bands = None  # None：全部能带
polarization = "TE"
inverse_rule = "matrix"
kpoints = [(-0.5, 0.0), (0.5, 0.0)]
labels = ["-X", "X"]
ylim = (0.0, 1.2)
figsize = (7.0, 5.5)
dpi = 240


# 单胞：node 采样保持与 Zao 基准一致，半径与中心均使用实际长度。
cell = UnitCell2D(((period, 0), (0, period)), background=background, resolution=grid_size,
                         sampling="node")
cell.add_circle(radius=radius, epsilon=epsilon)
# 可选预览：cell.plot()

# 能带：返回 BandResult；frequencies() 形状 (500, 49)。
crystal = cell.pwem(orders=order)
bands = crystal.bands(
    kpoints, points_per_segment=samples - 1, polarization=polarization,
    num_bands=num_bands, inverse_rule=inverse_rule, labels=labels,
)

# 只保存图
axis = bands.plot(
    x_axis="kx", ylim=ylim, figsize=figsize, dpi=dpi, output=output,
    marker=".", linestyle="none", color="#228b22", markersize=1.6,
    title=f"{polarization} photonic-circle bands: local C++ PWEM",
)
plt.close(axis.figure)

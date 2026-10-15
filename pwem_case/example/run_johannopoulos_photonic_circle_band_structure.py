"""本地 C++ PWEM：Joannopoulos 二维圆柱光子晶体能带，只保存 PNG。"""

from pathlib import Path
import sys

import matplotlib

root = Path(__file__).resolve().parents[2]
output = root / "pwem_case/images/johannopoulos_photonic_circle_band_structure.png"
sys.path.insert(0, str(root))

from sRCWA import UnitCell2D


matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 参数：zao/PWEM_examples/PWEM_2D_photonic_circle.py 的方形晶格圆柱。
# 路径及显示范围采用 zao/img/johannopoulos_photonic_circle_band_structure.png。
period = 1.0
radius = 0.2 * period
epsilon = 8.9
background = 1.0
grid_size = 512
order = 5
samples = 500  # 每段含端点的采样数，连接点只保留一次
num_bands = 4  # None：全部能带
polarizations = ("TM", "TE")  # TM = Ez，TE = Hz
inverse_rule = "matrix"  # 与 Zao 的 inverse(C_epsilon) 一致
kpoints = [(0.0, 0.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.0)]
labels = [r"$\Gamma$", "X", "M", r"$\Gamma$"]
ylim = (0.0, 0.8)
figsize = (7.0, 5.5)
dpi = 240

# 图例与求解接口使用同一套偏振定义。
colors = {"TM": "#1b60b5", "TE": "#f32732"}
legends = {
    "TM": r"TM ($E_z$)",
    "TE": r"TE ($H_z$)",
}


# 单胞：node 采样保持与 Zao 基准一致，半径与中心均使用实际长度。
cell = UnitCell2D(((period, 0), (0, period)), background=background, resolution=grid_size,
                         sampling="node")
cell.add_circle(radius=radius, epsilon=epsilon)
cell.plot()

# 能带：两种偏振共用 C++ Fourier 算子，横轴为实际倒空间累计距离。
crystal = cell.pwem(orders=order)
results = {
    polarization: crystal.bands(
        kpoints, points_per_segment=samples - 1, polarization=polarization,
        num_bands=num_bands, inverse_rule=inverse_rule, labels=labels,
    )
    for polarization in polarizations
}

# 只保存图
axis = None
for polarization, bands in results.items():
    # 每个值为 BandResult；frequencies() 形状 (1498, num_bands)。
    axis = bands.plot(
        ax=axis, ylim=ylim, figsize=figsize, label=legends[polarization],
        marker=".", linestyle="none", color=colors[polarization], markersize=1.6,
        title="Joannopoulos photonic-circle bands: local C++ PWEM",
    )
axis.legend(loc="lower center", frameon=False, markerscale=3)
output.parent.mkdir(parents=True, exist_ok=True)
axis.figure.savefig(output, dpi=dpi)
plt.close(axis.figure)

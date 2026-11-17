"""Trushin 2026 图 1(c)：单层光栅 TE 能带，只保存图片。

直接运行；常用参数集中在下方。长度单位为 um，频率单位为 THz。
薄膜上下为空气，使用开放边界 RCWA。N=13 取自论文图 1(e) 的说明。
"""

from pathlib import Path
import sys

import matplotlib
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
import sRCWA

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# 1. 参数：改这里即可调整结构、计算精度和图片。
a0 = 0.600                    # 平均周期，600 nm
N = 13                       # (N+1)*a1 = N*a2
refractive_index = 3.54       # 硅折射率，无损无色散
height = 0.180                # 光栅厚度，180 nm
fill_sum = 0.6                # 两根硅杆的总填充比
order = 9                    # 保留 -order 到 +order 阶谐波
points = 51                  # Gamma 到 X 的采样点数
output = root / "pwem_case/images/trushin_2026_fig1c.png"

periods = [a0, 2*N*a0/(2*N+1), 2*(N+1)*a0/(2*N+1)]
ratios = [1.0, 2.0, 2.0]         # 两根杆的宽度比
colors = ["#008b60", "#f33352", "#f78091"]
labels = [r"$a_0,\ r=1$", r"$a_1,\ r=2$", r"$a_2,\ r=2$"]
q = np.linspace(0, 0.5, points) # q = kx*a/(2*pi)，X 点为 0.5
k0_per_thz = 2*np.pi/299.792458
# q=0.3 附近三条能带的初始频率（THz），底层由此向两侧跟踪。
seeds = np.array([[98.0, 170.0, 302.0], [100.5, 179.0, 284.0], [95.5, 170.0, 268.0]])
results = []


# 2. 建模：每个周期内，窄杆位于中心，宽杆位于周期边界。
for case, (period, ratio) in enumerate(zip(periods, ratios)):
    sim = sRCWA.new(Lattice=(period, 1.0), Orders=(order, 0))
    sim.setMaterial("air", 1.0)
    # 论文 Ez 对应求解器 Ey。Ey 只依赖 epsilon_yy；其余分量置 1
    # 可排除 TM 模式，TE 结果与各向同性硅完全相同。
    sim.setMaterial("silicon", np.diag([1.0, refractive_index**2, 1.0]))
    sim.setSuperstrate("air")
    sim.setSubstrate("air")
    sim.addLayer("grating", height, "air")
    for center, fill in [(0.0, fill_sum/(1+ratio)),
                         (period/2, fill_sum*ratio/(1+ratio))]:
        sim.setRegionRectangle("grating", "silicon", Center=(center, 0),
                               Angle=0, Halfwidths=(fill*period/2, 0.5))
    # 3. 求能带：预测、重试和模式匹配由 C++ 自动完成。
    bands = sRCWA.modes.resonanceBands(
        sim,
        seeds[case]*k0_per_thz, Path=[(0, 0), (0.5, 0)],
        PointsPerSegment=points-1, Labels=[r"$\Gamma$", "X"],
        SeedPoint=round(0.6*(points-1)), SearchRange=np.array([90.0, 310.0])*k0_per_thz,
        AdaptiveReference=True, Subdivisions=max(4, (order+2)//3),
        ResidualTolerance=0.000000001,
    )
    results.append(bands)


# 4. 出图：计算结果只保留在内存中。
fig, ax = plt.subplots(figsize=(5.6, 6.5), constrained_layout=True)
for bands, color, label in zip(results, colors, labels):
    ax.plot(2*q, bands.frequency_thz, color=color, linewidth=2)
    ax.plot([], [], color=color, linewidth=3, label=label)
ax.plot(2*q, 299.792458*q/a0, color="black", linewidth=1.5,
        label="Air light line ($a_0$)")
ax.set(xlim=(0, 1), ylim=(100, 300), xticks=[0, 1], xticklabels=[r"$\Gamma$", "X"],
       xlabel=r"Reduced wavevector $k_x a_i/\pi$", ylabel="Frequency (THz)",
       title="Single-layer grating bands | Fig. 1(c)")
ax.legend(loc="lower left", fontsize=10, framealpha=1)
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=240)
plt.close(fig)

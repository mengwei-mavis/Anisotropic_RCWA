# sRCWA · PWEM 周期晶体能带 API

[API 总索引](rcwa_api_reference.md) · [C++ API](cpp_api.md) ·
[模态 API](modes_api.md) · [使用指南](../README.md)

本文记录 Python 的平面波展开（PWEM）接口。它使用独立的 `UnitCell2D` / `UnitCell3D`
单胞模型，计算无限周期晶体的实频能带、模态、Berry 曲率和绘图结果。

PWEM 使用自己的 `UnitCell2D` / `UnitCell3D` 建模和 `PWEM` 求解器，
不依赖 RCWA 的层、入射光或厚度。不通过“厚度为 0”推断二维结构。
`UnitCell2D.addRectangle(size=(width,height), epsilon=...)` 直接定义二维介电区域，
没有层名或厚度参数；`Simulation.setRegionRectangle(...)` 则在已有有限层内定义截面，
该层厚度由 `addLayer(...)` 指定。两者属于独立的建模接口。
推荐流程只有三步：**填充单胞材料 → 创建求解器 → 计算并绘图**。

- [快速开始](#快速开始)：TE、TM、Berry、1D、3D。
- [从介电区域开始建模](#从介电区域开始建模)：形状、材料函数、张量、直接数组。
- [求解接口](#求解接口)：路径、条数、范围、单点模态。
- [结果与绘图](#结果与绘图)：单位、带隙、返回数组。
- [能力与完整性](#能力与完整性)：已支持与未实现的边界。
- [数值算法与收敛](#数值算法与收敛)、[GitHub 对照](#github-对照)、[验证](#验证)。
- [算例脚本](../pwem_case/example/)：各算例的结构参数与求解设置。

所有公开调用的返回类型、字段和数组形状见[前端调用返回值逐项表](#前端调用返回值逐项表)。

## 快速开始

以下代码从项目根目录、已构建本地扩展的 Python 环境运行。求解不打印、不写数据。
`.plot(output=...)` 只保存图；不传 `output` 时返回坐标轴，由调用者使用 `plt.show()` 显示。

### 二维 TE 和 TM

```python
import matplotlib.pyplot as plt
from sRCWA import UnitCell2D

cell = UnitCell2D(((1, 0), (0, 1)), resolution=128)
cell.addCircle(radius=.2, epsilon=8.9)
crystal = cell.pwem(orders=3)
path = [(0, 0), (.5, 0), (.5, .5), (0, 0)]

fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
for ax, pol in zip(axes, ("TE", "TM")):
    bands = crystal.bands(path, labels=["Γ", "X", "M", "Γ"],
                          polarization=pol, num_bands=6, points_per_segment=20)
    bands.plot(ax=ax, title=pol)
fig.savefig("pwem_case/images/bands.png", dpi=240)
plt.close(fig)
```

`epsilon` 是相对介电常数，不是折射率；无损非磁介质可用 `epsilon=n**2`。
TE 固定指 **Hz 标量**，TM 固定指 **Ez 标量**。偏振必须显式指定，
仅接受 `"TE"`、`"TM"`、`"vector"`，大小写固定，无旧名称、别名或默认偏振。
同一个 `crystal` 可复用到多种偏振、路径和 Berry 计算。

### 二维 Berry 曲率

```python
from math import sqrt
import matplotlib.pyplot as plt
from sRCWA import UnitCell2D

cell = UnitCell2D(((.810, 0), (.810 / 2, 3**0.5 * .810 / 2)), background=3.7**2, resolution=128)
cell.addTriangle(side=.566, corner_radius=.100, epsilon=1,
                  center=(0, .810/sqrt(3)), angle=180)
crystal = cell.pwem(orders=3)
berry = crystal.berry(polarization="TE", band=0, mesh=12,
                      k_bounds=((0, 1), (0, 1)))
ax = berry.plot(output="pwem_case/images/berry.png")
plt.close(ax.figure)
```

这是便于试跑的低阶示例，正式结果需要独立检查 Fourier 阶数和网格收敛。
`band=0` 是最低带；库内完成本征态、重叠链接及曲率计算，用户无需写本征求解循环。
当前仅支持二维孤立单带；采样点简并或相邻态重叠消失会报错。

### 一维周期层与三维体晶体

```python
from sRCWA import PWEM, UnitCell3D
from sRCWA.pwem import sample_1d_layers

epsilon = sample_1d_layers(1, [0, .4, 1], [12, 1], resolution=128)
one_d = PWEM(epsilon, periods=1, orders=5)
bands_1d = one_d.bands([(0,), (.5,)], polarization="TE", num_bands=4)
bands_1d.plot(output="pwem_case/images/bands_1d.png")

cell = UnitCell3D(((1, 0, 0), (0, 1, 0), (0, 0, 1)), resolution=24)
cell.addSphere(radius=.25, epsilon=12)
bands_3d = cell.pwem(orders=1).bands(
    [(0, 0, 0), (.5, 0, 0), (.5, .5, 0), (.5, .5, .5), (0, 0, 0)],
    labels=["Γ", "X", "M", "R", "Γ"], polarization="vector", num_bands=6)
bands_3d.plot(output="pwem_case/images/bands_3d.png")
```

三维必须使用 `vector`。一维在 y/z 方向均匀、沿 x 传播；二维在 z 方向无限均匀且
`kz=0`；三维在三个方向均周期。二维无限长柱不等于有限厚度光子晶体板。

## 从介电区域开始建模

实空间晶格基矢按**行**排列。区域中心、半径和尺寸为笛卡尔实际长度，
与晶格使用同一种单位；不是像素或分数坐标。背景默认 `epsilon=1`。
区域自动周期重复，后添加的区域覆盖先前材料，空气孔直接填 `epsilon=1`。
圆环只填环带，其中心保留此前材料。

| 单胞入口 | 参数与含义 |
| --- | --- |
| `UnitCell2D(lattice_vectors, *, background=1, resolution=256, sampling="center")` | 任意二维非奇异晶格 |
| `UnitCell3D(lattice_vectors, *, background=1, resolution=64)` | 任意三维非奇异晶格 |

晶格统一由构造器接收基矢矩阵：方晶格为 `((a,0),(0,a))`，
矩形为 `((Px,0),(0,Py))`，三角晶格为 `((a,0),(a/2,sqrt(3)*a/2))`；
三维正交晶格为对角矩阵 `diag(Px,Py,Pz)`。所有晶格使用同一校验和采样实现。

`resolution` 为整数或每轴采样数元组，轴沿原胞基矢。默认在
`(i+.5)/N-.5` 处采样，原胞以原点为中心。二维还可使用 `sampling="node"`
在 `i/N-.5` 处采样。增加采样数不会增加平面波数。

| 区域方法（均返回当前 cell） | 几何参数 |
| --- | --- |
| `addCircle(radius=..., epsilon=..., center=(0,0))` | 二维圆 |
| `addRing(inner_radius=..., outer_radius=..., epsilon=..., center=(0,0))` | 二维圆环 |
| `addRectangle(size=(width,height), epsilon=..., center=(0,0), angle=0)` | 完整宽高；angle 为逆时针度数 |
| `addTriangle(side=..., epsilon=..., corner_radius=0, center=(0,0), angle=0)` | 等边三角形，side 为倒圆角前边长，圆角向内；angle=0 顶点朝 +y |
| `addBox(size=(Lx,Ly,Lz), epsilon=..., center=(0,0,0))` | 三维轴对齐长方体，完整尺寸 |
| `addSphere(radius=..., epsilon=..., center=(0,0,0))` | 三维球 |
| `addCylinder(radius=..., length=..., epsilon=..., center=(0,0,0), direction=(0,0,1))` | 三维有限圆柱，完整长度；方向自动归一化 |

`cell.sample()` 返回独立材料数组；`cell.plot(output=None, ...)` 返回 Matplotlib Axes。
三维预览可指定 `resolution=24`，只影响预览。
`cell.pwem(orders=3, normalization_length=None)` 采样并创建独立求解器快照；
之后修改 cell，需重新创建求解器才能生效。

### 单胞前端的完整返回值

`UnitCell2D`/`UnitCell3D` 的公开只读属性为 `lattice_vectors: float64[D,D]` 和 `resolution: tuple[int,...]`。上述几何添加方法返回当前单胞对象本身，不返回区域编号。方法名统一为 `addCircle`、`addRectangle` 等小驼峰形式，不提供旧下划线名称的兼容别名；参数拼写和尺寸含义保持不变。它们没有公开的 `periods` 或 `background` 属性。

| 方法/属性 | 返回类型与完整内容 |
| --- | --- |
| `UnitCell2D.sample()` | 新的 C contiguous `float64[N1,N2]`；轴 0/1 分别沿第一/第二晶格基矢，后添加区域覆盖先添加区域。 |
| `UnitCell3D.sample()` | 新的 `float64[N1,N2,N3]`（全为标量材料）或 `float64[N1,N2,N3,3,3]`（任一张量材料）；标量在张量输出中展开为 `epsilon*I`。 |
| `cell.pwem(...)` | 新的 `PWEM` 快照，包含 `dimension`、`anisotropic`、`plane_wave_count`、`orders`、`periods`、`lattice_vectors`、`reciprocal_vectors`、`normalization_length` 属性。 |
| `cell.plot(...)` | `matplotlib.axes.Axes`（二维）或 `mpl_toolkits.mplot3d.axes3d.Axes3D`（三维）；不会返回采样数组。 |

`sample()` 的材料值是相对介电常数；区域 `epsilon` 回调返回标量或与采样坐标
同 shape 的实数组，回调不会改变返回数组的 dtype。`plot(output=...)` 仍返回 Axes，
同时将图像写入指定路径；不传 `output` 不产生文件。

### 空间变化的材料

二维所有区域接受正实标量或 `epsilon(x,y)` 函数。函数只在区域内求值，
坐标是相对区域中心、随区域旋转的局部笛卡尔坐标，包含周期镜像处理。
返回标量或与 x 同形状的一维数组。背景仍需常数。

```python
cell = UnitCell2D(((1, 0), (1 / 2, 3**0.5 * 1 / 2)), resolution=128)
cell.addCircle(radius=.4, epsilon=lambda x, y: 8+3*(x*x+y*y))
```

这是**空间梯度**，不是随频率变化的色散。若公式使用 SI 长度而晶格使用 um，
需在函数内显式换算。重叠区域按添加顺序覆盖；同一区域的周期镜像相互重叠时，
按镜像索引升序覆盖。回调在每次采样时重新求值。

### 三维各向异性材料

三维背景与区域可使用正实标量或实对称正定的 `3×3` 相对介电张量：

```python
cell = UnitCell3D(((1, 0, 0), (0, 1, 0), (0, 0, 1)), resolution=24)
cell.addSphere(radius=.2, epsilon=[[4, .2, 0], [.2, 5, 0], [0, 0, 6]])
crystal = cell.pwem(orders=1)
k0 = crystal.solve((.1, .2, .3), polarization="vector", num_bands=6)
```

张量分量始终在固定的笛卡尔坐标系中；旋转几何不会自动旋转材料。
材料旋转需显式传入 `R @ epsilon @ R.T`。不支持复数、非对称或非正定张量。

### 直接提供介电数组

自定义形状可自行采样，再使用同一个 `PWEM` 求解器，无需另写算法：

```text
PWEM(epsilon, periods=None, orders=3, normalization_length=None,
     *, lattice_vectors=None)
```

- 标量数组形状 `(N1,)`、`(N1,N2)` 或 `(N1,N2,N3)`；三维张量为 `(N1,N2,N3,3,3)`。
- `periods`（正长度标量或 D 元组）与 `lattice_vectors` 二选一。
- `lattice_vectors` 为实数非奇异 `D×D` 矩阵；采样轴沿原胞分数坐标，末端点不重复。
- `orders` 为非负整数或 D 元组；保留每轴 `-M_i ... +M_i`。
- `normalization_length` 默认第一条实空间基矢的长度，决定归一化频率中的 a。

属性：`dimension`、`anisotropic`、`plane_wave_count`、`orders`、`periods`、
`lattice_vectors`、`reciprocal_vectors`、`normalization_length`。
其中 `periods` 为各基矢长度；张量格式即使表示各向同性也令 `anisotropic=True`。
不要修改求解器元数据来改变晶格或阶数，应重新构造 PWEM。

## 求解接口

```text
crystal.bands(vertices, *, points_per_segment=20, polarization,
              num_bands=8, labels=None, inverse_rule="fourier") -> BandResult

crystal.berry(*, band=0, mesh=40, k_bounds=((0,1),(0,1)),
              polarization, inverse_rule="fourier") -> BerryResult

crystal.solve(kpoint, *, polarization, num_bands=None,
              inverse_rule="fourier") -> k0

crystal.solve_modes(kpoint, *, polarization, num_bands=None,
                    inverse_rule="fourier") -> (k0, vectors)

crystal.sample_modes(kpoint, vectors, points, *, polarization,
                     periodic_part=False) -> fields
```

以上为签名示意。单点和路径输入都是**倒格基矢分数坐标**，不是笛卡尔波矢：
若实空间矩阵为 A，则 `B=2*pi*inv(A).T`，`k_cartesian=k_reduced @ B`。
二维例：方晶格 X=`(.5,0)`、M=`(.5,.5)`；上述三角晶格 M=`(.5,0)`、K=`(2/3,1/3)`。
标签只控制显示，不参与计算，库不根据 Γ/X/K 名称猜测路径。

| 参数 | 定义 |
| --- | --- |
| `vertices` | `(P,D)` 路径顶点，至少两个 |
| `points_per_segment=S` | 每段区间数，实际点数 `Nk=(P-1)*S+1`，连接点只保留一次 |
| `labels` | P 个标签，默认按顶点编号显示 |
| `num_bands` | 返回最低若干条带；正整数或 None（全部）；超过基底大小报错 |
| `band` | 从 0 开始的带索引，仅用于单带 Berry |
| `mesh` | 每轴小网格数，整数或 `(Nu,Nv)`；实际求解 `(Nu+1)*(Nv+1)` 个顶点 |
| `k_bounds` | `((u_min,u_max),(v_min,v_max))`；默认覆盖一个倒格原胞平行四边形 |
| `inverse_rule` | `"fourier"`（默认）或 `"matrix"`；精确定义见下文 |

### PWE 输入与输出类型

| 输入 | 类型与单位 | 约束 |
| --- | --- | --- |
| `vertices` | `float64[P,D]`，D 为 1、2 或 3 | 倒格基矢分数坐标；至少两个顶点，路径按给定顺序连接。 |
| `points_per_segment` | 正整数 `S` | 每段等分为 `S` 个区间，返回点数 `Nk=(P-1)S+1`。 |
| `polarization` | 字符串 `"TE"`、`"TM"` 或 3D 的 `"vector"` | TE 输出 `Hz`，TM 输出 `Ez`；3D vector 为横向全矢量 H。 |
| `num_bands` | 正整数或 `None` | 返回最低 `Nb` 条带；`None` 返回全部，超过本征基底大小报错。 |
| `inverse_rule` | `"fourier"` 或 `"matrix"` | 只影响介电函数卷积求逆方式，不改变输入坐标和输出单位。 |

`crystal.bands(...)` 返回 `BandResult` 对象而不是元组；`crystal.solve(...)` 返回
`float64[Nb]` 的单点 `k0` 数组；`solve_modes(...)` 返回二元组
`(k0, vectors)`，其中 `k0.shape==(Nb,)`，标量 `vectors.shape==(Ng,Nb)`，
矢量 `vectors.shape==(3*Ng,Nb)`，`Ng` 是
保留 Fourier 基大小。`k0` 固定为 `float64`，`vectors` 固定为 `complex128`。

`solve_modes` 支持 1D/2D 的 TE/TM 和 1D/2D/3D 的 vector。
列是周期场的 Fourier 系数，谐波按每轴 -orders 到 +orders 的字典序排列，末轴最快。
TE 为 Hz，欧氏归一；TM 为 Ez，按介电卷积矩阵度量归一，不能直接用普通内积算其 Berry。
vector 返回固定笛卡尔坐标下的磁场 H，行 `3*g + 0/1/2` 对应第 g 个谐波的
Hx/Hy/Hz，列满足欧氏正交归一（单位胞平均磁场平方范数为 1，mu=1）。
每个非零 `q=k+G` 满足 `q·H_G=0`；这也适用于斜晶格和三维实对称正定介电张量。
精确 `q=0` 时，两条声学零频模使用任意的 x/y 正交基，不代表从指定方向趋近 Γ 的极限。
简并子空间内的向量可随求解器旋转，不能按某个固定分量逐项比较不同运行的本征矢量。
返回值为周期部分的 Fourier 系数，可用 `sample_modes` 重建实空间场；
vector 模式尚不提供由 H 转换得到的 E 场。

```python
k0, h = crystal.solve_modes((.1, .2, .3), polarization="vector", num_bands=6)
h_xyz = h.reshape(crystal.plane_wave_count, 3, len(k0))
# points 为相对介电数组第一个采样点的实空间分数坐标。
points = np.array([[0., 0., 0.], [.2, .3, .4]])
field = crystal.sample_modes((.1, .2, .3), h, points, polarization="vector")
# field.shape == (2, 3, 6)，最后两轴为 Hx/Hy/Hz、能带。
```

`sample_modes(kpoint, vectors, points, *, polarization, periodic_part=False)`
复用现有系数，不再求解本征问题。`points.shape==(P,D)`；标量输出为
`complex128[P,Nb]`（TE 为 Hz、TM 为 Ez），vector 输出为 `complex128[P,3,Nb]`。
空点集 `(0,D)` 返回相应空数组。系数列也可为线性叠加；不会重新归一化，
调用者负责使用对应晶体、波矢和偏振的系数。采样精度受原有 Fourier 截断限制。

坐标约定：令 `u=points`，实空间位移为 `r=u @ lattice_vectors`。
原点是输入 epsilon 数组的全零索引位置，样点索引 i 对应 `u=i/N`。
默认求和 `sum_G F_G exp(2*pi*i*(G+k)·u)`，允许胞外坐标，满足 Bloch 平移关系。
`periodic_part=True` 则省略 k，只返回周期部分。
由 `UnitCell2D/3D.pwem()` 创建的晶体也遵循这一原点约定：
若位置 s 相对几何中心表示为分数坐标，传入 `u=s-s0`，中心采样的
`s0=0.5/resolution-0.5`；2D 节点采样为 `s0=-0.5`。
笛卡尔几何位置 x 则先转换 `s=x @ inv(lattice_vectors)`。
这与居中几何原点下的模态仅相差整体相位，不影响强度。

路径辅助函数 `reciprocal_path(vertices, points_per_segment=20, *, reciprocal_vectors=None)`
返回 `(kpoints, distances, vertex_indices)`。提供倒格基矢时 distances 为真实笛卡尔距离，
不提供时为分数坐标距离；通常直接调用 `bands` 即可。

## 结果与绘图

### BandResult

| 成员 | 形状、单位或含义 |
| --- | --- |
| `k0` | `(Nk,Nb)`，`omega/c`，rad/几何长度单位 |
| `kpoints` | `(Nk,D)`，倒格分数坐标 |
| `cartesian_kpoints` | `(Nk,D)`，rad/几何长度单位 |
| `normalized_kpoints` | `(Nk,D)`，笛卡尔 `q=k*a/(2*pi)` |
| `distances` | `(Nk,)`，累计笛卡尔倒空间路径距离 |
| `vertex_indices` / `labels` | 路径顶点对应的数组索引 / 标签 |
| `polarization` / `lattice_vectors` / `periods` / `normalization_length` | 本次结果的偏振及晶格元数据 |

若路径有 `Nk` 个采样点、请求 `Nb` 条带，则所有频率数组的第一维都是 `Nk`，第二维
都是 `Nb`：`k0.shape == frequencies().shape == (Nk,Nb)`。`kpoints` 和
`cartesian_kpoints` 的 shape 是 `(Nk,D)`，`distances.shape == (Nk,)`；它们按路径
顺序排列，不包含额外的段编号。`bands.frequencies(unit=...)` 返回独立的
`float64[Nk,Nb]` 数组，`unit="normalized"` 时无量纲，实际 Hz/GHz/THz 必须同时
提供几何长度单位。

`bands.frequencies(unit="normalized", *, length_unit=None)` 返回频率数组。
unit 支持 `normalized/Hz/GHz/THz`；换算实际频率必须显式提供几何单位
`length_unit="m"/"mm"/"um"/"nm"`。程序不猜测单位。
每个点的列按频率升序排列，简并重数保留，不跟踪跨点模式身份。

`PathGap` 是 frozen dataclass，完整字段为 `band: int`（下方带的 0 起始索引）、
`lower: float`、`upper: float`；只读属性 `width: float=upper-lower` 和
`relative_width: float=2*width/(upper+lower)`。`BandResult.path_gaps()` 返回
`tuple[PathGap, ...]`，没有额外的全布里渊区带隙字段。

```text
bands.plot(ax=None, *, num_bands=None, x_axis="distance", ylim=None,
           title=None, label=None, output=None, figsize=(7,5.5), dpi=240,
           frequency_unit="normalized", length_unit=None, gap_after=None, **kwargs)
```

- 返回 Axes。`ax` 可组合子图；`label` 为整个偏振添加一个图例项。
- `num_bands` 仅限制显示条数，不重算；与求解时名称统一，旧 `bands=` 不再支持。
- `x_axis="distance"` 按真实路径长度；`"segments"` 每段等宽；`"kx"/"ky"/"kz"` 为笛卡尔 q 分量。
- `ylim` 使用所选频率单位，只限制视图，不改变求解范围。
- `gap_after=N` 标出第 N 与 N+1 条显示带之间的路径间隙，N 为正的条数。
- `kwargs` 传给 Matplotlib `Axes.plot`，如 color、linewidth、marker、linestyle。
- `output` 支持 Path/字符串，会创建父目录。绘图不自动 show 或 close；批量保存后关闭 figure。

### 路径带隙

```python
gaps = bands.path_gaps(frequency_unit="normalized", length_unit=None)
for gap in gaps:
    ax.axhspan(gap.lower, gap.upper, alpha=.2)
```

返回 `tuple[PathGap]`，只包含严格正宽度的相邻带间隙。
`gap.band` 是下方带的 **0 起始索引**，`lower=max(lower_band)`，`upper=min(upper_band)`，
`width=upper-lower`，`relative_width=width/((upper+lower)/2)`（比例，不是百分数）。
上下边界与宽度使用所选频率单位。单带结果返回空元组。
例如 `gap.band=1` 表示第 2/3 条带，等价于绘图 `gap_after=2`。

这是对**已采样路径**的统计；局部两条曲线分离，不一定存在沿整条路径的间隙。
路径空白也不证明整个布里渊区的完全带隙；需检查路径外波矢以及数值收敛。

### BerryResult

| 成员 | 形状、单位或含义 |
| --- | --- |
| `kpoints` | `(Nu+1,Nv+1,2)`，分数倒空间网格顶点 |
| `normalized_kpoints` | 同形状，笛卡尔 q 坐标 |
| `flux` | `(Nu,Nv)`，沿递增 u/v 方向的有向 Berry 相位，rad |
| `curvature` | `(Nu,Nv)`，flux 除以有符号 q 面积 |
| `integral` | 所选范围内笛卡尔取向的积分除以 `2*pi`，不取整为 Chern 数 |
| `minimum_gap` | 所有采样顶点与邻带的最小 k0 间隔，rad/几何长度单位 |
| `band` / `polarization` / `lattice_vectors` / `normalization_length` | 带索引及求解元数据 |

```text
berry.plot(ax=None, *, colorbar=True, clim=None, points=None, title=None,
           output=None, figsize=(6,5), dpi=240, **kwargs)
```

返回 Axes，绘制 q 平面上的曲率。默认色标关于零对称，`clim=(min,max)` 固定色标。
`points={"K": (2/3,1/3)}` 使用分数倒空间坐标注释；kwargs 传给 pcolormesh。

采用 `A=i<u|M grad u>`，`flux=-arg(Uu Uv Uu* Uv*)`；TE 的 M=I，TM 的 M=C_epsilon。
两侧边界各自求解，不对固定 G 索引的态做简单周期回卷。求解时只保留相邻两行态。
采样点之间的交叉仍可能漏检；minimum_gap 不是连续区域无简并的保证。
有限 Fourier 截断破坏严格的倒空间平移等价，积分需检查阶数与网格收敛。
任意范围积分和谷积分通常不是整数，不能直接称作 Chern 数。

## 能力与完整性

**无损、无色散周期介质的核心能带流程已可用；尚非完整的通用光子能带软件。**

| 能力 | 本地状态 |
| --- | --- |
| 1D/2D 标量 TE、TM；1D/2D/3D 横向 vector | 支持，包括斜晶格、真实零频分支、路径扫描 |
| 三维各向异性 | 支持实对称正定 epsilon 张量 |
| 磁性、损耗、负 epsilon、频率色散 | 不支持；mu 固定为 1，输入必须为正实无色散材料 |
| 2D 孤立单带 Berry | 支持 TE/TM 的规范不变小网格相位及正确度量 |
| 简并带子空间、非阿贝尔 Berry、Wilson loop、3D/vector Berry | 未实现 |
| 本征场 | 标量和全矢量 H 的 Fourier 系数、任意分数坐标场采样；vector E 场与群速度未封装 |
| 大规模部分谱、目标频率、对称性分块、跨点模式跟踪 | 未实现；当前稠密全谱求解 |
| 任意多边形、CAD、3D 材料函数 | 无高层入口；可自行生成 epsilon 数组 |
| 有限厚度开放板的泄漏模、复频、Q 因子 | 不属于当前 PWEM；参见 [模态 API](modes_api.md) 的 metasurfaceBands |
| 超胞板模型 | 可用 3D 周期晶格与空气间隔近似周期板阵列，需收敛空气层；不施加出射边界 |

RCWA 入射偏振按入射面定义；板的 TE-like/TM-like 是模态分类，不能直接等同本处的
二维 TE/TM 标量分离。`run_huang_2020_science_fig1b.py`、`run_trushin_2026_fig1c.py`
虽然位于 pwem_case 目录，实际调用 RCWA 的 `metasurfaceBands`，不是 PWEM 能力证明。
历史文件 `run_tm_pwem_fdfd_dispersive_benchmark.py` 实际只算无色散 TE（Hz）PWEM，
没有 FDFD 比较；图片名称已改为 `te_pwem_circle_benchmark.png`。

## 数值算法与收敛

FFT、卷积矩阵、本征求解、路径扫描与 Berry 重叠由后端完成；Python 负责几何、坐标与绘图。
偏振仅接受 `TE`、`TM`、`vector`，前端不另建别名映射。
原生类型与头文件见 [C++ PWEM 接口](cpp_api.md#pwem-接口)。

| 偏振 | 本征方程，q=k+G |
| --- | --- |
| TE（Hz） | `(Qx eta Qx + Qy eta Qy) H = k0^2 H` |
| TM（Ez） | `diag(qx^2+qy^2) E = k0^2 C_epsilon E` |
| vector | `curl epsilon^-1 curl H = k0^2 H`，逐谐波投影到两个横向分量 |

vector 使用 `2*Ng` 维矩阵，消除非零 q 的纵向伪模；Γ 点保留两条声学零频分支。
标量使用 Ng 维矩阵。FFT 约定为 `exp(-i*2*pi*m*j/N)`，除以总采样数，
卷积矩阵 `C[i,j]=epsilon_hat(G_i-G_j)`，场展开为 `exp(i*(k+G)*r)`。

| inverse_rule | eta 的构造 |
| --- | --- |
| `fourier`（默认） | 逐采样点求 epsilon 的逆，再构造卷积矩阵 |
| `matrix` | 先构造 epsilon 卷积矩阵，再求矩阵逆 |

张量的逆是完整 3×3 或 3Ng×3Ng 矩阵逆，不是逐元素倒数。
TM 始终使用 C_epsilon，不受该选项影响。旧 `tm_inverse_rule` 不支持。
两种规则在有限阶、非连续材料上不同，没有一种规则对所有结构都保证更快收敛。

每轴截断 `-M_i...M_i`，`Ng=product(2*M_i+1)`。这是倒格基矢方向的矩形/长方体截断，
不是球形截断；斜晶格有限阶未必保留完整点群对称性。
卷积差阶需要 `[-2*M_i,2*M_i]`，因此采样数须满足 `N_i>=4*M_i+1`。
这只是 FFT 差阶不混叠的最低条件，不保证几何采样充分。

当前 LAPACK 求完整本征谱后截取最低若干条：**减少 num_bands 不降低本征矩阵维数或全谱求解成本**。
存储 O(Ng²)，每 k 点求解 O(Ng³)；三维增长尤其快。例如 orders=5 时
Ng=1331，vector 矩阵为 2662×2662。实对称张量准备还涉及更大的卷积矩阵。

建议先用低阶确认几何和路径，再分别增加 resolution、orders、路径点数或 Berry mesh。
保持 normalization_length、材料参数和 inverse_rule 一致后比较目标频率或积分。
不能把增大绘图分辨率当作提高求解精度，也不能把返回条数当作 Fourier 阶数。

本征值按频率升序排列；微小负平方频率按浮点误差阈值裁零，显著负值报错。
阈值为 `128*machine_epsilon*matrix_size*max(1,max_abs_eigenvalue)`，不代表截断误差界。
无频率扫描范围或 shift-invert 参数，ylim 仅限显示。

## GitHub 对照

以下项目可用于比较建模方式和求解范围；表中列出接口差异，不包含跨软件数值对标。

| 项目与源代码 | 可借鉴点 | 本地对应及差距 |
| --- | --- | --- |
| [MPB / Meep 示例](https://github.com/NanoComp/meep/blob/master/python/examples/mpb_hole_slab.py) | geometry、k_points、num_bands 交给 ModeSolver；板超胞使用 z-even/z-odd 分类 | 本地使用 cell → crystal.bands；目前没有对称性奇偶分块，3D 统一 vector |
| [Legume PlaneWaveExp](https://github.com/fancompute/legume/blob/master/legume/pwe/pwe.py) | run(kpoints, pol, numeig)，循环在库内；另提供 Fourier/实空间场接口 | 本地 bands 返回独立结果，sample_modes 重建标量场或矢量 H。所查看的 PWE run 同样全矩阵 eigh 后选带 |
| [PythTB WFArray](https://github.com/pythtb/pythtb/blob/main/pythtb/wfarray.py) | berry_flux 封装网格链接，支持多态子空间组织 | 仅借鉴 Berry 组织；PythTB 是紧束缚工具，不是 Maxwell PWE。本地目前只支持孤立单带 |

所查看文件的 Git blob：MPB 示例 `e95faa480d145ccbf3d57145c587c0108462d07b`；
Legume PWE `ec9cf5a88b8973e42f341d1c58eca6bf6fd44ba0`；
PythTB WFArray `2183d48dd6bd8b7829c275832329848fdaf4c3b2`。

本地接口保留一个明确入口：材料由 cell 定义，路径和条数交给 bands，网格和带索引交给 berry，
统一使用 num_bands，不增加 run_te/run_tm 等另一套调用名称或兼容分支。

## 验证

```powershell
ctest --test-dir build -R '^rcwaKernelTests$' --output-on-failure
```

Python 测试脚本已移除；当前保留 `tests/pwemTests.cpp` 和
`tests/numericalKernelTests.cpp` 中的原生回归。通过测试不等于任意算例都已收敛。

直接使用原生库时见 [C++ PWEM 接口](cpp_api.md#pwem-接口)。

## 前端调用返回值逐项表

D 为维度，Ng 为保留平面波数，Nb 为返回带数，Nk=(顶点数-1)*points_per_segment+1。数组记为 dtype[shape]，均为 NumPy ndarray。所有项目自定义结果对象的公开数据属性逐行列在下方；Matplotlib 对象不具有本库定义的固定数值字段。

| 调用 | 返回类型 | 完整字段 / 元素 |
| --- | --- | --- |
| `UnitCell2D(...)` | `UnitCell2D` | [单胞公开属性](#单胞公开属性) |
| `UnitCell2D.addCircle(...)` | `UnitCell2D` | 返回 self；单胞公开属性 |
| `UnitCell2D.addRing(...)` | `UnitCell2D` | 返回 self；单胞公开属性 |
| `UnitCell2D.addRectangle(...)` | `UnitCell2D` | 返回 self；单胞公开属性 |
| `UnitCell2D.addTriangle(...)` | `UnitCell2D` | 返回 self；单胞公开属性 |
| `UnitCell2D.sample(...)` | `float64[N1,N2]` | 完整材料网格，无字典字段 |
| `UnitCell2D.pwem(...)` | `PWEM` | 独立快照；[PWEM 对象字段](#pwem-对象字段) |
| `UnitCell2D.plot(...)` | `matplotlib.axes.Axes` | 返回绘图坐标轴 |
| `UnitCell3D(...)` | `UnitCell3D` | [单胞公开属性](#单胞公开属性) |
| `UnitCell3D.addBox(...)` | `UnitCell3D` | 返回 self；单胞公开属性 |
| `UnitCell3D.addSphere(...)` | `UnitCell3D` | 返回 self；单胞公开属性 |
| `UnitCell3D.addCylinder(...)` | `UnitCell3D` | 返回 self；单胞公开属性 |
| `UnitCell3D.sample(...)` | `float64[N1,N2,N3] 或 float64[N1,N2,N3,3,3]` | 完整材料网格，无字典字段 |
| `UnitCell3D.pwem(...)` | `PWEM` | 独立快照；[PWEM 对象字段](#pwem-对象字段) |
| `UnitCell3D.plot(...)` | `mpl_toolkits.mplot3d.axes3d.Axes3D` | 返回绘图坐标轴 |
| `PWEM(...)` | `PWEM` | PWEM 对象字段 |
| `PWEM.solve(...)` | `float64[Nb]` | 按本征频率排序的 k0；不会返回 complex128 |
| `PWEM.solve_modes(...)` | `tuple[ndarray,ndarray]` | [0]:float64[Nb]；[1]:complex128[Ng,Nb]（标量）或 complex128[3*Ng,Nb]（矢量 H） |
| `PWEM.sample_modes(...)` | `ndarray` | complex128[P,Nb]（标量 Ez/Hz）或 complex128[P,3,Nb]（矢量 H） |
| `PWEM.bands(...)` | `BandResult` | [能带结果完整字段](#能带结果完整字段) |
| `PWEM.berry(...)` | `BerryResult` | [Berry 结果完整字段](#berry-结果完整字段) |
| `reciprocal_path(...)` | `tuple[ndarray,ndarray,ndarray]` | [路径采样元素](#路径采样元素) |
| `sample_1d_layers(...)` | `float64[resolution]` | 一维相对介电采样，无字段 |
| `BandResult(...)` | `BandResult` | 按构造参数封装数据；能带结果完整字段 |
| `BandResult.frequencies(...)` | `float64[Nk,Nb]` | 按 unit/length_unit 转换后的频率 |
| `BandResult.path_gaps(...)` | `tuple[PathGap,...]` | 每个正带隙一个对象；[路径带隙完整字段](#路径带隙完整字段) |
| `BandResult.plot(...)` | `matplotlib.axes.Axes` | 绘图坐标轴 |
| `BerryResult(...)` | `BerryResult` | Berry 结果完整字段 |
| `BerryResult.plot(...)` | `matplotlib.axes.Axes` | 曲率坐标轴 |
| `PathGap(...)` | `PathGap` | 路径带隙完整字段 |

### 单胞公开属性

当前 UnitCell2D/3D 只公开这两个数据属性，不提供 background 或 periods 属性；背景从构造参数设定。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lattice_vectors` | `float64[D,D]` | 实空间基矢按行，副本 |
| `resolution` | `tuple[int,...]` | D 维采样数 |

### PWEM 对象字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `dimension` | `int` | 1/2/3 |
| `anisotropic` | `bool` | 是否输入张量网格 |
| `plane_wave_count` | `int` | Ng |
| `orders` | `tuple[int,...]` | 各维非负截断阶 |
| `periods` | `tuple[float,...]` | 各基矢长度 |
| `lattice_vectors` | `float64[D,D]` | 实空间基矢 |
| `reciprocal_vectors` | `float64[D,D]` | 倒空间基矢 |
| `normalization_length` | `float` | 归一化长度 a |

### 路径采样元素

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `[0] kpoints` | `float64[Nk,D]` | 分数坐标路径 |
| `[1] distances` | `float64[Nk]` | 累计距离 |
| `[2] vertex_indices` | `intp[顶点数]` | 每个顶点的采样索引 |

### 能带结果完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `kpoints` | `float64[Nk,D]` | 倒格分数坐标 |
| `k0` | `float64[Nk,Nb]` | omega/c |
| `distances` | `float64[Nk]` | 累计路径距离 |
| `vertex_indices` | `intp[顶点数]` | 顶点索引 |
| `labels` | `tuple[str,...]` | 顶点标签 |
| `periods` | `tuple[float,...]` | D 个基矢长度 |
| `normalization_length` | `float` | a |
| `polarization` | `str` | TE/TM/vector |
| `lattice_vectors` | `float64[D,D]` | 实空间基矢 |
| `reciprocal_vectors` | `float64[D,D]` | 求解器使用的倒格矢，按行存储 |
| `cartesian_kpoints` | `float64[Nk,D]` | 笛卡尔倒空间坐标 |
| `normalized_kpoints` | `float64[Nk,D]` | k*a/(2*pi) |

### 路径带隙完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `band` | `int` | 下方带的零基索引 |
| `lower` | `float` | 带隙下边缘 |
| `upper` | `float` | 带隙上边缘 |
| `width` | `float` | upper-lower |
| `relative_width` | `float` | 2*width/(upper+lower) |

### Berry 结果完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `kpoints` | `float64[Nu+1,Nv+1,2]` | 倒格分数坐标节点 |
| `flux` | `float64[Nu,Nv]` | 每个小网格的 Berry 通量 rad |
| `lattice_vectors` | `float64[2,2]` | 实空间基矢 |
| `reciprocal_vectors` | `float64[2,2]` | 计算 Berry 网格面积和标注坐标时使用的倒格矢 |
| `normalization_length` | `float` | a |
| `polarization` | `str` | TE/TM |
| `band` | `int` | 零基带索引 |
| `minimum_gap` | `float` | 采样节点最小隔离间距，k0 单位 |
| `normalized_kpoints` | `float64[Nu+1,Nv+1,2]` | 笛卡尔 q=k*a/(2*pi) |
| `curvature` | `float64[Nu,Nv]` | 通量除以有向 q 面积 |
| `integral` | `float` | 有向总通量/(2*pi)，不自动取整 |

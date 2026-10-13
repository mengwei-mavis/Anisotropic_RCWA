# 光子晶体平面波展开（PWE / PWEM）

底层实现位于 `include/rcwa/pwem.hpp`、`src/rcwa/pwem.cpp`，Python 绑定为
`PwemCrystal`，便捷入口为 `sRCWA.PWEM`。FFT、卷积矩阵装配、
横向投影、LAPACK 本征求解及整条 k 路径扫描都在 C++ 中完成。
Python 只负责构造材料采样、生成扫描路径、归一化和绘图，不再有独立的 PWE 求解器。

## 从介电区域开始建模

二维算例推荐使用 `UnitCell2D`：选晶格和背景，再按实际尺寸添加介质区域。
无需手写 `meshgrid`、圆环掩膜或周期镜像。以下例子是三角晶格空心柱：

```python
import matplotlib.pyplot as plt
from sRCWA import UnitCell2D

a = 0.500  # 统一使用 um
cell = UnitCell2D.triangular(a, background=1.0, resolution=512)
cell.add_ring(inner_radius=0.266*a, outer_radius=0.450*a, epsilon=12.0)

cell.plot()  # 查看真实笛卡尔坐标中的单胞介电分布，包含颜色条
crystal = cell.pwem(orders=7)  # 返回可重复使用的本地 C++ PWEM 求解器
bands = crystal.bands(
    [(0.5, 0), (0, 0), (2/3, 1/3), (0.5, 0)],
    labels=["M", "Γ", "K", "M"],
    points_per_segment=40, polarization="TE", num_bands=8,
)
bands.plot(x_axis="segments", ylim=(0, 0.5), output="bands.png")
plt.show()
```

`TE` 在本项目中表示 `Ez`，即电场沿无限长柱的轴线。`epsilon` 是相对介电常数，
不是折射率；若已知折射率 `n`，无损非磁介质填写 `epsilon=n**2`。
示例中的低阶参数便于试算，正式计算仍应检查网格和 Fourier 阶数收敛。

### 单胞和区域接口

| 调用 | 含义及返回值 |
| --- | --- |
| `UnitCell2D.square(a, background=1, resolution=256)` | 方形晶格，返回 `UnitCell2D`。 |
| `UnitCell2D.rectangular((Px, Py), ...)` | 矩形晶格，返回 `UnitCell2D`。 |
| `UnitCell2D.triangular(a, ...)` | 三角晶格，最近邻间距 `a`；基矢为 `(a,0)`、`(a/2,sqrt(3)*a/2)`。 |
| `UnitCell2D([[a1x,a1y],[a2x,a2y]], ...)` | 自定义二维原胞，基矢按行排列。 |
| `cell.add_circle(radius=..., epsilon=..., center=(0,0))` | 添加实心圆；返回当前 `cell`，可以连续调用。 |
| `cell.add_ring(inner_radius=..., outer_radius=..., epsilon=..., center=(0,0))` | 添加圆环；返回当前 `cell`。 |
| `cell.add_rectangle(size=(width,height), epsilon=..., center=(0,0), angle=0)` | 添加矩形；`size` 为完整宽高，`angle` 为绕中心逆时针旋转的角度数；返回当前 `cell`。 |
| `cell.sample()` | 返回新的 `numpy.ndarray`，`float64`、C 连续，形状 `(N1,N2)`，内容为相对介电常数。 |
| `cell.pwem(orders=3, normalization_length=None)` | 采样并返回准备好的 `PWEM`；默认归一化长度为第一条基矢长度。 |
| `cell.plot(output=None, ...)` | 预览介电网格；返回 `matplotlib.axes.Axes`，可选保存图片。 |

半径、矩形尺寸、中心坐标与晶格常数使用同一种**实际长度单位**；`center` 是笛卡尔
`(x,y)` 坐标，不是像素索引，也不是原胞分数坐标。默认原胞以原点为中心。
所有区域自动周期重复，超出原胞的部分会从对边接回，斜原胞同样适用。
后添加的区域在自身覆盖范围内替换先前材料。圆环只涂覆环带，其中心孔保留原材料。
例如，在介质背景中开空气孔：

```python
cell = UnitCell2D.square(1.0, background=12, resolution=512)
cell.add_circle(radius=0.2, epsilon=1.0)
# 也可叠加多个不同材料、不同位置的区域：
cell.add_rectangle(size=(0.12, 0.25), epsilon=4.0, center=(0.3, 0), angle=30)
```

`resolution` 可为单个整数或 `(N1,N2)`，两轴分别沿实空间基矢 `a1,a2`。
默认 `sampling="center"` 使用 `(i+0.5)/N-0.5` 的分数坐标；
`sampling="node"` 使用 `i/N-0.5`，现有 Zao 圆柱算例用它保留原采样。
`cell.sample()` 每次返回独立数组；`cell.pwem()` 是当时几何的快照。
之后修改 `cell` 不会改变已准备的 `crystal`，需重新调用 `cell.pwem()`。
多种偏振或多条路径应复用同一个 `crystal`。

### 空间变化的介电常数

二维圆、圆环、矩形的 `epsilon` 也可传入函数 `epsilon(x,y)`，无需把梯度材料
手工拆成多个区域。例如柱内 `epsilon(r)=k*r^2+b`：

```python
a = 1.0  # um；此值必须来自实际结构，不能只凭 R/a 确定
k = 3e12  # m^-2
b = 8.0
cell = UnitCell2D.triangular(a, background=1, resolution=512)
cell.add_circle(radius=.4*a, epsilon=lambda x, y: b+k*1e-12*(x*x+y*y))
```

`x,y` 是区域内部采样点相对该周期镜像中心的局部笛卡尔坐标，一维数组，
与晶格使用相同长度单位；矩形还会变换到随矩形旋转的局部坐标系。
回调只在区域内求值，返回正实有限标量或与 `x.shape` 相同的数组。
它在每次 `sample()` 时重新执行；若闭包依赖外部可变参数，后续采样会反映参数变动。
同一函数式区域的周期镜像若相互重叠，按镜像索引升序覆盖；不相交圆柱没有该歧义。
已准备的 `PWEM` 仍保存独立采样快照。

示例 `pwem_case/example/run_triangular_radial_dielectric_photonic_crystal_bands.py`
将 TE（本地命名，Ez）和 TM（Hz）绘制在同一张图的左右子图（左 TE、右 TM），共享纵轴范围，输出到
`pwem_case/images/triangular_radial_dielectric_photonic_crystal_bands.png`。
脚本按顶层过程式执行，无自定义函数及打印；变量 `results` 为
`{"TE": BandResult, "TM": BandResult}`，默认两者的
`normalized_frequency` 均为 `(181,16)`，单位为 `omega*a/(2*pi*c)`；
`k0` 为同形状数组，单位 rad/um。单胞介电分布也单独保存为 PNG。

截图未给出 `a` 的实际值，脚本暂按 `a=1 um`、`k` 单位 `m^-2` 计算。
曲线取决于无量纲量 `k*a^2`，所以改变 a 并非只改变频率单位。
图中的 `Γ–X–M–Γ` 暂按六角布里渊区的“中心—边中点—顶点—中心”解释，
对应常见三角晶格命名 `Γ–M–K–Γ`；代码明确给出分数倒空间坐标。
原文对 a、路径与偏振的定义尚需核对，当前不宣称已复现五个带隙或类 Dirac 点。

反比例径向材料示例为
`pwem_case/example/run_triangular_inverse_radial_dielectric_photonic_crystal_bands.py`：
柱内 `epsilon(r)=k/(r+d)+b`，`k=7e-6 m`、`d=2e-6 m`、`b=11`，`R=.3a`，
空气背景。几何坐标用 um，计算材料函数时将 r 换为 m；暂定 `a=1 um`，
柱心介电常数 14.5，柱边界内侧约 14.043478。
默认 `768²` 网格、13 阶展开、每段 61 点，顶层变量 `results` 保存两种偏振的
`BandResult`，每个 `normalized_frequency.shape=(181,20)`。
TE 位于左子图，TM 位于右子图；能带和单胞 PNG 使用
`pwem_case/images/triangular_inverse_radial_dielectric_*.png` 文件名。
这两个脚本直接在三角原胞上生成周期径向介电数组，再调用 `PWEM`；
无需定义材料回调函数或 `main()`。常量区域示例继续使用 `UnitCell2D/3D`。
斜线阴影表示相邻带之间在采样路径上的空白，可用 `show_path_gaps=False` 关闭；
它不表示已经检验整个布里渊区。截图未提供实际 a，正式复现需核实该长度及路径定义。
Γ、边中点、顶点三点的最低 20 带检查中，13→15 阶的最大绝对频率变化为
TE `0.000144`、TM `0.005109`；高带尤其是 TM 仍有截断变化，不能称为全谱已收敛。
默认仅显示宽度大于 `0.005` 的路径空白，避免将约 `0.002` 的有限阶简并劈裂
直接标为带隙；该显示阈值本身不构成带隙认证。

### 高层求解函数返回的数据格式

`crystal.solve(kpoint, ...)` 返回 `float64` 一维数组 `(Nb,)`，数值为
`k0=omega/c`，单位 `rad/长度`。`crystal.bands(...)` 返回 **`BandResult` 对象**，
不是字典、图片或元组。设路径有 `P` 个顶点，每段等分为 `S=points_per_segment`
个区间，则 `Nk=(P-1)*S+1`；相邻段共享端点只存一次。`Nb` 为返回的能带数，
`D` 为单胞维数。

路径采样由共享的 C++ `reciprocalPath` 完成。需要单独取得采样路径时，调用
`sRCWA.reciprocal_path(vertices, points_per_segment=20, reciprocal_vectors=None)`，
返回 `(points, distances, vertex_indices)`。可选倒格矢按行排列；提供时距离使用实际
倒空间度量，否则使用输入坐标的欧氏距离。支持一至三维。

| 属性 | 类型 / 形状 | 内容和单位 |
| --- | --- | --- |
| `bands.normalized_frequency` | `float64[Nk,Nb]` | `omega*a/(2*pi*c)=a/lambda`，无量纲；**第 i 行是第 i 个 k 点，第 j 列是第 j+1 条能带**。 |
| `bands.k0` | `float64[Nk,Nb]` | `omega/c`，单位 `rad/长度`。 |
| `bands.kpoints` | `float64[Nk,D]` | 倒格矢分数坐标，无量纲。 |
| `bands.cartesian_kpoints` | `float64[Nk,D]` | 实际笛卡尔波矢，单位 `rad/长度`。 |
| `bands.distances` | `float64[Nk]` | 实际倒空间累计路径长度，单位 `rad/长度`。 |
| `bands.vertex_indices` | 整数数组 `[P]` | 高对称顶点对应的行索引，从 0 开始。 |
| `bands.labels` | 长度 `P` 的元组 | 顶点标签，例如 `("M","Γ","K","M")`。 |
| `bands.lattice_vectors` | `float64[D,D]` | 实空间晶格基矢，按行排列，单位为建模长度单位。 |
| `bands.periods` | 长度 `D` 的元组 | 实空间基矢长度。 |
| `bands.normalization_length` | `float` | 归一化所用的 `a`，单位为建模长度单位。 |
| `bands.polarization` | `str` | 本地偏振名 `TE`、`TM` 或 `vector`。 |

例如上面的 4 个顶点、每段 40 个区间、8 条能带，返回形状为 **`(121,8)`**：

```python
frequency = bands.normalized_frequency  # (121,8)
first_band = frequency[:, 0]            # (121,)，第一条能带
gamma_row = bands.vertex_indices[1]     # 40，路径中的第二个顶点 Γ
gamma_bands = frequency[gamma_row, :]    # (8,)，Γ 点所有已求得频率
```

每一行按频率升序排列，简并重数保留；列号不代表跨交叉点跟踪后的模态身份。
`num_bands=None` 返回基底允许的全部能带。

### 绘图与保存

`bands.plot()` 和 `cell.plot()` 均返回 **Matplotlib `Axes`**。
`output="目录/文件.png"` 会自动创建目录并保存；不传则只创建图，不自动弹窗。
交互查看用 `plt.show()`，批量保存后用 `plt.close(ax.figure)` 释放图形。

```python
ax = bands.plot(x_axis="segments", ylim=(0, 0.5),
                marker=".", linestyle="none", color="blue",
                title="Ez bands", output="output/bands.png", dpi=240)
plt.close(ax.figure)
```

| `bands.plot` 参数 | 行为 |
| --- | --- |
| `x_axis="distance"`（默认） | 按真实倒空间路径距离排列顶点。 |
| `x_axis="segments"` | 每段路径等宽，适合对齐文献图；不改变返回的原始数据。 |
| `x_axis="kx"` / `"ky"` / `"kz"` | 横轴为实际笛卡尔波矢分量乘归一化长度，例如 `kx*a`；仅接受存在的维度。 |
| `bands=4` | 只画已经求得的最低 4 条能带，不重新计算。 |
| `ylim=(0,0.5)`, `title="..."` | 纵轴显示范围与标题。 |
| `ax=existing_axis`, `label="Ez"` | 叠加到已有坐标轴；该组能带只生成一个图例项。 |
| `output`, `figsize`, `dpi` | 保存位置、新图尺寸和保存分辨率；默认新图 `(7,5.5)`、240 dpi。 |
| `color`, `marker`, `linestyle`, `markersize` 等 | 直接传给 Matplotlib `Axes.plot`。 |

双偏振叠加也无需手工处理频率数组与刻度：

```python
ax = te_bands.plot(label="Ez", color="blue", ylim=(0,0.8))
tm_bands.plot(ax=ax, label="Hz", color="red", output="two_polarizations.png")
```

## 通用三维单胞建模

`UnitCell3D` 使用与二维相同的“晶格 + 背景 + 区域”方式；结构名称、层序和
高对称路径都由前端定义。C++ 后端只接收介电采样和晶格基矢，不包含 Woodpile 专用算法。

```python
from sRCWA import UnitCell3D

cell = UnitCell3D.orthorhombic((1.0, 1.0, 1.4), background=1, resolution=64)
cell.add_box(size=(1.0, 0.4, 0.35), center=(0, 0, -0.525), epsilon=9.72)
cell.add_sphere(radius=0.15, center=(0.3, 0.1, 0.2), epsilon=4)
epsilon_grid = cell.sample()  # float64[64,64,64]
crystal = cell.pwem(orders=2, normalization_length=1.0)
# 三维必须使用 vector；路径坐标为原胞倒格矢的分数坐标。
bands = crystal.bands([(0,0,0),(.5,0,0)], polarization="vector", num_bands=8)
bands.plot(output="bands_3d.png")
cell.plot(output="cell_3d.png")
```

| 三维接口 | 参数与返回值 |
| --- | --- |
| `UnitCell3D(lattice_vectors, background=1, resolution=64)` | 任意非奇异 `3×3` 实空间晶格；基矢按行排列，返回单胞。 |
| `UnitCell3D.cubic(a, ...)` | 简立方原胞。 |
| `UnitCell3D.orthorhombic((Px,Py,Pz), ...)` | 正交长方体原胞。 |
| `cell.add_box(size=(Lx,Ly,Lz), epsilon=..., center=(0,0,0))` | 轴对齐长方体，`size` 为完整尺寸；返回当前单胞。 |
| `cell.add_sphere(radius=..., epsilon=..., center=(0,0,0))` | 球形区域；返回当前单胞。 |
| `cell.add_cylinder(radius=..., length=..., direction=(0,0,1), epsilon=..., center=(0,0,0))` | 任意笛卡尔方向的有限圆柱，`length` 是完整长度，方向内部归一化；返回当前单胞。 |
| `cell.sample()` | 新的 C 连续 `float64[N1,N2,N3]` 数组；若任一材料为张量，则为 `float64[N1,N2,N3,3,3]`。前三轴沿原胞基矢。 |
| `cell.pwem(orders=..., normalization_length=...)` | 本地矢量 PWEM 求解器快照。 |
| `cell.plot(resolution=24, output=None, ...)` | 非背景介质的体素预览，返回 `Axes3D`；预览分辨率独立于求解分辨率。 |

坐标与尺寸为实际长度，背景和区域介电常数接受正实标量或实对称正定 `3×3` 张量。采样位于
`(i+0.5)/N-0.5`；超出单胞的图案自动周期重复。后添加区域覆盖先前区域。
长方体采用负表面包含、正表面排除的约定，并统一处理周期等价表面的舍入误差。
原胞可以倾斜，区域的长方体仍沿笛卡尔轴放置。
圆柱轴向向量使用固定的笛卡尔坐标；若 `length*unit_direction` 等于某条晶格平移，
周期圆柱端部相接，形成连续杆。几何旋转不会自动旋转材料张量。
预览只显示哪些体素是非背景材料，使用统一颜色，不表示不同材料的介电常数大小。

### 三维各向异性材料

```python
import numpy as np
from sRCWA import UnitCell3D

epsilon = np.array([[4.0, 0.6, 0.2],
                    [0.6, 3.0, 0.4],
                    [0.2, 0.4, 2.0]])
cell = UnitCell3D.cubic(1.0, background=1.0, resolution=48)
cell.add_cylinder(radius=0.2, length=1.0, direction=(0,0,1), epsilon=epsilon)
grid = cell.sample()  # float64[48,48,48,3,3]
bands = cell.pwem(orders=2).bands(
    [(0,0,0), (.5,0,0), (.5,.5,0), (0,0,0)],
    labels=["Γ", "X", "M", "Γ"], points_per_segment=12, num_bands=8)
frequencies = bands.normalized_frequency  # float64[37,8], omega*a/(2*pi*c)
bands.plot(output="anisotropic_bands.png")  # 返回 matplotlib Axes
cell.plot(output="anisotropic_cell.png")    # 返回 Axes3D
```

末两轴依次为材料张量的笛卡尔行、列，**不是**斜原胞基矢分量。
若有任一张量材料，所有标量背景/区域自动提升为 `epsilon*I`；非对角元为零。
材料输入会复制，后续改动原始数组不改变单胞；后添加区域覆盖完整张量。
旋转材料时显式使用 `R @ epsilon @ R.T`。也可直接调用
`PWEM(grid, lattice_vectors=..., orders=...)`；`.dimension` 仍为 3，
`.anisotropic` 表示输入是否采用张量网格格式（包括以张量表示的各向同性材料）。
张量必须实数、对称、严格正定；零或负本征值、非对称张量、非有限值会报错。
一般各向异性问题必须使用 `vector`，不存在独立的 TE/TM 分解。

## 计算范围与物理边界

支持 1/2/3 维周期晶格，包括二维、三维斜原胞；实数严格正的标量相对介电常数，
三维还支持实对称正定介电张量，且 `mu=1`。材料无损、无频率色散。
这是无限周期体晶体的实频本征问题。
不支持负介电常数金属、复数损耗、非对称或非正定张量、磁性或色散材料。
这些情形不能简单通过取本征值实部来计算，当前入口会拒绝不符合材料条件的输入。

周期方向采用 Bloch 边界：

\[
F(\mathbf r+P_i\hat e_i)=\exp(i2\pi\kappa_i)F(\mathbf r),\qquad
k_i=2\pi\kappa_i/P_i.
\]

斜晶格使用 `PWEM(epsilon, lattice_vectors=[a1, a2, ...], orders=...)`，
与 `periods` 互斥。`D×D` 矩阵的每行为一条实空间基矢的笛卡尔分量；
必须有限、非零且线性独立，维度 `D` 与介电采样的空间维度相同（张量网格为 3）。
介电网格均匀采样原胞分数坐标，例如三维位置为 `u*a1+v*a2+w*a3`。
`kpoint` 和路径顶点也使用倒格矢分数坐标：`k=k1*b1+k2*b2`，
三维相应为 `k=k1*b1+k2*b2+k3*b3`。
其中 `a_i·b_j=2*pi*delta_ij`。`.periods` 返回各条基矢的长度，
`.lattice_vectors`、`.reciprocal_vectors` 分别给出实空间和倒空间基矢。
默认归一化长度为 `|a1|`，路径距离按实际笛卡尔倒空间长度计算。

没有上/下半空间、入射光、辐射边界、PML 或层厚参数。
一维晶体在 y/z 无限均匀，当前沿 x 法向传播；二维晶体沿 z 无限均匀且 `kz=0`；
三维晶体在 x/y/z 均周期。有限厚度光子晶体板的出射复频极点仍属于
`resonanceBands` 的问题。既有开放层和 z 周期 Bloch 算法保留为不同物理问题的接口，
不拿它们的结果替代体晶体 PWE，也未因先前示例用错边界条件而删除其实现。

## 偏振和本征方程

| 输入名称 | 未知量 | 适用维度 | 本征方程 |
| --- | --- | --- | --- |
| `TE` | Ez 标量 | 1、2 | `diag(qx²+qy²) E = k0² C_epsilon E` |
| `TM` | Hz 标量 | 1、2 | `(Qx eta Qx + Qy eta Qy) H = k0² H` |
| `vector` | 横向 H 场 | 1、2、3 | `curl epsilon^-1 curl H = k0² H` |

这里 TE/TM 是 **Zao 的命名**；部分光子晶体文献恰好反过来。
参数仅接受 `TE`、`TM`、`vector`，不接受 `Ez`、`Hz` 别名。
一、二维默认 `TM`；三维默认 `vector`，不能分成两个独立的 TE/TM 标量问题。

矢量模式逐谐波满足 `(k+G)·H_G=0`，直接在两个横向分量中装配 `2N×2N`
Hermitian 矩阵，消除每个非零波矢的纵向伪零模。在 Γ 点保留两个声学零频分支；
零波矢处选择固定二维规范，零频静态场的方向不作为模式识别依据。

## 材料采样、截断和数值边界

标量 `epsilon.shape` 对应 `(N1,)`、`(N1,N2)` 或 `(N1,N2,N3)`；
三维张量为 `(N1,N2,N3,3,3)`。C 行优先，最后一轴变化最快。
传入的是一个周期单胞上的等间隔采样，网格为半开区间 `[0,P_i)`，不能重复末端点。
采样原点或统一的半步平移只改变 Fourier 相位，不改变能带本征值。
一维层使用 `sample_1d_layers`；二维、三维几何统一通过
`UnitCell2D` / `UnitCell3D` 构造并调用 `sample()`，在分数坐标网格上按实际笛卡尔几何生成周期材料。
默认使用网格中心采样，正交和斜晶格共用同一套周期几何实现。
圆/球图案会按周期重复，半径过大时对应的是相邻图案重叠后的周期材料分布。

保留谐波为每条倒格矢方向 `m_i=-orders[i]...+orders[i]`，总数
`N=product(2*orders[i]+1)`。这采用长方体截断，不是倒空间球截断。
斜晶格中对应倒空间平行四边形/平行六面体截断；有限阶时不一定保持晶格的完整点群对称性，
尤其应检查简并点的阶数收敛。
卷积系数需覆盖所有差阶 `[-2*orders[i],2*orders[i]]`，因此每轴采样数
必须至少为 `4*orders[i]+1`。此下限只防止所需差阶的 FFT 索引混叠，
不保证不连续几何已被充分采样。

FFT 使用 `exp(-i2π m·j/S)` 并除以样本总数，
`C[i,j]=epsilon_hat(G_i-G_j)`；Bloch 平面波为 `exp(i(k+G)·r)`。
`tm_inverse_rule` 为磁场标量及矢量问题选择同一个 eta：

| 规则 | eta | 用途 |
| --- | --- | --- |
| `fourier`（默认） | `C_(1/epsilon)` | 标准 H 场 Fourier/Galerkin PWE |
| `matrix` | `inverse(C_epsilon)` | Zao 基准采用的有限阶逆规则 |

两种有限阶离散在不连续材料上会给出不同结果，必须分别做阶数收敛。
对于张量，`fourier` 先逐采样点求 **3×3 张量逆**，再对各分量作 Fourier 变换；
`matrix` 先组装完整 **3N×3N 张量卷积矩阵**，再求矩阵逆。
它们都不能替换为对每个张量元素取倒数或独立逆掉九个卷积块。
矢量算子元素为 `(q_r×t_ri)^T eta[r,c] (q_c×t_cj)`，其中 `t` 是横向单位基。
本征算子仍是 `2N×2N`，张量准备阶段的内存与矩阵求逆开销高于标量。
`TE` 广义本征问题始终使用 `C_epsilon`，不受该开关影响。
TM benchmark 显式选择 `matrix`，普通新示例默认采用 `fourier`。

LAPACK 使用 Hermitian 标准/正定广义本征驱动，结果按频率升序排列。
`num_bands=None` 返回全部 `N`（标量）或 `2N`（矢量）条，正整数则返回最低若干条。
请求超过基底大小会报错，不填 NaN。简并重数保留，不做重叠跟踪或跨点模式身份分配。
真实零频声学分支保留；数值舍入产生的微小负本征值裁为零，超过
`128*machine_epsilon*matrix_size*max(1,max_abs_eigenvalue)` 的负值会报错。
这是一项数值舍入检查，不是 Fourier 截断误差界。

`k0=omega/c` 单位为 rad/所用长度单位，`normalized_frequency=k0*a/(2π)`。
`a` 默认 `periods[0]`，可由 `normalization_length` 指定。
路径输入为约化倒空间坐标，绘图距离按实际倒空间长度累计。

无需指定频率扫描范围：每个 k 点直接求本征频率，`num_bands` 选择最低若干条。
显示范围可以用 `bands.plot().set_ylim(f_min, f_max)` 设置；这里的上下限是
归一化频率 `a/lambda`，只影响绘图，不改变本征求解。

有限阶截断会破坏严格的跨布里渊区周期等价；建议路径留在第一布里渊区。
加密网格、增加 Fourier 阶数是两项独立收敛检查。
当前为稠密矩阵实现，存储为 O(N²)，每个 k 点全谱求解为 O(N³)；
三维的 `N=(2n+1)^3` 增长很快，返回少量能带也不会减少全谱求解成本。
没有任意的人为阶数上限，但整数溢出/维度越界会被拒绝，大矩阵仍受实际内存限制。

## 简单用法

```python
import sRCWA
import matplotlib.pyplot as plt

cell = sRCWA.UnitCell2D.square(1., resolution=256)
cell.add_circle(radius=.2, epsilon=8.9)
crystal = cell.pwem(orders=3)
bands = crystal.bands(
    [(0, 0), (.5, 0), (.5, .5), (0, 0)],
    polarization="TM", num_bands=6,
    labels=["Γ", "X", "M", "Γ"], points_per_segment=20,
)
bands.plot()
plt.show()
```

当前二维前端示例：

```text
python pwem_case/example/run_tm_pwem_fdfd_dispersive_benchmark.py
python pwem_case/example/run_johannopoulos_photonic_circle_band_structure.py
python pwem_case/example/run_triangular_annular_photonic_crystal_bands.py
```

示例只保存 PNG，不写 CSV/NPZ。TM benchmark 重新计算 PWEM 频率；
其文件名沿用原路径，但没有运行独立的 FDFD 求解器或保存 FDFD 数据。

Joannopoulos 二维圆柱能带算例：

```text
python pwem_case/example/run_johannopoulos_photonic_circle_band_structure.py
```

沿用 Zao 方形晶格的 `r=0.2a`、圆柱 `epsilon=8.9`、空气背景、
`512×512` 网格及每轴 `±5` 阶，使用本地 C++ PWEM 计算 `Γ–X–M–Γ`
路径上的两种偏振。磁场标量选择 Zao 的 `matrix` 逆规则。
图例按书中名称显示：蓝色 TM（Ez，本地 `TE`）、红色 TE（Hz，本地 `TM`）。
前端与 TM benchmark 一样采用集中参数和绘图代码，只保存
`pwem_case/images/johannopoulos_photonic_circle_band_structure.png`；
阶数保持与 Zao 示例一致，不代表已达到收敛。

三角晶格空心介质柱（二维无限长柱，Ez）算例：

```text
python pwem_case/example/run_triangular_annular_photonic_crystal_bands.py
```

参数来自用户提供的图 3：`a=0.500 um`、内半径 `r=0.266a`、外半径
`R=0.450a`、柱壳 `epsilon=12`、孔内及背景为空气。
实空间基矢为 `(a,0)` 和 `(a/2,sqrt(3)*a/2)`，
倒格矢分数坐标路径为 `M=(1/2,0) → Γ=(0,0) → K=(2/3,1/3) → M`。
使用本地 `TE`（Ez）求解，图中三段路径按参考图等宽显示；
`bands.distances` 仍保留实际倒空间距离。只保存
`pwem_case/images/triangular_annular_photonic_crystal_bands.png`。
图注的有限阵列“26 层”不进入无限周期原胞能带，也不解释为板厚。
默认采用 `2048×2048` 原胞采样、每条倒格矢 `±13` 阶及每段 101 点。
给定三位小数半径下，Γ 点第 2–5 带约为 `0.40452–0.40472`，
对应中心波长约 `1.236 um`；有限数值精度下为近简并，不能直接宣称严格无隙狄拉克点。

## SiC Woodpile 三维算例

```text
python pwem_case/example/run_sic_woodpile_photonic_crystal_bands.py
```

参数来自用户提供的图 4/5：空气背景、SiC `epsilon=9.72`，
`a=1 um`、`w=0.4a`、`h=sqrt(2)*a/4`、四层周期 `c=4h`。
四层长方柱依次沿 x/y/x/y 排列，第 3/4 层分别错开横向 `a/2`。
这些操作全部由示例中的 `layers` 列表和通用 `add_box` 完成。

常规四层胞体积为 `a*a*c`；计算使用体积减半的 FCC 原胞：
`a1=(a/2,a/2,c/2)`、`a2=(a/2,-a/2,c/2)`、`a3=(a,0,0)`。
它由常规 FCC 基矢旋转到柱坐标得到，常规 FCC 立方边长为 `sqrt(2)*a`。
归一化长度仍为柱间距 `a`。倒格矢分数坐标为：

| 顶点 | `(k1,k2,k3)` |
| --- | --- |
| X | `(1/2,0,1/2)` |
| U | `(5/8,1/4,5/8)` |
| L | `(1/2,1/2,1/2)` |
| Γ | `(0,0,0)` |
| W | `(1/2,1/4,3/4)` |
| K | `(3/8,3/8,3/4)` |

默认 `160³` 采样、每方向 `±5` 阶（1331 个平面波、2662 个横向分量），
矢量模式、`matrix` 逆规则；沿 `X–U–L–Γ–X–W–K` 每段 17 点，
当前保留 8 条能带，返回 `BandResult.normalized_frequency.shape=(97,8)`。
保存能带图和单胞预览到 `pwem_case/images/sic_woodpile_*.png`。

该阶数下高对称路径的第 2/3 条矢量能带间空白约为 `0.322916–0.371221`，
相对宽度约 `13.92%`，对应波长 `2.694–3.097 um`。
参考图给出的区间为 `0.321719–0.362304`，当前结果与其上边界相差约 `2.5%`，
不能称为数值完全复现。提高阶数后的点值仍会变化，且高对称路径本身不能认证完全带隙。
在同一 `160³` 网格、`matrix` 规则下的阶数检查为：

| 每方向阶数 | X 点第 2 带 | L 点第 3 带 |
| --- | --- | --- |
| 4 | 0.315978 | 0.369837 |
| 5 | 0.316785 | 0.371221 |
| 6 | 0.317365 | 0.372228 |

固定 4 阶时，网格从 `80³` 加密至 `160³` 再到 `240³`，
X 点第 2 带分别为 `0.315988 / 0.315978 / 0.315976`，
L 点第 3 带分别为 `0.369865 / 0.369837 / 0.369832`。
这些点的网格误差已明显小于当前 Fourier 截断变化。

另以 4 阶在布里渊区内抽样 `4×4×4` 个点，得到候选空白区
`0.325386–0.369473`；这说明路径之外会改变边界。
该粗网格检查不是完整带隙的认证，也不能与 5 阶路径结果混合成一个收敛区间。
Γ 点保留两条声学零频分支，所以这里使用数组第 2/3 列之间的间隔；
不能把三维场拆成 TE/TM 后直接套用二维带号。

三维稠密求解计算量较大；本机可在 PowerShell 中单独设置运行时线程数，
无须修改项目配置：

```powershell
$env:MKL_THREADING_LAYER = "INTEL"
$env:RCWA_BLAS_THREADS = "4"
python pwem_case/example/run_sic_woodpile_photonic_crystal_bands.py
```

## 各向异性 BCC 演示

已撤下的 BCC 演示曾使用通用圆柱区域和
张量材料，计算 `Γ–H–N–Γ–P–H` 路径，默认 `48³` 网格、3 阶、`fourier` 规则，
返回 `normalized_frequency[46,10]`，保存能带/求解原胞预览 PNG。
**当前圆柱几何已被指出与目标结构不符，本例暂不能用于复现该结构。**
原文截图确认的原胞基矢为
`a1=a*(-1/2,1/2,1/2)`、`a2=a*(1/2,-1/2,1/2)`、`a3=a*(1/2,1/2,-1/2)`；
第一条基矢的负号已修正。晶格基矢不等于圆柱中心线定义，脚本中的三条中心线
仍是待替换的假设，需根据原文或参考文献 [13] 确定端点及连接关系。
图 3(b) 是原胞重新拼接的计算胞，不能用常规立方胞预览代替。
各向异性会破坏部分晶格点群对称性，路径中各点的笛卡尔代表在脚本内明确给出。

材料直接使用 `[[.6,.2,.1],[.2,.6,.2],[.1,.2,.6]]`，背景 1，常规晶格常数 `a=2.984`。
张量本征值为 `0.362772, 0.5, 0.937228`，整胞满足 `epsilon<=I`。
BCC 在 Γ 点最短非零倒格矢长度为 `sqrt(2)*2*pi/a`，因此首个非零归一化
频率必定不低于 `sqrt(2)`；这与归一化频率约 `.48` 的参考图不一致。
这个界只依赖晶格和材料，因此几何修正后仍需核对原图频率单位。
先前假设几何的频率数值及收敛表已撤下，不能用来说明目标结构的频率或收敛性。
项目内已有的 BCC 能带 PNG 同样不是目标结构的有效结果；几何核实后再重新计算。

## 校验

`tests/pwemTests.cpp` 包含 1/2/3D 均匀介质全谱解析对照、Γ 点声学零模数量、
非法材料/采样/维度拒绝、二维非均匀材料的标量/矢量偏振分离，以及
一维双层晶体对精确传输矩阵色散关系的阶数收敛测试。
其中包含三维斜晶格的均匀介质解析谱、刚性旋转不变性和奇异原胞拒绝。
这些校验不意味着任意输入在任意截断阶数下都已收敛。

`tests/test_pwem_frontend.py` 校验区域周期重复与覆盖顺序、旋转矩形、
斜晶格远邻镜像、旧算例采样/频率一致性、求解器快照、返回数组和绘图横轴：
也包含通用三维球/长方体、周期覆盖，以及矢量逆卷积规则对完整电场 Maxwell
广义本征问题的独立对照。
张量校验包含均匀各向异性解析色散、晶格与材料同时旋转的协变性、
各向同性张量对原标量结果的一致性、两种张量逆规则对完整电场 Maxwell 的独立对照、
非法张量拒绝，以及圆柱方向、周期重复、材料覆盖与张量预览。

```text
python -m unittest discover -s tests -p test_pwem_frontend.py -v
```

## C++ 入口

```cpp
#include "rcwa/pwem.hpp"

// epsilon: 512x512 C 行优先正实材料网格。
rcwa::PwemCrystal crystal(epsilon, {512, 512}, {1., 1.}, {3, 3});
auto frequencies = crystal.solve({.25, 0.}, rcwa::PwemPolarization::Magnetic,
                                  6, rcwa::PwemInverseRule::Matrix);
auto path = crystal.solvePath({0., 0., .25, 0., .5, 0.}, 3,
                              rcwa::PwemPolarization::Magnetic, 6);
// path.k0[point*path.bandCount+band]，单位 rad/长度。
```

C++ `bandCount=0` 表示返回全部能带；Python 对应 `num_bands=None`。
三维 C++ 张量输入仍传 `sampleShape={N1,N2,N3}`，`epsilon` 长度为
`N1*N2*N3*9`，每个采样点紧接九个笛卡尔行优先张量分量。
构造函数按长度识别张量网格，`anisotropic()` 返回是否使用该格式。

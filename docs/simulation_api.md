# sRCWA 仿真与建模 API

本文记录 Python 接口；C++ 类型、签名与示例统一见 [C++ API](cpp_api.md)。

[前端调用返回值逐项表](#前端调用返回值逐项表)：每个公开调用的返回类型、所有字段和嵌套结构。

仿真构造、层与图案建模、Fourier 收敛配置，以及 Python 方法签名索引。

本文的 `setRegionRectangle` 等方法定义已有 RCWA 层内的二维截面，厚度由层指定。
无厚度、沿 z 均匀的二维光子晶体使用独立的 `UnitCell2D` 单胞和 PWEM 求解器，
例如 `cell.addRectangle(size=(width,height), epsilon=...)`；见 [PWEM API](pwem_api.md)。

[API 总索引](rcwa_api_reference.md) · [使用指南](../README.md) · [材料 API](materials_api.md)

除参数另有说明外，长度和波长使用微米（um），角度使用度（deg），时间约定为 `exp(-i omega t)`。片段中的 `sim` 为已配置的 `Simulation`，`np` 为 NumPy；省略建模的片段需接在相应示例之后。

## 目录

- [热储库与多体建模](thermal_api.md#热储库与多体建模)

- [Python 导入约定](#python-导入约定)
- [Python Stack Setup](#python-stack-setup)
- [Python Materials](#python-materials)
- [Python PML materials](#python-pml-materials)
- [Python Geometry Regions](#python-geometry-regions)
- [完整 Python 签名索引](#完整-python-签名索引)
- [仿真构造与材料查询](#仿真构造与材料查询)
- [状态、材料与激励](#状态材料与激励)
- [统一层与图案结构](#统一层与图案结构)
- [二维区域](#二维区域)
- [Fourier 收敛](#fourier-收敛)
- [诊断、Fourier 块与缓存](#诊断fourier-块与缓存)
- [求解方法完整清单](#求解方法完整清单)
- [统一错误约定](#统一错误约定)

## Python 导入约定

### GDSII 导入

安装可选组件：`python -m pip install 'sRCWA[gds]'`。源码开发环境可直接安装
`python -m pip install 'gdstk>=1.0.2,<2'`。没有该依赖时，其他 sRCWA 功能照常导入和使用。
GDS 读取使用 gdstk 的 C++ 几何引擎；本项目负责选择、层级绝对变换、单位和材料映射，
最终几何进入原有 C++ Fourier/Li/Maxwell 求解流程。

```python
import sRCWA

sim = sRCWA.new(Lattice=(1.0, 1.0), Orders=(3, 3))
sim.setMaterial("Si", 12.0)
sim.addLayer("pattern", 0.22, "Air")

report = sim.GDS(
    "device.gds",
    {(1, 0): ("pattern", "Si")},   # (GDS layer, datatype) -> (RCWA layer, material)
    Cell="TOP",
    Window=(0.0, 0.0, 1.0, 1.0),  # 源版图微米坐标，不是数据库整数坐标
    Center="window",              # 把裁剪窗口中心移动到 RCWA 单胞中心
    Replace=True,
)
result = sim.spectrum([1.55], ("TE", "TM"), Workers=1)
```

GDSII 不定义 z 厚度、介电常数、磁导率或 RCWA 单胞周期；`Lattice`、材料和目标层必须
预先建立。厚度单位为微米。导入后图形按当前 RCWA 周期重复；`Window` 只是裁剪区域，
不会自动改变周期。材料映射字典的顺序决定不同 GDS 层重叠的优先级，后项覆盖前项。
同一 GDS 层/datatype 内先做集合并，保留回折边界形成的孔洞，不根据顺逆时针猜测孔洞。
孔洞保留背景或之前已画的区域；它不等同于主动填入空气。

也可先检查、预览，再复用同一几何快照导入多个模型：

```python
layout = sRCWA.gds.readGDS("device.gds", Cell="TOP", Layers=[(1, 0)],
                       Window=(0, 0, 1, 1), Center="window")
print(layout.cells, layout.top_cells, layout.specs, layout.bounds_um)
layout.plot(facecolors="steelblue", edgecolors="black")
layout.applyTo(sim, {(1, 0): ("pattern", "Si")}, Replace=True)
```

`readGDS(Filename, *, Cell=None, Layers=None, Window=None, Center=None, Offset=(0,0),
Angle=0, Scale=1, Tolerance=1e-3, MaxPolygons=100000, MaxInstances=100000,
MaxVertices=10000000, MaxFileBytes=536870912)` 返回只读 `GDSLayout`：

| 参数/字段 | 约定 |
| --- | --- |
| `Cell` | 任意库内 cell；省略时要求唯一顶层 cell，多顶层文件必须显式选择 |
| `Layers` | 精确 `(layer,datatype)` 列表；省略时读取选定 cell 的全部面积图形 |
| `Window` | 源微米坐标 `(xmin,ymin,xmax,ymax)`，先裁剪再进行全局变换 |
| `Center` | `None` 保留文件原点；二元组指定减去的源坐标；`"window"` 使用窗口中心 |
| `Scale/Angle/Offset` | 输出坐标为 `Scale*R(Angle)*(xy-Center)+Offset`；角度为逆时针度，Offset 为微米 |
| `Tolerance` | 路径圆端多边形近似的输出微米误差控制；仍需进行几何和 RCWA 阶数收敛验证 |
| `unit_m/precision_m` | 原始 GDS 用户单位和数据库单位，单位为米 |
| `precision_um` | 变换后布尔运算的舍入精度，保留缩小引用产生的亚数据库网格 |
| `polygons` | `GDSPolygon` 元组，每项有 `layer/datatype/vertices`；`points` 返回独立的 N×2 微米数组 |
| `labels` | `(text,layer,texttype,(x_um,y_um))` 元组；保留选中层级内的标签位置，不将标签变成材料，也不按几何 Window/Layers 过滤标签 |
| `ignored_records` | 不影响面积几何的库/元素元数据记录编号 |

`sim.GDS(Filename, Mapping, *, Cell=None, Window=None, Center=None, Offset=(0,0),
Angle=0, Scale=1, Tolerance=1e-3, Replace=False, MaxPolygons=100000, MaxInstances=100000)`
只读取 Mapping 中的 GDS 规格。`layout.applyTo(sim, Mapping, Replace=False)` 要求映射恰好
覆盖快照中全部规格。多个 GDS 规格可以映射到同一 RCWA 层或材料；同一版图可重复应用到
不同 z 层。返回报告包含 `cell/polygons/by_spec/bounds_um/labels/ignored_records`。

`Replace=False` 追加区域；`True` 仅清空此次涉及层的已有区域，背景、厚度和其他层不变。
所有区域通过 `setRegionPolygons(Regions, Replace=False)` 一次原子提交；任何目标层、材料或
顶点错误都不会留下部分导入或失效的缓存。成功导入会使相关几何/Fourier 缓存失效；此前
prepared 快照保持独立，新快照可正常保存、恢复和扫描厚度。Manhattan 矩形自动使用原生
矩形精确分解路径，其他多边形沿用现有的几何采样/解析 Fourier 配置。

覆盖 `BOUNDARY`、`BOX`、`PATH`（端点类型 0/1/2/4，正宽度及不随引用缩放的负宽度）、
`SREF/AREF`、嵌套旋转/反射/放大，以及 STRANS 绝对放大/旋转标志。文件单位统一换算为微米。
闭合回折多边形可表示孔洞。TEXT 只保留文本和位置元数据。未知记录、NODE/TEXTNODE、
未闭合边界、循环或未解析引用、零宽无面积路径、空筛选和超限展开明确报错；不会静默跳过
不理解的几何。理想 PEC/PMC 孔道接口仍限定矩形孔，任意 GDS 多边形应映射到有限材料层。

实现参考 GitHub [varRCWA 的 GDSIISampler](https://github.com/Columbia-Computational-X-Lab/varRCWA/blob/91c58f62aaee2cf872540e745672d3b210141f8d/src/core/GDSIISampler.cpp)
中以 gdstk 读取并转为微米几何的方式。没有使用 S4 或本机其他项目作为参考。
检查导入结果时，可用 KLayout 对照标准层级与路径的多边形覆盖范围，绝对变换另用已知坐标核验。
当前 CTest 仅运行原生测试，不自动验证 GDS 文件导入。

### 衍射 Mueller 矩阵与部分偏振

`sim.diffractionMueller(Wavelength=None, FromBottom=False, IncidentOrder=(0,0))`
返回各衍射级的功率 Mueller 矩阵。`FromBottom=None` 在同一次散射求解中计算两侧入射。
`prepared.diffractionMueller(Thicknesses=None, FromBottom=False, IncidentOrder=(0,0))`
使用冻结模态，支持厚度变化和存档恢复。

每行包含 `order`、`from_bottom`、`port`、`side`、`k`、`propagating`、`theta_deg`、
`phi_deg` 和实数 `Mueller`（4×4）。`port` 为出射端 `top/bottom`，`side` 为
`reflection/transmission`。矩阵保持绝对衍射效率，不除以 `M[0,0]`。

Stokes 顺序为 `[I,Q,U,V]`，在各通道局部 `[s,p]` 基中定义：
`Q=|s|²-|p|²`、`U=2 Re(conj(s)*p)`、`V=2 Im(conj(s)*p)`。
因此单位非偏振入射为 `[1,0,0,0]`，本项目 LCP/RCP 为 `[1,0,0,±1]`。
`Both` 仍为相干等幅 TE/TM，不能当作非偏振光。

```python
rows = sim.diffractionMueller(Wavelength=0.73)
incident = np.array([1., 0.4, 0., 0.])  # 70% s / 30% p 非相干混合
output = rows[0]["Mueller"] @ incident
unpolarized_efficiency = rows[0]["Mueller"][0, 0]
```

`sRCWA.spectrum.jonesToMueller(Jones)` 接受有限复数 2×2 矩阵，返回实数 4×4 矩阵。
若输入为功率归一化 Jones，输出就是功率 Mueller；普通电场 Jones 不自动补功率因子。
衍射接口已使用功率 Jones。无损倏逝级返回零矩阵；有损或其他不支持功率归一化的
出射介质返回 NaN，与 `diffractionJones` 一致。精确外部 Rayleigh 截止仍遵循已有场接口限制。
不同方向的完整 Stokes 向量不可直接相加，应先转换到统一的探测器偏振基；各级强度可求和。

参考 GitHub [SCATMECH RCW_Model](https://github.com/usnistgov/SCATMECH/blob/6c4975888d439948cea359f695b73f904ce08b60/code/rcw.cpp)
的逐级强度 Mueller 输出，以及其
[Jones/Stokes 约定](https://github.com/usnistgov/SCATMECH/blob/6c4975888d439948cea359f695b73f904ce08b60/code/mueller.h)。
本项目使用行主序 `[ss,sp,ps,pp]`，转换直接由 `C_out=J C_in J†` 推导，未照搬其内部存储顺序。
MATLAB 对照采用 [MatRCWA Source](https://github.com/insaliujia/MatRCWA/blob/21657c5c1e9a9cf9ceaae82e5b1cfe212fd27253/RCWA/Source.m)
的相干 TE/TM 合成；该实现本身不提供部分偏振接口。

公开接口使用文档中的精确拼写。顶层保留常用模型、求解器和原有运行环境/路径工具，
其他工具按职责导入：

```python
from sRCWA import new, wavelengthGrid
from sRCWA.spectrum import solveFr, plotFr
from sRCWA.analysis import root
from sRCWA.catalog import bigEps
from sRCWA.analysis import projField, projModes, srcResponse, feedback
from sRCWA.modes import conv1D, invOp, invS, mapK, mapModes
```

| 分类 | 公开函数 |
| --- | --- |
| 创建与波长 | `new`、`wavelengthGrid` |
| 光谱后处理 | `solveFr`、`combineFr`、`summarizeFr`、`plotFr`、`peak` |
| 材料 | `tensors`、`tensorsBatch`、`epsRatio`、`bigEps` |
| 场与源 | `projModes`、`projField`、`overlap`、`srcResponse`、`feedback` |
| 共振 | `root`、`zerosPoles`、`winding`、`qFactor`、`qThickness` |
| 模态 | `conv1D`、`invOp`、`invS`、`cascade`、`mapK`、`maxwell`、`mapModes` |
| 存储与插值 | `fileHash`、`fingerprint`、`interpS` |
| 运行环境 | `setupEnv`、`buildDir`、`extDir`、`loadBackend`、`timer` |

`fr` 表示 forward/reverse，`proj` 表示 projection，`src` 表示 source，
`inv` 表示 invariant，`map` 表示 coordinate mapping，`eps` 表示 epsilon。
类型保留完整名称，例如 `Simulation`、`CoordinateMap`、`DiskWorkspace`。

`solveFr` 的完整调用签名、正反角输入约束、结构化数组 dtype、字段含义和行顺序见
[频谱 API 的 solveFr 调用约定](spectrum_api.md#solvefr-调用约定)。
`Simulation` 方法按本文签名索引调用。

本文列出的名称是当前公开接口，旧名称不作为兼容入口。`__all__` 明确限定每个模块的公开导出。
原生计算函数直接绑定到 C++，没有为改名新增 Python 转发层；其 `help()` 可能显示底层
绑定名称，参数大小写和关键字约束仍按下文签名执行。`loadBackend()` 返回底层扩展模块，
用于诊断或直接访问原生绑定。

Import the pybind module:

```python
import numpy as np
import sRCWA
```

Use the single top-level interface for uniform multilayers, gratings, and
metasurfaces:

```python
sim = sRCWA.new(
    Lattice=(8.3, 8.3),
    Orders=(6, 6),
)
```

Every finite layer is created by `addLayer(Name, Thickness, Material)`. A layer
with no regions is uniform and is sent to the TMM/Berreman backend. Calling one
or more `setRegion...` methods on that same layer makes it patterned and sends
it to RCWA. There are no separate Multilayer, Grating, or Metasurface front-end
classes, factories, or construction gates.

`new()` without arguments creates a zeroth-order setup suitable for a uniform
multilayer. Periodic structures pass `Lattice` and explicit `Orders` to the
same factory.

`Lattice` may be a positive scalar period or a two-value `(period_x_um, period_y_um)`
sequence. `Orders=(Nx, Ny)` selects the symmetric rectangular range. Use
`setHarmonicRanges` for [asymmetric ranges](modes_api.md#asymmetric-fourier-ranges-and-bloch-eigenmodes).

Configuration methods and defaults are listed in the [Python signature index](#完整-python-签名索引).

The Python frontend defaults to rectangular `li=1` ordered
factorization with no Lanczos smoothing and the stable scattering-matrix stack
recurrence. `setFourierConvergenceOptions` exposes the optional S4-style
convergence controls; geometry-cell resolution remains automatic unless an
explicit `Resolution` is supplied.

扩展加载与公开 Python 入口的关系：`loadBackend()` 返回底层扩展模块；
应用使用 `conv1D`、`overlap`、`feedback`、`epsRatio` 等公开名称。
扩展模块不是第二套用户 API，其底层名称不用于替换本文的公开签名。

## Python Stack Setup

The construction rule is identical for every structure. A uniform multilayer
uses `new()` and `addLayer` only:

```python
sim = sRCWA.new()
sim.setMaterial("Air", 1.0 + 0.0j)
sim.setMaterial("Film", 2.25 + 0.01j)
sim.setSuperstrate("Air")
sim.setSubstrate("Air")
sim.addLayer("film", 0.5, "Film")
rows = sim.spectrumForAngles(
    np.linspace(0.8, 1.2, 101),
    Angles=(30.0, -30.0),
    Polarizations=("TE", "TM"),
    Workers=4,
)
```

For a 2D patterned layer, pass the lattice and orders to the same `new()`
factory. Add its background with `addLayer`, then add regions:

```python
sim = sRCWA.new(Lattice=(8.3, 8.3), Orders=(6, 6))
sim.setMaterial("Air", 1.0 + 0.0j)
sim.setMaterial("Si", 3.48**2 + 0.0j)

sim.setSuperstrate("Air")
sim.setSubstrate("Air")
sim.addLayer("Si_nanopore", 2.3, "Si")
sim.setRegionRectangle(
    "Si_nanopore",
    "Air",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(1.2, 1.2),
)
sim.setExcitationPlanewave((5.0, 0.0))
```

For circular incidence, pass equal-magnitude s/p amplitudes with a `+90` or
`-90` degree relative phase. The Python bridge maps these to the native
`LCP`/`RCP` coherent paths:

```python
sim.setExcitationPlanewave(
    (5.0, 0.0),
    sAmplitude=1 / np.sqrt(2),
    pAmplitude=1j / np.sqrt(2),   # LCP
)
```

A 1D binary lamellar grating uses exactly the same construction. Add the groove
material as the layer background and describe the ridge with an axis-aligned
rectangle spanning the y period:

```python
sim = sRCWA.new(
    Lattice=5.5,
    Orders=(20, 0),
    )
sim.setMaterial("Air", 1.0 + 0.0j)
sim.setMaterial("Si", 3.48**2 + 0.0j)
sim.addLayer("Si_grating", 0.65, "Air")
sim.setRegionRectangle(
    "Si_grating",
    "Si",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(0.5 * 3.355, 0.5 * 5.5),
)
```

For a one-dimensional texture, use ordered non-overlapping segments. Each
record is `(start_um, end_um, material)` in the periodic cell; uncovered parts
keep the layer background material. The backend builds exact piecewise Fourier
coefficients and Li inverse-rule blocks, including when different segments use
different scalar materials or full tensor materials with a fixed Li order:

```python
sim = sRCWA.new(Lattice=5.5, Orders=(5, 0))
sim.setMaterial("Air", 1.0)
sim.setMaterial("Si", 3.48**2)
sim.setMaterial("Ge", 4.0**2)
sim.addLayer("multimaterial_grating", 0.65, "Air")
sim.setRegionSegments(
    "multimaterial_grating",
    [(-2.75, -1.20, "Si"), (-0.55, 0.40, "Ge"), (1.10, 2.10, "Si")],
    Axis="X",
)
```

`Axis="Y"` selects the equivalent texture invariant along x. Segment bounds
must be sorted, strictly increasing within each record, non-overlapping, and
inside `[-period/2, period/2]`. This path remains analytic for conical
incidence when the retained y order is zero, matching the one-dimensional
texture construction.

The rectangle center is the former ridge offset. Tapered or profiled structures
are expressed explicitly as multiple `addLayer` slices, each followed by its
own `setRegionRectangle` or `setRegionCircle`. This keeps one visible stack
construction model instead of hidden structure-specific builders.

## Python Materials

`setMaterial`、`setMaterialNK`、`setMaterialModel` 的输入格式、模型参数、单位与用例见[材料 API](materials_api.md#python-材料注册)。

磁化 InAs 使用 `setMaterialModel("InAs", "MagnetoDrude", inas_parameters)`，
Ag 使用 `setMaterialModel("Ag", "Drude", ag_parameters)`。`Name` 仅为材料标签，
模型选择只由 `Model` 决定，不按材料名自动切换，也不接受旧磁化模型别名。

## Python PML materials

`PerfectBoundary.PEC/PMC` 是理想电/磁导体边界，不是 PML。
`setPMLMaterial(...)` 创建坐标拉伸材料；厚度和区域由后续建模调用显式指定。
坐标拉伸材料的变换、参数及用例见[材料 API：PML 材料](materials_api.md#pml-材料)。

## Python Geometry Regions

The region methods and built-in pattern structures are documented in this
section. Runnable patterned-layer constructions are available in the repository's
`../nonreciprocal_case/examples/` and `../isotropic_case/exmaples/` directories.

Regions are added to an existing layer and replace the layer background inside
the region. Later regions override earlier regions where they overlap.

Full signatures and geometry constraints are listed once in [region methods](#二维区域).

Angles are in degrees. Polygon vertices are local coordinates before rotation
and translation by `Center`.

`setRegionCircle(..., Rectangles=N)` uses the default nested-rectangle rule:
`N >= 2` equal-angle nested rectangles approximate the circle and are
normalized so their union has exactly the circle area. Increasing `N` is the
circle-geometry convergence control and does not change the retained basis.

Tapered and profiled structures are built explicitly as ordinary layers. For
each z slice call `addLayer`, then attach its rectangle, circle, or polygon with
the corresponding `setRegion...` method.

### 函数边界图案

建模流程保持 **先 `addLayer`，再 `setRegion...`**。新增图案也附着在已有层上；
不会自动增加、替换或重命名层，Prepared 厚度向量仍按用户添加的有限层排列。

`setRegionFunction(Layer, Material, X, Lower, Upper, *, Samples=129,
Center=(0,0), Angle=0)` 添加上下函数边界之间的区域：

```python
sim = sRCWA.new(Lattice=(1., 1.), Orders=(3, 3))
sim.setMaterial("air", 1.)
sim.setMaterial("fill", 2.25)
sim.addLayer('wave', .25, 'air')
geometry = sim.setRegionFunction(
    'wave', 'fill', X=(-.3, .3), Lower=-.12,
    Upper=lambda x: .12 + .04*np.cos(2*np.pi*x/.6),
    Samples=65, Center=(.02, 0), Angle=0)
# 原有图案可继续叠加，后添加的材料覆盖前面的图案。
sim.setRegionRectangle('wave', 'air', Center=(0,0), Angle=0, Halfwidths=(.03,.03))
```

`X=(xmin,xmax)` 为局部 x 坐标范围（μm），必须严格递增且有限。
`Lower/Upper` 可为实数常量、长度为 Samples 的一维实数组，或接受一维 NumPy x 数组的函数；
函数返回实标量或同长度实数组。Samples 为 2～2048，包含范围两端。
各函数在建模时仅调用一次；坐标数组只读。其输出立即复制为原生几何，后续求解、
并发扫描和 Prepared 不再调用 Python 函数。更改闭包变量不会改变已经添加的图案。
已有 `setMaterial` 仍按名称更新材料，并正常使相关缓存失效；准备对象保持原快照。

各采样点须满足 Lower ≤ Upper；内部采样点必须严格小于，避免自接触多边形。
边界允许在两端合拢，形成尖端。相邻采样点线性连接，端部直线闭合，之后按 Angle
旋转并平移至 Center。几何是单个周期性多边形区域，遵守原有后添加覆盖规则；
空面积、非有限值、复数或形状错误会报错，函数失败不会追加半成品图案。
函数自身若修改仿真，那些用户回调副作用不属于自动回滚范围。

返回字典中的 `x_um/lower_um/upper_um` 是局部采样副本，另含
`center_um/angle_deg/vertices/representation`。
`vertices` 为移除重复端点和严格共线点后的顶点数。上下边界均为常数时直接复用
原生 Rectangle（4 个角点），保留现有精确矩形 Li 路径；其余为 Polygon。
这提供的是沿层厚度拉伸的函数横截面，**不是 z=h(x,y) 高度曲面**。
增加 Samples 检查几何收敛，同时增加谐波阶数及 Fourier 采样分辨率检查电磁结果；
不能因提供了连续函数就认为离散几何和场已经收敛。
理想导体层继续使用 `addConductorAperture` 的既有孔型范围。

原生接口见 [C++ 函数边界图案](cpp_api.md#函数边界图案)。

Full-height or full-width scalar lamellar rectangles use analytic 1D Li
factorization. A single full-height or full-width tensor rectangle also
delegates to the corresponding x-normal or y-normal analytic tensor lamellar
Li route. Genuinely 2D axis-aligned rectangle and cross tensors use exact cell Fourier
integrals and ordered Li factorization (default `li=1`, y then x;
`LiOrder="XThenY"` selects the reverse sequence, and `"Auto"` selects the
`li=0` continuity ordering for scalar/diagonal materials). Circles use the same path
after area-normalized nested-rectangle construction. Rotated
rectangles and oblique polygons prefer exact direct Fourier integration when
contained and disjoint; their ordered Li blocks still use a uniform cell grid.
For these arbitrary shapes, increase the layer cell grid and
harmonic orders together and verify convergence of R/T/A and requested fields.

## 完整 Python 签名索引

本节列出仿真建模接口和常用材料查询函数。参数名大小写与绑定一致。
通过 `sRCWA.new` 创建 `Simulation`。修改材料、几何或谐波阶数会使相关层缓存失效。
用 `setFourierConvergenceOptions` 设置分解顺序、平滑和偏振处理等选项。

## 仿真构造与材料查询

| 签名 | 返回值与用途 |
| --- | --- |
| `new(Lattice=1.0, Orders=None)` | 唯一仿真工厂；均匀多层、光栅和二维超表面均返回同一个 `Simulation`。`Orders` 使用矩形阶数范围。 |
| `sRCWA.catalog.tensors(Model, Wavelength_um, Parameters=None)` | 计算内置色散模型，返回 `{"epsilon": complex[3,3], "mu": complex[3,3]}`。 |
| `sRCWA.catalog.tensorsBatch(Model, Wavelengths_um, Parameters=None)` | 一次构造模型并批量求张量，返回 `epsilon/mu` 两个 `complex128[L,3,3]` 数组。 |
| `wavelengthGrid(start_um, stop_um, points)` | 返回等间距 `float64` 一维数组；`points>=1`，等于 1 时仅含 start，否则含两端点。允许递减范围；求解器另行要求正波长。 |

`Orders` 传入时应写成 `(OrderX, OrderY)`；后端固定使用矩形索引范围。

### 构造参数与返回类型

| 参数 | Python 类型与约束 | 返回/副作用 |
| --- | --- | --- |
| `Lattice` | `float` 或长度为 2 的序列；每个周期必须为有限正数，标量表示 `period_x=period_y`。 | 不传周期时仍返回 `Simulation`，适合均匀多层；传入周期后可添加 1D/2D 图案。 |
| `Orders` | `None` 或 `(int, int)`，每项为非负保留阶数。 | `None` 使用零级基组 `N=1`；`(Nx,Ny)` 产生 `(2Nx+1)(2Ny+1)` 个谐波。 |
| `Model` | 内置模型名字符串，不区分大小写；按材料模型表校验，如 `MagnetoDrude`、`Drude`。 | 单点和批量张量查询均返回包含 `epsilon`、`mu` 数组的字典。 |
| `Wavelength_um` | 实数标量，单位 `um`，必须有限且为正。 | `tensors` 返回 `dict[str, complex128[3,3]]`，键为 `epsilon`、`mu`。 |
| `Wavelengths_um` | 一维实数组/序列；每项有限且为正。 | `tensorsBatch` 返回 `{'epsilon': complex128[L,3,3], 'mu': complex128[L,3,3]}`，`L=len(Wavelengths_um)`。 |

所有 setter（材料、层、区域、激励）均返回 `None`；错误在输入阶段抛出
`TypeError`/`ValueError`，不会返回部分构造对象。`Simulation` 方法返回的 NumPy
数组和字典拥有独立存储，修改返回值不会修改求解器状态。

## 状态、材料与激励

| `Simulation` 方法 | 说明 |
| --- | --- |
| `setMaterial(Name, Epsilon, Mu=None)` | 注册或替换材料。标量为各向同性值；NumPy `3x3` 复数组为张量；`Mu` 缺省时使用单位磁导率；字典仅支持 tabulated_index。 |
| `setMaterialNK(Name, Path, WavelengthUnit="um", Extrapolation="error")` | 直接注册三列 `wavelength n k` 文本文件；支持 `um`、`nm`、`m`，空行/注释行和逗号分隔；读取、校验、插值和介电常数转换均由 C++ 后端完成。 |
| `setMaterialModel(Name, Model, Parameters=None)` | 以可选参数字典注册内置色散材料。未知模型、未知参数键和缺失必填物理参数会抛出 `ValueError`。 |
| `setSuperstrate(Material)` | 设置入射半空间；材料必须已注册。远场功率接口要求其各向同性、无损且折射率实部为正。 |
| `setSubstrate(Material)` | 设置透射半空间；材料必须已注册，可为有损或各向异性材料。 |
| `setWavelength(Wavelength)` | 设置单状态接口使用的正波长，单位 um。 |
| `setExcitationPlanewave(Angles, sAmplitude=1+0j, pAmplitude=0j, Order=0, *, FromBottom=False)` | 设置 `(theta_deg, phi_deg)`、物理 s/p 复电场振幅、入射级次与端口；`Order=m` 等价于 `(m,0)`，也接受 `(m,n)`。场、功率、吸收和 `incidentSpectrum` 共用完整配置。 |
| `setHarmonicOrders(OrderX, OrderY, *, Truncation="Parallelogramic")` | 显式非负阶数；可选 `Circular`，默认矩形。清空非对称范围与图案层缓存，所有求解/场/模式入口使用同一保留基组。 |
| `setHarmonicRanges(X, Y=(0,0))` | 含端点的非对称整数范围，见 [Bloch eigenmodes](modes_api.md#asymmetric-fourier-ranges-and-bloch-eigenmodes)。 |
| `setPMLMaterial(Name, BaseMaterial, StretchX=1+0j, StretchY=1+0j, StretchZ=1+0j)` | 注册坐标拉伸材料，见 [PML materials](#python-pml-materials)。 |
| `setFieldReconstruction(Method)` | `Fourier`（默认）或 `Continuous`，见 [Continuous interface fields](field_api.md#continuous-interface-fields)。 |
| `setSymmetry(X=None, Y=None, Polarization=None, Automatic=True)` | 镜像策略，见 [Computation policies](workflow_api.md#computation-policies-mirrors-disk-cache-and-sparse-matrices)。 |
| `setCache(Directory="", ReadOnly=False)` | 设置磁盘模态缓存；空目录字符串关闭持久缓存。 |
| `setScatteringMemory(BudgetBytes=0, Directory="", BlockSize=128)` | 自动磁盘级联的每工作线程临时区预算；0 关闭，不是进程总内存上限。 |
| `setSparseProducts(Enabled=True)` | 启用符合稀疏条件的矩阵乘法；默认策略为关闭。 |

入射约定：z 向下，时间因子为 `exp(-iωt)`；s 沿 `(-ky,kx,0)`，
法向入射时 s 沿 +y，p 为 `s × k/n`。顶部入射在 z=0 定义振幅，底部入射
在有限堆栈总厚度处定义振幅。`Angles` 始终定义上包层零级波的 Bloch 横向动量；
选择 `(m,n)` 后增加 `(m*lambda/period_x,n*lambda/period_y)`。
`FromBottom=True` 保持该横向动量，改变传播方向，因此不同包层折射率下的实际入射角不同。
所选级次必须保留在 Fourier 基中且可传播，入射包层必须各向同性、正值、无损；
精确外部 Rayleigh 截止仍明确报错。旧命名偏振扫描仍使用上入射零级语义。
原生激励与对应求解重载见 [C++ 场与观测约定](cpp_api.md#场与观测约定)。

材料名是结构中的引用键。重新注册同名材料后，依赖它的预计算图案层会按色散性和
依赖关系失效；已经添加的层不需要重新添加。

### 材料与激励输入的数值格式

| 接口 | 输入数值格式 | 输出或状态字段 |
| --- | --- | --- |
| `setMaterial` | `Epsilon/Mu` 为复标量，或形状 `(3,3)` 的 NumPy 复数组；省略 `Mu` 时为单位磁导率。 | 无返回值；后续 `materialAt`/求解使用相对 `epsilon/mu`。 |
| `setMaterialNK` | 文件每行 `wavelength n k`，三列实数，波长严格递增；`WavelengthUnit` 为 `"um"/"nm"/"m"`。 | 无返回值；后端按 `epsilon=(n+ik)^2` 插值，超范围按 `Extrapolation` 报错或端点钳制。 |
| `setExcitationPlanewave` | `Angles=(theta,phi)` 为长度 2 的实序列；`sAmplitude/pAmplitude` 为复标量；`Order` 为整数或 `(m,n)`。 | 无返回值；状态保存完整复振幅、端口、级次、`theta_deg/phi_deg`，供场/功率/吸收接口复用。 |
| `setHarmonicOrders` | 两个非负整数；`Truncation` 为 `"Parallelogramic"` 或 `"Circular"`。 | 无返回值；新的谐波总数为 `harmonics`，并清空依赖旧基组的缓存。 |

## 统一层与图案结构

| `Simulation` 方法 | 说明 |
| --- | --- |
| `addLayer(Name, Thickness, Material)` | 追加有限层并指定背景材料；没有区域时自动走均匀层 TMM。 |

普通材料层的构造见 [Python Stack Setup](#python-stack-setup)；理想导体层使用 `addConductorLayer`。

```python
sim.addConductorLayer(Name="screen", Thickness=0.2, Boundary="PEC")
sim.addConductorAperture(
    Layer="screen", Material="Air", Center=(0.0, 0.0),
    Widths=(0.4, 0.3), ModeOrders=(2, 2),
)
# Widths=(0.4, float("inf")) instead creates an infinite y-directed slit.
rows = sim.spectrum(Wavelengths=[1.3], Polarizations=["TE", "TM"])
```

导体层模态查询返回 `aperture_gamma` 和 `S11/S12/S21/S22`；`W`、`gamma`、
`phase` 描述由 `port_basis` 标识的辅助均匀端口，而非导体材料本征模式。
`layerFourierMatrices` 拒绝理想导体层，因为不存在有限材料张量卷积。
内部导体层与 `spectrumWithPerfectBoundary` 的底部端口终止是不同接口。

## 二维区域

后添加的区域覆盖先添加区域。`Center=(x_um, y_um)`；`Angle` 为绕局部原点的逆时针
角度；多边形 `Vertices` 是应用旋转和平移前的局部坐标。

| `Simulation` 方法 | 说明 |
| --- | --- |
| `setRegionCircle(Layer, Material, Center, Radius, Rectangles=10)` | 添加圆，`Radius > 0`；`Rectangles` 为默认等角嵌套矩形数，范围 `[2,4096]`。 |
| `setRegionRectangle(Layer, Material, Center, Angle, Halfwidths)` | 添加旋转矩形，`Halfwidths=(hx, hy)`。 |
| `setRegionSegments(Layer, Segments, Axis="X")` | 一维分段纹理；`Segments` 为 `(Start, End, Material)` 列表，空白区沿用层背景材料，分段不得重叠且必须位于周期单胞内。 |
| `setRegionPolygon(Layer, Material, Center, Angle, Vertices)` | 添加简单多边形；顶点至少 3 个，不应自相交。 |
| `setRegionFunction(Layer, Material, X, Lower, Upper, *, Samples=129, Center=(0,0), Angle=0)` | 在已有层上添加采样函数边界图案；返回几何采样及表示方式，详见[函数边界图案](#函数边界图案)。 |
| `setRegionEllipse(Layer, Material, Center, Angle, Radii, Vertices=96)` | 原生椭圆，`Radii=(rx, ry)`，优先解析直接卷积；Vertices 仅控制边界辅助近似。 |
| `setRegionRegularPolygon(Layer, Material, Center, Angle, Sides, Radius)` | 添加正多边形，`Sides >= 3`。 |
| `setRegionCross(Layer, Material, Center, Angle, ArmLength, ArmWidth)` | 原生十字区域；轴对齐时直接卷积和 Li 分解使用精确分区，旋转后优先解析直接卷积。 |
| `setRegionRing(Layer, Material, HoleMaterial, Center, OuterRadius, InnerRadius)` | 原生圆环及孔材料内圆，优先解析直接卷积；要求 `0 <= InnerRadius < OuterRadius`。 |
| `setRegionRoundedRectangle(Layer, Material, Center, Angle, Halfwidths, CornerRadius, VerticesPerCorner=16)` | 原生圆角矩形，优先解析直线与圆弧级数积分；Li 分解仍需采样收敛。 |
| `setRegionCapsule(Layer, Material, Center, Angle, Length, Radius, VerticesPerCap=32)` | 原生胶囊形，Length 为以 Center 为中心的总长；优先解析直接卷积，Li 分解仍需采样收敛。 |
| `addConductorLayer(Name, Thickness, Boundary="PEC")` | 添加内部理想导体层；支持 PEC/PMC，未添加孔时为实心板。 |
| `addConductorAperture(Layer, Material, Center, Widths, ModeOrders=(0,0))` | 添加互不重叠的轴对齐矩形孔；Widths 为全尺寸，大于周期（含正无穷）表示该方向无限长。孔内使用均匀、无源、各向同性材料。 |
| `setRegionTrapezoid(Layer, Material, Center, Angle, BottomWidth, TopWidth, Height)` | 等腰梯形，宽高为全尺寸；优先解析边界积分。 |

## Fourier 收敛

`setFourierConvergenceOptions(PolarizationDecomposition=False, PolarizationBasis="VectorField", SubpixelSmoothing=False, LanczosSmoothing=False, LanczosPower=1, LanczosWidth=1.0, Resolution=8, AnalyticCircularGeometry=False, LiOrder="YThenX", LiOrders=None)`
设置收敛选项。

Python 前端默认使用 `li=1` ordered-Li。调用
`setFourierConvergenceOptions(...)` 可显式启用偏振分解、Lanczos 平滑和解析圆盘
Fourier 变换。`AnalyticCircularGeometry=True` 保留原有圆形层的闭式圆盘选项。
原生椭圆、圆环、圆角矩形、胶囊形和多边形默认优先解析直接卷积，重叠或跨单胞边界时保守回退。
解析直接卷积不代表 Li 分解脱离采样；可检查 `analytic_direct_convolution` 和
`factorization_uses_sampled_geometry`。`PolarizationBasis`
可取 `VectorField`、`Normal` 或 `Jones`，大小写固定，无缩写别名。

`LiOrder` 指定 ε、μ 的分解顺序：

| 值 | 内层 → 外层 Fourier/Li 变换 | 作用 |
| --- | --- | --- |
| `YThenX`（默认） | 先 y，后 x | 默认顺序 |
| `XThenY` | 先 x，后 y | 反向顺序 |
| `Auto` | x 法向分量先 x 后 y，y 法向分量先 y 后 x | 分量自适应顺序 |

固定顺序在有限阶下通常不同，并无普遍更优的一种。
`Auto` 仅支持本地坐标中的标量及对角 ε、μ：沿法向对倒数材料的条带
Toeplitz 矩阵求逆，再沿切向 Fourier 组装；`Qzz` 使用直接卷积。非对角材料（包括
均匀及层状材料）选择 `Auto` 会明确报错，须使用 `YThenX` 或 `XThenY` 的完整张量扩展。
`XThenY` 和 `Auto` 仅支持默认、无平滑的 formulation；与 `PolarizationDecomposition`、
`SubpixelSmoothing`、`LanczosSmoothing` 或 `AnalyticCircularGeometry` 同时启用会报错，
避免顺序设置被另一分解算法覆盖。原生形状的默认解析直接卷积仍可使用。

```python
sim = sRCWA.new(Lattice=(1., 1.), Orders=(2, 2))
sim.setMaterial("ridge", 2.25)
sim.addLayer("grating", .25, "Vacuum")
sim.setRegionRectangle("grating", "ridge", Center=(0,0), Angle=0, Halfwidths=(.2,.3))
sim.setFourierConvergenceOptions(LiOrder="Auto")
blocks = sim.layerFourierMatrices("grating", Wavelength=.83)
assert blocks["metadata"]["li_order"] == "Auto"
```

`LiOrders` 接受恰好 12 个整数，按算子位置排列；`1/-1/0`
分别表示 `YThenX/XThenY/Auto`。提供时完整覆盖 `LiOrder`，仅支持标量和对角材料。
默认 `None` 使用整体设置；再次调用 setter 时省略 `LiOrders` 会清除先前的逐算子设置。

| 位置（从 1 开始） | 算子 | 本地用途 |
| --- | --- | --- |
| 1、2 | `eepz`、`mmuz` | 模态纵向 ε、μ 消元 |
| 3、4 | `muy`、`mux` | `Qμ_yy`、`Qμ_xx` |
| 5、6 | `epy`、`epx` | `Qε_yy`、`Qε_xx` |
| 7、8 | `eepz`、`mmuz` | 场恢复纵向 ε、μ 消元 |
| 9、10、11、12 | `fex`、`fhx`、`fey`、`fhy` | 局部场恢复条带 |

对上述材料，纵向算子始终为直接卷积的逆；局部场条带仅沿一个坐标变化，三种选序
都化为同一个倒数材料 Toeplitz 矩阵的逆。因此 1、2、7–12 项在数学上与顺序无关，
保留其设置，不重复执行等价分解。横向 3–6 项独立改变有限阶 Li 块。
非对角材料不允许此设置；`LiOrders` 也不能与偏振分解、子像素平滑、Lanczos 或旧解析圆盘选项组合。

```python
orders = [1, -1, 1, -1, -1, 1, -1, 0, 1, -1, 0, 1]
sim.setFourierConvergenceOptions(LiOrders=orders)
assert sim.layerFourierMatrices("grating", Wavelength=.83)["metadata"]["li_orders"] == orders
```

精确材料分区和采样网格共用顺序控制；普通卷积块、谐波数组顺序、晶格和物理坐标不变。
圆形截断仍先在完整矩形包络上分解，再投影；`Auto` 和逐算子设置的一维光栅入口也遵循此规则。
纵向消元使用投影后的 `Qzz` 的逆。
`Auto` 在零阶谐波下仍应用各条带的法向逆规则；它不会因为某轴只保留一个谐波而跳过
该轴的材料变化。均匀材料使用快路径；固定整体顺序的一维快路径保持原有行为。
`Continuous` 场恢复使用同一顺序求得的模式与纵向算子；真正二维非对角张量按对应顺序反演，
支持 `YThenX/XThenY`。圆形截断的模式仍使用原保留级次；场恢复在完整矩形包络内完成，
不丢弃中间生成的 D/B 分量。Python 默认矩形，也可显式选择圆形截断。

原生选项见 [C++ Fourier 收敛](cpp_api.md#fourier-收敛)。
Python 设置变更会清除层缓存；模态缓存键包含整体顺序和完整逐算子设置。
已有 prepared 快照是冻结结果，切换顺序后须重新准备。

曲线及斜边界的 Li 块仍需联合检查几何分辨率和 `Orders` 收敛。

## 诊断、Fourier 块与缓存

| `Simulation` 方法 | 返回值 |
| --- | --- |
| `harmonicBasis()` | 结构化数组，字段为 `order_index, m, n`。 |
| `wavevectorMatrices(Wavelength=None, Theta=None, Phi=None)` | 返回求解状态、`orders`、复数 `Kx/Ky` 对角矩阵及 `kx_diag/ky_diag`。 |
| `layerFourierMatrices(Layer, Wavelength=None)` | 返回普通材料卷积块、Li Q 块、zz 逆块及因子分解元数据。 |
| `layerModes(Layer, Wavelength=None, Theta=None, Phi=None)` | 返回层模态矩阵 `W`、传播常数 `gamma`、传播相位 `phase` 与模态路径标志。 |
| `precomputeLayerCache(Layer=None, Wavelength=None)` | 预热一个或全部图案层缓存，并返回与 `layerCacheInfo` 相同的列表。 |
| `layerCacheInfo(Layer=None)` | 返回一个或全部图案层的缓存状态列表；均匀层也返回状态项。 |
| `computationInfo()` | 当前执行选项和累积缓存/对称/稀疏计数，见 [Computation policies](workflow_api.md#computation-policies-mirrors-disk-cache-and-sparse-matrices)。 |

`wavevectorMatrices` 字典字段：

| 字段 | 类型与含义 |
| --- | --- |
| `wavelength_um`, `theta_deg`, `phi_deg` | 实际使用的状态。 |
| `period_x_um`, `period_y_um`, `harmonics` | 晶格周期与保留谐波数 `N`。 |
| `orders` | 长度 `N` 的 `(order_index,m,n)` 结构化数组。 |
| `Kx`, `Ky` | `complex128[N,N]` 归一化切向波矢对角矩阵。 |
| `kx_diag`, `ky_diag` | 对角元素的一维视图副本。 |

`layerFourierMatrices` 字典字段：

| 字段 | 类型与含义 |
| --- | --- |
| `layer`, `wavelength_um`, `harmonics`, `orders` | 层名、状态与谐波基。 |
| `eps`, `mu` | 普通卷积块字典；键为 `xx,xy,xz,yx,yy,yz,zx,zy,zz`，值为 `complex128[N,N]`。 |
| `li_eps_q`, `li_mu_q` | Li 正确乘积规则后的 Q 块，键和尺寸同上。 |
| `li_eps_q_zz_inverse`, `li_mu_q_zz_inverse` | 纵向消元使用的 `complex128[N,N]` 逆块。 |
| `metadata` | `dict`，包含 `valid`、`harmonic_count`、`factorization_complete`、`li_order`、`li_orders`、标量/对角快路径、采样适用性及 formulation 信息；`li_order` 为整体顺序，`li_orders` 为覆盖它的 12 个算子值或 `None`。 |
| `field_grid` | `dict \| None`；无局部几何时为 `None`。存在时固定键为 `x,y,origin,midpoint_quadrature,epsilon,mu`：`x/y` 为 `list[float]` 坐标列表，`origin` 为二元坐标元组，`midpoint_quadrature` 为 `bool`，`epsilon/mu` 为 `complex128[S,3,3]`，`S` 为几何采样点数。 |

`layerModes` 的 `kind` 可能为 `UniformTMM`、`PatternedRcwa`、`Conductor`。`W` 的列是模态状态向量，`gamma` 是对应传播常数，
`phase` 是穿过该层厚度后的相位因子；这些量是诊断数据，模态列次序不承诺跨版本
稳定。

`layerModes` 字典的完整键为 `layer`、`wavelength_um`、`theta_deg`、`phi_deg`、
`harmonics`、`kind`、`uses_analytic_scalar_basis`、`used_y_mirror_symmetry_split`、
`W: complex128[4N,4N]`、`gamma: complex128[4N]`、`phase: complex128[4N]`、
`port_basis`（适用时）、`aperture_gamma`（导体层适用时）以及 `S11/S12/S21/S22`
（导体/参考端口路径适用时，复矩阵）。缺省情况下不保证可选键存在；调用者应按
`kind`/导体类型检查后再读取。

缓存信息字典包含 `layer`、`kind`、`region_count`、
`aperture_count`、`has_precomputed_tensor_cache`、`has_geometry_cache`、`sample_count_x`、`sample_count_y`、
`material_slot_count` 和 `cached_material_dependencies`。解析 Fourier 路径可能直接
建立张量缓存而不建立采样几何缓存，因此 `has_geometry_cache=False` 不等于未缓存。

## 求解方法完整清单

| `Simulation` 方法 | 返回值与行顺序 |
| --- | --- |
| `spectrum(Wavelengths, Polarizations=None, Workers=1)` | 总功率结构化数组；波长主序、偏振次序。 |
| `prepareStack(Wavelength=None, Theta=None, Phi=None)` | 冻结已解纹理和层序，返回可跨调用扫描厚度的 `PreparedStack`。 |
| `diffractionOrders(Wavelengths, Polarizations=None, Workers=1)` | 逐衍射级次功率；每个光谱行展开为 `N` 行。 |
| `spectrumForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0, Workers=1)` | 角度主序、波长次序、偏振末序。 |
| `diffractionOrdersForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0, Workers=1)` | 与上一接口相同的求解顺序，再按级次展开。 |
| `spectrumForPairs(Wavelengths, Angles, Polarizations, Phi=0.0, Workers=1)` | 请求主序、波长次序；`Polarizations` 可为单字符串或与 `Angles` 等长。 |
| `diffractionOrdersForPairs(Wavelengths, Angles, Polarizations, Phi=0.0, Workers=1)` | 配对请求的逐级次版本。 |
| `spectrumAndThermalForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0, Workers=1)` | 返回 `(spectrum, thermal)`，共享一次准备和完整散射级联。 |
| `findAbsorptivityPeak(WavelengthBracket, Polarization, Theta=None, Phi=None, GridPoints=65, Refinements=5, Workers=1)` | 返回峰值字典；全区间逐级加密，边界最大值按边界采样点返回。 |
| `S(Wavelength, Theta=None, Phi=None)` | 四个两端口 S 块的全部复振幅元素，返回原有结构化数组。 |
| `diffractionJones(Wavelength=None, FromBottom=False, IncidentOrder=(0,0))` | Physical and power-normalized 2x2 Jones matrices; FromBottom=None requests both incidence ports with one prepared stack. |
| `diffractionMueller(Wavelength=None, FromBottom=False, IncidentOrder=(0,0))` | 返回逐级次的 Mueller 矩阵列表。`FromBottom=None` 同时计算两侧入射。 |
| `repeatedSParameters(Repetitions, Wavelength=None)` | Logarithmic cascade of a finite cell with identical exterior materials. |
| `sParametersAnalyticContinuation(Wavelength, BlochWavevector)` | 在实数或复数 `(kx*ax/2pi, ky*ay/2pi)` 处返回模态振幅 S 参数；复波矢采用文中指定的解析分支，不作为功率效率。 |
| `zeroOrderAmplitudes(Wavelengths, Theta=None, Phi=None, Workers=1)` | 每波长 8 行：R/T 各自的 `2x2` TE/TM Jones 振幅。 |
| `directionalThermalChannels(Wavelengths, Theta=None, Phi=None, Workers=1, Polarizations=None)` | 完整功率归一化 S 矩阵的列/行亏损；默认返回 TE、TM。 |
| `fields(x, y, z)` | 当前波长和完整激励下的单点复场 `(E,H)`，各为 shape `(3,)` 的 NumPy 数组；坐标使用全局 µm。见[单点复场查询](field_api.md#单点复场查询)。 |
| `fieldGrid(Wavelength=None, Components="E", *, Plane="auto", Bounds=None, Points=None, fixed_um=None, Padding=None, Polarization=None, Theta=None, Phi=None, Workers=0)` | 返回自动推导截面与范围的紧凑复场网格，并提供分量名、坐标名和层界面键。 |
| `incidentSpectrum(Wavelengths, Workers=1)` | 完整物理激励的功率字典，见 [Python Spectrum API](spectrum_api.md#python-spectrum-api)。 |
| `spectrumWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)` | 底部理想边界的单状态总功率，见 [Bottom perfect boundary](spectrum_api.md#bottom-perfect-boundary)。 |
| `diffractionOrdersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)` | 底部理想边界的逐级次功率。 |
| `sParametersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)` | 底部理想边界的 S 参数。 |
| `diffractionAmplitudes(Wavelength=None)` | 各级次 Cartesian/Jones 振幅，见 [Physical order amplitudes and local power](field_api.md#physical-order-amplitudes-and-local-power)。 |
| `powerFlux(Layer, zOffset=0.0)` | Layer 必填；始终为局部有符号 `[forward,backward]`。归一化 R/T 使用 `incidentSpectrum`。 |
| `powerFluxByOrder(Layer, zOffset=0.0)` | 逐 Fourier 阶通量字典。 |
| `powerDensity(Position, Wavelength=None)` | 单点 Poynting 与损耗字典。 |
| `powerDensityGrid(Wavelength=None, *, Plane="auto", Bounds=None, Points=None, fixed_um=None)` | 网格 Poynting 与损耗。 |
| `layerAbsorption(Wavelength=None, Quadrature=(10,10,16), *, LayerQuadrature=None, Subdivisions=(1,1,1), ReturnDensity=False, MaxRefinements=0, AbsoluteTolerance=1e-8, RelativeTolerance=1e-4)` | 层表面通量差、独立体积分和可选自动求积加密。 |
| `materialAt(Position, Wavelength=None)` | 单点材料张量，见 [Material sampling](field_api.md#material-sampling-without-a-field-solve)。 |
| `materialGrid(Wavelength=None, *, Plane="auto", Bounds=None, Points=None, fixed_um=None)` | 网格材料张量与材料编号。 |
| `excitedFieldGrid(Excitation, Wavelength=None, Components="E", *, Plane="auto", Bounds=None, Points=None, fixed_um=None, Workers=0, SamplePoints=None)` | 相干波束、Fourier 场及电磁流激励，见 [Coherent beams and impressed currents](field_api.md#coherent-beams-and-impressed-currents)。 |
| `excitedPowerDensity(Excitation, Points, Wavelength=None)` | 任意点相干 Poynting 与电/磁损耗，见[相干光束与源的功率](field_api.md#相干光束与源的功率)。 |
| `excitedLayerAbsorption(Excitation, Wavelength=None, *, Quadrature=(10,10,16), LayerQuadrature=None, Subdivisions=(1,1,1), ReturnDensity=False, MaxRefinements=0, AbsoluteTolerance=1e-8, RelativeTolerance=1e-4)` | 中央单元内的相干层/材料吸收、侧面能流、源做功及自适应求积诊断。 |
| `sourceObservables(Sources, Wavelength=None, *, SourceBloch=(0,0), Quadrature=(10,10,16), LayerQuadrature=None, Subdivisions=(1,1,1), ReturnDensity=False, ReferenceSelf=False, SourceBlochPoints=(0,0), MaxRefinements=0, AbsoluteTolerance=1e-8, RelativeTolerance=1e-4)` | 返回源做功、辐射与吸收等[源观测字段](field_api.md#源观测完整字段)。 |
| `thermalBody(Shift=(0,0))` | 返回供 `ThermalSystem` 使用的 `ThermalBody`，参见[热储库与多体建模](thermal_api.md#热储库与多体建模)。 |
| `layerEigenmodes(Layer, BlochVector=(0,0), Wavelength=None)` | 无限延伸单层模态，见 [Bloch eigenmodes](modes_api.md#asymmetric-fourier-ranges-and-bloch-eigenmodes)。 |
| `blochModes(BlochVector=(0,0), Wavelength=None, Branch=0)` | 沿 z 周期重复有限栈的 `ModeSolution`。 |
| `prepareResonance(ReferenceWavelength=None, *, MaterialModels={}, Subdivisions=1)` | 独立的开放复频问题快照；参考波长默认当前仿真波长。详见 [开放超表面复频能带](modes_api.md#开放超表面复频能带)。 |
| `bandStructure(Wavelengths, BlochVectors, Branch=0, Track=True, Unwrap=True, DegeneracyTolerance=1e-7, MinimumOverlap=0.5, TrackingAxis="Wavelength")` | 模态跟踪、解缠与有效性数组。 |

`findAbsorptivityPeak` 返回普通字典的完整键为
`wavelength_um: float`、`polarization: str`、`theta_deg: float`、`phi_deg: float`、
`harmonics: int`、`R: float`、`T: float`、`A: float`、`conservation: float`。
`A` 是 `1-R-T`；该接口不返回峰宽或拟合系数。

### 求解返回值的形状与字段

各调用的完整输出按能力列在[光谱返回表](spectrum_api.md#前端调用返回值逐项表)、[场返回表](field_api.md#前端调用返回值逐项表)、[模态返回表](modes_api.md#前端调用返回值逐项表)和[工作流返回表](workflow_api.md#前端调用返回值逐项表)。
结构化数组可以用 `rows['R']` 取列；带有字符串字段时不要将整表强制转换为二维浮点数组。

支持 `Workers` 的批量和场接口接受 `0` 自动选择并发数，正整数指定线程上限，负数报错。
耗时的原生求解阶段释放 Python GIL；参数转换及 Python 回调仍需 GIL。为了避免外层任务线程
与 MKL/OMP 内层线程过度订阅，默认运行时把 BLAS 线程数设为 1，可用
`RCWA_BLAS_THREADS` 显式调整。

## 统一错误约定

- 后端参数校验通常抛出 `ValueError`；绑定类型/关键字不匹配抛出 `TypeError`，越界可抛出 `IndexError`。
- 未注册材料、未知层名、错误结构族调用和不受支持的物理配置同样以带上下文的
  `ValueError`/`RuntimeError` 抛出，不会静默选择近似算法。
- `theta` 必须满足 `-90 < theta < 90`；`phi` 按 360 度周期归一化。
- 光谱/衍射批量接口的空波长或角度输入返回空结果；峰值搜索、投影、模态和工作流辅助函数各自有非空约束。
- 返回的 NumPy 数组和字典矩阵拥有独立存储，修改它们不会反向修改求解器状态。

## 前端调用返回值逐项表

公开函数及 Simulation 方法按职责分表。构造和配置方法的返回值也列在下面；数值字段只在其对应能力文档定义。没有列出的 Python 内部双下划线协议不作为求解输出。

| 调用 | 返回类型 | 内容 / 完整字段表 |
| --- | --- | --- |
| `new(...)` | `Simulation` | 新仿真实例；无公开数据属性，使用查询方法 |
| `Simulation(...)` | `Simulation` | 与 new 创建相同类型实例 |
| `wavelengthGrid(start_um,stop_um,points)` | `float64[points]` | 等间隔波长数组，µm |
| `Simulation.setSuperstrate(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setSubstrate(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.addLayer(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.addConductorLayer(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.addConductorAperture(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionCircle(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionRectangle(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionSegments(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionPolygon(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionFunction(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionEllipse(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionRegularPolygon(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionCross(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionRing(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionRoundedRectangle(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionCapsule(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setRegionTrapezoid(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setExcitationPlanewave(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setFieldReconstruction(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setSymmetry(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setCache(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setSparseProducts(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setMatrixMemory(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setFieldMemory(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setScatteringMemory(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setWavelength(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setHarmonicRanges(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setHarmonicOrders(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setGeometrySampling(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setFourierConvergenceOptions(...)` | `None` | 修改仿真配置，无返回字段 |
| `Simulation.setMaterial(...)` | `None` | [材料 API 返回表](materials_api.md#前端调用返回值逐项表) |
| `Simulation.setMaterialModel(...)` | `None` | [材料 API 返回表](materials_api.md#前端调用返回值逐项表) |
| `Simulation.setMaterialNK(...)` | `None` | [材料 API 返回表](materials_api.md#前端调用返回值逐项表) |
| `Simulation.setPMLMaterial(...)` | `None` | [材料 API 返回表](materials_api.md#前端调用返回值逐项表) |
| `Simulation.prepareStack(...)` | `PreparedStack` | [工作流对象属性及方法](workflow_api.md#前端调用返回值逐项表) |
| `Simulation.prepareResonance(...)` | `ResonanceProblem` | [复频率返回表](spectrum_api.md#前端调用返回值逐项表) |
| `Simulation.harmonicBasis()` | 结构化 `ndarray[N]` | [谐波基字段](#谐波基字段) |
| `Simulation.wavevectorMatrices(...)` | `dict` | [波矢矩阵字段](#波矢矩阵字段) |
| `Simulation.layerFourierMatrices(...)` | `dict` | [层 Fourier 完整字段](#层-fourier-完整字段) |
| `Simulation.layerModes(...)` | `dict` | [层模态诊断字段](#层模态诊断字段) |
| `Simulation.layerCacheInfo(...)` | `list[dict]` | [层缓存字段](#层缓存字段) |
| `Simulation.precomputeLayerCache(...)` | `list[dict]` | 预热后返回层缓存字段 |
| `Simulation.computationInfo()` | `dict` | [计算诊断完整字段](workflow_api.md#计算诊断完整字段) |

### 谐波基字段

N 为保留谐波数，矩阵均按此顺序索引。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `order_index` | `int32` | 序号 / x 阶次 / y 阶次 |
| `m` | `int32` | 序号 / x 阶次 / y 阶次 |
| `n` | `int32` | 序号 / x 阶次 / y 阶次 |

### 波矢矩阵字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `wavelength_um` | `float` | 求解波长、角度、周期 |
| `theta_deg` | `float` | 求解波长、角度、周期 |
| `phi_deg` | `float` | 求解波长、角度、周期 |
| `period_x_um` | `float` | 求解波长、角度、周期 |
| `period_y_um` | `float` | 求解波长、角度、周期 |
| `harmonics` | `int` | N |
| `orders` | `ndarray[N]（结构化）` | 逐项 order_index:int32、m:int32、n:int32 |
| `Kx` | `complex128[N,N]` | 归一化波矢矩阵 |
| `Ky` | `complex128[N,N]` | 归一化波矢矩阵 |
| `kx_diag` | `complex128[N]` | 对角元副本 |
| `ky_diag` | `complex128[N]` | 对角元副本 |

### 层 Fourier 完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `layer` | `str` | 层名 |
| `wavelength_um` | `float` | 波长 |
| `harmonics` | `int` | N |
| `orders` | `ndarray[N]（结构化）` | order_index:int32、m:int32、n:int32 |
| `eps` | `dict` | 九个张量分量 |
| `eps.xx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.xy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.xz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.yx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.yy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.yz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.zx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.zy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `eps.zz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu` | `dict` | 九个张量分量 |
| `mu.xx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.xy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.xz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.yx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.yy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.yz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.zx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.zy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `mu.zz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q` | `dict` | 九个张量分量 |
| `li_eps_q.xx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.xy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.xz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.yx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.yy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.yz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.zx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.zy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q.zz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q` | `dict` | 九个张量分量 |
| `li_mu_q.xx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.xy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.xz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.yx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.yy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.yz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.zx` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.zy` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_mu_q.zz` | `complex128[N,N]` | 卷积/因子分解矩阵 |
| `li_eps_q_zz_inverse` | `complex128[N,N]` | zz 逆块 |
| `li_mu_q_zz_inverse` | `complex128[N,N]` | zz 逆块 |
| `metadata` | `dict` | 完整子字段如下 |
| `metadata.valid` | `bool` | 元数据有效 |
| `metadata.harmonic_count` | `int` | 谐波数 |
| `metadata.factorization_complete` | `bool` | 分解及标量快路径标志 |
| `metadata.scalar_epsilon_blocks` | `bool` | 分解及标量快路径标志 |
| `metadata.common_scalar_mu_identity` | `bool` | 分解及标量快路径标志 |
| `metadata.common_scalar_mu` | `complex` | 公共标量磁导率 |
| `metadata.diagonal_epsilon_blocks` | `bool` | 对角块标志 |
| `metadata.tensor_factorization_applicability` | `str` | 张量分解适用性 |
| `metadata.analytic_direct_convolution` | `bool` | 解析卷积 / 采样几何 / 联合收敛标志 |
| `metadata.factorization_uses_sampled_geometry` | `bool` | 解析卷积 / 采样几何 / 联合收敛标志 |
| `metadata.requires_joint_convergence` | `bool` | 解析卷积 / 采样几何 / 联合收敛标志 |
| `metadata.fourier_formulation` | `str` | Fourier 形式 |
| `metadata.lanczos_smoothing_applied` | `bool` | Lanczos 平滑 |
| `metadata.formulation_resolution` | `int` | 形式分辨率 |
| `metadata.li_order` | `str` | Auto/YThenX/XThenY |
| `metadata.li_orders` | `list[int] 或 None` | 12 项覆盖顺序，0/1/-1 |
| `field_grid` | `dict 或 None` | 无局部几何时 None；存在时包含下列六键 |
| `field_grid.x` | `list[float]` | 局部几何分数坐标分区 |
| `field_grid.y` | `list[float]` | 局部几何分数坐标分区 |
| `field_grid.origin` | `tuple[float,float]` | 分数坐标原点 |
| `field_grid.midpoint_quadrature` | `bool` | 是否采用中点求积 |
| `field_grid.epsilon` | `complex128[S,3,3]` | S 个几何单元材料张量 |
| `field_grid.mu` | `complex128[S,3,3]` | S 个几何单元材料张量 |

### 层模态诊断字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `layer` | `str` | 层名 |
| `wavelength_um` | `float` | 波长、角度 |
| `theta_deg` | `float` | 波长、角度 |
| `phi_deg` | `float` | 波长、角度 |
| `harmonics` | `int` | N |
| `kind` | `str` | UniformTMM/PatternedRcwa/Conductor |
| `uses_analytic_scalar_basis` | `bool` | 优化路径标志 |
| `used_y_mirror_symmetry_split` | `bool` | 优化路径标志 |
| `W` | `complex128[4N,4N]` | 模态列 |
| `gamma` | `complex128[K]` | 实际输出传播常数；读取 K=len(gamma)，常规层 K=4N |
| `phase` | `complex128[K]` | 对应相位因子 |
| `port_basis` | `str` | 仅导体层，HomogeneousReference |
| `aperture_gamma` | `complex128[Na]` | 仅导体层，Na 个孔道模式传播常数 |
| `S11` | `complex128[2N,2N]` | 仅导体层，参考端口散射块 |
| `S12` | `complex128[2N,2N]` | 仅导体层，参考端口散射块 |
| `S21` | `complex128[2N,2N]` | 仅导体层，参考端口散射块 |
| `S22` | `complex128[2N,2N]` | 仅导体层，参考端口散射块 |

### 层缓存字段

返回列表的每项如下；均匀层也可能出现在列表中，零计数表示没有图案缓存。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `layer` | `str` | 层名 |
| `kind` | `str` | 层类型 |
| `aperture_count` | `int` | 孔数 / 区域数 |
| `region_count` | `int` | 孔数 / 区域数 |
| `has_precomputed_tensor_cache` | `bool` | 张量 / 几何缓存标志 |
| `has_geometry_cache` | `bool` | 张量 / 几何缓存标志 |
| `sample_count_x` | `int` | 采样数量 / 材料槽数量 |
| `sample_count_y` | `int` | 采样数量 / 材料槽数量 |
| `material_slot_count` | `int` | 采样数量 / 材料槽数量 |
| `cached_material_dependencies` | `list[str]` | 缓存依赖材料名 |

# sRCWA API 参考

这是 sRCWA 的 API 入口页。Python 用户从 `sRCWA.new()` 开始，C++ 用户从
`rcwa::RcwaSolver` 开始。按任务查找专题文档，按返回值查找页末的字段表。

**快速入口**

[仿真与建模](simulation_api.md) · [材料](materials_api.md) ·
[光谱与共振](spectrum_api.md) · [场、功率与源](field_api.md) ·
[模态](modes_api.md) · [PWEM](pwem_api.md) · [工作流](workflow_api.md) ·
[热辐射](thermal_api.md) · [C++](cpp_api.md)

## 60 秒开始

下面的示例建立一个均匀薄膜并返回 TE 光谱。长度和波长单位为微米，角度单位为度。

```python
import sRCWA

sim = sRCWA.new()
sim.setMaterial("film", 2.25 + 0.02j)
sim.addLayer("film", 0.2, "film")

rows = sim.spectrum([0.8, 0.9, 1.0], Polarizations=("TE",))
for row in rows:
    print(row["lambda_um"], row["R"], row["T"], row["A"])
```

周期结构只需在构造时给出晶格和阶数，再用区域方法修改已有层：

```python
sim = sRCWA.new(Lattice=(1.0, 1.0), Orders=(3, 3))
sim.setMaterial("silicon", 12.0)
sim.setMaterial("air", 1.0)
sim.addLayer("surface", 0.2, "silicon")
sim.setRegionCircle("surface", "air", Center=(0.0, 0.0), Radius=0.25)
rows = sim.spectrum([1.2], Polarizations=("TE", "TM"))
```

示例中的 `Polarizations`、`Wavelength` 和其他关键字必须按对应方法签名的大小写书写。
完整签名和限制以专题文档为准。

## 统一约定

### 单位与时间约定

- 长度、厚度、周期和波长使用 `um`。
- 入射角、方位角和旋转角使用 `deg`。
- 时间因子为 `exp(-i omega t)`，有限层沿 `+z` 从上到下排列。
- 普通 RCWA 使用正实波长。复频率接口使用 `k0 = omega / c`，单位为 `rad/um`。
- Python 返回的结构化数组按文档给出的字段名访问，不依赖字段的偶然位置。

### 对象边界

| 对象 | 适用问题 | 主要入口 |
| --- | --- | --- |
| `Simulation` | 有限层、光栅和超表面 | `sRCWA.new()` |
| `PreparedStack` | 固定纹理下重复扫描厚度或激励 | `sim.prepareStack()` |
| `PWEM`、`UnitCell2D`、`UnitCell3D` | 无限周期晶体的实频能带 | `cell.pwem()` |
| `ThermalSystem`、`ThermalModel` | 热交换、热导和温度演化 | `sRCWA.thermal` |
| `DifferentiableRCWA` | 磁电耦合材料的原生反向梯度 | `sRCWA.DifferentiableRCWA` |
| `GDSLayout` | GDSII 版图检查与展开 | `sRCWA.gds.readGDS()` |

`Simulation` 的二维区域属于有限层截面。它与描述无限周期晶体的 `UnitCell2D` 和
`UnitCell3D` 是两套独立建模接口，不能互换。

### Python 导入

```python
import sRCWA
from sRCWA.spectrum import converge, peak
from sRCWA.analysis import root, zerosPoles
```

`import sRCWA` 只读取配置和轻量级 Python 入口，不初始化 C++ 扩展、NumPy 或绘图库。
首次调用 `new()`、`PWEM` 或其他原生功能时才加载扩展。模块入口按需导入，顶层仍提供
`new`、`Simulation`、`PreparedStack`、`PerfectBoundary`、`PWEM`、
`UnitCell2D`、`UnitCell3D`、`ThermalSystem`、`ThermalModel`、
`guidedSlabBands`、`bandPath` 和 `metasurfaceBands` 等公开对象。

## Python 模块

| 模块 | 内容 | 入口示例 |
| --- | --- | --- |
| `sRCWA` | 仿真、准备栈、运行时工具 | `new`, `PreparedStack`, `wavelengthGrid` |
| `sRCWA.catalog` | 材料目录与张量 | `catalogMaterial`, `materialCatalog`, `tensors` |
| `sRCWA.spectrum` | 收敛、峰值、复根和 Jones/Mueller | `converge`, `peak`, `solveFr`, `jonesToMueller` |
| `sRCWA.analysis` | 场投影、重叠、根和反馈 | `root`, `zerosPoles`, `projField`, `overlap` |
| `sRCWA.modes` | Bloch 模态、开放能带和坐标映射 | `guidedSlabBands`, `metasurfaceBands` |
| `sRCWA.pwem`、`sRCWA.unit_cell` | 无限周期晶体和单胞 | `PWEM`, `UnitCell2D`, `UnitCell3D` |
| `sRCWA.workflow` | 检查点、磁盘矩阵、稀疏矩阵 | `ScanCheckpoint`, `DiskWorkspace`, `SparseMatrix` |
| `sRCWA.thermal` | 热库、热积分和温度模型 | `ThermalQuadrature`, `ThermalSpectrum` |
| `sRCWA.gds` | GDSII 导入 | `readGDS`, `GDSLayout` |
| `sRCWA.runtime` | 配置、扩展加载和路径 | `configPath`, `loadBackend`, `timer` |

## 按任务查找

| 任务 | 文档 |
| --- | --- |
| 创建材料、层和二维图案 | [仿真与建模 API](simulation_api.md#分层建模) · [材料 API](materials_api.md#材料注册) |
| 选择 Fourier 阶数和 Li 分解 | [仿真与建模 API](simulation_api.md#fourier-收敛) |
| 计算 R/T/A、衍射和 S 参数 | [光谱 API](spectrum_api.md#python-光谱接口) |
| 采样复场、功率和吸收 | [场 API](field_api.md#python-场接口) |
| 扫描固定纹理的厚度 | [工作流 API](workflow_api.md#python-preparedstack-接口) |
| 计算 Bloch 模态和开放能带 | [模态 API](modes_api.md#开放超表面复频能带) |
| 计算无限周期晶体能带 | [PWEM API](pwem_api.md#求解接口) |
| 计算热流、热导和温度反馈 | [热辐射 API](thermal_api.md#热交换计算工作流) |
| 读取 GDSII 版图 | [仿真与建模 API](simulation_api.md#gdsii-导入) |
| 使用 C++ 原生接口 | [C++ API](cpp_api.md#c-api) |
| 构建、测试和运行时配置 | [工作流 API](workflow_api.md#构建与验证) |

## 结果与数组

专题文档的“前端调用返回值逐项表”是字段契约。常见规则如下：

- `spectrum()` 的结果按波长、偏振排列。`spectrumForAngles()` 进一步按角度主序，
  `spectrumForPairs()` 按请求顺序恢复结果。输入波长可以重复，后端只计算一次并在返回时恢复重复项。
- `fieldGrid()` 返回的二维或三维数组会在字段表中明确轴顺序。不要根据 NumPy 的默认打印布局推断物理轴。
- 级次结果使用谐波基中的实际 `(m, n)`。圆形截断和非对称范围的基组不保证是矩形数组。
- `R + T + A` 仅在相同归一化和可用的入射功率下具有直接守恒意义。强损耗、截止级次和有源材料需按专题文档的诊断字段判断。

## 数值边界

- 高对比度、尖角、曲线或斜界面需要同时增加谐波阶数、几何采样和积分精度，并检查联合收敛。
- `Continuous` 场重建需要保留材料几何。只有 Fourier 卷积块而没有几何网格时，不能恢复局部材料或体损耗。
- 热辐射入口要求材料和外部端口满足被动性检查。热交换结果不等同于带内部热源的温度场。
- QNM 复频率接口需要可解析的复频材料模型。实波长 NK 表不能自动外推为复频材料。
- 计算预算限制指定的工作区，不代表整个进程的内存上限。大规模二维问题仍需监测本征求解和结果数组的内存。

## 边界与材料命名

`PerfectBoundary.PEC` 和 `PerfectBoundary.PMC` 是理想导体边界，分别令切向电场或切向磁场为零。
它们不是 PML。PML 是通过 `setPMLMaterial()` 注册并显式加入层栈的坐标拉伸材料，详见
[材料 API 的 PML 章节](materials_api.md#pml-材料)。

当前接口只接受文档中的方法名、参数名和数据格式。旧名称、缩写别名和旧格式不会自动迁移，
输入错误会直接抛出异常。删除或迁移的入口请查看各专题文档中的“统一错误约定”和版本说明。

## 支持范围

- 均匀层支持各向同性和各向异性的 `epsilon` / `mu` 张量。周期层支持一维或二维
  图案、各向异性材料、偏振转换和 Li Fourier 因子化。
- 矩形、圆形、椭圆、环、圆角矩形、胶囊、多边形和用户采样区域都有对应的建模入口。
  曲线、斜界面和高对比度尖角需要联合检查几何采样、Fourier 阶数和积分收敛。
- `TE`、`TM`、`LCP` 和 `RCP` 可以在同一准备栈上批量求解。非对称 Fourier 范围和圆形
  截断使用实际保留基组，级次结果不保证是完整矩形数组。
- `Continuous` 场重建需要材料几何。只有 Fourier 卷积块而没有几何网格时，不能恢复局部
  材料或体损耗。导体孔道仅支持文档中列出的边界、孔形和端口组合。
- 热辐射入口要求被动材料。QNM 入口要求解析的复频材料模型，实波长 NK 表不能自动外推
  为复频材料。详细限制以对应专题文档为准。

## 入口迁移

当前版本不提供旧名称的兼容别名。常见迁移关系如下：

| 旧写法 | 当前写法 |
| --- | --- |
| `Simulation.fieldPlane` | `Simulation.fieldGrid` |
| `Simulation.excitedFields` | `Simulation.excitedFieldGrid` |
| `Simulation.setFrequency` | `Simulation.setWavelength(1 / frequency)` |
| `Simulation.setRegionTriangle` | `Simulation.setRegionRegularPolygon(..., Sides=3, ...)` |
| `Simulation.sParameters` | `Simulation.S` |
| `UnitCell2D.square` / `rectangular` | `UnitCell2D(lattice_vectors, ...)` |
| `UnitCell3D.cubic` / `orthorhombic` | `UnitCell3D(lattice_vectors, ...)` |

迁移时应同时检查单位、关键字大小写和返回字段。不会自动转换旧输入，也不会静默修正
不完整的材料或几何参数。

## C++ 入口

C++ 数值内核不依赖 pybind11。常用入口如下：

| 类型 | 用途 |
| --- | --- |
| `rcwa::RcwaSolver` | 建模、求解、批量光谱和场 |
| `rcwa::StackBuilder`、`rcwa::PreparedStack` | 固定结构的准备与复用 |
| `rcwa::TensorFourierMatrices` | 材料 Fourier 块和 Li 因子化 |
| `rcwa::PWEM` | 无限周期平面波展开 |
| `rcwa::DifferentiableRCWA` | 磁电耦合反向梯度 |

完整签名、枚举和结果字段见 [C++ API](cpp_api.md)。开发者还可参考
[开发说明](engineering.md) 了解代码布局、依赖和测试命令。

# sRCWA API 参考

本文档是 Python/C++ 接口的分类入口。快速安装和第一个算例见[README](../README.md)。

近场多体热交换、热流、热导和局部热场见 [ThermalSystem API](thermal_api.md#近场热交换)；温度相关材料、导热与瞬态演化见 [ThermalModel](thermal_api.md#温度反馈与瞬态传热)。

完整 ε/μ/ξ/ζ 磁电耦合有限层的原生反向梯度见
[DifferentiableRCWA](workflow_api.md#原生自动微分与磁电耦合)。该独立入口的材料与梯度契约不同于普通 `Simulation`。

## 通用约定

项目不提供向后兼容：只接受当前接口名、参数拼写和数据格式；旧名称、缩写别名和旧格式
直接报错，不自动迁移或回退。材料模型名、偏振名、场平面、单位及外推策略按文档大小写精确匹配。

除参数名另有说明外，长度和波长使用微米（um），角度使用度（deg）。普通求解使用正波长 `wavelength_um`；复频谐振的 `k0 = omega/c` 使用 rad/µm。时间约定为 `exp(-i omega t)`，有限层沿 `+z` 从上到下排列。

公开 Python 函数和方法采用小驼峰命名，类名采用大驼峰；关键字参数大小写以对应绑定签名为准。Python 稳定入口为 `sRCWA.new()` 返回的 `Simulation`；原生入口见 [C++ API](cpp_api.md)。

查询和计算接口直接使用 `spectrum()`、`fieldGrid()`、`bandStructure()`、
`metasurfaceBands()` 等名称，不加 `get` 前缀。单点受激场使用 `sim.fields(x,y,z)` 返回 `(E,H)`；
模态场使用 `mode.fields(...)`，
共振能带中的场快照使用 `bands.mode(Point=..., Band=...)`。
单胞几何使用 `addCircle()`、`addRectangle()`、`addSphere()` 等小驼峰方法名，
不提供旧下划线方法名的兼容别名。单胞关键字参数仍使用 `size`、`epsilon` 等原有拼写；
PWEM 求解接口保留 `solve_modes()`、`sample_modes()` 和 `num_bands` 等现有名称。
`UnitCell2D` 描述无厚度、沿 z 均匀的二维周期介电分布；`UnitCell3D` 描述三维周期体晶体。
它们与 `Simulation` 的有限层建模独立：`setRegionRectangle()` 定义已有层内的二维截面，
厚度由该层指定，不能用它替代二维 PWEM 单胞。

## 单一功能入口

每项能力由一个业务模块或方法负责。顶层保留 `new/Simulation` 和 `PerfectBoundary`，
`DifferentiableRCWA`、`PWEM`、`UnitCell2D/UnitCell3D`、`ThermalSystem/ThermalModel`、
`PreparedStack`、`wavelengthGrid`、`GuidedSlabBands`、`guidedSlabBands`、`metasurfaceBands`、
版本号、下表中的模块入口，以及运行环境和路径工具
`CONFIG_FILE/configPath/configPaths/configValue/setupEnv/buildDir/loadBackend/extDir/timer`。
材料表目录通过 `sRCWA.configPath("rcwa_materials")` 读取。示例直接使用项目根目录构造图片和数据路径，见 [示例目录](../README.md#示例目录)。

包入口按需导入：`import sRCWA` 只读取运行配置，不加载 C++ 扩展、NumPy 或绘图库，
也不改动线程和 DLL 搜索环境。首次使用 `new()` 或其他原生求解功能时，所属模块通过
`runtime.loadBackend()` 加载扩展。二维/三维单胞的构造、采样与预览可独立于原生扩展使用。
专业模块从 `runtime` 获取后端，不依赖包顶层初始化时创建的 `_backend` 对象。

| 模块入口 | 职责和代表名称 |
| --- | --- |
| `sRCWA` | `new`、`Simulation`、`PreparedStack`、`wavelengthGrid`、`DifferentiableRCWA`、`PerfectBoundary` 理想导体边界 |
| `sRCWA.catalog` | `catalogMaterial`、`materialCatalog`、`tensors`、`bigEps` |
| `sRCWA.spectrum` | `converge`、`peak`、`solveFr`、`plotFr`、`jonesToMueller` |
| `sRCWA.analysis` | `root`、`zerosPoles`、`projField`、`overlap`、`feedback` |
| `sRCWA.modes` | `guidedSlabBands`、`metasurfaceBands`、`ResonanceProblem`、`ModeSolution`、坐标映射与 S/G 运算 |
| `sRCWA.workflow` | `ScanCheckpoint`、`MaterialProvenance`、`DiskWorkspace`、`SparseMatrix` |
| `sRCWA.pwem` / `sRCWA.unit_cell` | PWEM 求解与结果、独立周期单胞几何 |
| `sRCWA.gds` | `readGDS`、`GDSLayout`、`GDSPolygon` |
| `sRCWA.thermal` | 热库、积分、温度模型、`ThermalQuadrature`、`ThermalSpectrum` |
| `sRCWA.runtime` | 配置和运行环境；与顶层运行工具重导出同一对象 |

专业工具直接从所属模块导入；例如 `from sRCWA.spectrum import converge`。
顶层不再重导出这些专业工具，没有重定向或兼容别名。

`PerfectBoundary` 表示理想导体边界。使用 `PerfectBoundary.PEC` 时切向电场为零，
使用 `PerfectBoundary.PMC` 时切向磁场为零。
它不是完美匹配层（PML）。PML 是 `sim.setPMLMaterial(...)` 注册的坐标拉伸材料，
需要通过 `addLayer` 或区域方法显式放入结构；见[材料 API](materials_api.md#pml-材料)。

以下重复入口及其专用实现已删除，不提供兼容别名：

| 已删除入口 | 使用方式 |
| --- | --- |
| `analysis.peak`、`analysis.PeakMetrics` | `sRCWA.spectrum.peak`、`sRCWA.spectrum.PeakMetrics`。 |
| `Simulation.fieldPlane` | `Simulation.fieldGrid`；复场位于 `values[C,V,U]`。 |
| `Simulation.excitedFields` | `Simulation.excitedFieldGrid(..., SamplePoints=points, Components=("Ex","Ey","Ez","Hx","Hy","Hz"))`；`values[:, :, 0].T` 为 `(P,6)`。 |
| `Simulation.sParametersAnalyticContinuationAtGamma` | `Simulation.sParametersAnalyticContinuation(Wavelength, BlochWavevector=(0,0))`。 |
| `Simulation.setFrequency` | `Simulation.setWavelength(1 / frequency)`；此处 frequency 为正的逆微米数值，不是 Hz。 |
| `Simulation.setRegionTriangle` | `Simulation.setRegionRegularPolygon(..., Sides=3, Radius=radius)`。 |
| `Simulation.setRegionStripe` | `Simulation.setRegionRectangle(..., Halfwidths=(0.5*hypot(Px,Py)+width, 0.5*width))`；显式给出正条宽和单胞周期。 |

其他旧入口的替代方法：

| 已删除入口或输入形式 | 使用方式 |
| --- | --- |
| `Simulation.diffractionResult`、`PreparedStack.diffractionResult` | `diffractionJones(..., FromBottom=None)`；两侧入射共享一次级联，结果仍为原先顺序的 `4N` 行。 |
| `UnitCell2D.square/rectangular/triangular` | `UnitCell2D(lattice_vectors, ...)`，显式传入二维基矢。 |
| `UnitCell3D.cubic/orthorhombic` | `UnitCell3D(lattice_vectors, ...)`，显式传入三维基矢。 |
| `BandResult.normalized_frequency` | `BandResult.frequencies()`，默认返回归一化频率。 |
| `setMaterial` 的 vacuum/constant/index/tensor 字典 | 直接传标量或张量；折射率转为 `n**2`，磁导率使用 `Mu` 参数。 |
| `setMaterial` 的 builtin 字典 | `setMaterialModel(Name, Model, Parameters)`；参数字典只接受物理参数。 |

常规 S 参数统一使用 `sim.S(Wavelength, Theta=None, Phi=None)` 和
`prepared.S(Thicknesses=None)`；仅重命名，参数要求、结构化数组格式及计算行为不变。
旧 `sParameters` 方法已删除；`S` 是公开方法命名中的明确例外。

## 分类文档

`cpp_api.md` 说明 C++ 建模、求解和结果接口，并链接到各模块的头文件。各主题 API 文档按任务介绍 Python 接口。

| 文档 | 内容 |
| --- | --- |
| [材料 API](materials_api.md) | 材料注册、NK 数据格式、内置色散模型、张量查询、材料目录、PML 与来源记录。 |
| [仿真与建模 API](simulation_api.md) | 仿真构造、层与二维图案、Fourier 收敛选项、诊断方法及 Python 签名索引。 |
| [光谱、散射与共振 API](spectrum_api.md) | R/T/A、衍射、S 参数、热通道、峰值、收敛扫描、复根与 QNM。 |
| [场、功率与源 API](field_api.md) | 近场采样、物理振幅、功率与吸收、相干光束、内部电流、源观测和 Continuous 恢复。 |
| [模态与坐标映射 API](modes_api.md) | Bloch 模态、能带跟踪、坐标映射、倾斜传播与 S/G 约束运算。 |
| [平面波展开 API](pwem_api.md) | Python 1D/2D/3D 光子晶体 PWE 建模、实频能带、Berry 与绘图。 |
| [计算与工作流 API](workflow_api.md) | 构建、运行时、PreparedStack、厚度扫描、纹理模块、磁盘矩阵、缓存、插值与断点续算。 |
| [热辐射 API](thermal_api.md) | 热储库、近场热交换、热场关联、稳态与瞬态传热。 |
| [C++ API](cpp_api.md) | C++ 材料、几何、求解器、结果结构、厚度复用、PWEM、扩展算法和头文件索引。 |

## 常用入口

下表按主题列出返回类型、数组形状、字典键和对象属性的查询位置。

| 返回表 | 对应能力 |
| --- | --- |
| [Simulation](simulation_api.md#前端调用返回值逐项表) | 创建、配置、几何、诊断 |
| [Spectrum](spectrum_api.md#前端调用返回值逐项表) | 光谱、衍射、S 参数、solveFr、峰值、复根、QNM |
| [Field](field_api.md#前端调用返回值逐项表) | 场、功率、吸收、源、投影 |
| [Materials](materials_api.md#前端调用返回值逐项表) | 张量查询、材料注册和目录 |
| [Modes](modes_api.md#前端调用返回值逐项表) | 模态、能带、映射、S/G 运算 |
| [PWEM](pwem_api.md#前端调用返回值逐项表) | 单胞、实频能带、Berry、绘图 |
| [Workflow](workflow_api.md#前端调用返回值逐项表) | PreparedStack、运行时、检查点、磁盘、稀疏矩阵 |
| [Thermal](thermal_api.md#近场热交换) | 热传输系数、光谱核、热流和热导 |

公开模块以上述入口表为准。内部 `_backend` 辅助入口不作为独立的前端 API。
`__version__: str`、`CONFIG_FILE: pathlib.Path` 是常量。`PerfectBoundary.PEC` 和
`PerfectBoundary.PMC` 是理想边界枚举成员，公开属性为 `name: str` 和 `value: int`。
`ModeSolution/MappedModes/MappedFieldSolution/RootResult/PeakMetrics/ResonanceMode/DiskMatrix`
由工厂或求解方法返回，不应直接调用构造器。

| 任务 | 对应章节 |
| --- | --- |
| 构建、测试或打包 | [构建与验证](workflow_api.md#构建与验证) |
| 添加层与图案 | [层设置](simulation_api.md#python-stack-setup)、[几何区域](simulation_api.md#python-geometry-regions) |
| 查询方法默认参数 | [Python 签名索引](simulation_api.md#完整-python-签名索引) |
| 计算光谱与衍射 | [光谱 API](spectrum_api.md#python-spectrum-api) |
| 获取散射矩阵 | [S 参数 API](spectrum_api.md#python-s-parameter-api) |
| 扫描固定纹理的厚度 | [PreparedStack](workflow_api.md#python-prepared-stack-api) |
| 获取场分布 | [场 API](field_api.md#python-field-api) |
| 加入光束或内部源 | [相干激励](field_api.md#coherent-beams-and-impressed-currents)、[源观测](field_api.md#arbitrary-internal-currents-and-source-observables) |
| 检查数值收敛 | [通用收敛扫描](spectrum_api.md#通用收敛扫描) |
| 求复频共振与 QNM | [复频率谐振](spectrum_api.md#复频率谐振) |
| 计算 Bloch 模态与能带 | [Bloch 模态](modes_api.md#asymmetric-fourier-ranges-and-bloch-eigenmodes) |
| 计算无限周期光子晶体实频能带 | [平面波展开 PWE](pwem_api.md) |
| 设置磁盘缓存与计算策略 | [计算策略](workflow_api.md#computation-policies-mirrors-disk-cache-and-sparse-matrices) |

## Supported Boundary

Current material and patterning support:

- Uniform layers support isotropic and anisotropic epsilon/mu tensors.
- 1D and 2D patterned layers support isotropic or anisotropic epsilon/mu
  tensors. Tensor permeability is Fourier-factorized and solved by the full
  periodic tensor eigenproblem when the scalar-mu fast path is not valid.
- Scalar 1D lamellar layers use Li inverse-rule blocks only in the interface
  normal direction.
- Patterned layers use exact cell partitions for direct and factorized blocks
  of axis-aligned tensor rectangles and crosses;
  circles use area-normalized nested rectangles by default, while
  the optional analytic circular-geometry setting retains the scalar disk route.
  Native ellipses, rings, rounded rectangles, capsules and polygons prefer analytic direct convolution while
  their ordered-Li blocks retain the geometry convergence requirement. Other shapes converge
  with the configured rectilinear grid. The selected ordered Li factorization is
  completed before a circular harmonic basis is projected. The inverse of the
  factorized `Qzz` block is used for longitudinal-field elimination.
- Full-height/full-width lamellar gratings retain the directional Li inverse
  rule and uniform multilayers retain their compact analytic propagation path.
- TE, TM, LCP, and RCP spectra at one wavelength/angle share the same prepared
  Li-factorized modal stack. High-contrast arbitrary shapes should still be
  checked by increasing the internal rectilinear cell resolution and harmonic
  order together.
- Sampled 2D layers require enough samples to cover the retained
  order-difference range.
- Curved or oblique anisotropic interfaces are supported as rectilinear convergence
  paths, not as unconditional finite-order strict equivalents. Their metadata
  reports `CurvedOrOblique` and `requires_joint_convergence=true`.
- 原生预计算 Fourier 输入的完整性要求见 [C++ Layer Types](cpp_api.md#layer-types)。

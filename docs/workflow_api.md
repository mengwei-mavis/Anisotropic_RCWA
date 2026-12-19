# sRCWA 计算与工作流 API

本文记录 Python 接口；C++ 类型、签名与示例统一见 [C++ API](cpp_api.md)。

[前端调用返回值逐项表](#前端调用返回值逐项表)：每个公开调用的返回类型、所有字段和嵌套结构。

构建验证、PreparedStack 厚度复用、模块组合、磁盘矩阵、缓存和断点续算。

[API 总索引](rcwa_api_reference.md) · [使用指南](../README.md) · [材料 API](materials_api.md)

除参数另有说明外，长度和波长使用微米（um），角度使用度（deg），时间约定为 `exp(-i omega t)`。片段中的 `sim` 为已配置的 `Simulation`，`np` 为 NumPy；省略建模的片段需接在相应示例之后。

## 目录

- [热交换计算工作流](thermal_api.md#热交换计算工作流)

- [构建与验证](#构建与验证)
- [Python prepared stack API](#python-prepared-stack-api)
- [`sRCWA` 运行时工具](#srcwa-运行时工具)
- [纹理库、任意 profile 与模块近场](#纹理库任意-profile-与模块近场)
- [对称、端口与截断](#对称端口与截断)
- [磁盘矩阵与散射组合](#磁盘矩阵与散射组合)
- [插值与断点恢复](#插值与断点恢复)
- [Computation policies: mirrors, disk cache and sparse matrices](#computation-policies-mirrors-disk-cache-and-sparse-matrices)

## 构建与验证

Windows 源码构建使用本机已有的 CMake 3.20+、支持 C++20 的 MinGW-w64 编译器、Python、Intel oneAPI MKL（含 LAPACKE、CBLAS、`mkl_rt`）和 FFTW3。外部路径与运行库默认设置统一来自根目录 `config.json`。FFTW3 和 Catch2 使用配置中已下载的本地源码；缺失时直接报错，不联网下载。若 MKL 不在当前配置位置，修改 `paths.mklroot` 与 `paths.rcwa_oneapi_mkl_bin`；原有 `$env:MKLROOT` 覆盖仍有效。

Python 包安装命令见 [README](../README.md)。需要开发用的 C++ 构建与回归测试时，从仓库根目录运行：

```powershell
. ./tools/build_wheel.ps1 -EnvironmentOnly
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release --output-on-failure
& $env:RCWA_PYTHON_EXECUTABLE -B -c "import sRCWA; print(sRCWA.CONFIG_FILE); print(sRCWA.loadBackend().__file__)"
```

`release` 预设将编译产物写入 `build/`，Python 解释器从 `config.json` 的 `paths.rcwa_python_executable` 读取（默认 `.venv`，不存在时自动查找）。改用其他构建目录时，通过 `-B` 或预设指定 CMake 输出目录，并相应更新 `paths.rcwa_build` 与 `paths.rcwa_extension`。导入 `sRCWA` 后可用 `CONFIG_FILE` 和 `extDir()` 检查实际配置与后端。仅构建 C++ 核心：

```powershell
cmake -S . -B build-cpp -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DRCWA_ENABLE_PYTHON_BINDINGS=OFF
cmake --build build-cpp --parallel
ctest --test-dir build-cpp --output-on-failure
```

Windows wheel 可执行 `./tools/build_wheel.ps1`。脚本使用当前 Python 环境中已安装的 `build`、`twine`、`scikit-build-core`、`pybind11` 和 `numpy`，通过 `--no-isolation` 构建，不安装或升级依赖。构建工具直接从 `sRCWA/__init__.py` 读取 `__version__`。下游 CMake 集成见 [C++ API](cpp_api.md#c-api)。

| CMake 选项 | 默认值 | 用途 |
| --- | --- | --- |
| `RCWA_ENABLE_PYTHON_BINDINGS` | 顶层 `ON`，子项目 `OFF` | 构建 Python 扩展。 |
| `RCWA_SINGLE_PRECISION` | `OFF` | 使用单精度实数、复数与 FFTW3f；需重新验证数值误差。 |
| `RCWA_ENABLE_IPO` | `ON` | Release 构建启用可用的 IPO/LTO。 |
| `RCWA_BUILD_TESTING` | 顶层 `ON`，子项目 `OFF` | 注册 `rcwaTests` 和 `rcwaKernelTests` 两个原生测试目标。 |
| `RCWA_ENABLE_WARNINGS` | 顶层 `ON`，子项目 `OFF` | 对本项目的库和绑定启用编译器告警，不影响第三方依赖。 |
| `RCWA_CONFIG_FILE` | 根目录 `config.json` | 指定 Python/CMake 共用的完整配置文件；也可使用同名环境变量。 |

扩展加载优先使用 `paths.rcwa_extension`。该项为空时，已安装 wheel 使用包内扩展，
源码安装使用 `paths.rcwa_build` 下的 `python/`。不扫描 `build-*`、不按时间戳挑选其他构建，
指定扩展缺失或进程中已加载不同路径的扩展直接报错。`buildDir()` 在未配置源码构建目录时
报错。`RCWA_BLAS_THREADS` 的无效值直接报错，不静默采用配置默认值。

## Python prepared stack API

`sim.prepareStack(Wavelength=None, Theta=None, Phi=None)` 返回独立的 `PreparedStack`
对象；`None` 使用仿真当前波长或角度。它冻结当前材料在该波长处的取值、横向纹理、
周期、谐波、计算选项、入射角和有限层顺序。该工作流负责准备冻结纹理、
厚度扫描只更新传播相位和 S 级联，不重新计算材料/Fourier
矩阵或求层本征模。普通材料层复用界面；导体孔层需重新求孔面匹配及相接约束。

```python
prepared = sim.prepareStack(Wavelength=.8, Theta=17., Phi=23.)
print(prepared.layer_names, prepared.thicknesses_um)
profiles = [prepared.thicknesses_um, [0.2] * len(prepared.layer_names)]
rows = prepared.spectrumBatch(profiles, ["TE", "TM"], Workers=2)
orders = prepared.diffractionOrders(profiles[1], ["TE", "TM"])
s = prepared.S(profiles[1])
```

| 属性或方法 | 参数与结果 |
| --- | --- |
| `save(Path)` | 原子替换完整冻结归档，失败不覆盖已有文件；父目录须已存在。 |
| `PreparedStack.load(Path)` | 静态方法，跨进程恢复准备状态、层名、偏振及完整相干激励，不求本征模。 |
| `layer_names` | 从上到下的有限层名称，不包含上下半空间。 |
| `thicknesses_um` | 准备时各有限层厚度的副本；修改该 Python 列表不改变对象。 |
| `modal_basis_builds` | 准备阶段未通过同栈纹理复用获得的有限层模态数量；不含上下半空间，也不等于底层 LAPACK 调用数。查询不重做准备。 |
| `spectrum(Thicknesses=None, Polarizations=None)` | 与 `Simulation.spectrum` 相同的结构化数组字段，按请求偏振顺序排列。 |
| `diffractionOrders(Thicknesses=None, Polarizations=None)` | 与已有衍射 API 相同的字段，偏振主序、衍射阶次序。 |
| `S(Thicknesses=None)` | 与 `Simulation.S` 相同的全部四个 S 块复振幅结构化数组。 |
| `spectrumBatch(ThicknessProfiles, Polarizations=None, Workers=1)` | 每个 profile 只级联一次 S，共享给该 profile 的全部请求偏振；结果为 profile 主序、偏振次序。 |
| `texture_names` | 当前纹理池：有限层名称后追加 `Superstrate`、`Substrate`。 |
| `withProfile(Textures, Thicknesses, *, SuperstrateTexture=None, SubstrateTexture=None, Shifts=None)` | 纹理按索引或唯一层名选择；可重排、重复、更换上下均匀外介质，`Shifts` 为各层 `(dx,dy)` 微米位移，不重新求普通纹理本征模。 |
| `withModules(Modules)` | 模块字典含 `Textures/Thicknesses/Repetitions/Shift`；纹理按索引或唯一层名选择，展开错位几何和模态，支持近场、功率与吸收。 |
| `moduleSParameters(Modules)` | 二进制重复各模块并组合，可选 `Shift=(dx,dy)` 平移整个模块（µm）；上下外介质可不同。跨模块/重复单元导体接缝按实际错位展开联合约束求解。 |
| `sParametersComplexThickness(Thicknesses)` | 固定模态分支的复厚度延拓；返回四块复 S 的结构化数组。 |
| `scattering(Thicknesses=None, *, Cutoff=0, TopIn=None, BottomIn=None, TopOut=None, BottomOut=None)` | 四块复数组、外端口索引和内部保留模态数；0 不作内部截断。 |
| `fieldGrid(Thicknesses=None, *, Plane, Bounds, Points, fixed_um, Components='E', Polarization=None, Workers=1)` | 复用模态及 Fourier 块，`values` 为 `(components,v,u)`。默认保留复 s/p、入射方向和级次；显式 Polarization 仅替换 s/p。四个采样关键字必须提供。 |
| `layerAbsorption(Thicknesses=None, *, Quadrature=(8,8,8), LayerQuadrature=None, Subdivisions=(1,1,1), ReturnDensity=False, MaxRefinements=0, AbsoluteTolerance=1e-8, RelativeTolerance=1e-4)` | 分层通量、体积分、材料损耗、可选三维密度及自动求积加密，格式同 Simulation。 |
| `powerDensity(Position, Thicknesses=None)` | 单个物理坐标点的 `Poynting/electric_loss/magnetic_loss/loss`；z 从有限层堆顶部起算。 |
| `powerFlux(Layer, zOffset=0., Thicknesses=None)` | 有符号 `[forward, backward]`；Layer 为名称、整数索引或 `Superstrate/Substrate`。 |
| `incidentSpectrum(Thicknesses=None)` | 冻结的完整配置激励下的字典，含长度为 1 的 `lambda_um/R0/T0/R/T/A` 数组及 `excitation` 元数据。 |
| `diffractionAmplitudes(Thicknesses=None)` | 各反射/透射级次的 `order/side/k/E/H/Jones/propagating/theta_deg/phi_deg/efficiency` 字典列表，格式同 Simulation。 |
| `diffractionJones(Thicknesses=None, FromBottom=False, IncidentOrder=(0,0))` | Reuses the prepared modal stack; FromBottom=None returns both incidence ports with one cascade. False/True selects one port. |
| `diffractionMueller(Thicknesses=None, FromBottom=False, IncidentOrder=(0,0))` | 逐衍射级次返回功率归一化的 4×4 Mueller 矩阵，Stokes 顺序为 I、Q、U、V。 |
| `directionalThermalChannels(Thicknesses=None, Polarizations=None)` | 顶部零级热通道结构化数组；默认 TE/TM，可选 TE/TM/LCP/RCP，与配置激励无关。 |
| `observables(Thicknesses=None, Polarizations=None)` | 返回 `(incident_spectrum, thermal)`，共享一次 S 级联；Polarizations 只选择热通道。 |
| `observablesBatch(ThicknessProfiles, Polarizations=None, Workers=1)` | 每个 profile 只级联一次 S；光谱数组每个 profile 一项，热通道按 profile 主序、偏振次序排列。 |

### PreparedStack 输入/输出类型

设有限层数为 `L`、冻结谐波数为 `N`、profile 数为 `B`。所有厚度输入均为
`float`（单位 `um`）的一维序列；长度必须等于 `L`，每项有限且非负，零厚度合法。

| 成员/方法 | 输入类型 | 返回类型与形状 |
| --- | --- | --- |
| `layer_names` | 无 | `list[str]`，长度 `L`，从上到下排列。 |
| `thicknesses_um` | 无 | 独立的 `list[float]`，长度 `L`；修改它不会改变对象。 |
| `spectrum(Thicknesses, Polarizations)` | `Thicknesses: 1-D float[L]`；偏振字符串或字符串序列 | 与 `Simulation.spectrum` 相同的结构化数组，单 profile shape `(P,)`。 |
| `spectrumBatch(ThicknessProfiles, Polarizations=None, Workers=1)` | `Sequence[Sequence[float]]` 或 `float[B,L]`；空 profile 合法 | 结构化数组 shape `(B*P,)`，profile 主序、偏振次序；没有 profile 编号字段。 |
| `diffractionOrders` | 单个厚度向量和偏振序列 | 结构化数组 shape `(P*N,)`，偏振主序、级次次序。 |
| `S` | 单个厚度向量或 `None` | S 参数结构化数组；完整端口时长度为 `16*N*N`。 |
| `fieldGrid` | `Plane/Bounds/Points/fixed_um` 四个关键字必须提供，厚度向量可省略 | `dict`；`values` shape `(C,V,U)`，完整字段见[冻结栈场网格字段](#冻结栈场网格字段)，结构元数据与 Simulation 版本不同。 |
| `layerAbsorption` | `Quadrature/Subdivisions` 为整数元组或每层配置字典 | `list[dict]`，长度为 profile 的有限层数；可选 `loss_density[nz,ny,nx]`。 |
| `observablesBatch` | `float[B,L]` 与偏振序列 | `(incident_spectrum, thermal)`；前者每个 profile 一项，后者 shape `(B*P,)`。 |

`withProfile`/`withModules` 返回新的 `PreparedStack`，输入纹理索引为整数或唯一层名，
`Shifts` 为 `(dx,dy)` 微米二元组列表；原对象的厚度、激励和缓存不被修改。`save`
返回 `None`，`load` 返回新的 `PreparedStack`；归档损坏、版本不兼容或长度不匹配时
抛出异常而不会静默重新求解。

归档用法：

```python
prepared.save("stack.rcwa")
# 可在另一个进程中运行，无需原 Simulation 或材料回调。
from sRCWA import PreparedStack
restored = PreparedStack.load("stack.rcwa")
rows = restored.incidentSpectrum()
```

归档保存冻结 ε/μ、材料名称、原生层几何、Fourier/Li 场恢复算子、紧凑或稠密模态基、
传播状态、镜像端口和理想导体孔道耦合。加载后重新构造界面级联计划，不重求材料色散、
Fourier 算子或本征模；可继续改厚度、重组纹理/外端口、求场、功率及吸收。
`modal_basis_builds` 保留原准备阶段的历史计数，不表示加载时有该次数的本征求解。
波长仍冻结，归档不会恢复原色散回调以便改变频率；原本不支持的场/材料采样组合仍不支持。

格式含版本、数值精度、字节序、索引宽度、载荷长度及校验和；不兼容、截断或损坏文件抛异常，
不会静默重新计算。要求这些格式属性兼容，不是外部软件文件互换格式。流式写入避免复制整套
稠密数据；临时文件完整写入后再原子发布。缓存路径、磁盘临时目录和统计计数是进程资源，
加载时重置；级联预算和块大小保留，临时目录回到系统默认。Python 归档另保存层名、偏振标签、
复 s/p、方向和级次；不使用 pickle 执行对象构造。加载要求归档包含本接口保存的元数据；
跨语言回读方式见 [C++ 厚度复用](cpp_api.md#c-厚度复用)。
当前写入格式为版本 2，额外保存采样网格的局部原点；仍可读取版本 1，缺少的原点默认为零。

`Thicknesses` 是按 `layer_names` 排列的完整一维厚度向量，单位微米；长度必须匹配，
每项必须有限且非负。零厚度合法。`None` 使用准备时的厚度。`ThicknessProfiles`
是这些向量的序列或二维 NumPy 数组；空序列返回空结果。批量结果没有新增 profile
编号字段，调用者需保留输入顺序，例如两个偏振时 `rows['R'].reshape(-1, 2)`。

`spectrum/spectrumBatch/diffractionOrders` 仍从上方零阶入射，支持
`TE/TM/Both/LCP/RCP`；`None` 使用准备时的偏振标签。完整激励接口
`incidentSpectrum/diffractionAmplitudes/observables/observablesBatch`
以及场、功率、吸收接口保留准备时的复 s/p、非零入射阶和底部入射。
`fieldGrid(Polarization='TE')` 仅替换 s/p，保留方向和级次。

准备后的 `spectrum/spectrumBatch` 在普通层级联时只计算零阶 s/p 入射列及有功率贡献的外部输出，
内部连接仍保留全部倏逝模；有损衬底使用实际功率权重选择输出。全均匀堆栈只级联被请求的独立谐波。
镜像扇区和理想导体继续使用各自的求解路径；遇到异常大系数时使用完整 S 及既有直接振幅求解。
该优化自动生效，完整 S、任意入射和热通道接口保留各自所需的通道。
`withProfile/withModules` 继续继承配置激励。

```python
# 一层示例，非零入射级次须在基组内，且具有非零入射功率。
sim.setExcitationPlanewave((17, 23), sAmplitude=.8+.2j,
                          pAmplitude=.3j, FromBottom=True, Order=(-1, 0))
prepared = sim.prepareStack(Wavelength=1.13)
spectrum = prepared.incidentSpectrum([.19])
amplitudes = prepared.diffractionAmplitudes([.19])
spectrum, thermal = prepared.observables([.19], ['TE', 'TM', 'LCP', 'RCP'])
batch_spectrum, batch_thermal = prepared.observablesBatch(
    [[.11], [.19], [.27]], ['TE', 'TM'], Workers=2)
```

光谱效率按实际入射功率归一化；`R0/T0` 始终是出射 `(0,0)` 级次。
Jones 是本次激励的两个复振幅分量，不是完整的 2×2 Jones 矩阵。
热通道使用顶部零级通道的完整功率归一化 S 行/列亏损；不随上述底部/非零级配置激励改变。
材料被动性基于冻结材料检查一次，结果在线程间共享；有源材料仍可进行普通散射计算，
但热通道及联合接口会报错。
热通道不包含内部热源、局部温度或多温度辐射求解。

`Workers=0` 自动选择外层线程数，正整数指定上限，负数报错。对象支持并发读取，求解时释放 GIL。
原 Simulation 修改或销毁不影响快照。波长、角度、材料、纹理、基组变化须重新准备；
已有纹理的重排可用 `withProfile/withModules`。

支持普通均匀/周期/张量层、有限介电常数金属和理想 PEC/PMC 矩形孔、狭缝、实心板。
导体共享孔模与横向重叠矩阵；改厚度或重排时重新求孔面匹配和相接层 Fourier 约束。
跨模块导体接缝需要展开，不能保证二进制重复的对数复杂度。普通层保留原有二进制级联。
新 profile 复制已解模态并解新界面；近场调用重新求激励振幅及必要的局部恢复算子。
病态 S 触发已有连续条件回退时，仍需更新内部传播数据，不能保证通常的加速。

导体支持 `sParametersComplexThickness` 的固定频率复厚度延拓，用于厚度共振分析，
不等同于复频率求解；物理场及功率仍要求实数非负厚度。指数超出可表示范围时明确报错。
导体的 `scattering` 要求 `Cutoff=0`，外端口选取可用；retained 是参考 Fourier 端口数。
恰好孔模截止时方向通量分解无定义，`powerFlux` 报错，净吸收仍可通过 `layerAbsorption` 获取。
非对角张量的 Continuous 局部场/体损耗支持 x/y 层状图案及真正二维分区；二维路径要求固定整体 Li 顺序，圆形模式基组自动使用完整矩形包络恢复场。
通量不依赖局部恢复，仍可计算。
缺少空间几何的 opaque Fourier 层不能求局部损耗。

各方法的参数、端口约定与例子见[纹理库与模块近场](#纹理库任意-profile-与模块近场)。

## 平面表面等离激元

`sRCWA.analysis.surfacePlasmon(metal_epsilon, dielectric_epsilon=1, wavelength_um=1,
ky_normalized=0)` 对应 Reticolo `retguide` 的非磁性平面 TM 表面模。
输入为相对介电常数；Reticolo 的折射率输入需先平方。
该接口复用后端的复平方根延拓分支。原生接口见 [C++ 公共原生扩展](cpp_api.md#公共原生扩展)。

```python
mode = sRCWA.analysis.surfacePlasmon(-10 + .5j, 1, wavelength_um=.8)
print(mode['bound'], mode['beta'], mode['propagation_length_um'])
```

`beta=kx/k0`，`ky_normalized=ky/k0`，满足
`beta**2 + ky_normalized**2 = epsilon_m*epsilon_d/(epsilon_m+epsilon_d)`。
`q_metal/q_dielectric` 是沿界面法向的波数除以 `k0`：金属在 `z<0`，
两侧因子分别为 `exp(-i*k0*q_metal*z)` 和 `exp(i*k0*q_dielectric*z)`。
`beta` 取主平方根，q 使用已有模态延拓分支。

`boundary_residual` 检查 TM 界面连续性，`bound` 同时要求两侧场向外衰减。
普通介质组合也能产生代数根，须先检查 `bound`；本接口不求有限厚度薄膜模。
`propagation_length_um`、`metal_penetration_um`、`dielectric_penetration_um`
均为强度的 1/e 长度，零衰减返回无穷大；`attenuation_db_per_mm` 使用衰减率绝对值。
有增益时这些长度只表示变化尺度。零介电常数、表面共振奇点和传播截止会报错。
`poynting/lorentz_integral` 沿用 `retguide` 的界面磁场归一化及积分约定，
非束缚根返回 NaN；不能当作任意激励下的绝对 SI 功率。

函数始终返回一个包含以下全部字段的 `dict`；各字段的标量类型如下：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `beta` | `complex` | 归一化面内传播常数 `kx/k0`。 |
| `q_metal`、`q_dielectric` | `complex` | 两侧归一化法向波数，分别对应金属和介质的出射分支。 |
| `boundary_residual` | `float` | TM 界面边界条件残差。 |
| `bound` | `bool` | 两侧是否满足向外衰减的束缚条件。 |
| `propagation_length_um` | `float` | 沿传播方向的强度 `1/e` 长度（µm）。 |
| `metal_penetration_um`、`dielectric_penetration_um` | `float` | 两侧法向强度 `1/e` 穿透深度（µm）。 |
| `attenuation_db_per_mm` | `float` | 沿传播方向的衰减率，单位 dB/mm。 |
| `poynting` | `float` | 归一化界面 Poynting 指标。 |
| `lorentz_integral` | `complex` | 归一化 Lorentz 积分指标。 |

## `sRCWA` 运行时工具

这些函数由 `sRCWA.__all__` 导出，主要用于定位扩展和控制示例脚本：

| 签名 | 说明 |
| --- | --- |
| `setupEnv()` | 配置 DLL 搜索目录以及 MKL/OMP 线程环境。导入 `sRCWA` 时已自动调用。 |
| `CONFIG_FILE` | 实际读取的 `config.json` 的绝对路径。 |
| `configPath(name)` | 读取 `paths` 中的小写配置键，对应的大写环境变量优先；JSON 相对路径以配置目录为基准，环境变量相对路径以 Python 工作目录为基准。可选路径为 `null` 时返回 `None`。 |
| `configPaths(name)` | 读取 `search_paths` 中的路径列表，返回绝对路径列表。 |
| `configValue(section, name)` | 读取原始配置值；配置项缺失时报告配置文件和键名。 |
| `buildDir()` | 返回当前选择的 CMake 构建目录 `pathlib.Path`。优先读取 `RCWA_BUILD`。 |
| `extDir()` | 返回包含 `rcwa_cpp` 扩展的目录。`RCWA_EXTENSION` 优先级最高。 |
| `loadBackend()` | 加载并检查编译扩展；扩展过旧或缺少必需方法时抛出 `RuntimeError`。 |
| `timer(label)` | 上下文管理器，退出时打印 `[time] label: ...s`。 |

执行 `python -c "import sRCWA; print(sRCWA.CONFIG_FILE); print(sRCWA.extDir())"`
可检查实际配置文件与扩展目录，适合排查加载了错误构建产物的问题。

## 纹理库、任意 profile 与模块近场

以下接口由公共 C++ 算法实现，Python 负责调用与数据转换。长度单位为微米，z 轴向下。

```python
import numpy as np
import sRCWA

sim = sRCWA.new(Lattice=(1, 1), Orders=(2, 2))
sim.setMaterial('air', 1)
sim.setMaterial('fill', (2 + .03j)**2)
sim.setMaterial('glass', 2.25)
sim.setSubstrate('glass')
sim.addLayer('pattern', .12, 'air')
sim.setRegionRectangle('pattern', 'fill', Center=(0, 0), Angle=0,
                       Halfwidths=(.225, .275))
sim.addLayer('gap', .08, 'air')
sim.setFieldReconstruction('Continuous')
sim.setSymmetry(X=0, Y=0, Automatic=False)
base = sim.prepareStack(Wavelength=.83)

profile = base.withProfile(Textures=['pattern', 'gap', 'pattern'],
                           Thicknesses=[.12, .08, .24],
                           Shifts=[(.13, -.17), (0, 0), (-.21, .11)])
rows = profile.spectrum(Polarizations=['TE', 'TM'])
modules = [dict(Textures=['pattern', 'gap'], Thicknesses=[.12, .08],
                Repetitions=3, Shift=(.13, -.17))]
s = base.moduleSParameters(modules)  # 二进制重复，只求外部 S
expanded = base.withModules(modules)   # 展开各有限层，供内部场使用
field = expanded.fieldGrid(
    Plane='xz', Bounds=((-0.5, 0.5), (.001, .599)), Points=(81, 61),
    fixed_um=.1, Components=['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'],
    Polarization='TE', Workers=1,
)
print(expanded.modal_basis_builds)  # 0：新 profile 没有重新求纹理本征模
```

`Textures` 是**调用该方法的准备对象**中的有限层索引（从 0 开始）或唯一层名。
模块不接受上下半空间纹理；`withProfile` 另允许外介质索引及 `Superstrate/Substrate` 名称。
同名层或与外端口重名时，名字选择报歧义，须用索引。索引随当前 profile 层序变化。
`Shifts=None` 或空序列表示不移动，否则长度须与 `Textures` 一致，每项为有限的 `(dx,dy)` 微米值。
允许重排、重复和空 profile；模块的 `Repetitions` 默认 1，可为 0。
`moduleSParameters` 的复杂度随重复次数按二进制幂增长，不需要上下外部介质相同。
`withModules` 会展开层序并保存对应模态，巨大重复次数只需 S 时应使用前者。

模块可选 `Shift=(dx,dy)`（默认 `(0,0)`，单位 µm），表示沿本地 x/y 正方向整体移动
模块中的所有纹理；各次重复使用**同一位移**，不会逐次累加。厚度与 z 向下约定不变。
例如直接组合两组错位周期单元：

```python
shifted_s = base.moduleSParameters([
    dict(Textures=[0, 1], Thicknesses=[.12, .08], Repetitions=3, Shift=(.13, -.17)),
    dict(Textures=[0, 1], Thicknesses=[.12, .08], Repetitions=2, Shift=(-.21, .11)),
])
```

实现先在共同的上半空间参考端口求模块 S，再按端口平移矩阵的 `D⁻¹ S D`
施加 Fourier 相位，重复并级联后接回实际下半空间。复用冻结纹理，无需重新求本征模；
支持非对称/圆形谐波集、全张量材料和原纹理的镜像加速（相位变换在完整端口上执行）。
`withProfile/withModules` 同时移动物理材料几何、局部采样坐标、Fourier/Li 算子及模态相位，
因此可直接调用场、功率及吸收接口。采样网格保留原单元，不重新采样；普通纹理不重求本征模。
同一次 profile 构造内，相同纹理及相同归一化位移只平移一次；重复层共享只读 Fourier/Li 块，
复用平移后的模态，并按各层厚度独立更新传播。复用表仅在该次调用内存在，不引入全局可变缓存。
有效非零位移会取消原共同镜面对称端口，避免保留错误的奇偶约束。
导体移动时重建解析孔模重叠和孔面约束；跨模块或重复单元的导体接缝会展开并联合匹配，
耗时/存储随展开层数增长。这类组合不保证二进制重复的对数复杂度。
整周期位移视为零；零次重复和空模块跳过，但所有位移仍须有限。
原生模块结构见 [C++ 厚度复用](cpp_api.md#c-厚度复用)。

冻结状态、厚度约束、返回形状与近场支持范围统一见 [Python prepared stack API](#python-prepared-stack-api)。

## 对称、端口与截断

镜像平面的适用条件和统计字段见 [Computation policies](#computation-policies-mirrors-disk-cache-and-sparse-matrices)。

```python
full = profile.scattering()
small = profile.scattering(
    Cutoff=1e-8, TopIn=[0, 3], BottomIn=[2], TopOut=[1, 4], BottomOut=[5],
)
print(small['S11'].shape)  # (2, 2)
print(small['retained_down'], small['retained_up'])
```

`scattering(Thicknesses=None, *, Cutoff=0, TopIn=None, BottomIn=None,
TopOut=None, BottomOut=None)` 返回复数 NumPy `S11/S12/S21/S22`、四组实际端口索引、
每层上下行保留模态数和阈值。约定为：

返回字典的全部键和类型为：`S11`、`S12`、`S21`、`S22`（`numpy.complex128`，
shape 分别为 `(len(top_out),len(top_in))`、`(len(top_out),len(bottom_in))`、
`(len(bottom_out),len(top_in))`、`(len(bottom_out),len(bottom_in))`）；
`top_in`、`bottom_in`、`top_out`、`bottom_out`（`list[int]`，完整端口索引）；
`retained_down`、`retained_up`（`list[int]`，每个有限层保留的向下/向上模态数）；
`cutoff`（`float`，内部模态截断阈值）。

```text
[top outgoing   ]   [S11 S12] [top incoming   ]
[bottom outgoing] = [S21 S22] [bottom incoming]
```

四组索引均指完整外部单向模态列（不是 `(m,n)` 阶次对），范围为 `0..2N-1`；
顺序按给定列表保持，不能重复；`None` 表示全选，`[]` 表示空端口。
外端口可用 `layerModes` 的 W 和 `S` 的阶次/偏振字段解释。
外部选择是输出子矩阵；它本身不会避免完整外部 S 的生成。

内部 `0 <= Cutoff < 1` 按每层厚度及正反向衰减分别筛选，0 不截断。
强反射或共振可能放大被删通道的影响；检查更小 Cutoff 与 0 的复振幅、R/T 和近场结果。
不能将阈值当作输出误差上界。

## 磁盘矩阵与散射组合

`sRCWA.workflow.DiskWorkspace(directory=None, *, memory_budget=67108864, block_size=128)`
在指定父目录或系统临时目录下创建独立子目录；预算以字节计且至少 4096，块大小至少 1。
支持上下文管理器，或显式 `close()`；`closed`、`directory` 为只读属性。
下表中的 `/` 表示使用位置参数；这些原生绑定未提供表中语义参数名的关键字调用。

| 方法 | 输入与返回 |
| --- | --- |
| `empty(shape, /)`、`identity(n, /)` | 新建指定二维形状矩阵或单位矩阵，返回 `DiskMatrix`。 |
| `array(values, /)` | 从二维数组或另一 `DiskMatrix` 复制到本工作区。 |
| `block(a, rows, columns, /)` | 复制半开范围子块。 |
| `concatenate(a, b, /)` | 按列拼接两个行数相同的矩阵。 |
| `add(a, b, *, alpha=1, beta=1)` | 返回 `alpha*a + beta*b`。 |
| `matmul(a, b, /)`、`solve(a, rhs, /)` | 矩阵乘法或方阵线性求解，均返回磁盘矩阵。 |
| `scattering(blocks, /)` | 将四个内存 S 块转换为包含 `DiskMatrix` 的字典。 |
| `cascade(upper, lower, /)` | 连接两个磁盘 S 字典，返回新磁盘 S 字典。 |
| `DiskMatrix.read(rows=None, columns=None)` | 读取块到内存 `complex128` 数组。 |
| `DiskMatrix.write(rows, columns, values, /)` | 写入形状与范围一致的二维数组；无返回值。 |

`DiskMatrix` 只能由工作区创建，`shape` 和 `path` 为只读属性。

`DiskMatrix` 的 Python 属性完整为 `shape: tuple[int,int]` 和 `path: pathlib.Path`；
`read(rows=None, columns=None)` 返回独立的 `numpy.complex128[rows,columns]`，
`write(...)` 返回 `None`。`DiskWorkspace` 的只读属性为 `directory: pathlib.Path`
和 `closed: bool`；`empty/array/identity/block/concatenate/add/matmul/solve` 返回
`DiskMatrix`，`scattering`/`cascade` 返回恰好含 `S11,S12,S21,S22` 四个键的字典，
每个值都是 `DiskMatrix`。`close()` 返回 `None`，关闭后所有矩阵访问都会报错。

```python
from sRCWA.workflow import DiskWorkspace

with DiskWorkspace(memory_budget=8*1024**2, block_size=64) as work:
    a = work.array([[2, .1j], [-.1j, 3]])
    b = work.array([[1], [0]])
    x = work.solve(a, b)
    answer = x.read(rows=(0, 2), columns=(0, 1))
```

`empty/array/identity/block/concatenate/add/matmul/solve` 返回工作区内 `DiskMatrix`。
`read(rows=(start,stop), columns=(start,stop))` 和 `write(...)` 的范围右端不包含。
**不指定范围的 `read()` 会将整个矩阵读入内存**。工作区预算覆盖算法内部数组；
调用者输入/读取结果、解释器、BLAS 工作内存及文件缓存不计入。
LU 所需最小 panel 也放不下时会报 `RuntimeError`。

`work.scattering(prepared.scattering())` 导入四块 S；`work.cascade(upper, lower)`
执行磁盘分块 Redheffer。相接的上下行端口必须表示相同模式、顺序、归一化和参考面；
只满足矩阵维度相同并不保证物理上可连接。需要时先显式加入界面基变换。
一次级联共用一次 LU 求解多个 RHS，允许上下行端口数量不同。

工作区只删除自己新建的临时子目录；上下文退出后矩阵失效，不支持并发写入。
该模块没有将 C++ 本征分解移到磁盘；现有 `setCache` 仍是独立的持久模态缓存。

## 插值与断点恢复

以下接口来自 `sRCWA.workflow`：

| 签名 | 返回值与用途 |
| --- | --- |
| `fileHash(path, /)` | 文件内容 SHA-256 十六进制字符串。 |
| `fingerprint()` | 加载的扩展二进制及包内 Python 文件的联合指纹。 |
| `ScanCheckpoint(path, configuration, *, solver_id=None)` | 打开或创建目录式检查点；默认求解器身份来自 `fingerprint()`。 |
| `checkpoint.get(point)`、`checkpoint.put(point, result)` | 读取数组或 `None`；提交不可变结果记录。已有点只校验旧记录后保留旧值，后续 `put` 不比较也不覆盖新提交值。 |
| `checkpoint.run(points, evaluate)` | 按输入顺序迭代 `(point,result)`；仅对未缓存点调用 `evaluate`。 |
| `checkpoint.close()` | 关闭存储；也支持 `with` 管理生命周期。 |

`MaterialProvenance` 是 frozen dataclass，完整字段及类型为
`name: str`、`path: str`（绝对路径）、`sha256: str`（64 位十六进制）、
`citation: str`、`wavelength_unit: str`（`um/nm/m`）、
`valid_range_um: tuple[float,float]`、`extrapolation: str`（`error/clamp`）。
`capture(...)` 返回该对象；`metadata()` 返回包含上述全部 7 个键的普通字典；
`validate(...)`、`install(...)` 返回 `None`。`fileHash`/`fingerprint` 返回 `str`。

`ScanCheckpoint.get(point)` 返回 `numpy.ndarray`（按 `np.save` 恢复，dtype/shape
与 `put` 时相同）或 `None`；`put`、`close` 返回 `None`；`run` 返回生成器，依次
产生 `(point, ndarray)` 二元组。检查点不会返回 Python 对象数组，因为存储始终使用
`allow_pickle=False`。

checkpoint 只读取当前格式和标识，旧标识直接报错，不迁移、不回退。
默认 `fingerprint()` 随代码和二进制变更；配置、格式和求解器身份必须完全一致才能复用。

配置和点键必须可用 JSON 编码，且不能包含 NaN/Infinity。结果必须可用
`np.save(..., allow_pickle=False)` 编码；对象数组不可存储。
材料来源记录的完整签名、单位、校验规则和用例见[材料 API：材料来源记录](materials_api.md#材料来源记录)。

`interpS(x, scattering, points, axis=0, method='cubic',
representation='reciprocal', reference=None)` 默认用于末两维为 `(2,2)` 且 `S12=S21` 的
标量互易端口，用参考透射幅度及其归一化反射量表示。
不同外阻抗应先使用合适的功率端口归一化；透射零点需拆分区间或换表示。
`representation='phase'` 按矩阵元素插值幅值和 unwrap 相位，也支持更大矩阵。
两种表示均不保证采样间的被动性，应加密尖锐共振区间；不允许外插。

`x` 为严格递增实数样本；`axis` 必须满足 `0 <= axis < scattering.ndim-2`，不接受负数。
`points` 只能是标量或一维数组：标量移除样本轴，数组将该轴长度替换为点数，其他轴顺序不变。
`reference` 是互易表示的参考样本索引，`None` 使用 `len(x)//2`；它不是参考散射矩阵。

`method='cubic'` 对齐本机 MATLAB R2024a：均匀网格使用 cubic convolution 与二次端点延拓，
非均匀网格使用 cubic spline。MATLAB R2020b 以前的 cubic 语义不同，可显式用 `pchip`；
也支持 `linear`、`spline`。多维表可沿参数轴逐次插值。

`interpS` 返回 `numpy.complex128` 数组：输入 `scattering` 的前 `axis` 轴及最后两
矩阵轴之外的形状保持不变，`points` 为标量时移除样本轴，为一维数组时将样本轴替换
为 `len(points)`；返回 shape 可写成
`scattering.shape[:axis] + points_shape + scattering.shape[axis+1:]`。函数没有额外
元数据或诊断字段，禁止外插和非有限输入。

```python
from sRCWA.workflow import ScanCheckpoint

configuration = dict(wavelength=.83, lattice=[1, 1], orders=[2, 2],
                     materials={'air': 1, 'fill': [4-.03**2, .12], 'glass': 2.25},
                     rectangle_halfwidths=[.225, .275], incidence=[0, 0],
                     textures=[0, 1, 0], symmetry=[0, 0], polarizations=['TE', 'TM'])
with ScanCheckpoint('thickness_scan.checkpoint', configuration) as checkpoint:
    for height, result in checkpoint.run(
        [.1, .2, .3],
        lambda h: profile.spectrum([h, .08, h], Polarizations=['TE', 'TM']),
    ):
        print(height, result['R'])
```

configuration 必须完整描述物理模型、选项、结果约定及材料 metadata；对象不会自动解析
用户 callback 的闭包。默认还记录本机加载的扩展二进制和 Python 数值模块指纹。
配置/求解器变更会拒绝读取同一个 checkpoint。只有成功返回的数值数组会逐点提交，
再次运行只计算未完成点；结果通过无 pickle 的 NPY blob 与 SHA-256 校验存储。
当前 checkpoint 是 C++ 管理的目录，每条记录原子发布；不支持旧 SQLite 文件。
不要用固定 `solver_id` 绕过正常构建身份校验，除非调用者自行承担版本管理。

## Computation policies: mirrors, disk cache and sparse matrices

```python
S.setSymmetry(X=0.13, Y=-0.09, Automatic=True)
S.setCache(Directory=".rcwa-modal-cache", ReadOnly=False)
S.setSparseProducts(Enabled=True)
info = S.computationInfo()
```

`setSymmetry(X=None, Y=None, Polarization=None, Automatic=True)` replaces the
mirror policy. Coordinates are in micrometers. A reflection must preserve the
harmonic set, transverse Bloch vector, and epsilon/mu Fourier tensors; invalid
requests raise an error. Displaced planes include Fourier translation phases,
and magnetic components use axial-vector parity. Two sectors per mirror (four
for two mirrors) are solved separately. For ordinary material stacks, explicit
mirror sectors now remain separate through interface solves, propagation and
S cascades; the exterior result is transformed back to the original port basis.
Full modes are retained for coherent fields. `computationInfo()` reports
`symmetry_interfaces`, `symmetry_cascades` and `symmetry_max_port`.
When a compact uniform modal block has no reliable inverse (including exact
Rayleigh cutoffs), the stack retains the complete interface path to avoid a
singular parity-to-exterior basis conversion. No artificial loss is added.
Uniform layers retain their compact
4x4 formulation. PEC/PMC aperture geometries are validated but currently use
their existing complete waveguide solver without additional mirror splitting.

`Polarization="TE"` or `"TM"` optionally selects unit incident s or p amplitude.
It does not delete modes. A later `setExcitationPlanewave` may replace these
amplitudes. With no explicit planes, `Automatic=True` retains the existing
automatic y-mirror split and angle reuse. `Automatic=False` disables automatic
optimizations; explicit planes remain active. These conditions follow the
solver's symmetry policy without requiring an internal sector layout.

`setCache(Directory="", ReadOnly=False)` disables disk caching by default.
A nonempty directory enables persistent modal records for ordinary dielectric
layers, including anisotropic and complex-Bloch calculations. Stack solves and
`layerModes` use the cache; another process running the same build can reuse
records. Keys contain complete evaluated operators, wavevectors, wavelength,
precision and execution policy. Thickness is excluded: a hit reuses the modal
basis and recomputes propagation phases and substeps with the ordinary layer
algorithm for the requested thickness. Hash filenames only locate records;
full input bytes must match. Readers check version, dimensions, finite values
and checksums. Invalid records trigger a miss and recomputation. Writers publish
via unique temporary files and atomic replacement. Read-only mode never creates
or repairs files. I/O failures increment `cache_rejected` and preserve the
normal calculation path.

The cache excludes conductor waveguide layers and exterior halfspaces. It stores
thickness-independent eigenvalues and modal bases (including compact uniform
blocks and their inverses), not full S matrices or Python material functions.
Mirror ports are rebuilt by stack preparation after loading. The independent
`modal_cache` module owns key construction, serialization, validation and atomic
file publication; geometry schedules reuse and the layer module owns propagation.
Uniform scalar
**spectrum** calculations retain their Fresnel shortcut and do not populate
modal files. Caches include a source/header/build-configuration fingerprint,
including incremental rebuild changes; they are not external interchange files.
`computationInfo()` returns cumulative `cache_hits`, `cache_misses`,
`cache_writes`, `cache_rejected`, `symmetry_blocks`, and `sparse_products`, plus
active options. Worker copies share counters; execution policies are scoped per
thread and separate simulations have separate counters.

返回值是包含以下全部键的普通 `dict`（计数器和字节数为 Python `int`；路径为
`str`；开关为 `bool`；未设置镜像面时 `mirror_x_um/mirror_y_um` 为 `None`）：

| 键 | 类型 | 含义 |
| --- | --- | --- |
| `cache_hits`, `cache_misses`, `cache_writes`, `cache_rejected` | `int` | 模态缓存命中、未命中、写入和被拒绝次数。 |
| `sparse_products` | `int` | 实际使用稀疏乘法的累计次数。 |
| `symmetry_blocks`, `symmetry_interfaces`, `symmetry_cascades`, `symmetry_max_port` | `int` | 对称分块、接口分解、级联和最大端口统计。 |
| `cache_directory`, `scattering_workspace_directory`, `field_workspace_directory` | `str` | 持久模态缓存目录、散射临时工作目录和场求解临时工作目录；未设置时为空字符串。 |
| `cache_read_only`, `sparse_products_enabled`, `automatic_symmetry` | `bool` | 缓存只读、稀疏乘法和自动对称选项。 |
| `mirror_x_um`, `mirror_y_um` | `float \| None` | 显式镜像平面坐标（µm），未启用对应方向时为 `None`。 |
| `scattering_workspace_budget_bytes`, `scattering_workspace_block_size` | `int` | 散射工作区预算（字节）和分块大小。 |
| `disk_cascades`, `disk_cascade_bypasses` | `int` | 使用磁盘级联及因不适用而绕过磁盘级联的次数。 |
| `field_workspace_budget_bytes`, `field_workspace_block_size` | `int` | 场求解工作区预算（字节）和分块大小。 |
| `disk_field_solves`, `disk_field_bypasses` | `int` | 使用磁盘场工作区及绕过次数。 |
| `peak_workspace_bytes` | `int` | 工作区累计峰值字节数。 |
| `matrix_budget_bytes`, `matrix_live_bytes`, `matrix_peak_bytes`, `matrix_rejected_allocations` | `int` | 矩阵内存预算、当前占用、峰值占用和被预算拒绝的分配次数。 |

`setScatteringMemory(BudgetBytes=0, Directory="", BlockSize=128)` enables automatic
spill for ordinary Redheffer cascade workspaces, including prepared, mirror-sector
and selected-port paths. Zero keeps the resident path; a positive budget must be
at least 4096 bytes, and BlockSize must be positive. The conservative temporary
estimate is `16 * max_port_extent**2 * sizeof(Complex)`. Above the threshold,
inputs are written to a private DiskWorkspace and blocked products/LU run there;
output blocks are read back. The workspace is removed on success or exception.
Directory must already exist; an empty string uses the system temporary directory.
An insufficient one-column LU-panel budget raises an error rather than silently
allocating a large resident workspace. Disk I/O failures also propagate.

This is **per-worker temporary cascade memory**, not a process RSS ceiling. Modes,
input/output matrices, interface solves, eigensolvers and field-amplitude solves
remain resident. Uniform scalar/local 2x2 shortcuts remain local. Rank-aware
redundant-constraint cascades (including conductor/module paths) retain their
resident solver, since blocked LU cannot substitute for the consistency solve.
`computationInfo()` reports `disk_cascades`, `disk_cascade_bypasses`,
`scattering_workspace_budget_bytes`, `scattering_workspace_directory` and
`scattering_workspace_block_size`. Counters are cumulative and shared by workers.
Enable this for memory pressure; disk operations can be considerably slower.

```python
sim.setScatteringMemory(BudgetBytes=64 * 1024**2, BlockSize=128)
prepared = sim.prepareStack()  # captures the policy
s = prepared.S()
print(sim.computationInfo()["disk_cascades"])
```

`setSparseProducts` is opt-in. Eligible modal matrix products with at most 1/8
exact nonzeros use MKL CSR multiplication; other products retain BLAS. No small
nonzero coefficient is discarded. Conversion costs can outweigh the savings;
benchmark the actual geometry. General 2D Fourier convolutions are dense and
do not gain a universal sparse speedup.

The separate immutable CSR utility supports general complex matrices:

```python
import numpy as np
from sRCWA.workflow import SparseMatrix

dense_array = np.diag(np.arange(1., 33.)).astype(complex)
RHS = np.ones((32, 2), dtype=complex)
A = SparseMatrix.fromDense(dense_array)
# Or: SparseMatrix(Rows, Columns, RowPointers, ColumnIndices, Values)
# CSR indices: zero-based, sorted and unique within each row.
product = A.multiply(RHS)  # RHS is two-dimensional
solution = A.solve(RHS)   # PARDISO with backward-residual validation
values, vectors = A.eigenpairs(
    Shift=8.2+0.3j, Count=4, Subspace=24,
    Tolerance=1e-10, MaxIterations=100)
```

`toDense()`, `shape`, and `nnz` expose contents and dimensions. `eigenpairs` uses
a reused PARDISO shift factorization, block inverse iteration, double
reorthogonalization, and Rayleigh-Ritz projection. It returns converged Ritz
pairs near the shift, ordered by distance, satisfying
`||A v - lambda v||2 <= Tolerance * (||A||inf + |lambda|) * ||v||2`.
For highly nonnormal matrices this backward-error criterion does not guarantee
small eigenvalue forward error or certify that all closer eigenvalues were
found. Increase `Subspace` for clusters. Rank loss, an unusable shift, and
nonconvergence raise errors. Partial Ritz vectors **never replace the complete
basis** in the RCWA scattering solve.

These restrictions are part of the public contract: unsupported configurations
raise explicit errors instead of silently using an incorrect factorization.

## 前端调用返回值逐项表

下表逐项列出 PreparedStack、运行时、存储和稀疏矩阵调用。W 为波长数，N 为谐波数，P 为偏振数，B 为 profile 数，L 为有限层数。跨能力结果链接指向完整逐字段表，不使用“主要字段”等省略列表。

| 调用 | 返回类型 | 完整字段 / 元素 |
| --- | --- | --- |
| `Simulation.prepareStack(...)` | `PreparedStack` | [冻结栈对象字段](#冻结栈对象字段) |
| `PreparedStack.load(...)` | `PreparedStack` | 冻结栈对象字段 |
| `PreparedStack.save(...)` | `None` | 归档保存，无字段 |
| `PreparedStack.withProfile(...)` | `PreparedStack` | 新对象，字段见冻结栈对象字段 |
| `PreparedStack.withModules(...)` | `PreparedStack` | 展开模块后的新对象 |
| `PreparedStack.spectrum(...)` | `ndarray[P]（结构化）` | [总光谱字段](spectrum_api.md#总光谱字段) |
| `PreparedStack.spectrumBatch(...)` | `ndarray[B*P]（结构化）` | 总光谱字段；profile 主序 |
| `PreparedStack.diffractionOrders(...)` | `ndarray[P*N]（结构化）` | [衍射功率字段](spectrum_api.md#衍射功率字段) |
| `PreparedStack.S(...)` | `ndarray[16*N*N]（结构化）` | [S 参数字段](spectrum_api.md#s-参数字段) |
| `PreparedStack.moduleSParameters(...)` | `ndarray[16*N*N]（结构化）` | [S 参数字段](spectrum_api.md#s-参数字段) |
| `PreparedStack.sParametersComplexThickness(...)` | `ndarray[16*N*N]（结构化）` | [S 参数字段](spectrum_api.md#s-参数字段) |
| `PreparedStack.scattering(...)` | `dict` | [冻结栈散射字段](#冻结栈散射字段) |
| `PreparedStack.fieldGrid(...)` | `dict` | [冻结栈场网格字段](#冻结栈场网格字段) |
| `PreparedStack.layerAbsorption(...)` | `list[dict]，L 项` | [层吸收完整字段](field_api.md#层吸收完整字段) |
| `PreparedStack.powerDensity(...)` | `dict` | [单点功率密度字段](field_api.md#单点功率密度字段) |
| `PreparedStack.powerFlux(...)` | `float64[2]` | forward/backward 有符号通量 |
| `PreparedStack.incidentSpectrum(...)` | `dict` | [配置激励光谱字段](spectrum_api.md#配置激励光谱字段)，W=1 |
| `PreparedStack.diffractionAmplitudes(...)` | `list[dict]，2N 项` | [物理振幅字段](field_api.md#物理振幅字段) |
| `PreparedStack.diffractionJones(...)` | `list[dict]，2N 项（FromBottom=None 时为 4N）` | [衍射 Jones 字段](field_api.md#衍射-jones-字段) |
| `PreparedStack.diffractionMueller(...)` | `list[dict]`，单侧 2N 项，双侧 4N 项 | 与 [Simulation 的 Mueller 输出](simulation_api.md) 使用相同约定。 |
| `PreparedStack.directionalThermalChannels(...)` | `ndarray[P]（结构化）` | [热通道字段](spectrum_api.md#热通道字段) |
| `PreparedStack.observables(...)` | `tuple[dict,ndarray]` | [联合观测元素](#联合观测元素) |
| `PreparedStack.observablesBatch(...)` | `tuple[dict,ndarray]` | 联合观测元素，profile 主序 |
| `surfacePlasmon(...)` | `dict` | [表面等离激元完整字段](#表面等离激元完整字段) |
| `setupEnv(...)` | `None` | 设置环境；无字段 |
| `configPath(...)` | `pathlib.Path 或 None` | 配置路径或空配置 |
| `configPaths(...)` | `list[pathlib.Path]` | 路径列表 |
| `configValue(...)` | `JSON 值` | str/int/float/bool/None/list/dict；键及嵌套内容由配置文件决定，无固定输出字段 |
| `buildDir(...)` | `pathlib.Path` | 构建目录 |
| `extDir(...)` | `pathlib.Path` | 扩展目录 |
| `loadBackend(...)` | `types.ModuleType` | 已加载 rcwa_cpp 模块；无数值结果字段 |
| `timer(...)` | `contextlib.AbstractContextManager[None]` | with timer(...) as value 中 value 为 None，退出打印用时 |
| `fileHash(...)` | `str` | 64 字符 SHA-256 十六进制摘要 |
| `fingerprint(...)` | `str` | 求解器/前端联合指纹 |
| `MaterialProvenance(...)` | `MaterialProvenance` | [材料来源字段](#材料来源字段) |
| `MaterialProvenance.capture(...)` | `MaterialProvenance` | 材料来源字段 |
| `MaterialProvenance.metadata(...)` | `dict` | 材料来源字段，以字典键形式返回 |
| `MaterialProvenance.validate(...)` | `None` | 验证；失败抛异常 |
| `MaterialProvenance.install(...)` | `None` | 注册材料；无字段 |
| `ScanCheckpoint(...)` | `ScanCheckpoint` | 公开 configuration:str，标准化 JSON；无求解结果 |
| `ScanCheckpoint.get(...)` | `ndarray 或 None` | 命中时保留 put 的 shape/dtype/全部结构字段，否则 None |
| `ScanCheckpoint.put(...)` | `None` | 写入记录；无字段 |
| `ScanCheckpoint.close(...)` | `None` | 关闭；无字段 |
| `ScanCheckpoint.run(...)` | `generator[tuple[object,ndarray],None,None]` | 每步 [0] 输入 point；[1] evaluate 的完整数组，shape/dtype/字段由 evaluate 决定 |
| `interpS(...)` | `complex128 数组` | 输出 shape=scattering.shape[:axis]+points_shape+scattering.shape[axis+1:]；无字典字段 |
| `DiskWorkspace(...)` | `DiskWorkspace` | [磁盘工作区字段](#磁盘工作区字段) |
| `DiskWorkspace.close(...)` | `None` | 关闭；无字段 |
| `DiskWorkspace.empty(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.identity(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.array(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.block(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.concatenate(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.add(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.matmul(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.solve(...)` | `DiskMatrix` | [磁盘矩阵字段](#磁盘矩阵字段) |
| `DiskWorkspace.scattering(...)` | `dict[str,DiskMatrix]` | [磁盘散射字段](#磁盘散射字段) |
| `DiskWorkspace.cascade(...)` | `dict[str,DiskMatrix]` | 磁盘散射字段 |
| `DiskMatrix.read(...)` | `complex128[rows,columns]` | 指定半开区间子块；省略返回全矩阵 |
| `DiskMatrix.write(...)` | `None` | 写入子块；无字段 |
| `SparseMatrix(...)` | `SparseMatrix` | [稀疏矩阵字段](#稀疏矩阵字段) |
| `SparseMatrix.fromDense(...)` | `SparseMatrix` | 稀疏矩阵字段 |
| `SparseMatrix.toDense(...)` | `complex128[R,C]` | 完整矩阵 |
| `SparseMatrix.multiply(...)` | `complex128[R,K]` | R×C 矩阵乘 C×K RHS |
| `SparseMatrix.solve(...)` | `complex128[R,K]` | R×R 方阵求解 R×K RHS |
| `SparseMatrix.eigenpairs(...)` | `tuple[ndarray,ndarray]` | [0]:complex128[Count] 本征值；[1]:complex128[R,Count] 本征向量列 |

### 冻结栈对象字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `layer_names` | `list[str]` | L 个有限层名称 |
| `thicknesses_um` | `list[float]` | L 个厚度副本 |
| `modal_basis_builds` | `int` | 准备时构造模态数 |
| `texture_names` | `list[str]` | 有限层纹理名及 Superstrate/Substrate |

### 联合观测元素

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `[0]` | `dict` | 配置激励光谱字典，lambda_um/R0/T0/R/T/A 数组长度：单 profile 为 1，批量为 B；excitation 固定四字段详见配置激励光谱字段 |
| `[1]` | `ndarray（结构化）` | 热通道全部字段；单 profile 为 (P,)，批量为 (B*P,) |

### 冻结栈散射字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `S11` | `complex128[n3,n1]` | 顶部入射到顶部出射 |
| `S12` | `complex128[n3,n2]` | 底部入射到顶部出射 |
| `S21` | `complex128[n4,n1]` | 顶部入射到底部出射 |
| `S22` | `complex128[n4,n2]` | 底部入射到底部出射 |
| `top_in` | `list[int]` | 选择后实际端口索引 |
| `bottom_in` | `list[int]` | 选择后实际端口索引 |
| `top_out` | `list[int]` | 选择后实际端口索引 |
| `bottom_out` | `list[int]` | 选择后实际端口索引 |
| `retained_down` | `list[int]` | 各有限层保留向下 / 向上模态数 |
| `retained_up` | `list[int]` | 各有限层保留向下 / 向上模态数 |
| `cutoff` | `float` | 截断阈值 |

### 冻结栈场网格字段

PreparedStack.fieldGrid 没有 interfaces_z_um、stack_bounds_z_um、source_representation；layer_names/layer_thickness_um 是列表。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `values` | `complex128[C,V,U]` | 分量、v、u 顺序 |
| `u_um` | `float64[U]` | u 轴 µm |
| `v_um` | `float64[V]` | v 轴 µm |
| `layer_index` | `int32[V]` | 每个 v 行所属层；不是 V×U 数组 |
| `z_local_um` | `float64[V]` | 每个 v 行的层内 z |
| `components` | `tuple[str,...]` | C 个分量名；E/H 各代表一个模长分量 |
| `u_axis` | `str` | 物理坐标轴名 x/y/z |
| `v_axis` | `str` | 物理坐标轴名 x/y/z |
| `fixed_axis` | `str` | 物理坐标轴名 x/y/z |
| `fixed_um` | `float` | 固定轴坐标 |
| `plane` | `str` | xy/xz/yz |
| `wavelength_um` | `float` | 波长 µm |
| `polarization` | `str` | 偏振标签或 Coherent |
| `theta_deg` | `float` | 冻结角度 |
| `phi_deg` | `float` | 冻结角度 |
| `harmonics` | `int` | 谐波数 |
| `{u_axis}_um` | `float64[U]` | 与 u_um 共享数组 |
| `{v_axis}_um` | `float64[V]` | 与 v_um 共享数组 |
| `{fixed_axis}_um` | `float` | 固定坐标 |
| `{component}` | `complex128[V,U]` | 每个请求分量 Ex/Ey/Ez/Hx/Hy/Hz/E/H 的动态键 |
| `magnitude` | `float64[V,U]` | 仅单分量请求存在 |
| `layer_names` | `list[str]` | L 个名称 |
| `layer_thickness_um` | `list[float]` | 本次 profile 厚度 |
| `excitation` | `dict` | 普通平面波接口存在 |
| `excitation.sAmplitude` | `complex` | s 振幅 |
| `excitation.pAmplitude` | `complex` | p 振幅 |
| `excitation.FromBottom` | `bool` | 底部入射 |
| `excitation.Order` | `tuple[int,int]` | 入射阶次 |

### 表面等离激元完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `beta` | `complex` | 归一化面内 / 金属法向 / 介质法向波数 |
| `q_metal` | `complex` | 归一化面内 / 金属法向 / 介质法向波数 |
| `q_dielectric` | `complex` | 归一化面内 / 金属法向 / 介质法向波数 |
| `boundary_residual` | `float` | 边界残差 |
| `bound` | `bool` | 是否束缚 |
| `propagation_length_um` | `float` | 传播长度 / 两侧穿透长度 |
| `metal_penetration_um` | `float` | 传播长度 / 两侧穿透长度 |
| `dielectric_penetration_um` | `float` | 传播长度 / 两侧穿透长度 |
| `attenuation_db_per_mm` | `float` | dB/mm |
| `poynting` | `float` | 归一化 Poynting 积分 |
| `lorentz_integral` | `complex` | Lorentz 积分 |

### 材料来源字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `name` | `str` | 名称 / 绝对路径 / 哈希 / 引用 / 波长单位 |
| `path` | `str` | 名称 / 绝对路径 / 哈希 / 引用 / 波长单位 |
| `sha256` | `str` | 名称 / 绝对路径 / 哈希 / 引用 / 波长单位 |
| `citation` | `str` | 名称 / 绝对路径 / 哈希 / 引用 / 波长单位 |
| `wavelength_unit` | `str` | 名称 / 绝对路径 / 哈希 / 引用 / 波长单位 |
| `valid_range_um` | `tuple[float,float]` | 有效波长范围 µm |
| `extrapolation` | `str` | error/clamp |

### 磁盘工作区字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `directory` | `pathlib.Path` | 工作区子目录 |
| `closed` | `bool` | 是否已关闭 |

### 磁盘矩阵字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `shape` | `tuple[int,int]` | 行列数 |
| `path` | `pathlib.Path` | 矩阵文件路径 |

### 磁盘散射字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `S11` | `DiskMatrix` | 各块 shape/path 见磁盘矩阵字段；不返回其他元数据 |
| `S12` | `DiskMatrix` | 各块 shape/path 见磁盘矩阵字段；不返回其他元数据 |
| `S21` | `DiskMatrix` | 各块 shape/path 见磁盘矩阵字段；不返回其他元数据 |
| `S22` | `DiskMatrix` | 各块 shape/path 见磁盘矩阵字段；不返回其他元数据 |

### 稀疏矩阵字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `shape` | `tuple[int,int]` | 行列数 |
| `nnz` | `int` | 非零元数量 |

### 计算诊断完整字段

Simulation.computationInfo() 固定返回下表全部 30 个键。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `cache_hits` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `cache_misses` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `cache_writes` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `cache_rejected` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `sparse_products` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `symmetry_blocks` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `symmetry_interfaces` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `symmetry_cascades` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `symmetry_max_port` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `scattering_workspace_budget_bytes` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `scattering_workspace_block_size` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `disk_cascades` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `disk_cascade_bypasses` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `field_workspace_budget_bytes` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `field_workspace_block_size` | `int` | 场求解磁盘工作区分块大小 |
| `disk_field_solves` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `disk_field_bypasses` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `peak_workspace_bytes` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `matrix_budget_bytes` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `matrix_live_bytes` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `matrix_peak_bytes` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `matrix_rejected_allocations` | `int` | 累计计数 / 字节预算或占用 / 分块大小，详细含义见计算策略 |
| `cache_directory` | `str` | 配置路径字符串 |
| `scattering_workspace_directory` | `str` | 配置路径字符串 |
| `field_workspace_directory` | `str` | 场求解临时工作目录；未设置时为空字符串 |
| `cache_read_only` | `bool` | 当前开关 |
| `sparse_products_enabled` | `bool` | 当前开关 |
| `automatic_symmetry` | `bool` | 当前开关 |
| `mirror_x_um` | `float 或 None` | 显式镜像坐标；未设置时 None |
| `mirror_y_um` | `float 或 None` | 显式镜像坐标；未设置时 None |

## 原生自动微分与磁电耦合

`sRCWA.DifferentiableRCWA` 在 C++ 内进行反向自动微分，支持有限层的完整复数
ε、μ、ξ、ζ 张量。Python 仅传递输入和梯度，不需要 PyTorch/JAX。
使用 `exp(-iωt)`、`h=Z0 H` 以及无量纲本构约定：

```text
[D/ε0]   [ ε   ξ ] [E]
[ c B] = [ ζ   μ ] [h]
```

`constitutive` 的行、列均按 `x,y,z` 电分量后接 `x,y,z` 磁分量排列。
ξ 与 ζ 是独立输入；不会自动施加转置、共轭或互易约束。互易材料满足
`ε.T=ε, μ.T=μ, ξ.T=-ζ`；例如此时间约定下的 Pasteur 手性材料可以取
`ξ=1j*kappa*I, ζ=-1j*kappa*I`。被动性应检查完整本构矩阵的
`(C-C.conj().T)/(2j)` 半正定，而不能仅检查 ε、μ。

```python
import numpy as np
import sRCWA

C = np.eye(6, dtype=complex)
C[:3, :3] *= 2.25
C[:3, 3:] = 0.08j * np.eye(3)   # xi
C[3:, :3] = -0.08j * np.eye(3)  # zeta
result = sRCWA.DifferentiableRCWA(
    [{"constitutive": C, "thickness_um": 0.3}],
    Wavelength=1.55, Lattice=(0.7, 0.7), Orders=(0, 0),
)
print(result.power())
gradient = result.powerGradient("T")
print("dT/d thickness:", gradient["thickness_um"][0])
gC = gradient["layers"][0]["constitutive"][0, 0]
print("dT/d Re(xi_xy):", gC[0, 4].real)
print("dT/d Im(xi_xy):", gC[0, 4].imag)
```

构造签名：

```python
DifferentiableRCWA(Layers, Wavelength, Lattice=(1,1), Orders=(0,0),
                  BlochVector=(0,0), TopIndex=1, BottomIndex=1,
                  LiOrder="YThenX", MinimumDoublings=0)
```

`Layers` 是由上至下的字典列表，各层包含 `constitutive` 和 `thickness_um`。
均匀材料接受 `(6,6)`，周期分区接受 `(Ny,Nx,6,6)`；可指定
`x_boundaries` / `y_boundaries`，分别是长度 `Nx+1` / `Ny+1` 的严格递增数组，
端点固定为 `-0.5,0.5`。默认使用等宽分区。边界是晶格周期的比例，层厚和波长是微米。
`BlochVector` 是固定的 `(kx/k0,ky/k0)`，不是入射角。

算法在每个矩形分区内联合处理 `(D_n,B_n)` 与 `(E_n,h_n)`，采用完整 `2x2`
磁电法向枢轴的有序 Li 分解；`LiOrder` 支持 `YThenX` 和 `XThenY`。
随后联合消去 `Ez,hz`。双精度有限层使用短步 `[13/13]` Padé 近似，
缩放依据 `min(||G||₁, sqrt(||G²||₁ + δ))`，其中 `δ` 是平方乘积的舍入误差上界；
将这一界缩至不超过 4，减少非正规生成矩阵的过度缩放。短步直接求 S 矩阵后反复倍增。
单精度使用范数不超过
0.25 的十二阶 Taylor 展开。不会对有限层进行本征分解，也不会构造整个厚层的传输矩阵。
这不是论文 BCM 四阶边界递推的逐式移植。

Fourier 组装将 Kronecker 求和打包成 BLAS 矩阵收缩，在一个反向节点内完成，
不逐个保存完整乘积和部分和；反向通过两个共轭收缩恢复分区梯度。
固定旋度、波矢和端口算子的精确稀疏乘法在前向和反向都保留稀疏结构；
不会根据设计变量的当前零值删去其导数，也不按数值阈值丢弃小耦合。
双精度将 Padé 的奇偶多项式 `U,V` 与端口基底 `W` 组合，直接求解
`(V W J - U W) X = V W J + U W`，其中 `J=diag(I,-I)`，
从 `X` 的四个块恢复散射矩阵，省去中间传输矩阵及其端口逆变换。
单精度保留逐项累加顺序，避免共振附近的舍入误差放大。
Li 法向变换使用通用的可微主元变换节点，支持任意主元索引和非对称复矩阵，
不保存多个选择、乘积和重组节点；材料单元及边界仍是独立设计变量。
反向矩阵乘法直接使用 BLAS 共轭转置标志并累加到梯度，减少临时数组。
这些优化保持本构、端口和梯度定义不变；收益随谐波数、分区数和机器而变化。

稠密线性求解节点保存不可变 LU 因子，反向用同一因子求解共轭转置系统，
多次或并发反传使用独立右端项工作区；对角系统保留直接除法路径。
空栈的恒等连接和相同外介质之间的固定端口转换不再进入级联图。
这不会跳过零厚度的物理层，其厚度梯度仍参与反传。

| 接口 | 返回及语义 |
| --- | --- |
| `result.S` | `S11,S12,S21,S22` 四个 `(2H,2H)` 复数组副本；前 H 个通道为 s，后 H 个为 p |
| `result.orders` | y 为外循环、x 为内循环的 `(m,n)` 列表，`H=(2NxOrder+1)(2NyOrder+1)` |
| `result.doublings` | 各有限层实际采用的散射倍增次数 |
| `result.power(Incident=None, FromBottom=False)` | 所有传播级次的总 `R,T,A`；`A=1-R-T` |
| `result.powerGradient(Objective="T", Incident=None, FromBottom=False)` | 实目标 `R`、`T` 或 `A` 对所有有限层参数的反向梯度 |
| `result.powerObjective(Incidents, Weights, FromBottom=None)` | 多个入射场景的加权 R/T/A 总目标；返回 `value,powers,gradient`，只执行一次反传 |
| `result.vjp(Cotangents)` | 任意实目标对 S 的余切反传；字典可以省略不需要的 S 块 |

默认入射是零级 s 偏振；指定 `Incident` 时传入长度 `2H` 的复振幅，支持相干偏振和
多传播级次激励。`FromBottom=True` 从底部入射；输入中非零倏逝波和零入射功率会报错。
端口 s/p 电振幅在传播通道对应单位电场，功率计算含每个通道的纵向通量权重。

梯度字典含 `thickness_um`（每层一个实数）和 `layers`（每层一个字典）。
每层 `constitutive` 始终是 `(Ny,Nx,6,6)` 复梯度，`x_boundaries/y_boundaries`
是实梯度，固定外端点的梯度为零。复梯度约定为
`df = Re sum(conj(g) * dC)`，所以 `g.real/g.imag` 分别对应实部/虚部导数。
例如目标 `abs(result.S["S21"][i,j])**2` 的反传种子是仅 `(i,j)` 处非零、
值为 `2*result.S["S21"][i,j]` 的 `S21` 数组。
若一个设计参数同时影响 ξ 与 ζ，必须按链式法则收缩两个块的梯度。
每次反传都使用独立的梯度工作区，同一个结果可以多次反传；构造时保存了输入快照。

### 迭代优化接口的性能路径

如果所有有限层在某一横向轴上都只有一个分区，求解器自动按该轴的守恒谐波拆成独立问题。
例如 `(1,Nx,6,6)` 的一维 x 光栅保留 `Orders=(Mx,My)` 时，拆成 `2*My+1` 个
大小为 `4*(2*Mx+1)` 的 Maxwell 问题；均匀层可与这些光栅混合，两个 Li 顺序均适用。
整栈均匀时进一步拆成独立的 4x4 问题。完整二维图案仍使用耦合路径。

仍返回完整 S 矩阵，跨独立组的元素精确为零；反向只访问种子涉及的组，并将共享材料、
移动分区边界和层厚梯度相加。`doublings` 返回每层各组的最大倍增次数。
相同数值的多个独立分区不会被合并，保留全部分区设计自由度。

对多个偏振/入射条件的实数加权总目标，使用 `powerObjective` 代替逐次反传再相加：

```python
# 在同一波长、Bloch 波矢及结构下，平均零级 s/p 的透射率。
orders = np.asarray(result.orders)
H = len(orders)
center = np.flatnonzero(np.all(orders == 0, axis=1))[0]
incidents = np.zeros((2, 2*H), complex)
incidents[0, center] = 1
incidents[1, H+center] = 1
objective = result.powerObjective(
    Incidents=incidents,
    Weights=[[0, 0.5, 0], [0, 0.5, 0]],  # 每行是 R、T、A 的实权重
)
print(objective["value"], objective["gradient"]["thickness_um"])
```

`Incidents` 形状为 `(K,2H)`，`Weights` 为 `(K,3)`，K 必须为正；可选
`FromBottom` 是 K 个布尔值，默认全为 False。每行是一个独立场景，行内各通道相干，
各场景的目标不相干相加。不同波长、不同 Bloch 波矢或不同结构需要分别构造结果。
`powers` 给出 K 个 R/T/A 字典，`gradient` 的格式与 `powerGradient` 相同。
接口合并的是目标梯度；若需要各场景独立的 Jacobian，仍需分别反传。
全零余切被跳过，但任何非零余切（无论多小）都会保留。

本接口的限制：

- 上下半空间使用各向同性、非磁、正实折射率；有限层支持一般复数磁电耦合。
- 当前求导变量是有限层本构矩阵、层厚和内部矩形分区边界。波长、晶格、Bloch 波矢、
  外介质和谐波阶数固定；色散或光轴旋转参数可在外部对本构梯度应用链式法则。
- 不改变 `Simulation.setMaterial` 的材料契约；普通近场、热辐射、PEC/PMC、模态和
  PWEM 接口尚未接入这个磁电耦合后端。
- 使用现有 CPU/MKL 计算，保存反向图会增加内存，不使用 GPU，也不是 PyTorch 的自动计算图。
  大网格、高阶和优化前需实际测量内存与耗时。
- 精确外端口 Rayleigh 截止、奇异法向本构枢轴或奇异散射线性系统会报错。
  不添加人工损耗或本征梯度展宽。改变 `MinimumDoublings` 可检查纵向传播误差；
  仍需独立检查 Fourier 阶数和几何分区收敛。

原生回归包含手性介质解析旋光、零磁电耦合极限、联合界面连续性、全部 36 个复分量的
实虚梯度、周期分区边界梯度、两侧入射以及厚倏逝层的稳定性。

可运行示例：
`python nonreciprocal_case/examples/run_differentiable_bianisotropic_design.py`。
它用原生 `vjp` 联合优化磁电耦合参数和层厚，先用中心差分验证参数链式梯度，
再执行 100 步优化。图片保存到项目的 `nonreciprocal_case/images/`。

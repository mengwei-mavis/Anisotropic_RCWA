# RCWA C++ / Python 项目说明与使用文档

本项目是一个 C++20 RCWA（Rigorous Coupled-Wave Analysis，严格耦合波分析）求解器，并提供
S4 风格的 Python 绑定、回归测试、示例脚本和绘图工具。它面向周期性光学/光子结构的远场谱和近场平面采样，支持均匀层、1D 光栅层、2D 采样周期层、图案化 2D 层，以及各向异性和色散材料。

“严格耦合波”描述 Maxwell/Fourier-modal 离散路线，不表示任意有限谐波和采样
网格已经等于连续极限。尤其是圆形、曲线或斜边张量界面必须联合检查谐波数与
几何采样收敛，不能无条件宣称有限阶严格对等；完整边界见
`docs/backend_algorithm_audit.md`。

长度单位默认是微米，角度单位默认是度。整个项目只使用一套符号约定：时间因子为
`exp(-i*omega*t)`，入射超层位于 `z < 0`，有限层按添加顺序沿 `+z` 堆叠，周期结构位于
`x/y` 平面；`theta` 从 `+z` 测量，`phi` 从 `+x` 朝 `+y` 测量。材料张量、磁场方向、
场分量和 S 参数都使用这套坐标。论文采用不同坐标时，必须在录入参数时一次性换算，不能在
后端或后处理阶段切换符号约定。完整定义见 `docs/rcwa_api_reference.md`。

入射角必须满足 `-90 < theta < 90`；负 `theta` 是本项目为非互易扫描提供的
便捷表示，等价于正角度配合 `phi + 180 deg`。入射超层必须是无损、各向同性、
正实折射率介质，否则 TE/TM 入射功率没有唯一的远场归一化，求解器会明确拒绝。
有限层和基底仍可使用有损及受支持的各向异性材料。

## 文档入口

| 文档 | 内容 |
| --- | --- |
| `README.md` | 项目说明、环境准备、构建、运行测试、Python 使用流程和常见问题。 |
| `docs/rcwa_api_reference.md` | C++ / Python 公开 API、材料字典、图案接口、谱和场平面返回字段。 |
| `docs/backend_algorithm_audit.md` | 全局符号约定、GitHub RCWA 实现对照、后端审计结论和精度边界。 |
| `docs/anisotropic_rcwa_route.md` | 求解器实现路径、RCWA 算法步骤、源码模块职责和扩展路径。 |
| `tests/rcwaTests.cpp` | 本地解析基准、直接 Berreman 单层/多层交叉路径和完整 C++ 回归测试。 |

## 项目结构

```text
bindings/   pybind11 Python 绑定和内置材料模型
cmake/      MKL、FFTW、Catch2 依赖发现和 FetchContent 配置
docs/       API、图案结构、实现路径与算法文档
examples/   光谱、非互易性、场图和图案图库示例
include/    公开 C++ 头文件
src/        C++ 求解器实现
tests/      Catch2 回归测试
utils/      Python 示例共享工具
```

生成文件不应进入源码包：`build/`、`.venv/`、`__pycache__/`、`images/`、`*.pyd`、`*.dll`、`*.lib`、`*.obj`、`*.exe`。`.gitignore` 已经覆盖这些输出。

本项目当前版本为闭源专有软件，详见 `LICENSE`。MKL、FFTW、Catch2、pybind11
等第三方组件仍分别遵守其自身许可证；项目不复制、链接或内嵌 S4 的 GPL 源码。

## 依赖

系统工具：

```text
Python 3.9+
CMake 3.20+
C++20 compiler
Intel oneAPI MKL
```

Python 包：

```powershell
python -m pip install -r requirements.txt
```

`requirements.txt` 包含：

```text
numpy
matplotlib
pybind11
```

CMake 会优先查找系统 FFTW3 和 Catch2。找不到时会自动下载：

```text
FFTW 3.3.11
Catch2 3.7.1
```

配置时会验证缓存的 FFTW 头文件和库路径；若软件被移动或卸载，失效的
`FFTW3_INCLUDE_DIR`/`FFTW3_LIBRARY` 会被丢弃并重新发现，避免生成指向旧
FreeFEM 等安装目录的导入目标。

Intel oneAPI MKL 是当前唯一的 dense numerical backend。CMake 必须能找到 `mkl_lapacke.h`、`mkl_cblas.h` 和 `mkl_rt`。`Kx/Ky` 与传播相位等严格对角算子使用 O(N) 结构化存储；Fourier 卷积、完整模态本征系统和 S-matrix 保持稠密，不使用会丢失完整模态基的少模 sparse eigensolver。

## Windows 快速开始

按以下步骤配置、构建并验证项目。

1. 创建虚拟环境并安装 Python 包：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -r requirements.txt
```

2. 安装 Intel oneAPI MKL。若 CMake 不能自动找到 MKL，可设置：

```powershell
$env:MKLROOT = "C:\Program Files (x86)\Intel\oneAPI\mkl\latest"
```

3. 配置和构建：

```powershell
cmake --preset release
cmake --build --preset release
```

4. 运行测试：

```powershell
ctest --preset release
```

5. 运行示例：

```powershell
python examples\run_wsm_ag_spectrum.py
python examples\run_wsm_ag_field_maps.py --spectrum-points 120 --x-points 121 --z-points 141
python examples\run_builtin_pattern_gallery.py
```

示例会从 `build/python` 加载 `rcwa_cpp` 扩展，并把生成图像写到 `images/`。

## Linux / macOS 快速开始

安装 Python、CMake、C++20 编译器和 Intel oneAPI MKL 后：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target rcwa_cpp rcwaTests -j
ctest --test-dir build --output-on-failure
python examples/run_wsm_ag_spectrum.py
```

如果系统已有 FFTW3 或 Catch2，CMake 会直接使用；否则会下载到 `build/_deps`。

## Python 使用流程

推荐从 Python 入口使用本项目，流程和 S4 类似：

1. 通过 `import asyrcwa` 加载编译好的 `rcwa_cpp`。
2. 按结构选择 `rcwa.Multilayer()`、`rcwa.Grating(...)` 或
   `rcwa.Metasurface(...)` 顶层接口。
3. 用 `SetMaterial` 或 `SetMaterialModel` 定义材料。
4. 用 `SetSuperstrate`、`SetSubstrate` 定义上下半空间。
5. 用 `AddLayer`、`AddGratingLayer` 和 `SetRegion...` 建立层堆栈。
6. 用 `GetSpectrum`、`GetSpectrumForAngles` 或
   `GetSpectrumForAnglePolarizationPairs` 求远场谱。
7. 非互易热辐射用 `GetDirectionalThermalChannels` 求功率归一化散射矩阵的
   吸收列亏损和发射行亏损；接口保留 TE–TM 相干项，并可通过
   `Polarizations` 显式返回 LCP/RCP，不要把 `A(-theta)` 通用于存在通道转换的结构。
   热接口要求全部局域材料被动，并把堆栈视为同温发射体；普通光谱/S 参数接口仍允许
   主动介质。多温结构必须按各区域涨落源分别求和，不能只用全局 `I-SS†`。
8. 需要近场时再用 `GetFieldPlane` 求 `XY`、`XZ` 或 `YZ` 平面。

最小示例：

```python
import numpy as np

import asyrcwa

rcwa = asyrcwa
sim = rcwa.Metasurface(
    Lattice=(8.3, 8.3),
    Orders=(6, 6),
    LatticeTruncation="Circular",
)

sim.SetMaterial("Air", 1.0 + 0.0j)
sim.SetMaterial("Si", 3.48**2 + 0.0j)
sim.SetSuperstrate("Air")
sim.SetSubstrate("Air")

sim.AddPatternedLayer("Si_nanopore", 2.3, "Si")
sim.SetRegionRectangle(
    "Si_nanopore",
    "Air",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(1.2, 1.2),
)

# 可选：启用原版 S4 风格的高级 Fourier 收敛增强。
sim.SetFourierOptions(
    Formulation="PolBasisNV",  # Default / PolBasisVL / PolBasisJones / Kottke
    LanczosSmoothing=True,
    LanczosPower=1,
    LanczosWidth=1.0,
    Resolution=8,
)

# 可选：使用 Moharam 1995 增强透射矩阵；默认值为 "SMatrix"。
sim.SetStackingAlgorithm("EnhancedTMatrix")

rows = sim.GetSpectrum(np.linspace(16.4, 17.6, 101), ["TE", "TM"], Workers=8)
print(rows[["lambda_um", "pol", "R", "T", "A", "conservation"]])
```

三个顶层接口的构建入口不同，但材料、激励和全部计算方法一致：

| 结构 | 创建 | 主要构建方法 |
| --- | --- | --- |
| 多层膜 | `rcwa.Multilayer()` | `AddLayer` |
| 1D 光栅 | `rcwa.Grating(Lattice=..., Orders=...)` | `AddLayer`、`AddGratingLayer`、自适应光栅层 |
| 2D 超表面 | `rcwa.Metasurface(Lattice=..., Orders=...)` | `AddLayer`、`AddPatternedLayer`、`SetRegion...` |

例如三类结构都使用相同的
`GetSpectrum(...)`、`GetSpectrumForAngles(...)`、`GetSParameters(...)`、
`GetDirectionalThermalChannels(...)` 和 `GetFieldPlane(...)` 调用方式。

均匀各向同性或各向异性多层膜示例：

```python
sim = rcwa.Multilayer()
sim.SetMaterial("Air", 1.0 + 0.0j)
sim.SetMaterial("Film", 2.25 + 0.01j)
sim.SetSuperstrate("Air")
sim.SetSubstrate("Air")
sim.AddLayer("film", 0.5, "Film")
rows = sim.GetSpectrumForAngles(
    np.linspace(0.8, 1.2, 101),
    Angles=(30.0, -30.0),
    Polarizations=("TE", "TM"),
    Workers=4,
)
```

`Multilayer()` 固定使用唯一的零阶通道，并直接进入均匀层的
Berreman/TMM 路径；它不要求也不接受周期、截断或 Fourier 收敛参数。
`New()` 和 `NewMultilayer()` 保留为兼容入口；新代码推荐使用三个按结构命名的
顶层接口。

这些选项默认关闭，因此现有脚本结果不变。`PolBasisVL/NV/Jones` 用于标量
介电常数图案；`Kottke` 可处理标量或张量材料，并按原版 S4 的优先级覆盖
PolBasis。也可以分别调用 `UsePolarizationDecomposition`、
`UseNormalVectorBasis`、`UseJonesVectorBasis`、`UseSubpixelSmoothing`、
`UseLanczosSmoothing` 和 `SetLanczosSmoothingWidth`。当前配置可由
`GetFourierOptions()` 查询。

圆偏振可以直接用 `"LCP"` / `"RCP"`。求解器会在同一个
angle/wavelength stack 中复用 TE/TM 入射通道，并在功率求和前做相干叠加：

```python
rows = sim.GetSpectrum(np.linspace(5.15, 5.50, 151), ["LCP", "RCP"], Workers=20)
```

如果每个角度只需要一个偏振，例如 LCP 只扫 `-10..0`、RCP 只扫 `0..10`，
使用 pair 批量入口可以避免把两个半区拆成多次求解：

```python
angles = np.r_[np.linspace(-10.0, 0.0, 21), np.linspace(0.0, 10.0, 21)]
pols = ["LCP"] * 21 + ["RCP"] * 21
rows = sim.GetSpectrumForAnglePolarizationPairs(
    np.linspace(5.15, 5.50, 151),
    angles,
    pols,
    Phi=90.0,
    Workers=20,
)
```

更多 Python/C++ API、材料参数、图案接口、内置图案结构、谱字段和场图字段统一维护在
`docs/rcwa_api_reference.md`。

## 示例脚本

| 脚本 | 用途 |
| --- | --- |
| `examples/run_wsm_ag_spectrum.py` | WSM/Ag 方孔结构正反角光谱。 |
| `examples/run_wsm_ag_field_maps.py` | 在谱峰附近生成 WSM/Ag 结构场图。 |
| `examples/run_builtin_pattern_gallery.py` | 生成所有内置图案结构图库。 |
| `examples/run_cdte_grating_nonreciprocal_spectrum.py` | 磁化 CdTe 1D 光栅非互易光谱。 |
| `examples/run_ma_2016_one_way_absorber_fig2_fig3.py` | 用专用多层接口复现 Ma 2016 单向吸收器 Fig. 2/3。 |
| `examples/run_song_2018_pcsel_fig1.py` | 复现 Song 2018 PCSEL 的 Fig. 1 反射带图、复频率极点和 Γ 点反射谱。 |
| `examples/run_yan_2023_big_au_fig3.py` | 复现 Yan 2023 Au/BIG/GGG 四种结构的 Faraday 旋转与透射 Fig. 3。 |
| `examples/run_wu_2024_hbn_tamm_fig3.py` | 复现 Wu 2024 hBN Tamm 声子极化激元 Fig. 3 的反射条件、相位和场增强。 |
| `examples/run_shi_2025_ge_hollow_array_inas_ag_fig2.py` | 复现 Shi 2025 Ge 圆孔方阵/InAs/Ag 的 TE 三通道、TM 四通道非互易热辐射 Fig. 2。 |
| `examples/run_au_sio2_si_three_profiles_spectrum.py` | 计算 500 nm 周期 Au/SiO₂/Si 平顶、三角和半椭圆三种结构的 0.3–1.5 μm 光谱。 |
| `examples/run_si_nanopore_graphene_inas_spectrum.py` | Si nanopore / graphene / InAs / Al 结构光谱。 |
| `examples/run_al_graphene_inas_tunable_spectrum.py` | Graphene/InAs 可调参数光谱。 |
| `examples/run_mutlu_2012_hcg_circular_polarizer_spectrum.py` | HCG 圆偏振器的 LCP/RCP 与 Jones 系数示例。 |
| `examples/run_sun_2025_saddle_band_fig3cd_emissivity.py` | Sun 2025 Fig. 3c,d 风格 LCP/RCP 角分辨热发射复现。 |
| `examples/run_li_2024_graphene_inas_ag_all_spectra_fields.py` | Li 2024 graphene/InAs/Ag 光谱和场分布汇总复现。 |

所有示例都优先通过 `asyrcwa` 加载当前构建产物。若你有多个 build 目录，可设置：

```powershell
$env:RCWA_BUILD_DIR = "D:\RCWA-C++-codex\build"
```

## 实现概览

源码级数据流、算法公式、模块职责、缓存策略和扩展建议统一维护在 `docs/anisotropic_rcwa_route.md`。

## 收敛与性能建议

- 先用较小 `Orders` 或 `Harmonics` 做结构检查，再逐步提高阶数做收敛性测试。
- 对尖锐边界、圆角、多边形和高折射率反差结构，可提高 `SetLayerSampleGrid`。
- `GetSpectrum`、`GetSpectrumForAngles` 和
  `GetSpectrumForAnglePolarizationPairs` 支持 `Workers`；MKL 线程默认由
  `asyrcwa` 控制为 1，避免和 Python/NumPy 运行时冲突。
- 多角度批量扫描会复用与波长相关的图案层傅里叶缓存；波长无关的图案层会在 Python 绑定中跨求解复用。
- 圆偏振谱应一次请求 `["LCP", "RCP"]`，或用
  `GetSpectrumForAnglePolarizationPairs` 描述每个角度需要的 handedness；这样同一
  angle/wavelength 的 TE/TM 通道和 S-matrix 不会重复计算。
- `conservation` 应接近 `R + T`。无损结构通常接近 1；有损结构中吸收为 `1 - R - T`。
- 热通道会按 `exp(-iωt)` 约定检查
  `(ε-ε†)/(2i) ⪰ 0` 与 `(μ-μ†)/(2i) ⪰ 0`；逐元素虚部为正并不足以证明
  一般张量被动。

## 常见问题

### `rcwa_cpp` cannot be imported

先构建 Python 扩展：

```powershell
cmake --build build --config Release --target rcwa_cpp
```

如果示例加载了旧扩展，删除旧 build 或设置：

```powershell
$env:RCWA_BUILD_DIR = "D:\RCWA-C++-codex\build"
```

### MKL cannot be found

安装 Intel oneAPI MKL，并检查：

```powershell
$env:MKLROOT = "C:\Program Files (x86)\Intel\oneAPI\mkl\latest"
```

### First CMake configure is slow

这是 FFTW3 或 Catch2 不在系统路径时的正常行为。CMake 会下载并构建到 `build/_deps`，不要提交该目录。

### 2D layer sampling error

采样网格必须覆盖保留谐波的阶差范围。对 `Orders=(Nx, Ny)`，采样下限与 `4 * order + 1` 相关；复杂图案建议用更高网格：

```python
sim.SetLayerSampleGrid("pattern", SampleCountX=161, SampleCountY=161)
```

### Mixed lattice error

同一次 RCWA 求解中的所有 patterned / grating / sampled periodic 层必须共享同一个 `period_x/period_y`。如果结构本身不同周期，需要重新定义超胞或拆成不同仿真。

## 源码包检查清单

轻量源码包保留：

```text
bindings/
cmake/
docs/
examples/
include/
src/
tests/
CMakeLists.txt
CMakePresets.json
README.md
requirements.txt
.gitignore
```

不要包含构建输出、虚拟环境、生成图片、论文 PDF、本地缓存或第三方源码树。

# ASYRCWA

ASYRCWA 是一个与 RETICOLO V9 约定校准的 RCWA 求解器。本文给出从源码构建、
运行第一个光栅算例、选择数值精度和提交前验证的完整路径；公开 Python/C++ 方法的
逐项签名请参阅 [完整接口文档](docs/rcwa_api_reference.md)；Li Fourier 数学约定和
实现入口见 `include/rcwa/fourier.hpp` 与 `include/rcwa/li_factorization.hpp`。

ASYRCWA 是一个面向周期光学结构与各向异性分层介质的高性能 RCWA
（Rigorous Coupled-Wave Analysis，严格耦合波分析）求解器。项目以 C++20
实现数值核心，通过 pybind11 提供 Python 接口，适合光栅、超表面、光子晶体、
磁光非互易结构和热辐射器件的光谱、衍射、散射参数与场分布计算。

## 项目背景

RCWA 将周期介质及电磁场展开到 Fourier 谐波空间，并把 Maxwell 方程转化为
矩阵本征问题。它对规则周期结构非常高效，但有限阶截断下的材料不连续、TM
收敛、各向异性张量耦合和深层结构传播稳定性都需要专门处理。

本项目围绕这些问题实现了：

- 均匀多层介质的 Berreman 4x4/TMM 求解；
- 一维层状光栅和二维周期图案的 RCWA 求解；
- 标量、各向异性和磁光介电常数/磁导率张量；
- Li Fourier 分解：界面法向分量使用逆规则，切向分量使用直接规则；
- 一维 TE/TM 正确分块，以及二维坐标对齐结构的有序 `L_y L_x` 分解；
- 稳定散射矩阵级联，避免厚层、金属和倏逝模导致的传递矩阵数值失稳；
- RETICOLO 矩形谐波阶数、`li=1` 有序 Li 分解和稳定散射矩阵级联；
- 反射、透射、吸收、衍射级次、S 参数、零级复振幅、方向热辐射通道和场平面输出；
- C++ 静态库与 Python `asyrcwa` 接口。

项目采用时间约定 `exp(-i*omega*t + i*k0*k.r)`，长度和波长接口默认使用
微米。Li 分解的公式、适用范围和文献对应关系见
`include/rcwa/fourier.hpp` 与 `include/rcwa/li_factorization.hpp`。Python 与 C++
的完整签名、参数约束、返回字段和高级诊断接口见
[docs/rcwa_api_reference.md](docs/rcwa_api_reference.md)。

### 代码结构

```text
include/rcwa/   C++ 公共接口与内部算法声明
src/rcwa/       C++ 数值核心
bindings/       pybind11 绑定
asyrcwa/        Python 包与运行时加载逻辑
examples/       论文结构复现和完整计算脚本
materials/      材料数据
tests/          C++ 回归与物理基准测试
docs/           Python / C++ API 文档（单一文件）
```

通用数值功能在 C++ 静态库中按职责实现：`fourier` 管理傅里叶卷积，`modes` 管理坐标/模态，
`field` 管理场重构与投影，`excitation` 管理激励与源反馈，`spectrum` 管理光谱与共振分析，
`smatrix` 管理散射矩阵运算与插值，`physics` 管理波传播分支与物理参考解，
`computation` 管理磁盘计算和断点存储；Python 只负责调用、数据编解码和展示。
完整入口见 [公共 C++ 扩展](docs/rcwa_api_reference.md#公共原生扩展)。Python 公开函数统一使用短名，
可直接从 `asyrcwa` 导入。加速条件由结构和算子性质决定，不包含特定算例判断。
全部 24 个 C++ 实现文件的分类、职责边界与调用关系见
[模块与头文件索引](docs/rcwa_api_reference.md#c-头文件索引)。

## 启动方式

### 快速开始（Python）

在仓库根目录执行下面的命令即可构建扩展并运行最小示例：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install -e .
cmake --preset release
cmake --build --preset release --parallel
ctest --preset release --output-on-failure
python examples\run_emlab_1d_grating_spectrum.py
```

脚本默认会显示 Matplotlib 图形。无图形环境下，将示例中的 `show_plot = False`
设为 `False` 即可保存 PNG 而不打开窗口。

### 环境要求

当前仓库主要在 Windows + MinGW-w64 环境验证。需要：

- CMake 3.20 或更高版本；
- 支持 C++20 的编译器，预设使用 MinGW-w64；
- Python 3.11（推荐使用 3.11.9）；
- Intel oneAPI MKL，必须包含 LAPACKE、CBLAS 和 `mkl_rt`；
- FFTW3。未检测到本地 FFTW3 时，CMake 会下载并静态构建 FFTW 3.3.11；
- 首次配置时需要网络，以便在缺少本地依赖时获取 FFTW3 和 Catch2。

如果 MKL 不在默认 oneAPI 目录中，请设置 `MKLROOT`：

```powershell
$env:MKLROOT = "D:\path\to\oneAPI\mkl\latest"
```

### 推荐：构建 C++ 与 Python 后端

在 PowerShell 中执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .

cmake --preset release
cmake --build --preset release --parallel
ctest --preset release
```

构建产物位于 `build/`，Python 扩展位于 `build/python/`。验证 Python 包是否找到
最新后端：

```powershell
python -m asyrcwa
```

`asyrcwa` 会自动注册 oneAPI、MinGW 和扩展目录的 Windows DLL 搜索路径。如果使用
自定义构建目录，可显式指定：

```powershell
$env:RCWA_BUILD_DIR = (Resolve-Path .\build-debug).Path
python -m asyrcwa
```

### 仅构建 C++ 核心

```powershell
cmake -S . -B build-cpp `
  -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DRCWA_ENABLE_PYTHON_BINDINGS=OFF
cmake --build build-cpp --parallel
ctest --test-dir build-cpp --output-on-failure
```

### 构建 Wheel

Wheel 构建使用 `pyproject.toml` 和 CMake，版本号唯一来源是
`asyrcwa/_version.py`。Windows + oneAPI MKL 环境下执行：

```powershell
.\tools\build_wheel.ps1
```

脚本会生成 `dist/asyrcwa-<version>-<python>-<platform>.whl`，并运行
`twine check`。wheel 内包含 `asyrcwa` Python 包和 `rcwa_cpp` 扩展；FFTW 的
构建中间文件不会被打包。打 `v*` 标签或手动触发
`.github/workflows/release.yml` 会先构建测试，再生成并上传 wheel。
发布版本时先更新 `asyrcwa/_version.py`，提交后推送对应标签，例如
`git tag v0.2.0; git push origin v0.2.0`。

下游 CMake 项目可通过 `add_subdirectory` 引入本仓库，并链接目标 `rcwa::rcwa`。
作为子项目时 Python 绑定与测试均默认关闭，不会查找 pybind11、下载 Catch2
或向父项目注册测试；需要时可显式开启对应选项。

### 常用构建选项

| 选项 | 默认值 | 说明 |
| --- | --- | --- |
| `RCWA_ENABLE_PYTHON_BINDINGS` | 顶层 `ON`，子项目 `OFF` | 构建 `rcwa_cpp` Python 扩展 |
| `RCWA_SINGLE_PRECISION` | `OFF` | 使用单精度实数/复数和 FFTW3f |
| `RCWA_ENABLE_IPO` | `ON` | Release 构建启用可用的 IPO/LTO |
| `RCWA_BUILD_TESTING` | 顶层 `ON`，子项目 `OFF` | 构建并注册 C++ 回归测试 |

性能计算建议使用 `Release`，并保留 `RCWA_ENABLE_IPO=ON`。`RCWA_SINGLE_PRECISION=ON`
可降低内存占用，但材料色散、峰值位置和能量守恒的误差容限会明显放宽；发表或与
RETICOLO 对照时应使用默认双精度。批量接口的 `Workers=0` 表示按硬件并发度自动选择，
也可以传入正整数限制外层工作线程数。若 MKL 已启用，避免同时把 MKL/OMP 和外层
`Workers` 都设置为机器满线程数，以免过度订阅。

## 实例

### 简短导入

```python
from asyrcwa import New, wl_grid, root, big_eps

sim = New()
rows = sim.GetSpectrum(wl_grid(0.8, 1.2, 21), "TE")
pole = root(lambda z: z - (2 - 0.01j), 1.9)
epsilon = big_eps(0.7)
```

正反向光谱使用 `solve_fr`、`combine_fr`、`plot_fr`、`summarize_fr`；
材料使用 `tensors`、`tensors_batch`、`eps_ratio`；场投影使用 `proj_field`、`proj_modes`。
也可按模块导入，例如 `from asyrcwa.analysis import root, qfactor`。
完整短名、参数和返回值见 [Python 导入约定](docs/rcwa_api_reference.md#python-导入约定)。
本次统一替换原有长函数名，仓库中的调用已同步迁移；外部脚本也需更新导入和调用名。

### 最小一维光栅光谱

下面的代码计算空气中的硅/空气二元光栅在 0.9-1.1 um 范围内的 TE/TM
反射、透射和吸收：

```python
import numpy as np
import asyrcwa

simulation = asyrcwa.New(
    Lattice=1.0,
    Orders=(3, 0),
)

simulation.SetMaterial("Air", 1.0 + 0.0j)
simulation.SetMaterial("Si", 12.0 + 0.0j)
simulation.SetSuperstrate("Air")
simulation.SetSubstrate("Air")
simulation.AddLayer("grating", 0.35, "Air")
simulation.SetRegionRectangle(
    "grating",
    "Si",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(0.25, 0.5),
)
simulation.SetExcitationPlanewave((0.0, 0.0))

wavelengths_um = np.linspace(0.9, 1.1, 101)
spectrum = simulation.GetSpectrum(
    wavelengths_um,
    ("TE", "TM"),
    Workers=1,
)

for row in spectrum[::25]:
    print(
        row["lambda_um"],
        row["pol"],
        row["R"],
        row["T"],
        row["A"],
        row["conservation"],
    )
```

提高 `Orders` 会增加 Fourier 谐波数量和计算成本。正式计算应对谐波阶数、图案
采样分辨率和可选 Fourier 公式进行联合收敛检查。

### 固定纹理扫描厚度

固定波长、入射角和横向结构时，可按 V10 的 `res1 → res2` 思路准备一次模态与
界面散射矩阵，再反复更新各层传播厚度。接续上面的一层光栅示例：

```python
prepared = simulation.PrepareStack(Wavelength=1.0, Theta=0.0, Phi=0.0)
heights_um = np.linspace(0.05, 0.8, 101)
rows = prepared.GetSpectrumBatch(
    ThicknessProfiles=[[h] for h in heights_um],
    Polarizations=["TE", "TM"],
    Workers=1,
)
reflectance = rows["R"].reshape(len(heights_um), 2)  # 每个厚度依次为 TE、TM
```

每个厚度向量按 `prepared.layer_names` 的顺序提供全部有限层厚度，单位为微米。
准备对象独立于原仿真；改变波长、角度、材料、纹理或谐波需重新准备。已有纹理可用
`WithProfile` 重排、用 `WithModules` 重复并求内部近场；只需重复结构 S 时使用
`GetModuleSParameters` 的二进制重复。支持普通材料层（含有限介电常数金属），
不接受理想导体孔层。接口说明见
[厚度复用 API](docs/rcwa_api_reference.md#python-prepared-stack-api)。二维连续场、对称端口级联、内部截断、
磁盘矩阵、复根/Q、源投影反馈、坐标映射与扫描恢复的用法及适用范围见
[Python 扩展 API](docs/rcwa_api_reference.md#python-扩展-api)。

### 最小场分布调用

场分布会复用仿真中已经设置的激励与几何信息。通常只需给出波长和分量：

```python
simulation.SetExcitationPlanewave(
    (30.0, 0.0),
    sAmplitude=0j,
    pAmplitude=1.0,
)
field = simulation.GetFieldGrid(1.0, "Hy")

x_um = field["x_um"]
z_um = field["z_um"]
hy_magnitude = field["magnitude"]
```

默认截面覆盖一个周期和完整有限层堆，并自动选择采样点数。需要包含半空间或指定
分辨率时，只覆盖对应选项，例如
`GetFieldGrid(1.0, "Hy", Padding=(0.5, 0.2), Points=(241, 301))`。
完整参数和返回键见 [场分布 API](docs/rcwa_api_reference.md#python-field-api)。

### 运行仓库实例

```powershell
# 均匀磁光多层结构
python examples\run_chen_2024_defect_inas_multilayer_fig2.py

# 一维嵌入式 InAs 光栅
python examples\run_zou_2025_embedded_inas_grating_fig3.py

# 二维方孔超表面
python examples\run_huang_2026_wsm_si_square_holes_fig2.py

# 高对比度光栅圆偏振器
python examples\run_mutlu_2012_hcg_circular_polarizer_spectrum.py
```

实例通常会将图像写入 `images/`，部分脚本也会生成数值数据。论文复现脚本包含较密
的波长扫描和较高谐波阶数，运行时间可能明显高于上面的最小示例。

## 未来方向

- 建立覆盖更多公开 RCWA/FEM/FDTD 数据的自动化交叉验证集；
- 完善曲线和斜边界的 normal-vector/Jones/Kottke 收敛模型及适用性诊断；
- 增加 GPU 或批量线性代数后端，优化大谐波二维结构和多波长扫描；
- 支持分布式参数扫描、断点续算和标准化结果缓存；
- 扩充材料数据库、温度依赖模型及实验数据拟合接口；
- 增加伴随梯度、拓扑优化和参数反演工作流；
- 完善 C++/Python API 文档、跨平台 CI、预编译 wheel 和版本化发布流程；
- 继续降低 Fourier 矩阵、本征模和层缓存的峰值内存占用。

## 验证与许可

光谱调用方式和求解路径的适用范围见
[光谱 API](docs/rcwa_api_reference.md#python-spectrum-api)。

提交代码前建议运行：

```powershell
cmake --build --preset release --parallel
ctest --preset release
```

当前 Release 回归包含 Li TE/TM 有效介质极限、有序二维分解、各向异性模式、能量
守恒和独立 S4 基准。项目使用 [MIT License](LICENSE)。

## 贡献与提交检查

提交前请确认工作区没有误删的材料、CSV 或示例，并执行：

```powershell
git status --short
cmake --build --preset release --parallel
ctest --preset release --output-on-failure
```

新增公开接口时，同时更新 `docs/rcwa_api_reference.md`、最小可运行示例和相应回归
测试；涉及 Fourier 或模态排序时，还应在 `include/rcwa/fourier.hpp` 和对应回归测试中记录
数学约定与 RETICOLO 对照依据。

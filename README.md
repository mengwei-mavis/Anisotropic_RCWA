<p align="center">
  <img src="icon.jpg" alt="sRCWA 图标：方孔与单条波形" width="96" height="96">
</p>

# sRCWA

sRCWA 是面向周期光学结构的 C++20 电磁求解器，提供 Python 接口。可计算均匀多层膜、一维光栅和二维超表面的反射、透射、吸收、衍射级次及电磁场。长度和波长默认以微米（µm）计，角度以度计，时间因子为 `exp(-iωt)`，层沿 `+z` 自上而下排列。

## 实现了什么

- **零厚度导电片**支持在多个界面设置均匀标量或 2×2 张量面电导，输出面电流做功、体层吸收和能量残差。[平面波示例](docs/field_api.md#零厚度导电片)包含直接求取石墨烯 Kubo 面电导的方法。
- **科研后处理与联合优化**支持真空截面 Maxwell 应力、周期点偶极角谱与 NA 收光、Purcell 参考功率，以及波长/角度/制造偏差联合目标。[科研计算 API](docs/field_api.md#第二阶段科研计算)。

- **结构与材料：** 均匀层使用 TMM/Berreman，周期图案层使用 RCWA；支持标量及完整 ε/μ 张量、材料色散、三列 NK 数据、矩形/圆形/多边形等二维区域，以及有限层内的 PEC/PMC 导体孔道。
- **求解与输出：** Li Fourier 分解和稳定散射矩阵级联；支持 TE/TM/圆偏振、波长与角度扫描、逐级次效率、S 参数、Jones 振幅、近场、局部功率与分层吸收。
- **近场热辐射：** 多体热交换、热流与热导、两点热场关联、介质内部净热沉积；`ThermalModel` 联立温度相关光学响应、导热和热容，求稳态与瞬态温度。见 [热辐射 API](docs/thermal_api.md)及[热交换计算工作流](docs/thermal_api.md#热交换计算工作流)。
- **高级计算：** 相干光束与内部电/磁流、固定纹理的厚度扫描、Bloch 模态与能带、复频谐振及受限 QNM 归一化、磁盘缓存和部分求解工作区的内存预算。
- **原生自动微分：** `DifferentiableRCWA` 支持完整 ε/μ/ξ/ζ 磁电耦合有限层，通过 C++ 反向传播计算 S 矩阵或 R/T/A 对材料、层厚、矩形分区边界的梯度；使用 CPU/MKL，外介质限于正实各向同性折射率。见[使用方法与限制](docs/workflow_api.md#原生自动微分与磁电耦合)。
- **GDSII 导入：** `readGDS` 检查和展开版图，`Simulation.GDS` 将指定 layer/datatype 原子映射到已有材料层；支持层级、阵列、路径、单位转换和裁剪。需安装可选依赖 `pip install 'sRCWA[gds]'`，详见 [GDSII 导入](docs/simulation_api.md#gdsii-导入)。

## 适用边界

- 模型由上下半空间和沿 `z` 堆叠的有限层组成；横向图案具有一维或二维周期。曲线、斜边界及随 `z` 变化的形状需要检查几何采样或切片、Fourier 阶数和积分精度的**联合收敛**。尖峰场值不能仅凭 R/T/A 收敛判断可靠。
- 常用远场入射功率接口要求入射半空间为均匀、各向同性、无损介质，并要求选定入射级次可传播；透射半空间可以有损。精确 Rayleigh 截止和部分特殊端口组合会明确报错。
- `Continuous` 场重建需要可用的材料几何；没有几何的纯 Fourier 预计算块不能计算局部场或体损耗。二维非对角张量需固定整体 Li 顺序。理想导体孔道限于轴对齐矩形孔或狭缝、各向同性填充；孔内源限于 PEC 切向电流或 PMC 切向磁流，源中心须严格位于开口内。
- QNM 归一化目前限于零 Bloch 波矢、互易且非简并的简单极点；实波长 NK 表不会自动成为复频解析材料。热辐射通道要求被动材料，不等同于多温度或内部热源模型。
- `setScatteringMemory` 等预算只约束指定的临时工作区，并非整个进程的内存上限。大规模二维计算仍需监测模态、本征求解和结果数组的内存。

接口参数见 [API 总索引](docs/rcwa_api_reference.md)。无限周期光子晶体使用
`sRCWA.PWEM`，也可从 `UnitCell2D` 或 `UnitCell3D` 建模后调用 `cell.pwem()`。
PWEM 中 TE 求 Hz、TM 求 Ez，`vector` 求全矢量 H；建模、能带和 Berry 曲率示例见
[PWEM API](docs/pwem_api.md)。

项目布局和测试命令见[开发说明](docs/engineering.md)。

## 示例目录

| 类型 | 脚本 | 默认图片位置 |
| --- | --- | --- |
| 非互易结构 | `nonreciprocal_case/examples/` | `nonreciprocal_case/images/` |
| 各向同性结构 | `isotropic_case/exmaples/` | `isotropic_case/images/` |
| 光子晶体能带 | `pwem_case/example/` | `pwem_case/images/` |

新增示例从脚本位置确定项目根目录。图片写入各案例的 `images/`，CSV、NPZ 和 JSON
写入项目根目录下的 `data/`。在脚本中直接声明完整相对路径，写文件前创建父目录。
仅绘图的示例可以省略数据路径。以下示例适用于上表的两层脚本目录。

```python
from pathlib import Path

root = Path(__file__).resolve().parents[2]
output = root / "pwem_case/images/bands.png"
data_output = root / "data/bands.csv"
output.parent.mkdir(parents=True, exist_ok=True)
data_output.parent.mkdir(parents=True, exist_ok=True)
```

## 安装

Windows 源码安装使用本机已有的 Python、CMake、支持 C++20 的编译器、Intel oneAPI MKL 和 FFTW 源码。配置的 Python 环境需已安装 `pip`、`scikit-build-core`、`pybind11`、`numpy`；在仓库根目录的 PowerShell 中运行：

```powershell
. ./tools/build_wheel.ps1 -EnvironmentOnly
& $env:RCWA_PYTHON_EXECUTABLE -m pip install --no-index --no-build-isolation --no-deps -e .
& $env:RCWA_PYTHON_EXECUTABLE -c "import sRCWA; print(sRCWA.CONFIG_FILE); print(sRCWA.extDir())"
```

以上安装命令只使用当前环境中的本地依赖，通过 CMake 构建 Python 扩展。MKL 不在当前配置目录时，修改根目录 `config.json` 中的 `paths.mklroot` 和 `paths.rcwa_oneapi_mkl_bin`。绘制下方场图还需当前 Python 环境已安装 Matplotlib；C++ 构建、测试和 wheel 打包见[构建与验证](docs/workflow_api.md#构建与验证)。

## 外部配置

项目的外部路径统一维护在根目录 `config.json`，Python、CMake、示例和 wheel 打包脚本共用此文件：

- `paths` 包含 MKL、oneAPI 编译器运行库、MinGW、Python、构建目录、扩展、材料表和 wheel 输出目录。
- `search_paths`：本机 oneAPI / FFTW 搜索目录。当前 FFTW 使用本地源码，因此 `fftw_roots` 为空。扩展只从配置指定的目录加载，不扫描其他构建目录。
- `paths.fetchcontent_source_dir_fftw3` / `paths.fetchcontent_source_dir_catch2`：已下载的本地源码，当前分别为 `build/_deps/fftw3-src` 和 `build/_deps/catch2-src`。依赖缺失时直接报错，不自动下载。
- `runtime`：BLAS 线程数与 MKL 线程层默认值。

配置键使用小写，相对路径以配置文件所在目录为基准。对应的大写环境变量可覆盖 `paths` 设置，例如 `RCWA_EXTENSION` 覆盖 `paths.rcwa_extension`。环境变量中的路径建议填写绝对路径。`RCWA_BLAS_THREADS` 和 `MKL_THREADING_LAYER` 分别覆盖线程数和线程层。

独立本机配置可通过 `$env:RCWA_CONFIG_FILE = "D:/local/rcwa-config.json"` 指定，CMake 也支持 `-DRCWA_CONFIG_FILE=...`。修改配置后重启 Python；构建依赖路径变更后重新配置 CMake，需要清除旧缓存时运行 `cmake --fresh --preset release`（CMake 3.24+）。

Python 中使用 `sRCWA.configPath("rcwa_materials") / "Ag_Johnson.txt"` 获取材料路径，`sRCWA.CONFIG_FILE` 可检查实际配置文件。材料文件名和缓存目录等显式参数仍由调用者指定。

配置读取逻辑位于 `sRCWA/runtime.py`、`cmake/deps.cmake` 和 `tools/build_wheel.ps1` 中。PowerShell 工具或 VS Code 调试需继承配置中的运行库环境时，执行 `. ./tools/build_wheel.ps1 -EnvironmentOnly`，再从该终端启动 `code .`。打包脚本默认将 wheel 写入 `paths.rcwa_dist`。wheel 携带包内配置和材料表，安装后无需原仓库目录。

## 三个基础案例

以下三个代码块依次运行时分别创建 `multilayer`、`grating`、`metasurface`；后面的高级案例复用这些变量。可将代码保存为 `demo.py` 后运行 `python demo.py`，也可单独运行任一基础案例。示例采用常数材料参数演示用法，实际计算可用[色散模型或 NK 数据](docs/materials_api.md)替换。

### 1. 多层结构：有损薄膜

空气 / 有损薄膜 / 透明间隔层 / 玻璃，计算三个波长的 TE/TM 光谱。没有横向图案时使用 `sRCWA.new()`，不需要设置谐波阶数。

```python
import sRCWA

multilayer = sRCWA.new()
multilayer.setMaterial("Air", 1.0)
multilayer.setMaterial("Film", (2.0 + 0.03j) ** 2)
multilayer.setMaterial("Spacer", 1.45 ** 2)
multilayer.setMaterial("Glass", 2.25)
multilayer.setSuperstrate("Air")
multilayer.setSubstrate("Glass")
multilayer.addLayer("film", 0.18, "Film")
multilayer.addLayer("spacer", 0.12, "Spacer")
multilayer.setExcitationPlanewave((0.0, 0.0))

rows = multilayer.spectrum([0.6, 0.7, 0.8], ("TE", "TM"), Workers=1)
for row in rows:
    print(row["lambda_um"], row["pol"], row["R"], row["T"], row["A"])
```

### 2. 一维光栅：硅条纹

周期为 0.7 µm 的硅/空气光栅；`Orders=(3, 0)` 保留 x 方向 `-3…3` 阶。矩形在 y 方向铺满周期，因此是一维结构。

```python
import sRCWA

grating = sRCWA.new(Lattice=0.7, Orders=(3, 0))
grating.setMaterial("Air", 1.0)
grating.setMaterial("Si", 12.0)
grating.setSuperstrate("Air")
grating.setSubstrate("Air")
grating.addLayer("grating", 0.35, "Air")
grating.setRegionRectangle("grating", "Si", Center=(0, 0), Angle=0,
                           Halfwidths=(0.15, 0.35))
grating.setExcitationPlanewave((0, 0))

rows = grating.spectrum([0.9, 1.0, 1.1], ("TE", "TM"), Workers=1)
for row in rows:
    print(row["lambda_um"], row["pol"], row["R"], row["T"], row["A"])
```

### 3. 二维超表面：方孔薄膜

玻璃上的硅薄膜开周期性方孔；`Orders=(1, 1)` 保留二维谐波。这里用较低阶数保证示例运行快，正式结果需要提高阶数检查收敛。

```python
import sRCWA

metasurface = sRCWA.new(Lattice=(1.0, 1.0), Orders=(1, 1))
metasurface.setMaterial("Air", 1.0)
metasurface.setMaterial("Si", 12.0)
metasurface.setMaterial("Glass", 2.25)
metasurface.setSuperstrate("Air")
metasurface.setSubstrate("Glass")
metasurface.addLayer("surface", 0.2, "Si")
metasurface.setRegionRectangle("surface", "Air", Center=(0, 0), Angle=0,
                               Halfwidths=(0.2, 0.2))
metasurface.setExcitationPlanewave((0, 0))

rows = metasurface.spectrum([1.2], ("TE", "TM"), Workers=1)
for row in rows:
    print(row["pol"], row["R"], row["T"], row["A"])
```

仓库中还提供较完整的 [磁光多层](nonreciprocal_case/examples/run_chen_2024_defect_inas_multilayer_fig2.py)、[一维光栅](isotropic_case/exmaples/run_emlab_1d_grating_spectrum.py)和 [二维方孔](nonreciprocal_case/examples/run_huang_2026_wsm_si_square_holes_fig2.py)脚本；它们的扫描密度与谐波阶数较高，运行时间通常长于以上入门案例。

## 场分布与高级功能

下面的片段接续上面三个案例。方孔结构的 `Continuous` 场重建给出复数 `Ex[z, x]`，并画出幅值；横坐标为 x，纵坐标为 z。保存图像需要 Matplotlib。

```python
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

metasurface.setExcitationPlanewave((0, 0), sAmplitude=0j, pAmplitude=1 + 0j)
metasurface.setFieldReconstruction("Continuous")
field = metasurface.fieldGrid(
    1.2, "Ex", Points=(61, 61), Padding=(0.1, 0.1), Workers=1,
)

fig, ax = plt.subplots()
mesh = ax.pcolormesh(field["x_um"], field["z_um"],
                     np.abs(field["Ex"]), shading="auto")
ax.set(xlabel="x (µm)", ylabel="z (µm)", title="|Ex|")
fig.colorbar(mesh, ax=ax)
root = Path(__file__).resolve().parent  # demo.py 位于项目根目录
output = root / "isotropic_case/images/field_ex.png"
output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output, dpi=160)
plt.close(fig)
```

还可以取得薄膜的独立体积分损耗、在**固定波长和横向纹理**下复用模态扫描光栅厚度，以及查看超表面的逐级次衍射：

```python
loss = multilayer.layerAbsorption(Wavelength=0.7, Quadrature=(4, 4, 8))
print(loss[0]["Layer"], loss[0]["absorbed"], loss[0]["integration_residual"])

heights = [0.2, 0.35, 0.5]
prepared = grating.prepareStack(Wavelength=1.0)
scan = prepared.spectrumBatch([[h] for h in heights], ["TE", "TM"], Workers=1)
print(scan["R"].reshape(len(heights), 2))  # 每行依次为 TE、TM

orders = metasurface.diffractionOrders([1.2], ["TE"], Workers=1)
for row in orders:
    print((row["m"], row["n"]), row["R"], row["T"])
```

更详细的入口见[材料 API](docs/materials_api.md)、[光谱与共振 API](docs/spectrum_api.md)、[场与源 API](docs/field_api.md)、[计算与工作流 API](docs/workflow_api.md)。项目使用 [MIT License](LICENSE)。

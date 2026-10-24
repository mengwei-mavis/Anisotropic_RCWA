<p align="center">
  <img src="icon.jpg" alt="sRCWA 图标：方孔与单条波形" width="96" height="96">
</p>

# sRCWA

sRCWA 是面向周期光学结构的 C++20 电磁求解器，提供 Python 接口。可计算均匀多层膜、一维光栅和二维超表面的反射、透射、吸收、衍射级次及电磁场。长度和波长默认以微米（µm）计，角度以度计，时间因子为 `exp(-iωt)`，层沿 `+z` 自上而下排列。

## 实现了什么

- **结构与材料：** 均匀层使用 TMM/Berreman，周期图案层使用 RCWA；支持标量及完整 ε/μ 张量、材料色散、三列 NK 数据、矩形/圆形/多边形等二维区域，以及有限层内的 PEC/PMC 导体孔道。
- **求解与输出：** Li Fourier 分解和稳定散射矩阵级联；支持 TE/TM/圆偏振、波长与角度扫描、逐级次效率、S 参数、Jones 振幅、近场、局部功率与分层吸收。
- **高级计算：** 相干光束与内部电/磁流、固定纹理的厚度扫描、Bloch 模态与能带、复频谐振及受限 QNM 归一化、磁盘缓存和部分求解工作区的内存预算。
- **GDSII 导入：** `readGDS` 检查和展开版图，`Simulation.GDS` 将指定 layer/datatype 原子映射到已有材料层；支持层级、阵列、路径、单位转换和裁剪。需安装可选依赖 `pip install 'sRCWA[gds]'`，详见 [GDSII 导入](docs/simulation_api.md#gdsii-导入)。

## 适用边界

- 模型由上下半空间和沿 `z` 堆叠的有限层组成；横向图案具有一维或二维周期。曲线、斜边界及随 `z` 变化的形状需要检查几何采样或切片、Fourier 阶数和积分精度的**联合收敛**。尖峰场值不能仅凭 R/T/A 收敛判断可靠。
- 常用远场入射功率接口要求入射半空间为均匀、各向同性、无损介质，并要求选定入射级次可传播；透射半空间可以有损。精确 Rayleigh 截止和部分特殊端口组合会明确报错。
- `Continuous` 场重建需要可用的材料几何；没有几何的纯 Fourier 预计算块不能计算局部场或体损耗。二维非对角张量需固定整体 Li 顺序。理想导体孔道限于轴对齐矩形孔或狭缝、各向同性填充；孔内源限于 PEC 切向电流或 PMC 切向磁流，源中心须严格位于开口内。
- QNM 归一化目前限于零 Bloch 波矢、互易且非简并的简单极点；实波长 NK 表不会自动成为复频解析材料。热辐射通道要求被动材料，不等同于多温度或内部热源模型。
- `setScatteringMemory` 等预算只约束指定的临时工作区，并非整个进程的内存上限。大规模二维计算仍需监测模态、本征求解和结果数组的内存。

各接口的准确参数与更完整的适用条件见 [API 总索引](docs/rcwa_api_reference.md)。
无限周期光子晶体的 1D/2D/3D 平面波展开使用原生 C++ `PwemCrystal`，
Python 入口为 `sRCWA.PWEM`；物理边界、偏振命名和截断条件见
[PWE API](docs/pwem_api.md)。
PWEM 保持独立建模体系，不使用 RCWA 层厚或“厚度为 0”的隐式识别。
所有 PWEM 求解均显式指定 `polarization="TE"/"TM"/"vector"`：TE 求 Hz、TM 求 Ez、
vector 求横向全矢量 H 场；不支持场分量别名或旧定义。逆介电规则使用 `inverse_rule`。
二维介电区域可用 `UnitCell2D(lattice_vectors)` 定义晶格，再用
`add_circle/add_ring/add_rectangle/add_triangle` 添加图案；`cell.plot()` 预览单胞，
`cell.pwem().bands(path, polarization="TE", num_bands=4)` 返回 `BandResult`，
`bands.plot(output="bands.png")` 直接保存能带图。
求解和绘图的条数参数统一为 `num_bands`；`bands.path_gaps()` 提取采样路径间隙，
不能据此直接认定全布里渊区带隙。当前为稠密全谱求解，减少返回条数不会降低本征求解成本。
`crystal.berry(polarization="TE", band=0, mesh=40).plot(output="berry.png")`
计算并绘制二维孤立单带 Berry 曲率。建模示例、返回数组的形状与单位见
[区域建模与返回数据格式](docs/pwem_api.md#从介电区域开始建模)。
三维使用通用 `UnitCell3D`，支持任意三维晶格和 `add_box/add_sphere` 区域；
Woodpile 等结构由前端组合区域，调用同一个 C++ 矢量 PWEM 后端求解。
三维 PWEM 支持实对称正定介电张量；通用单胞可组合长方体、球与任意方向圆柱。
张量采样格式为 `(N1,N2,N3,3,3)`，能带频率为 `(路径点数,能带数)`；见
[三维各向异性材料](docs/pwem_api.md#三维各向异性材料)。
能力边界与 GitHub 项目对照见 [PWEM 完整性检查](docs/pwem_api.md#能力与完整性)，
论文参数及历史数值记录见 [PWEM 算例说明](docs/pwem_examples.md)。

工程结构、模块职责和统一测试入口见[工程化约定与检查记录](docs/engineering.md)。

## 示例目录

| 类型 | 脚本 | 默认图片位置 |
| --- | --- | --- |
| 非互易结构 | `nonreciprocal_case/examples/` | `nonreciprocal_case/images/` |
| 各向同性结构 | `isotropic_case/exmaples/` | `isotropic_case/images/` |
| 光子晶体能带 | `pwem_case/example/` | `pwem_case/images/` |

示例可从仓库根目录或脚本所在目录启动，只保存图片；计算数据保留在内存中，
诊断结果输出到终端。材料输入使用 `config.json` 中的 `rcwa_materials_dir`。
图像路径设置为 `rcwa_images_dir` 和 `rcwa_isotropic_images_dir`，分别对应非互易和各向同性图片目录。
旧的 `rcwa_instance_dir` 配置也指向 `isotropic_case/images/`。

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

- `paths`：MKL、oneAPI 编译器运行库、MinGW、Python、扩展、材料表、公共数据及结果输出目录。
- `search_paths`：本机 oneAPI / FFTW 搜索目录与候选构建目录。当前 FFTW 使用本地源码，因此 `fftw_roots` 为空。
- `paths.fetchcontent_source_dir_fftw3` / `paths.fetchcontent_source_dir_catch2`：已下载的本地源码，当前分别为 `build/_deps/fftw3-src` 和 `build/_deps/catch2-src`。依赖缺失时直接报错，不自动下载。
- `runtime`：BLAS 线程数与 MKL 线程层默认值。

配置键使用小写；环境变量、CMake 选项及 MKL 枚举值（如 `SEQUENTIAL`）保留其标准大写形式。配置文件中的相对路径以该文件所在目录为基准，不受运行时工作目录影响。对应的大写环境变量可覆盖 `paths` 设置，例如 `RCWA_BUILD_DIR` 覆盖 `paths.rcwa_build_dir`；旧的大写配置键仍兼容。跨 Python/CMake 使用时，环境变量中的路径建议填写绝对路径。`RCWA_BLAS_THREADS` 可覆盖线程数，`MKL_THREADING_LAYER` 可覆盖线程层。需要独立本机配置时，用 `$env:RCWA_CONFIG_FILE = "D:/local/rcwa-config.json"` 指定一份完整配置；CMake 也支持 `-DRCWA_CONFIG_FILE=...`。修改配置后重新启动 Python；构建依赖路径变更后重新配置 CMake，已有依赖缓存可用 `cmake --fresh --preset release` 清除（需要 CMake 3.24+）。

Python 中使用 `sRCWA.configPath("rcwa_materials_dir") / "Ag_Johnson.txt"` 获取材料路径，`sRCWA.CONFIG_FILE` 可检查实际配置文件。已有显式文件参数（例如 `setMaterialNK` 的文件名、命令行 `--output` 和缓存目录）仍由调用者指定，不会被全局配置强制覆盖。

配置读取逻辑位于现有的 `sRCWA/runtime.py`、`cmake/deps.cmake` 和 `tools/build_wheel.ps1` 中。PowerShell 工具或 VS Code 调试需继承配置中的运行库环境时，执行 `. ./tools/build_wheel.ps1 -EnvironmentOnly`，再从该终端启动 `code .`；此选项仅加载环境，不执行打包。wheel 会携带包内配置及材料、公共数据，安装后无需原仓库目录。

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
fig.savefig("field_ex.png", dpi=160)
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

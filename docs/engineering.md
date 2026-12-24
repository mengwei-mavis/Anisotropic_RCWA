# 开发说明

C++ 负责数值求解，Python 负责建模、数组组织和绘图。Python 绑定放在 `bindings/`，
原生接口放在 `include/rcwa/`。

## 代码布局

| 实现文件（`src/rcwa/`） | 用途 |
| --- | --- |
| `matrix.cpp`、`sparse.cpp` | 稠密和稀疏线性代数 |
| `computation.cpp`、`modal_cache.cpp` | 执行选项、工作区和模态缓存 |
| `material.cpp`、`physics.cpp` | 材料色散、张量与传播约定 |
| `pattern.cpp`、`geometry.cpp`、`fourier.cpp`、`li_factorization.cpp` | 几何、Fourier 材料矩阵和 Li 分解 |
| `layer.cpp`、`conductor.cpp`、`modes.cpp`、`symmetry.cpp` | 层模态、导体孔道、Bloch 模态与对称约化 |
| `bands.cpp`、`pwem.cpp` | 模态跟踪与平面波展开 |
| `smatrix.cpp`、`scalar_stack.cpp` | 散射级联和均匀标量堆栈 |
| `excitation.cpp`、`field.cpp`、`spectrum.cpp`、`thermal.cpp` | 激励、场、光谱、热交换与温度求解 |
| `solver.cpp`、`engine.cpp`、`prepared.cpp`、`results.cpp` | 求解调用、冻结栈复用与结果整理 |

FFTW 调用集中在 `fourier.cpp`，稠密 LAPACK/BLAS 在 `matrix.cpp`，
稀疏 MKL 在 `sparse.cpp`。数值内核不依赖 pybind11。

`bindings/rcwaSimulationModel.hpp` 保存材料、层和线程安全缓存；
`rcwaSimulationResults.cpp` 转换数组及结果字典；
`rcwaPreparedSimulation.hpp/.cpp` 保存冻结栈及其 Python 元数据。
公共参数解析放在 `rcwaBindingUtils`，工作区选项由
`validateComputationOptions` 检查。

Python 前端入口负责组织调用，输入规范化和独立处理阶段放在模块私有函数中：

- `__init__.py` 维护版本号和公开入口。首次访问建模、冻结栈、自动微分或理想导体边界时按需加载并缓存原生对象。仅导入包不会初始化数值后端。
- `runtime.py`：配置、路径与原生扩展加载。专业模块调用 `loadBackend()`，不反向依赖包顶层的后端变量。
- `workflow.py`：检查点、材料来源与磁盘/稀疏矩阵；`spectrum.py` 和 `analysis.py` 分别负责光谱后处理、场投影与复根分析。
- `gds.py`：`_ImportOptions` 规范化几何选项；快照读取、解码、单元选择、层级遍历和几何输出分别处理。层级遍历保留源文件顺序与资源限制。
- `unit_cell.py`：`_shape_2d` 准备形状边界和局部坐标采样器；`UnitCell2D.sample()` 遍历周期副本并应用材料。形状准备不调用用户的材料函数。
- 单胞预览和 PWEM 绘图共用 `unit_cell.py` 内的私有 `_save_figure`；不依赖额外绘图辅助文件。Matplotlib 在绘图方法内导入。
- `modes.py` 统一处理倒空间路径和标签。`guidedSlabBands()` 求均匀板导模，`metasurfaceBands()` 准备或复用出射问题并包装复频结果。

### 前端数据与执行边界

入口可以按顺序组织准备、计算和结果装配，但每个阶段应有明确的数据契约。
重构以减少隐式依赖为目标，不用函数行数衡量可维护性，也不为简单转发增加封装。

- 输入准备函数只校验和规范化数据，不创建求解器。多字段结果使用具名数据结构，
  如 `_CrystalInputs`、`_ResonanceInputs`，避免调用方依赖六七个返回值的位置。
- 求解器创建、数值求解和用户回调必须在执行流程中可见。名称为结果装配的函数
  只处理已求得的数据；例如热演化先逐时刻采样功率，再传给 `_evolution_result`，
  装配过程中不再调用光学模型或功率回调。
- 数组轴、单位和扁平向量布局只定义一次。`_HeatFluxLayout` 统一热积分向量的
  打包与解包，顺序为源/接收热库矩阵的行主序元素，再接各热库净功率。
- 私有函数及其参数使用 `snake_case`。已有公开关键字保持当前拼写；公开参数
  改名属于接口迁移，不与内部重构混在一起，也不增加静默大小写转换。
- 数据结构留在所属模块，只承载所需字段。跨模块确有重复行为时再提取公共工具，
  避免引入通用执行框架或依赖隐式可变状态的结果转换器。
- PWEM 的周期长度输入在入口转成晶格矩阵，传给后端时统一使用这一表示，
  不额外保存两套原生构造参数。二维和三维几何共享周期副本范围计算，保留各自的形状采样。
- 运行环境先计算并校验待更新项，再写入环境变量；不复制整个进程环境。
  依赖目录只在发现阶段筛选，PATH 和 DLL 注册按规范化路径去重。

## 修改代码

局部辅助函数放在匿名命名空间。跨模块确实需要同一运算时再提取公共函数。
注释说明公式约定或容易误改的边界，避免重复函数名和代码步骤。

均匀标量、紧凑 4×4 层模态和一般张量 RCWA 的成本不同，应保留各自的求解路径。
RCWA 与 PWEM 的 FFT 轴序、相位和谐波布局也不同，合并实现时必须保留这些约定。
Python 和 C++ 都能独立接收输入，各自需要边界检查。

FFTW 计划按形状和执行方式缓存，规划时加锁，执行使用线程私有缓冲区。
计划保留到进程结束，以避开 Windows 扩展的 DLL 卸载顺序问题。

数值算法改动应通过解析解或独立实现核对，再检查阶数、采样或积分收敛。
性能改动用代表性算例计时，并记录精度、线程数和问题规模。

## 构建与测试

先在 `config.json` 设置本机依赖路径。Windows 开发使用 MinGW-w64、MKL、
FFTW3、Catch2，以及 Python 环境中的 NumPy 和 pybind11。
GDSII 导入功能另需可选依赖 gdstk。

```powershell
. ./tools/build_wheel.ps1 -EnvironmentOnly
cmake --preset release
cmake --build --preset release --parallel 4
ctest --preset release
& $env:RCWA_PYTHON_EXECUTABLE -B -c "import sRCWA as s; print(s.new().spectrum([1.0], ['TE']))"
& $env:RCWA_PYTHON_EXECUTABLE -B -m unittest discover -s tests -p "test_*.py"
```

| CTest 目标 | 覆盖范围 |
| --- | --- |
| `rcwaTests` | 散射、场、材料、导体、激励、冻结栈与模态 |
| `rcwaKernelTests` | 数值内核与 PWEM |

CTest 注册上述两个原生目标，固定 BLAS/OMP 单线程。Python 命令单独验证扩展加载、一次透射求解，以及分段纹理在默认轴和指定轴上的 Fourier 矩阵。
启用测试构建时，Python 扩展同时启用 GIL 引用计数检查。

只运行原生测试：

```powershell
ctest --test-dir build --output-on-failure -L native
```

求解器仅支持 IEEE 754 双精度。C++ 的 `Real` 和 `Complex` 分别为
`double` 和 `std::complex<double>`，对应 NumPy 的 `float64` 和 `complex128`。
单独运行数值内核测试可执行 `ctest --test-dir build --output-on-failure -L kernels`。

Linux 的 Release 和 Debug 构建及测试见
[GitHub Actions 配置](../.github/workflows/ci.yml)。依赖由工作流安装，
CMake 不自动下载源码。打包和构建选项见[工作流 API](workflow_api.md#构建与验证)。

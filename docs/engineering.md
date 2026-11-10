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
GDS 测试还使用 gdstk，部分交叉验证使用 KLayout。

```powershell
. ./tools/build_wheel.ps1 -EnvironmentOnly
cmake --preset release
cmake --build --preset release --parallel 4
ctest --preset release
```

| CTest 目标 | 覆盖范围 |
| --- | --- |
| `rcwaTests` | 散射、场、材料、导体、激励、冻结栈与模态 |
| `rcwaKernelTests` | 数值内核与 PWEM |
| `rcwaGdsTests` | Python GDS 导入 |
| `rcwaDifferentiableTests` | 完整磁电耦合自动微分的 Python 输入、快照和复数梯度契约 |
| `rcwaContractTests` | 当前唯一参数拼写、配置键和扩展加载路径；拒绝别名与静默回退 |

关闭 Python 绑定后只注册两个原生目标。测试固定 BLAS/OMP 单线程。
Python GDS 回归需要 `pip install '.[test]'` 中的依赖。
启用测试构建时，Python 扩展同时启用 GIL 引用计数检查。

只运行原生测试：

```powershell
ctest --test-dir build --output-on-failure -L native
```

单精度使用独立构建目录，设置 `RCWA_SINGLE_PRECISION=ON`，构建
`rcwaKernelTests` 后运行 `ctest -L kernels`。集成测试仍包含双精度容差。

Linux 构建和单精度内核检查见
[GitHub Actions 配置](../.github/workflows/ci.yml)。依赖由工作流安装，
CMake 不自动下载源码。打包和构建选项见[工作流 API](workflow_api.md#构建与验证)。

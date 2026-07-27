# RCWA 实现路径与算法说明

本文档说明整个项目的实现路线、主要算法、源码模块职责和后续扩展位置。公开 API、内置图案结构、返回字段和 Python 调用示例统一见 `docs/rcwa_api_reference.md`。

## 总体架构

项目分为四层：

| 层级 | 主要路径 | 职责 |
| --- | --- | --- |
| 构建与依赖 | `CMakeLists.txt`, `cmake/deps.cmake` | 发现 MKL，查找或下载 FFTW3/Catch2，构建静态库、测试和 Python 扩展。 |
| C++ 求解核心 | `include/rcwa/`, `src/rcwa/` | 材料、傅里叶矩阵、层模式、S 矩阵、批量谱和场重建。 |
| Python 绑定 | `bindings/` | S4 风格 `asyrcwa.New(...)` 接口、材料模型、图案快捷方法和 NumPy structured array 输出。 |
| 示例和工具 | `examples/`, `utils/`, `tests/` | 光谱/场图示例、运行时扩展加载、非互易性后处理和回归验证。 |

核心数据流：

```text
Python examples / C++ caller
  -> rcwa_cpp.Simulation or rcwa::RcwaSolver
  -> StackBuilder
  -> HarmonicBasis + Kx/Ky + layer modes
  -> Fourier/pattern tensor convolution matrices
  -> S-matrix cascade
  -> SpectrumResult / NumPy spectrum rows
  -> optional FieldPlaneResult / NumPy field rows
```

## 核心数据结构

| 类型 | 定义位置 | 说明 |
| --- | --- | --- |
| `Real`, `Complex` | `include/rcwa/types.hpp` | 默认 double 精度；启用 `RCWA_SINGLE_PRECISION` 时为 float。 |
| `Material`, `Tensor3` | `include/rcwa/material.hpp` | 常数、色散、各向异性和张量材料。 |
| `Matrix` | `include/rcwa/matrix.hpp` | 行主序复矩阵包装；矩阵乘、线性方程和本征值调用 MKL。 |
| `HarmonicBasis` | `include/rcwa/fourier.hpp` | 保留衍射级次和截断方式。 |
| `TensorFourierMatrices` | `include/rcwa/fourier.hpp` | epsilon/mu Fourier convolution blocks 以及 Li-style `li_eps_q` / `li_mu_q` blocks。 |
| `LayerModes` | `include/rcwa/layer.hpp` | 每层的 `[Ex,Ey,Hx,Hy]^T` 模态矩阵、传播相位和 `gamma`。 |
| `LayerSpec` | `include/rcwa/geometry.hpp` | `UniformLayer`、`GratingLayer`、`PeriodicLayer2D`、`PatternedLayer2D`、`PrecomputedPeriodicLayer2DPtr` 的 variant。 |
| `PreparedStack` | `include/rcwa/geometry.hpp` | 已准备好的 `Kx/Ky`、层模式、谐波基和晶格信息。 |
| `SMatrix` | `include/rcwa/smatrix.hpp` | 四块散射矩阵 `S11/S12/S21/S22`。 |
| `SpectrumResult` | `include/rcwa/solver.hpp` | 分级次和总反射/透射。 |
| `SpectrumAnglePolarization` | `include/rcwa/solver.hpp` | 一行 angle/polarization pair 批量谱请求。 |
| `FieldPlaneResult` | `include/rcwa/field.hpp` | 近场平面采样结果。 |

## 谐波基和晶格

实现位置：`src/rcwa/fourier.cpp`、`src/rcwa/geometry.cpp`、`src/rcwa/solver.cpp`。

调用者可用两种方式设置谐波：

- `setHarmonicCount(N, truncation)` 或 Python `Harmonics=N`：生成近似数量为 `N` 的保留级次。
- `setHarmonicOrders(order_x, order_y, truncation)` 或 Python `Orders=(Nx, Ny)`：显式给出 `m/n` 方向阶数。

截断方式：

- `Circular`：按实际倒格矢半径
  `|m b1 + n b2|` 保留完整简并壳层；正交晶格的度量为
  `(m/period_x)^2 + (n/period_y)^2`。
- `Parallelogramic`：保留完整矩形/parallelogramic 网格。

`StackBuilder` 会推断所有周期层共享的 `period_x/period_y`。如果一个 stack 中出现多个不一致周期，`infer_stack_lattice()` 会抛错，而不是静默复用第一个周期。

对每个 retained order，归一化横向波矢由 `makeKxOperator()` 和 `makeKyOperator()` 构造；旧 `makeKxMatrix()` / `makeKyMatrix()` 只保留为稠密兼容接口。概念上：

```text
kx_h = Re(n_inc) * sin(theta) * cos(phi) + m * lambda / period_x
ky_h = Re(n_inc) * sin(theta) * sin(phi) + n * lambda / period_y
```

这里 `Kx/Ky` 是以 `k0 = 2*pi/lambda` 归一化后的结构化对角算子，内部只存 N 个对角值。

## 材料路径

实现位置：`src/rcwa/material.cpp`、`include/rcwa/material.hpp`、`bindings/rcwaBindingUtils.cpp`。

C++ 材料支持：

- `Material::constant(name, epsilon, mu)`
- `Material::fromIndex(name, n)`
- `Material::dispersive(name, fn)`
- `Material::anisotropic(name, epsilon_tensor, mu_tensor)`
- `Material::anisotropicDispersive(name, fn)`

内置材料模型属于 C++ 后端，Python 绑定只负责把 Python dict 参数解析成后端参数结构。Python 绑定支持 scalar、`3 x 3` NumPy tensor、材料字典和内置材料模型。内置模型按计算模型分组：

| 模型 | 路径 | 特点 |
| --- | --- | --- |
| `Air`, `Vacuum`, `Si`, `Ge` | `builtinMaterialModel()` | 固定 isotropic 材料。 |
| `Drude` | `drude_epsilon()` | 金属 Drude 色散。 |
| `WSM` | `wsm_epsilon_tensor()` | Weyl semimetal 张量色散，xz gyrotropy。 |
| `BP` / `BlackPhosphorusDrude` | `black_phosphorus_epsilon_tensor()` | 黑磷二维各向异性 Drude 面电导率，换算为薄层介电张量。 |
| `GrapheneKubo` | `graphene_kubo_epsilon()` | local Kubo conductivity 转等效 epsilon。 |
| `InAsMagneto` | `inas_epsilon_tensor()` | y 方向磁化 InAs 张量。 |
| `CdTeLorentzDrude` | `cdte_lorentz_drude_epsilon_tensor()` | 磁化 CdTe Lorentz-Drude 张量。 |

`Material` 对色散张量有简单缓存。Python 侧如果重新设置材料，会通过 `invalidate_layers_using_material()` 清理依赖该材料的图案层预计算缓存。

## 傅里叶卷积矩阵

实现位置：`src/rcwa/fourier.cpp`、`src/rcwa/pattern.cpp`。

RCWA 的周期层首先转成 Fourier convolution matrices。矩阵元素使用 order difference：

```text
Conv[r, c] = coeff(order_r - order_c)
```

### 均匀层

`tensor_fourier_matrices_uniform()` 只在零阶系数上放入材料张量，形成对角卷积矩阵。均匀层真正求模式时会走更快的 uniform route，不会为每层建立完整周期本征问题。

### 1D 二元光栅

`tensor_fourier_matrices_binary_grating()` 生成 lamellar grating 的 Fourier blocks。1D x-only 光栅在 `Ny > 1` 时可提升到 2D 谐波网格。

epsilon factorization 使用 Li-style inverse-rule `Q_ij` blocks，集中在：

```text
fill_li_eps_q_uniform()
fill_li_eps_q_binary()
fill_li_eps_q_binary_2d()
fill_li_eps_q_from_convolution()
fill_li_mu_q_uniform()
fill_li_mu_q_binary()
fill_li_mu_q_binary_2d()
fill_li_mu_q_from_convolution()
```

Python/API 侧仍只暴露 `Harmonics=N` 或 `Orders=(Nx, Ny)` 作为截断输入；
factorization route 由后端根据保留谐波和材料张量自动选择。x-only 张量条纹使用
x 法向 Li inverse-rule，y-only 张量条纹使用 y 法向 Li inverse-rule。对于常见的
非磁性 scalar 图案层，`mu` 会保持 uniform factorization block，不再重复生成 `mu`
Fourier convolution 和 dense inverse。

### 2D 采样层

`tensor_fourier_matrices_from_samples_2d()` 从 sample grid 生成张量 Fourier blocks。采样 Fourier 系数使用 FFTW3，并缓存 FFTW plan。

对于 scalar 或 tensor 2D 采样层，`eps` / `mu` 的普通卷积块仍保存材料 Fourier
系数。若材料只沿 x 或 y 变化，Li-style blocks 只在对应法向方向使用一维
inverse rule。若材料同时沿 x/y 变化，后端按 Li 2003 的固定顺序构造
`L2*L1 = l2+ F2 l2- l1+ F1 l1-`：先保留 y 为实空间采样，在每个 y 切片上完成
x 向 Toeplitz 变换和块逆；再把所得 x 模态块视为 y 的矩阵值函数，完成 y 向
Toeplitz 变换和第二次块逆。epsilon 和 mu 分别执行相同算法。

对于 circular truncation，`L2*L1` 先在
`(2*orderX+1)*(2*orderY+1)` 的完整矩形包络中完成，之后才投影到请求的
`HarmonicBasis.orders`。`li_*_q_zz_inverse` 是投影后 `Qzz` 的矩阵逆。代码不会
默认平均 `L2*L1` 与 `L1*L2`，因为有限截断下二者不相等，平均还可能破坏所选
形式的内部一致性。

Li 2003 的 Cartesian 张量推导要求材料 facet 与所选坐标面平行。因此，有序
`L2*L1` 对轴对齐矩形/lamellar 张量界面具有标准因子分解依据；圆、旋转矩形和
斜边 polygon 的张量界面属于采样收敛路线，不能把任意一个有限谐波/有限采样
结果称为与连续曲边问题严格对等。后端通过
`tensor_factorization_applicability`、`factorization_uses_sampled_geometry`
和 `requires_joint_convergence` 报告这一区别。

采样网格必须覆盖保留阶差范围。代码要求：

```text
sample_count_x >= 4 * basis.order_x + 1
sample_count_y >= 4 * basis.order_y + 1
```

这样可以覆盖 convolution matrix 需要的 order-difference coefficients，避免 aliasing 藏进 RCWA 矩阵。

### 图案化 2D 层

`PatternedLayer2D` 由 background material 和 regions 组成。后添加 region 覆盖先添加 region。

`tensor_fourier_matrices_patterned_layer_2d()` 优先识别满高/满宽 1D binary
lamellar rectangles；这一路仍走专门的解析 1D Li factorization，只在法向方向
使用 inverse-rule。之后会优先尝试解析 Fourier indicator route：单个圆/矩形/
多边形、互不重叠或严格嵌套的简单 region 组合，以及对应的 anisotropic tensor
epsilon/mu 图案，都会优先构造解析 material Fourier blocks。对于真正二维张量
图案，普通 `eps`/`mu` 卷积仍保留解析形状系数，而 `li_eps_q`/`li_mu_q` 中间复合
函数从同一几何缓存的材料槽样本直接计算，再执行有序 `L2*L1`；不能把各因子的
二维 Fourier 系数先相乘来替代复合函数系数。只有复杂部分相交、自交、跨单元等
不能安全解析的普通材料卷积才完全回退到 FFTW 采样。

满高/满宽的单个张量矩形会直接委托给对应 x-normal/y-normal 解析 binary-grating
Li 路线；一般二维
轴对齐张量图案虽然满足 Cartesian facet 条件，但当前 `L2*L1` 复合函数仍来自
几何缓存，所以仍要求 sample-grid/harmonic 联合收敛。

## 层模式算法

实现位置：`src/rcwa/layer.cpp`。

每层都转换成同一形式：

```text
state = [Ex, Ey, Hx, Hy]^T
W     = 4N x 4N modal state matrix
gamma = normalized kz/k0 for each modal column
phase = exp(i * gamma * k0 * thickness)
```

`LayerModes` 中前 `2N` 列是 downward/forward modes，后 `2N` 列是 upward/backward modes。

### 均匀层统一 4×4 Berreman TMM

所有均匀层都进入同一套 `UniformTmm` 后端，状态统一为
`[Ex, Ey, Hx, Hy]^T`。每个 retained order 独立处理，不构造 Fourier
卷积矩阵，也不耦合不同 order。各向异性层由 `tensorBerremanModes()`
调用 `berremanStateMatrix()`，严格求解一个 `4 x 4` 一阶 Maxwell
本征问题，支持复数 tensor epsilon 和 tensor mu。

严格标量材料仍属于同一套 4×4 TMM。由于它的两对 Berreman 本征值
精确简并，`scalarBerremanModes()` 解析构造该 4×4 状态空间中的 TE/TM
本征基，以避免数值本征分解返回病态的任意简并基：

```text
gamma = sqrt(epsilon * mu - kx^2 - ky^2)
```

前向模式先按衰减方向选择；无损传播模式再按 z 向 Poynting flux
选择，因此也正确覆盖无损双负参数介质。标量判断使用精确张量比较，
任何非零各向异性分量都会进入完整 4×4 本征路径。标量层和张量层
随后使用同一个完整耦合 4×4 界面匹配、传播和级联算法，不存在独立的
标量 2×2 界面求解器。

### 周期 isotropic 层

`compute_isotropic_periodic_modes_impl()` 会检查 epsilon blocks 是否是 scalar material route。若 `li_eps_q` 是 diagonal blocks，则调用 `compute_periodic_modes_reduced()`，求一个 reduced `2N x 2N` electric eigensystem，再恢复 `Hx/Hy`。

该路径适用于 scalar 1D/2D 图案以及 factorization 能表达为 diagonal epsilon
blocks 的情况。真正二维 tensor 图案会走完整 `4N x 4N` 状态矩阵。

### 周期 anisotropic 层

`compute_anisotropic_tensor_periodic_modes_impl()` 用完整 tensor epsilon/mu blocks 构造 `4N x 4N` 一阶 Maxwell operator，然后调用 `modes_from_state_matrix()` 做本征分解。它支持 spatially varying tensor epsilon 和 tensor mu。

### 数值后端

实现位置：`src/rcwa/matrix.cpp`。

- `Matrix::operator*` / `multiply()` 调用 MKL CBLAS `zgemm` 或单精度时的 `cgemm`。
- `solve_linear()` 调用 MKL LAPACKE `zgesv` / `cgesv`。
- `eig()` 调用 MKL LAPACKE `zgeev` / `cgeev`。

没有 Eigen、OpenBLAS、Reference LAPACK 或手写 fallback route。`matrix.hpp` 只保留 CPU 后端；当前 CMake 只允许 MKL 路线。

## S 矩阵级联

实现位置：`src/rcwa/smatrix.cpp`。

均匀层内部使用上述 4×4 Berreman TMM，但不直接连乘全局 transfer
matrix。每个层/界面的 TMM 结果会转换为 S-matrix，再通过 Redheffer
star product 稳定级联。这样既保留严格的 4×4 切向场连续条件，也避免
把指数增长的 evanescent propagation factor 放进全局矩阵。

核心步骤：

1. 对相邻介质建立 interface S-matrix，满足切向场连续。
2. 对有限层建立 propagation S-matrix。
3. 通过 Redheffer star product 级联 interface 和 propagation。
4. 只对请求的 incident channels 计算 partial S-matrix，避免不必要的列。
5. 用模态 Poynting flux weights 把反射/透射幅度转换为功率效率。

关键函数：

| 函数 | 作用 |
| --- | --- |
| `local_interface_smatrix()` | 均匀层之间按 harmonic 建立完整耦合 4×4 Berreman 界面。 |
| `dense_interface_smatrix()` | 一般模式之间建立完整 dense interface。 |
| `propagation_smatrix()` | 把层内传播相位转为 S-matrix。 |
| `full_star_product()` | 标准 Redheffer star product。 |
| `stack_to_partial_smatrix()` | 从全 stack 得到只含目标 incident channels 的 partial S-matrix。 |
| `compute_stack_efficiencies_impl()` | 计算 R/T/R0/T0/conservation。 |

均匀连续层会被 `uniform_run_end()` 和相关 segment 函数合并处理，减少不必要的 dense solve。

功率计算中，evanescent order 的 z 向 flux weight 为零，因此不会贡献 far-field R/T。

## 光谱批量求解

实现位置：`src/rcwa/spectrum.cpp`、`src/rcwa/solver.cpp`。

批量入口：

```text
solveSpectrumBatchOnly(wavelengths, polarizations, workers)
solveSpectrumBatchForAngles(theta_degs, phi_deg, wavelengths, polarizations, workers)
solveSpectrumBatchTotalsOnly(...)
solveSpectrumBatchTotalsForAngles(...)
```

结果排序：

```text
angle-major -> wavelength-major -> polarization-major
```

单角度 `GetSpectrum()` 只有一个 angle，所以表现为 wavelength-major、polarization-major。

`run_spectrum_plan()` 通过 `AngleSweepPlan` 和 `AnglePolarizationPlan` 统一普通 angle sweep 与 angle/polarization pair 的批量入口。缓存调度集中在 `run_cached_jobs()`，根据任务情况选择三种路径：

- flat jobs：每个 angle/wavelength 是独立 job。
- cached flat jobs：多 worker 时先并行预取每个 wavelength 的 periodic tensor cache，再并行求解 flat jobs。
- wavelength-grouped jobs：当多角度并且存在可缓存周期层时，按 wavelength 分组。这样同一波长下多个角度可共享 patterned layer Fourier cache。

`runIndexedJobs()` 用 `std::thread` 做简单 work queue，并捕获第一个异常后在主线程重新抛出。

圆偏振和 pair 批量入口使用同一套 S-matrix 光谱核心：

```text
LCP = (TE + i TM) / sqrt(2)
RCP = (TE - i TM) / sqrt(2)
```

`make_spectrum_solve_plan()` 会先扫描请求的 polarization，决定本次 stack
是否需要零级 TE 通道、TM 通道或两者。`LCP`、`RCP` 和 `Both` 都会请求 TE/TM
两列，但同一个 angle/wavelength stack 中这些列只解一次；后续在
`compute_stack_efficiencies_impl()` 中按复振幅相干叠加，再做反射/透射功率求和。

`AnglePolarizationPlan` 服务
`solveSpectrumBatchForAnglePolarizations()` 和
`solveSpectrumBatchTotalsForAnglePolarizations()`。它先按完全相同的
`theta_deg` 分组，每个角度组只保留该角度真正需要的 polarization 列表。输出顺序仍按
调用者传入的 request-major、wavelength-major 写回；重复角度和重复 polarization
请求会复用同一份结果。对于 LCP/RCP 半角扫描，这能避免把 `theta=0` 或其他共享角度拆成
多次 stack/S-matrix 求解。

## 近场重建

实现位置：`src/rcwa/field.cpp`。

近场和远场是分离入口。光谱只需要 S-matrix；场图才会额外求层内振幅和空间场。

`RcwaSolver::solveFieldPlane()` 的流程：

1. 验证 `FieldPlaneRequest`。
2. 用 `StackBuilder` 准备同一 stack。
3. 对需要缓存的周期层生成 Fourier tensor cache。
4. 用 `physical_incident_amplitudes()` 把入射 TE/TM 模式归一化到物理切向平面波幅度。
5. 调用 `solve_stack_amplitudes()` 解每层上下行模态幅度。
6. 根据 `finite_layer_thicknesses()` 和 `locate_global_depth()` 判断每个采样点位于 superstrate、有限层或 substrate。
7. 用 `harmonic_field_components()` 从 `[Ex,Ey,Hx,Hy]` 恢复 `Ez/Hz`。
8. 用 Fourier phase 累加空间场：

```text
F(x, y, z) = sum_h F_h(z) * exp(i * (kx_h * x + ky_h * y) * 2*pi/lambda)
```

9. 按 `iv -> iu -> component` 顺序写入 `FieldPlaneResult.samples`。

`XY` 平面所有点具有相同 `z`，所以代码会复用同一个 row state。`XZ/YZ` 平面会沿 `v` 方向为每个 z 深度准备 state。

## Python 绑定实现路径

实现位置：`bindings/rcwaSimulation.cpp`。

Python `Simulation` 保存：

- lattice period。
- harmonic count 或 explicit orders。
- truncation。
- 当前 wavelength、theta、phi、polarization。
- material map。
- layer list。
- patterned layer precomputed cache。

`make_solver_impl()` 把 Python 层堆栈转换为 C++ `RcwaSolver`：

- grating `FillFactor=0` 退化为 groove uniform layer。
- grating `FillFactor=1` 或 ridge/groove 相同退化为 ridge uniform layer。
- 没有 regions 的 `AddLayer` 退化为 uniform layer。
- 波长无关 patterned layer 会预计算并缓存 `PrecomputedPeriodicLayer2D`。
- 依赖色散材料的 patterned layer 在 batch 中延迟到具体波长计算。

NumPy 输出由 `make_structured_array()` 和 dtype 字段手动组装。谱输出字段包括 `lambda_um`、`pol`、`theta_deg`、`phi_deg`、`harmonics`、`R0`、`T0`、`R`、`T`、`A`、`conservation`。场输出字段包括平面、分量、坐标、layer index、复数实虚部和 magnitude。

## 当前支持边界

材料和结构支持：

- 均匀层支持 isotropic epsilon/mu 和 anisotropic epsilon。
- 1D/2D patterned layer 支持 isotropic 或 anisotropic epsilon/mu tensor。
- patterned layer 不再要求整层只有一个 common scalar permeability；非标量或空间变化的 mu 会进入完整 tensor periodic eigenproblem。
- `PatternedLayer2D` 默认优先解析 Fourier；用户显式 sample grid 只影响需要采样兜底的
  图案，不会覆盖可解析图案的 Fourier blocks。
- x-only/y-only anisotropic sampled grating 使用对应法向的 tensor Li
  inverse-rule。
- fully 2D sampled scalar/anisotropic patterned layer 使用有序 `L2*L1`；解析张量
  图案保留普通材料块的解析系数，并只对 Li 中间复合函数使用几何样本。
- `li_*_q_zz_inverse` 保存投影后 factorized `Qzz` 的矩阵逆。
- 高反差或尖角图案需要同时做 sample grid 和 harmonic convergence check。

几何约束：

- 一个 solve 中所有 periodic/patterned/grating layer 必须共享同一 `period_x/period_y`。
- `PeriodicLayer2D.cells.size()` 必须等于 `sample_count_x * sample_count_y`。
- 采样网格不足时直接抛错。

数值约束：

- double precision 是默认和回归基线。
- single precision 可编译，但需要用户自行做精度验证。
- Fourier 卷积、完整模态本征问题、界面矩阵和 S-matrix 使用 MKL dense
  BLAS/LAPACK；这些对象一般是全耦合稠密矩阵。
- `PreparedStack::Kx/Ky` 使用 O(N) `DiagonalOperator`，传播相位使用一维数组，
  对角乘法直接缩放行/列。旧 dense `Matrix` 重载只作严格对角验证后的兼容委托。
- 不使用只求少数本征对的 sparse eigensolver，因为 RCWA 界面匹配需要完整保留
  模态集合，包括倏逝模。

## 回归测试覆盖

实现位置：`tests/rcwaTests.cpp`。

测试覆盖：

- MKL LAPACKE/CBLAS 和 FFTW 是否启用。
- 矩阵 shape 错误、线性方程、本征值和 FFTW Fourier convention。
- vacuum stack、Fresnel interface、oblique TE/TM、uniform film Airy/TMM。
- scalar vs tensor isotropic equivalence。
- lossless anisotropic uniform layer。
- lossy metal stability。
- anisotropic lamellar grating。
- 1D grating lifted into 2D harmonic grid。
- sampled 2D periodic layer。
- 2D anisotropic uniform-limit consistency。
- spectrum 和 field 分离入口。
- uniform vacuum 中六分量场重建。
- undersampled 2D layer 和 mixed-lattice stack 错误。
- fully 2D anisotropic sampled patterned route。

修改算法后至少运行：

```powershell
cmake --build build --config Release --target rcwaTests rcwa_cpp
ctest --test-dir build -C Release --output-on-failure
```

## 扩展路径

### 添加新的材料模型

1. 在 `include/rcwa/material.hpp` 添加参数结构或复用现有结构。
2. 在 `src/rcwa/material.cpp` 添加识别函数、默认参数、公式函数和 `builtinMaterialModel()` overload。
3. 在 `bindings/rcwaBindingUtils.cpp` 添加参数字典解析别名。
4. 在 `docs/rcwa_api_reference.md` 更新模型名、参数和单位。
5. 添加一个小测试或示例，确认模型能随 wavelength 更新。

### 添加新的图案快捷接口

1. 如果底层可用 circle/rectangle/polygon 表示，优先只在 `bindings/rcwaSimulation.cpp` 添加 `SetRegion...` 方法，把几何转换为已有 region。
2. 如果需要新的 analytic Fourier route，再修改 `src/rcwa/pattern.cpp`。
3. 更新 `docs/rcwa_api_reference.md` 的 pattern geometry 章节。
4. 添加 gallery 绘图或最小谱测试。

### 添加新的层类型

1. 在 `LayerSpec` variant 中加入新类型。
2. 更新 `infer_stack_lattice()`、`tensor_matrices_for_layer()`、`compute_layer_modes()`、`finite_layer_thicknesses()`。
3. 如果 Python 也需要支持，在 `bindings/rcwaSimulation.cpp` 增加 layer 描述和转换。
4. 添加 C++ 回归测试和 API 文档。

### 修改 S 矩阵或本征模式算法

1. 先保留 `SpectrumResult` 和 `FieldPlaneResult` 的公开语义。
2. 对比 vacuum/Fresnel/uniform film 基准。
3. 检查 lossless conservation、lossy absorption、field reconstruction。
4. 保持 evanescent order 不贡献 far-field power。
5. 更新本文档中的算法路径。

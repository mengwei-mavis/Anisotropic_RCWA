# sRCWA C++ API

原生求解器、散射与场接口、结果类型、扩展算法和 C++ 模块索引。

[API 总索引](rcwa_api_reference.md) · [使用指南](../README.md) · [材料 API](materials_api.md)

除参数另有说明外，长度和波长使用微米（um），角度使用度（deg），时间约定为 `exp(-i omega t)`。下文的原生示例使用 `rcwa` 命名空间；材料构造的完整细节见本文 [Materials](#materials)。

## Native differentiable constitutive scattering

`solver.hpp` now exposes `DifferentiableScattering`, `DifferentiableLayer` and
`ScatteringGradient`. `fourier.hpp` defines `ConstitutiveGrid`: y-major `6x6`
complex cells and normalized x/y partition boundaries. The constitutive order
is `[D/eps0,cB] = [[epsilon,xi],[zeta,mu]] [E,Z0H]`.

```cpp
rcwa::DifferentiableLayer layer;
layer.thicknessUm = 0.3;
rcwa::Matrix c = rcwa::Matrix::identity(6);
for (std::size_t i = 0; i < 3; ++i) {
    c(i,i) = 2.25;
    c(i,i+3) = rcwa::iu * 0.08;
    c(i+3,i) = -rcwa::iu * 0.08;
}
layer.constitutive.cells = {c};
rcwa::DifferentiableScattering result({layer}, {0.7,0.7}, 0, 0, 1.55);
const auto power = result.power({1,0});
const auto gradient = result.powerGradient({1,0}, 0, 1); // dT
```

Constructor arguments are `(layers, periodUm, orderX, orderY, wavelengthUm,
incidentNormalized={}, topIndex=1, bottomIndex=1, liOrder=YThenX,
minimumDoublings=0)`. `powerGradient(incident,rWeight,tWeight,fromBottom=false)`
returns the gradient of `rWeight*R+tWeight*T`; use `(-1,-1)` for absorptivity.
`vjp(SMatrix cotangent)` differentiates arbitrary real functions of the four
complex S blocks. Empty cotangent blocks are zero. Cell gradients use
`df=Re sum(conj(g)*dC)`; boundary/thickness gradients are real. A copied result
shares an immutable forward graph and supports independent repeated pullbacks.

`powerObjective(incidents, weights, fromBottom)` accepts K incident vectors,
K real `{R,T,A}` weight triples and K side flags. It returns
`DifferentiablePowerObjective {value, powers, gradient}` with one reverse traversal
of the weighted sum. An axis with one partition in every layer conserves its
harmonic index: uniform and aligned lamellar stacks automatically use independent
graphs for these harmonic blocks. Shared material, boundary and thickness gradients
are summed; `doublings()` reports each layer's maximum over blocks. Equal-valued
independent cells are never merged. The full S matrices retain the original order.

This entry uses existing CPU/MKL kernels. Its analytic reverse rules live in
`matrix.cpp`, coupled Li transforms in `fourier.cpp`, joint longitudinal
elimination in `layer.cpp`, short-interval scattering and doubling in
`smatrix.cpp`, and orchestration/power objectives in `solver.cpp`. No finite
differences or eigenderivatives are used in production. Input scope, fixed
variables, port conventions and singularity handling are documented in
[the Python/native workflow](workflow_api.md#原生自动微分与磁电耦合).

`detail::MatrixTape::principalPivot(a, indices)` implements the signed principal
pivot transform for arbitrary distinct indices of a square complex matrix, with
an analytic pullback. The selected principal block must be invertible; an empty
index set is the identity and selecting all indices gives the inverse. Li
factorization uses this general primitive to avoid retaining intermediate graphs.
Double-precision propagation uses a square-norm bound with a rounding guard and
solves the rational scattering equations directly; these optimizations do not
depend on material names, particular geometries or selected objective functions.

## 目录

逐级偏振强度新增 `RcwaSolver::solveDiffractionMueller(fromBottom=false, incidentOrder={})`
和 `PreparedStackSolver::solveDiffractionMueller(thicknesses, fromBottom=false, incidentOrder={})`。
返回 `std::vector<DiffractionMuellerResult>`；`mueller` 为行主序 4×4 实数功率矩阵，
保留 `order/reflected/propagating/fromBottom/kNormalized/thetaDeg/phiDeg`。
`std::nullopt` 计算两侧入射。`jonesToMueller(std::array<Complex,4>)` 位于 `physics.hpp`，
Stokes 约定为 `[I, |s|²-|p|², 2 Re(conj(s)*p), 2 Im(conj(s)*p)]`。
无损倏逝级为零矩阵；不支持功率归一化的出射介质为 NaN。详见
[Mueller 与部分偏振](simulation_api.md#衍射-mueller-矩阵与部分偏振)。

- [热辐射接口](#热辐射接口)
- [C++ API](#c-api)
- [Basic Spectrum solve](#basic-spectrum-solve)
- [Solver Configuration](#solver-configuration)
- [Materials](#materials)
- [Layer Types](#layer-types)
- [Fourier 收敛](#fourier-收敛)
- [Batch Spectra](#batch-spectra)
- [SpectrumResult](#spectrumresult)
- [C++ S-Parameter API](#c-s-parameter-api)
- [C++ Field API](#c-field-api)
- [公共原生扩展](#公共原生扩展)
- [收敛扫描](#收敛扫描)
- [映射与 Bloch 模态](#映射与-bloch-模态)
- [PWEM 接口](#pwem-接口)
- [C++ 完整高层接口](#c-完整高层接口)
- [`rcwa::RcwaSolver` 配置与结构方法](#rcwarcwasolver-配置与结构方法)
- [`rcwa::RcwaSolver` 求解方法](#rcwarcwasolver-求解方法)
- [C++ 厚度复用](#c-厚度复用)
- [C++ 主要输入与结果类型](#c-主要输入与结果类型)
- [C++ 材料模型函数](#c-材料模型函数)
- [C++ 头文件索引](#c-头文件索引)

## C++ API

下游 CMake 项目可用 `add_subdirectory` 引入本仓库并链接 `rcwa::rcwa`。
构建命令见[构建与验证](workflow_api.md#构建与验证)。

Include the solver header:

```cpp
#include "rcwa/solver.hpp"
```

## Basic Spectrum solve

Use `rcwa::RcwaSolver` for a single wavelength and polarization:

```cpp
rcwa::RcwaSolver solver;
solver.setWavelength(1.0);
solver.setIncidence(5.0, 0.0);
solver.setHarmonicCount(81, rcwa::LatticeTruncation::Circular);
solver.setSuperstrate(rcwa::Material::air());
solver.setSubstrate(rcwa::Material::air());
solver.setPolarization(rcwa::Polarization::TE);

const rcwa::SpectrumResult spectrum = solver.solveSpectrumOnly();
```

Global convention: fields have time dependence `exp(-i omega t)`. Finite
layers are stacked along solver `+z`. The
superstrate is the incident half-space at `z < 0`; by default this is `Air`,
not `Vacuum`. The first finite layer starts at `z = 0`, additional layers
follow in `addLayer` order toward `+z`, and the substrate starts after the
last finite layer. `theta` is measured from solver `+z`; `phi` is the in-plane
azimuth from `+x` toward `+y`, so the incident zero order obeys
`kx/k0 = n_inc sin(theta) cos(phi)` and
`ky/k0 = n_inc sin(theta) sin(phi)`. The incident superstrate is required to
be isotropic, lossless, and to have a positive real refractive index, so
`n_inc` is real. Injection from a lossy, active, or anisotropic half-space is
rejected because TE/TM far-field incident power is not uniquely normalized.
The substrate and finite layers may still be lossy or anisotropic. Passive constitutive models therefore
have positive-semidefinite loss (`Im(epsilon) >= 0` in the scalar case), and a
downward evanescent mode has `Im(kz) > 0`. Material tensor components, magnetic
field directions, source angles, fields, and S-parameters all use this one
coordinate convention; paper coordinates must be converted when parameters
are entered, not by changing solver signs internally.

`theta_deg` must be strictly between `-90` and `90`. Negative theta is a
signed-angle convenience used by the nonreciprocal examples; `(-theta, phi)`
represents the same transverse wavevector direction as
`(+theta, phi + 180 deg)`. `phi_deg` is periodic and is reduced modulo
`360 deg` before trigonometric evaluation.

## Solver Configuration

`RcwaSolver` stores one stack definition and one current solve state.

The complete method signatures are listed in [C++ configuration](#rcwarcwasolver-配置与结构方法).

Harmonic count and explicit harmonic orders are mutually exclusive. Calling one
mode resets the other.

`Polarization::Both` solves equal-amplitude TE and TM incidence and reports the
combined power response. Use explicit `{TE, TM}` batches when separate TE and
TM rows are needed.

`Polarization::LCP` and `Polarization::RCP` use coherent zero-order circular
states in the solver's TE/TM basis:

```text
LCP = (TE + i TM) / sqrt(2)
RCP = (TE - i TM) / sqrt(2)
```

Circular spectra are computed from the complex S-matrix amplitudes before
power summation, so TE/TM conversion and interference terms are retained.

## Materials

Common material constructors:

```cpp
#include "rcwa/material.hpp"

auto air = rcwa::Material::constant("Air", {1.0, 0.0});
auto si = rcwa::Material::fromIndex("Si", {3.48, 0.0});
auto tensor = rcwa::Material::anisotropic(
    "uniaxial",
    rcwa::Tensor3::diagonal({2.25, 0.0}, {2.25, 0.0}, {2.56, 0.0}));
```

Use `Material::dispersive()` or `Material::anisotropicDispersive()` when the
permittivity depends on wavelength.

### 构造、查询与模型工厂

`Material` 的完整高层方法如下：

| 方法 | 说明 |
| --- | --- |
| `Material()` | 构造名为 `unnamed` 的单位 epsilon/mu 材料。 |
| `Material::constant(name, epsilon, mu={1,0})` | 常数各向同性材料。 |
| `Material::fromIndex(name, nComplex)` | 由复折射率建立 `epsilon=n^2, mu=1` 的材料。 |
| `Material::tabulatedIndex(name, wavelengthsUm, refractiveIndices, extrapolation=Error)` | 由严格递增的波长与复折射率样本建立线性插值材料。 |
| `Material::fromNkFile(name, path, wavelengthScaleToUm=1, extrapolation=Error)` | 在 C++ 后端读取无表头三列 `wavelength n k` 文件并建立插值材料。 |
| `Material::dispersive(name, DispersionFn)` | 回调按波长返回标量 `(epsilon, mu)`。 |
| `Material::anisotropic(name, epsilon, mu=I)` | 常数 `Tensor3` 材料。 |
| `Material::anisotropicDispersive(name, TensorDispersionFn)` | 回调按波长返回 `(epsilonTensor, muTensor)`。 |
| `Material::vacuum()` / `Material::air()` | 单位介质便捷工厂。 |
| `name() const` | 返回材料名。 |
| `epsilon(wavelengthUm=1)` / `mu(wavelengthUm=1)` | 返回标量值；仅适用于标量材料。 |
| `tensors(wavelengthUm=1)` | 返回 `(Tensor3 epsilon, Tensor3 mu)`。 |
| `epsilonTensor(wavelengthUm=1)` / `muTensor(wavelengthUm=1)` | 分别返回完整张量。 |
| `passivity(wavelengthUm=1)` | 返回 `MaterialPassivityResult`。 |
| `refractiveIndex(wavelengthUm=1)` | 返回标量材料的复折射率。 |
| `isDispersive() const` | 是否包含标量或张量色散回调。 |

`material.hpp` 为每个可参数化模型提供 `...ModelParameters`、
`default...ModelParameters(model)` 和 `builtinMaterialModel(name, model,
parameters)` 重载。模型族为 `GrapheneKubo`、`Drude`、
`PhononPolariton`、`YIG`、`WSM`、`BP`、`MagnetoDrude`、
`LorentzDrude`；无参数内置材料还包括 `Air`、`Si`、
`Ge` 和 `MoS2`。模型选择只由 `model` 决定，`name` 仅为材料标签。

磁化载流子模型的 C++ 接口为 `MagnetoDrudeModelParameters`、
`isMagnetoDrudeMaterialModel(model)`
以及 `builtinMaterialModel(name, "MagnetoDrude", parameters)`。
参数结构的字段、默认值与单位如下：
默认参数直接通过 `MagnetoDrudeModelParameters{}` 构造。

| 字段 | 默认值 | 单位与约束 |
| --- | --- | --- |
| `magneticFieldT` | 0.0 | T；有限实数，正号表示 +y |
| `epsInf` | 12.37 | 无量纲；有限实数 |
| `carrierDensityCm3` | 7.8e17 | cm^-3；正有限值 |
| `effectiveMassRatio` | 0.033 | 相对电子质量；正有限值 |
| `dampingRateRadS` | 1.55e11 | rad/s；正有限值 |
旧 C++ 类型与函数名不再提供；`DrudeModelParameters` 仅用于 `Drude`，
两种参数结构传给另一种模型时均抛出 `std::invalid_argument`。

`materialPassivity(epsilon, mu)` 和 `Material::passivity(wavelengthUm)` 返回
`MaterialPassivityResult`，包含 epsilon/mu 损耗算子的最小本征值、数值容差和
`passive` 标志。

### PML 材料

`coordinateStretchMaterial(base, stretchX={1,0}, stretchY={1,0}, stretchZ={1,0}, name="")`
和 `pmlMaterial(base, stretchX={1,0}, stretchY={1,0}, stretchZ={1,0}, name="")`
声明于 `rcwa/material.hpp`，返回坐标拉伸后的 `Material`。
参数 `base` 为原材料，三个 stretch 参数为复数拉伸因子，默认均为单位拉伸。
两种接口使用相同的坐标拉伸张量规则。

## Layer Types

Finite layers are stacked along `z`. Periodicity is in the `x/y` plane.

| Type | Use |
| --- | --- |
| `UniformLayer` | Uniform isotropic or anisotropic finite layer. |
| `GratingLayer` | 1D binary grating with ridge/groove materials, fill factor, period, optional `ridge_offset_um`, and thickness. |
| `AdaptiveTaperedGratingLayer` | VarRCWA-inspired helper for sidewall-sloped or trapezoidal 1D gratings; expands to `GratingLayer` slices and preserves `ridge_offset_um`. |
| `AdaptiveProfiledGratingLayer` | Generalized VarRCWA-inspired helper for measured or nonlinear sidewall profiles; expands to `GratingLayer` slices and preserves `ridge_offset_um`. |
| `PeriodicLayer2D` | Explicit sampled material cells on one `period_x_um` by `period_y_um` lattice. |
| `PatternedLayer2D` | Background plus circle, rectangle, ellipse, ring, rounded rectangle, capsule, cross, trapezoid, or polygon regions. |
| `ConductorLayer` | Internal PEC/PMC plate, optionally perforated by non-overlapping rectangular apertures or infinite slits with isotropic filling. |
| `PrecomputedPeriodicLayer2D` | Cached tensor Fourier matrices for repeated solves. |

`PrecomputedPeriodicLayer2D` inputs must provide complete factorized epsilon
  and mu Q blocks plus their zz-inverse blocks. Missing blocks raise an error;
  the solver no longer substitutes ordinary material convolution implicitly.

All patterned and conductor layers in one solve must use the same `x/y` lattice. Mixed
periods are rejected. Later regions override earlier regions.

Internal ideal conductors use `ConductorLayer` / `ConductorAperture` from
`rcwa/conductor.hpp`, appended with `RcwaSolver::addConductorLayer`. They impose
PEC (`E_t=0`) or PMC (`H_t=0`) boundary conditions directly; no large finite
permittivity is introduced. Empty `apertures` gives a solid plate with zero
transmission from either side. Layers may have zero or positive thickness and
may be interleaved with dielectric layers or other conductor layers.
Touching layers impose both layers' aperture constraints on a common Fourier
tangential field, following the internal G-matrix interface equations.
This includes direct PEC-to-PMC contact. No additional modes are introduced on
the geometric aperture intersection. At low truncations, different-size holes
can consequently give total reflection despite having a geometric overlap;
agreement at fixed orders does not establish physical convergence.
The ordinary scatter cascade handles separated layers.

Each aperture has `material`, `center`, full `widthsUm`, `modeOrderX`, and
`modeOrderY`. Width **greater than** the corresponding period, including
positive infinity, means an infinite slit direction. Width **equal to** the
period retains a metal wall at the periodic boundary. Both widths greater
than the periods reduce exactly to a homogeneous film. Apertures are aligned
with the x/y axes, may cross the cell boundary, and must not overlap each other
or periodic copies of other apertures. Fillings must be passive, finite,
nonzero isotropic epsilon/mu; different holes may have different dispersive
materials. Anisotropic aperture fillings and arbitrary curved/rotated holes
are not part of this rectangular-waveguide implementation.
Complex exterior Bloch wavevectors are supported through direct S parameters
and `RcwaSolver::solveExcitedFieldGrid` with `FieldExcitation`. The two
halfspaces must have finite nonzero isotropic epsilon/mu; finite dielectric
layers may have anisotropic tensors. For complex wavevectors the forward and
dual aperture Fourier integrals are evaluated independently,
`sc/scm` formulation, rather than taking a Hermitian adjoint at the same Bloch
wavevector. The exceptional nonzero slit waveguide vector satisfying
`kx^2+ky^2=0` is rejected because the present aperture TE/TM basis coalesces
there; it is not a TEM mode. This restriction does not apply to homogeneous
dielectric layers, which use independent Cartesian polarizations in that case.

The solver uses TE/TM waveguide modes (including the slit TEM mode), analytic
sine/cosine-to-Fourier overlaps, and stable two-port scattering. Exact aperture
cutoff is evaluated with a regularized limiting expression. `modeOrderX/Y`
specify the maximum standing-wave index; zero automatically selects
`2 * corresponding Fourier order + 1`, matching the retained Fourier orders
along that axis (for example, `setHarmonicOrders(2,2)` selects maximum indices `(5,5)`).
Infinite directions use the retained
Bloch harmonics. Increase both Fourier orders and aperture mode orders when
checking convergence. Zero-thickness screens also allow more aperture modes
than exterior channels; redundant constraints use a consistent minimum-norm
solve. If the aperture Fourier span fills all exterior channels, a screen can
become fully transmitting at that truncation. Inspect convergence
of both bases before interpreting a screen or a touching-layer junction.

接在已配置 `solver` 后，可添加周期为 1 um 的空气矩形孔板：

```cpp
rcwa::ConductorLayer screen;
screen.thicknessUm = 0.2;
screen.boundary = rcwa::PerfectBoundary::PEC;
rcwa::ConductorAperture aperture;
aperture.material = rcwa::Material::air();
aperture.widthsUm = {0.4, 0.3};
aperture.modeOrderX = 2;
aperture.modeOrderY = 2;
screen.apertures.push_back(aperture);
solver.addConductorLayer(screen);
```

Spectrum, diffraction, S-parameters, passive thermal channels, and field-grid
APIs use this internal-layer route. Fields inside apertures are reconstructed
from analytic waveguide modes, with exactly zero fields inside the conductor.
`computeConductorModes` returns `LayerModes` with aperture propagation and
auxiliary homogeneous port data. A finite material tensor convolution does
not exist for an ideal conductor.
`solveSpectrumWithPerfectBoundary` terminates only the bottom port;
it is separate from inserting a `ConductorLayer` inside a stack.

With `PatternedLayer2D::preferAnalytic=true` (the default), contained ellipses,
annuli, rounded rectangles, capsules, rotated rectangles and simple polygons (including crosses and
trapezoids) use exact **direct epsilon/mu Fourier coefficients**. Ellipses use
`2 J1(t)/t`, rings subtract the inner disk, and polygons use a closed-form
edge integral. Rounded rectangles and capsules use straight-edge integrals
and a convergent Jacobi-Anger (Bessel) series for circular arcs; its tail is
truncated at floating-point precision, independently of the boundary vertex
count and sampling grid. Translation contributes `exp(-i dot(G, center))`; rotations act on the
wavevector in the shape's local frame. The geometry coefficients are shared
by all epsilon/mu tensor components.

This path conservatively requires disjoint bounding boxes. A circular hole
inside an annulus is also supported, with its own material. Overlapping,
nested, or cell-crossing shapes otherwise retain the periodic sampled route
and its material override ordering. Set `preferAnalytic=false` in
C++ to compare with the sampled direct convolution.

**Direct Fourier integration and Li factorization are separate.** The default
ordered y-then-x Li blocks for curved/oblique interfaces still use a
piecewise-constant grid. `metadata.analyticDirectConvolution` identifies the exact direct coefficients;
`factorizationUsesSampledGeometry` / `requiresJointConvergence` stay true when
the Li blocks or polarization vector field still depend on discretization.
A closed-form direct transform alone does not eliminate the joint geometry /
harmonic convergence study. Kottke uses its own subpixel averaging formulation.

Axis-aligned rectangles and crosses keep exact cell partitions for both direct
convolution and ordered Li factorization. Circles keep the
existing area-normalized nested-rectangle route by default; their explicit
`analyticCircularGeometry` option remains available.

```cpp
rcwa::PatternedLayer2D layer;
layer.background = rcwa::Material::vacuum();
layer.regions.push_back(rcwa::PatternRegion::ellipse(
    rcwa::Material::constant("inclusion", {4.0, 0.0}),
    {0.05, 0.0}, 30.0, {0.20, 0.10}));
// No analyticCircularGeometry flag is needed for native ellipses/rings/polygons.
```

`PatternRegion` constructors use micrometres and counterclockwise angles in
degrees. `capsule(..., length, radius)` uses the total tip-to-tip length and is
centered at `center`. `cross(..., halfwidths, armHalfwidths)` uses the overall
x/y half-extents and the vertical-arm x / horizontal-arm y halfwidths.
`trapezoid(..., vertices)` accepts four local vertices in boundary order with
a parallel opposite pair; the constructor applies the centre and rotation.
A native `ring` leaves its inner hole transparent to earlier regions/background.
若要指定孔内材料，需显式追加内圆区域。

### 函数边界图案

使用 `PatternRegion::functionBand(material, center, angleDeg, x, lower, upper)`，
接受采样向量并返回已校验的 Rectangle 或 Polygon，可追加到 `PatternedLayer2D::regions`。

## Fourier 收敛

使用 `FourierConvergenceOptions::liOrder = LiOrder::Auto`，随后调用
`solver.setFourierConvergenceOptions(options)`；`tensorFourierMatricesFromSamples2d`
的两个重载也接受末尾可选的 `LiOrder` 和 `std::optional<LiOperatorOrders>` 参数。
逐算子设置为 `FourierConvergenceOptions::liOperatorOrders`，数组元素使用 `LiOrder` 枚举。

已预计算的 Fourier 块与准备栈均是冻结结果；修改 Li 顺序后须重新准备。
曲线及斜边界的 Li 块仍需联合检查几何分辨率和谐波阶数收敛。

## Batch Spectra


Use the batch wavelength API for high-throughput spectra:

```cpp
std::vector<double> wavelengths{16.4, 16.5, 16.6};
std::vector<rcwa::Polarization> pols{
    rcwa::Polarization::TE,
    rcwa::Polarization::TM,
};

std::vector<rcwa::SpectrumResult> rows =
    solver.solveSpectrumBatchOnly(wavelengths, pols, 20);
```

The result order is wavelength-major. For each wavelength, results appear in
the same order as `pols`. Internally each wavelength builds one prepared stack
and shares it across the requested polarizations.

For one wavelength with multiple polarizations, call
`solveSpectrumOnlyForPolarizations(pols)`.

For sparse angle/polarization requests, use the pair batch API. This is useful
for circular-emission maps where one handedness is sampled on one half-angle
range and the opposite handedness is sampled on the other:

```cpp
std::vector<rcwa::SpectrumAnglePolarization> requests{
    {-10.0, rcwa::Polarization::LCP},
    {-5.0, rcwa::Polarization::LCP},
    {0.0, rcwa::Polarization::LCP},
    {0.0, rcwa::Polarization::RCP},
    {5.0, rcwa::Polarization::RCP},
    {10.0, rcwa::Polarization::RCP},
};

std::vector<rcwa::SpectrumTotalsResult> rows =
    solver.solveSpectrumBatchTotalsForAnglePolarizations(
        requests,
        90.0,
        wavelengths,
        20);
```

`SpectrumAnglePolarization` contains `thetaDeg` and `polarization`. Result
order is request-major, then wavelength-major. Internally, equal `thetaDeg`
requests are grouped, so the example above solves the normal direction once
and computes LCP/RCP from the same prepared stack and TE/TM incident channels.
The same grouping is available with diffraction-order output through
`solveSpectrumBatchForAnglePolarizations()`.

## SpectrumResult

`SpectrumResult` contains diffraction-order and total power data:

| Field | Meaning |
| --- | --- |
| `rOrders`, `tOrders` | Reflection and transmission efficiencies for retained orders. |
| `centerIdx` | Index of the zero diffraction order. |
| `R0`, `T0` | Zero-order reflection and transmission efficiencies. |
| `rTotal`, `tTotal` | Total reflected/transmitted interface flux, normalized by incident flux. Transmission includes power entering a lossy substrate. |
| `conservation` | Power conservation diagnostic returned by the solver. |
| `wavelengthUm`, `thetaDeg`, `phiDeg` | solve state used for the row. |
| `N` | Number of retained harmonics. |

Finite-stack absorption is computed as `1 - rTotal - tTotal`. These C++ member
names differ from the Python structured-array field names. `conservation` is
`rTotal + tTotal`; it is not an independent error estimate and need not equal
1 for absorbing finite layers.

## C++ S-Parameter API

Use `solveSParameters()` when complex scattering amplitudes are needed
without running the spectrum or field-plane entry points:

```cpp
const rcwa::SParameterResult s = solver.solveSParameters();
```

The returned `S11`, `S12`, `S21`, and `S22` matrices use the usual two-port
scattering convention:

```text
[outgoing top, outgoing bottom]^T =
[[S11, S12], [S21, S22]] [incident top, incident bottom]^T
```

Each block has shape `(2 * N, 2 * N)`, where `N` is the number of retained
harmonics. Channels `0..N-1` are TE for `orders[channel]`; channels `N..2N-1`
are TM for `orders[channel - N]`. Values are complex amplitude coefficients,
not power efficiencies. Power spectra still use the existing flux-normalized
`solveSpectrumOnly()` and the spectrum batch APIs. TE/TM channel labels describe
isotropic exterior bases; anisotropic exterior columns are the solver's modal
basis and must not be interpreted as physical s/p Jones amplitudes.

## C++ Field API

`E/Ex/Ey/Ez` 使用求解器的电场振幅尺度，`H/Hx/Hy/Hz` 使用模态求解器
归一化后的磁场分量。没有显式完成磁场单位换算时，不应将 `|E|` 与 `|H|` 作为
同单位物理量共用绘图尺度。

The compact C++ entry point derives the plane, periodic bounds, finite-stack
depth, and sampling resolution from the configured solver:

```cpp
rcwa::FieldSamplingOptions options;
options.components = {rcwa::FieldComponent::Hy};
const auto request = solver.makeFieldPlaneRequest(options);
const rcwa::FieldGridResult field = solver.solveFieldGrid(request);
```

Override only the values needed for a particular analysis:

```cpp
rcwa::FieldSamplingOptions options;
options.components = {rcwa::FieldComponent::Hy};
options.uPoints = 241;
options.vPoints = 301;
options.paddingBeforeUm = 2.0;
options.workers = 8;

const rcwa::FieldGridResult field =
    solver.solveFieldGrid(solver.makeFieldPlaneRequest(options));
```

`solveFieldGrid(request)` accepts a `FieldPlaneRequest`; use
`makeFieldPlaneRequest(options)` to resolve automatic sampling first. Overloads
with a second `PlaneWaveExcitation` argument preserve arbitrary coherent s/p
amplitudes, incident order and incident side.

For complete coordinate control, the existing explicit request remains
available:

```cpp
rcwa::FieldPlaneRequest request;
request.plane = rcwa::FieldPlane::XZ;
request.uMinUm = -4.15;
request.uMaxUm = 4.15;
request.uPoints = 161;
request.vMinUm = 0.0;
request.vMaxUm = 7.1;
request.vPoints = 181;
request.fixedUm = 0.0;
request.components = {rcwa::FieldComponent::E, rcwa::FieldComponent::H};
request.workers = 8;

const rcwa::FieldGridResult field = solver.solveFieldGrid(request);
```

The request uses global coordinates, with `z = 0` at the top of the first
finite layer. Negative `z` samples the incident half space. `z` beyond the
finite stack samples the transmission half space.

Plane coordinate mapping:

| Plane | `u` axis | `v` axis | `fixedUm` |
| --- | --- | --- | --- |
| `XY` | `x` | `y` | `z` |
| `XZ` | `x` | `z` | `y` |
| `YZ` | `y` | `z` | `x` |

Valid components are `Ex`, `Ey`, `Ez`, `E`, `Hx`, `Hy`, `Hz`, and `H`.
Aggregate `E` and `H` are magnitudes of their vector components.

`FieldGridResult.values` is ordered by requested component, then `iv`, then `iu`.
Coordinates and layer metadata are stored once in `uUm`, `vUm`, `fixedUm`,
`layerIndexByV` and `zLocalUmByV`.

### 场与观测约定

使用 `PlaneWaveExcitation`、`solveIncidentSpectrum` 和场/功率/吸收重载；
均匀结构需要通过 `setPeriod({px,py})` 设置非零级次所用的周期。

`solveDiffractionJones(fromBottom, incidentOrder)` 返回逐阶 Jones 结果；
`fromBottom=std::nullopt` 共用一次模态准备与级联，先返回顶部入射，再返回底部入射。

`DiffractionJonesResult` 定义于 `results.hpp`。

`solveRepeatedSParameters(repetitions)`, `repeatSMatrix`, and
`cascadeSMatrix`. Low-level cascade callers must supply identical adjacent port
bases.

`sampleMaterials(points)` returns
`MaterialSample` values and rejects opaque precomputed Fourier layers when
their interior is queried because they lack material geometry.

相干场求解使用 `RcwaSolver::solveExcitedFieldGrid(request, excitation)`;
激励类型声明于 `rcwa/excitation.hpp`，求解方法声明于 `rcwa/solver.hpp`。

使用 `solveExcitedPowerDensity(points, excitation)` 和
`solveExcitedLayerAbsorption(excitation, options)`。

`solver.setFieldReconstruction(rcwa::FieldReconstruction::Continuous)`.

## 公共原生扩展

以下算法均属于静态库 `rcwa`，可直接在 C++ 中使用。

| C++ 入口（命名空间 `rcwa`） | 参数/结果约定 |
| --- | --- |
| `piecewiseConvolution(boundaries, values, order, period)` | 返回分段 Fourier 卷积 `Matrix`。 |
| `projectModes(samples, basis, components, weights={}, rcond=-1)` | `samples` 为 `P×C`，`basis` 为 `(P*C)×M` 的按点/分量展平矩阵；返回 `LeastSquaresResult`，系数为 `M×1`。 |
| `projectFieldSamples(points, electric, orders, period, bloch={}, weights={}, quadrature=false)` | 返回 `LeastSquaresResult`，系数为 `N×2`。 |
| `fieldOverlap(first, second, weights, normal, reciprocity=false)` | 场数组按点展平为 `6P`，返回 `Complex`。 |
| `sourceResponseMatrix(sources, planeOffset, quadrature, evaluate)` | 回调签名 `Matrix(std::size_t source, const std::vector<Vec3>& points)`，返回 `P×6` 场；函数返回源响应 `Matrix`。 |
| `solveSourceFeedback(response, susceptibility, drive)` | 返回 `FeedbackResult`，含 amplitudes/field/relativeResidual/suppliedPower/condition。 |
| `findComplexRoot(function, seeds, options={})` | `seeds` 为复数向量，默认使用 `RootOptions{}`；返回 `RootResult`。 |
| `findZerosPoles(function, bounds, zeroAttempts=12, poleAttempts=12, seed=0, options={})` | `ZerosPolesResult`，包含零点、极点和 `RootAttempt` 列表。 |
| `contourCount(function, contour, maxPhaseStep=pi/2)`、`qualityFactor(pole, wavelength=false)` | 返回整数计数/实数 Q。 |
| `qualityFromThicknessPoles(wavelengths, poles, height=std::nullopt)` | 返回 `(wavelengthPole,height)`，Q 需另调 `qualityFactor(wavelengthPole,true)`。 |
| `measurePeak(x, y, window=std::nullopt)` | 返回 `PeakMetrics`，成员名使用 camelCase。 |
| `planarSurfacePlasmon(metalEpsilon, dielectricEpsilon, wavelengthUm, kyNormalized={})` | `physics.hpp` 中的非磁性平面 TM 表面模解析解，返回 `SurfacePlasmonResult`。 |
| `interpolateScattering(samples, table, points, matrixRows, matrixColumns, method="cubic", representation="reciprocal", reference=std::nullopt)` | `table` 按样本作行，其余轴展平作列；返回同样布局的 `Matrix`。 |
| `mappedWavevectors(orders, period, wavelength, bloch={}, maps={})`、`mappedMaxwellOperator(tensors,kx,ky)`、`mappedModes(tensors,kx,ky)` | `maps` 为两项可选 `CoordinateMap`；映射快照见[映射与 Bloch 模态](#映射与-bloch-模态)。 |
| `invariantOperator(const InvariantLayer&)`、`invariantScattering(layer, thickness, top={1,1}, bottom={1,1})` | `InvariantLayer` 汇集分段材料、阶数、周期、波长、角度、Bloch 和可选 mapping。 |
| `MappedStack(tensors, orders, period, wavelength, bloch={}, maps={}, reconstruction=FieldReconstruction::Fourier, tilt={})` | 显式传入公共有序谐波基；`modes()`、`scattering(thicknesses)`、`solve(thicknesses,top={},bottom={},sheets={})`；面源为 `MappedCurrentSheet{z,currents,host}`；支持 `projectIncident/projectCurrents/pointSheet`；受激快照提供 `fields/poynting/flux/powerDensity`、上下迹及边界/源深度。磁盘预算使用当前 `ComputationScope`。 |
| `DiskWorkspace(directory={}, memoryBudget=67108864, blockSize=128)` | 公共磁盘矩阵工作区；`read/write/block` 使用起点与尺寸。`DiskScattering` 为按 S11/S12/S21/S22 排列的四项数组。 |
| `ScanStore(directory, configuration, solverId)` | 字符串键和二进制字符串载荷；`get(point)` 返回 `optional<string>`，`put(point,payload)` 首次发布后保留旧值，`close()` 关闭。 |
| `sha256Bytes(bytes)`、`fileSha256(path)`、`solverFingerprint(files)`、`validateMaterialProvenance(path,hash,range,wavelengths,clamp=false)` | 原生校验与来源记录工具；不依赖 Python 序列化。 |
| `combineDirectionalSpectra(spectrum,forwardChannels,reverseChannels,forwardAngle,reverseAngle)` | 输入 `DirectionalSpectrumRow` 向量，返回 `PairedSpectrumRow` 向量。 |
| `materialTensorComponentRatio(material,wavelengths,numerator={0,2},denominator={0,0})` | 按波长返回张量分量模值比 `std::vector<Real>`。 |
| `bismuthIronGarnetEpsilon(wavelengthUm,parameters={})` | 接受 `BismuthIronGarnetParameters`，返回 `Tensor3`；默认使用 `BismuthIronGarnetParameters{}`。 |
| `trackBandFrame(solution, options={}, previous=nullptr)` | 按 `BandTrackingOptions` 跟踪单个 `ModeSolution`，返回 `BandFrame`；迭代调用以串联波长或 Bloch 路径。 |
| `ResonanceProblem::solveModes(initial, options={}, previous=nullptr)` | 复频出射极点的独立零空间模态列表；半单简并模态的 `multiplicity>1`，`previous` 可选用于连续求根的奇异向量选择。`solve` 仅返回简单极点。 |
| `ResonanceMode::radiationChannels()` | 返回 `std::vector<RadiationChannel>`，按侧和谐波列出 `top, order, teFlux, tmFlux, relativeAmplitude`。参见[开放通道约定](modes_api.md#开放超表面复频能带)。 |
| `ResonanceProblem::search(bloch, range, depth, quadrature=8, options={})` | 在单个约化波矢自动搜索出射极点，实频范围及衰减深度均以 k0（rad/µm）表示。返回 `PoleSearch` 的 modes、evaluations、candidates 和 status。 |
| `metasurfaceBands(problem, vertices, pointsPerSegment, range, depth, options={})` | `MetasurfaceOptions` 配置 quadrature、minimumOverlap、storeModes、seeds、seedPoint。range、depth 和 seeds 均使用 k0（rad/µm）。空 seeds 逐点搜索，有初值时从 seedPoint 双向追踪。`vertices` 为每行两列的 `std::vector<std::vector<Real>>`。从 `ResonanceBandResult.path` 读取 points、distance、vertexIndices，详见[搜索判据](modes_api.md#开放超表面复频能带)。 |
| `ResonanceProblem::withBloch(bloch, referenceK0={})` / `period()` | 复用有限层本构回调、厚度、传播分段和谐波基，重设面内约化 Bloch；可选 `referenceK0` 重设正实频出射锚点，省略时沿用原参考频率。period 返回 µm 周期。 |
| `ResonanceMode::trackingVector()` | 传播段中点的归一化 Fourier 切向场向量，以段厚度平方根加权，供分支匹配复用。 |
| `reciprocalPath(vertices, pointsPerSegment, reciprocalVectors={})` | `bands.hpp` 中的一至三维公共路径采样；返回展平坐标、累计距离和顶点下标。可选倒格矢按行排列；PWEM 前端与开放共振扫描复用此实现。 |
| `guidedSlabBands(period, thickness, core, top, bottom, vertices, pointsPerSegment, harmonics, polarization)` | `GuidedSlabResult` 共用 path 和 harmonics。每个 `spectra` 元素含 polarization、列索引 indices (m,n,垂直阶数) 和按点优先的 k0。`Polarization::Both` 依次返回 TE、TM。输入为折射率和 µm 尺寸。 |
| `PwemCrystal::reciprocalVectors()` | 返回按行排列的 D×D 倒空间基矢，满足实空间基矢与倒格矢点积为 2πδᵢⱼ，直接用于 `reciprocalPath`。 |

头文件位置见 [C++ 头文件索引](#c-头文件索引)。

`sourceResponseMatrix` 接收 C++ 场求解回调，`findComplexRoot` 接收
`std::function<Complex(Complex)>`；二者均可接入任意求解器或解析模型。
场投影使用秩揭示 SVD，报告秩、残差和条件数。

```cpp
#include "rcwa/fourier.hpp"
#include "rcwa/spectrum.hpp"

auto convolution = rcwa::piecewiseConvolution({-.5, 0., .5}, {2., 1.}, 4, 1.);
auto root = rcwa::findComplexRoot(
    [](rcwa::Complex z) { return z * z - rcwa::Complex{2., .3}; }, {1.});
```

`ScanStore` 使用目录格式：校验配置和求解器身份后，每个结果经 SHA-256 校验，
通过同一文件系统中的目录重命名原子发布。不读取旧 SQLite 文件，也不提供格式迁移。
原子发布防止读取进程中断留下的半条记录；不宣称系统断电后的持久性保证。

光谱加速根据均匀层、图案层、张量结构、镜像对称性和外端口需求分流，
不会检查算例名、材料名或某个算例的尺寸/波长常量；不满足适用条件时使用通用求解路径。

### 收敛扫描

使用 `convergenceScan(evaluate, levels, absoluteTolerance, relativeTolerance, stableSteps, stopOnConvergence)`，
回调接收级别索引并返回固定长度 `std::vector<Complex>`；`ConvergenceResult.history` 保留数值和误差。

### 映射与 Bloch 模态

平移接口为 `translateSMatrix/translateGMatrix(matrix, orders, shiftUm, periodUm)`。

原生 `MappedStack::solve(heights, top={}, bottom={}, sheets={})` 返回 `MappedFieldSolution` 快照；
`sheets` 为 `std::vector<MappedCurrentSheet>`，包含 z、currents 和可选 `pair<Tensor3,Tensor3> host`。
`fields`、`poynting`、`flux`、`powerDensity` 的最后两个参数为 physicalCoordinates、upperTrace。
原生内存策略通过 `ComputationOptions.fieldMemory` 与 `ComputationScope` 设置。

非对称谐波范围使用 `HarmonicRanges`、`makeHarmonicBasisRanges` 和
`RcwaSolver::setHarmonicRanges`；范围必须包含零级，不兼容的镜像设置会报错。

`computeBlochModes` solves the generalized scattering eigenproblem by QZ:

```text
[S21   0] v = lambda [I  -S22] v,    v = [a_top; b_top].
[-S11  I]            [0   S12]
```

For a cell of height h, `F(z+h)=lambda*F(z)` with
`lambda=exp(i*k0*neff*h)`. The result includes
homogeneous `alpha`/`beta` and backward `residuals`. `sMatrixToTransferMatrix` is an explicit conversion and uses
the corrected forward ordering `[a_bottom;b_bottom]=T*[a_top;b_top]`, requiring
invertible transmission `S12`. Its blocks are not an internal port
layout; callers should use the documented field/port ordering.

## PWEM 接口

`rcwa::PwemCrystal` 声明于 `rcwa/pwem.hpp`，实现位于 `src/rcwa/pwem.cpp`。
它针对一至三维无限周期晶体求解，不使用 RCWA 的层、入射光或有限栈厚度。

| 原生入口 | 参数与结果 |
| --- | --- |
| `PwemCrystal(epsilon, sampleShape, periods, orders, latticeVectors={})` | epsilon 为展平的正实数标量采样，或三维实对称正定张量采样；晶格向量按行，使用 latticeVectors 时传空 periods。 |
| `dimension()` / `anisotropic()` / `planeWaveCount()` | 返回维度、是否张量、保留平面波数。 |
| `sampleShape()` / `periods()` / `orders()` | 返回相应向量的 const 引用。 |
| `solve(reducedK, polarization, bandCount=0, inverseRule=PwemInverseRule::Fourier, vectors=nullptr)` | 返回各带的 k0=ω/c。可选 `Matrix*` 接收周期场 Fourier 系数，每列一条带。标量有 N 行，矢量 H 有 3N 行，每个平面波按 x、y、z 排列。 |
| `sampleModes(reducedK, coefficients, fractionalPoints, polarization, periodicPart=false)` | 用已有系数在 P 个分数坐标点重建场，无需再次求解本征问题。坐标按点展平，每点 D 个实数。返回矩阵保留输入列数，标量为 P 行，矢量 H 为 3P 行。 |
| `solvePath(reducedK, pointCount, polarization, bandCount=0, inverseRule=PwemInverseRule::Fourier)` | 展平输入按路径点排列；返回 `PwemBands{pointCount,bandCount,k0}`，k0 按点优先、带其次排列。 |
| `berryCurvature(bounds, mesh, polarization, band=0, inverseRule=PwemInverseRule::Fourier)` | 二维孤立标量单带，band 从零开始；返回 `PwemBerry{flux,minimumGap}`。 |

`PwemPolarization::{TE,TM,Vector}` 分别表示 Hz 标量、Ez 标量和横向矢量 H。
`parsePwemPolarization(name)` 只接受 `"TE"`、`"TM"`、`"vector"`。
`PwemInverseRule::{Matrix,Fourier}` 选择卷积矩阵逆或逆介电函数 Fourier 卷积。
`bandCount=0` 表示全谱；三维仅支持 Vector。标量模态 TE 使用欧氏归一，
TM 使用介电卷积矩阵度量归一。矢量 H 按欧氏范数归一。在 q=0 时，两个声学模式选用 x、y 基。
采样坐标以介电数组的零号采样点为原点，完整场相位为 `exp(i 2π (G+k)·u)`，`periodicPart=true` 时省略 k。

`reducedK` 使用倒格基矢分数坐标。三维张量的 `sampleShape` 仍为
`{N1,N2,N3}`，每个采样点后接九个笛卡尔行优先分量。
Berry 的 `bounds={u_min,u_max,v_min,v_max}`，`mesh={Nu,Nv}` 计小网格而非顶点；
边界顶点显式求解，不直接回卷固定 G 系数，计算只保留相邻两行态。

## C++ 完整高层接口

应用代码通常只需包含：

```cpp
#include "rcwa/solver.hpp"
```

## `rcwa::RcwaSolver` 配置与结构方法

| 方法 | 说明 |
| --- | --- |
| `setWavelength(Real lambdaUm)` | 设置正波长。 |
| `state() const noexcept` | 返回 `const SolverState&`，只能读取；变更状态使用配置方法。 |
| `setPeriod(Vec2 periodUm)` | 设置公共 x/y 周期，纯均匀层的非零入射级次也需要它。 |
| `setComputationOptions(ComputationOptions options)` | 缓存、显式镜面、自动优化与稀疏乘法策略。 |
| `setHarmonicRanges(HarmonicRanges ranges)` | 设置含零的非对称矩形整数基。 |
| `setFieldReconstruction(FieldReconstruction value)` | 选择 `Fourier` 或 `Continuous`。 |
| `setIncidence(Real thetaDeg, Real phiDeg=0.0)` | 设置入射角。 |
| `setHarmonicCount(int harmonicCount, LatticeTruncation truncation=Circular)` | 使用目标谐波数。 |
| `setHarmonicOrders(int orderX, int orderY, LatticeTruncation truncation=Circular)` | 使用显式阶数。 |
| `setPolarization(Polarization pol)` | 设置 `TE/TM/Both/LCP/RCP`。 |
| `setFourierConvergenceOptions(FourierConvergenceOptions options)` | 设置完整 Fourier 收敛选项。 |
| `fourierConvergenceOptions() const` | 返回当前选项的 const 引用。 |
| `setSuperstrate(Material m)` / `setSubstrate(Material m)` | 设置两个半空间。 |
| `addLayer(LayerSpec layer)` | 追加任一 `LayerSpec` 变体。 |
| `addUniformLayer(Material mat, Real thicknessUm)` | 追加均匀层。 |
| `addGratingLayer(GratingLayer g)` | 追加一维层状光栅。 |
| `addAdaptiveTaperedGratingLayer(AdaptiveTaperedGratingLayer layer)` | 展开并追加线性锥度光栅。 |
| `addAdaptiveProfiledGratingLayer(AdaptiveProfiledGratingLayer layer)` | 展开并追加分段轮廓光栅。 |
| `addPeriodicLayer2d(PeriodicLayer2D layer)` | 追加显式采样二维层。 |
| `addPatternedLayer2d(PatternedLayer2D layer)` | 追加形状描述二维层。 |
| `addConductorLayer(ConductorLayer layer)` | 追加 PEC/PMC 板或孔层。 |
| `addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2D layer)` | 按值追加预计算 Fourier 层。 |
| `addPrecomputedPeriodicLayer2d(PrecomputedPeriodicLayer2DPtr layer)` | 共享指针版本，适合批量重复使用缓存。 |
| `clearLayers()` | 清空全部有限层，不改变半空间和当前求解状态。 |

## `rcwa::RcwaSolver` 求解方法

| 方法 | 返回值 |
| --- | --- |
| `solveSpectrumOnly() const` | 当前状态的 `SpectrumResult`。 |
| `solveSpectrumOnlyForPolarizations(polarizations) const` | 同一准备栈上的多个 `SpectrumResult`。 |
| `solveSpectrumBatchOnly(wavelengthsUm, polarizations[, workers]) const` | 波长主序、偏振次序的完整级次结果。 |
| `solveSpectrumBatchForAngles(thetaDegs, phiDeg, wavelengthsUm, polarizations[, workers]) const` | 角度主序批量完整结果。 |
| `solveSpectrumBatchForAnglePolarizations(requests, phiDeg, wavelengthsUm[, workers]) const` | 请求主序的角度/偏振配对结果。 |
| `solveSpectrumBatchTotalsOnly(wavelengthsUm, polarizations[, workers]) const` | 只返回零阶与总功率，减少内存。 |
| `solveSpectrumBatchTotalsForAngles(thetaDegs, phiDeg, wavelengthsUm, polarizations[, workers]) const` | 多角度 totals 版本。 |
| `solveSpectrumBatchTotalsForAnglePolarizations(requests, phiDeg, wavelengthsUm[, workers]) const` | 配对请求 totals 版本。 |
| `solveSParameters() const` | 完整两端口 `SParameterResult`。 |
| `solveRepeatedSParameters(std::uint64_t repetitions) const` | 相同外介质下重复有限栈的 S 参数。 |
| `solveDiffractionJones(std::optional<bool> fromBottom=false, HarmonicIndex incidentOrder={}) const` | `std::vector<DiffractionJonesResult>`，见[场与观测约定](#场与观测约定)。 |
| `solveSpectrumWithPerfectBoundary(PerfectBoundary boundary) const` | 底部 PEC/PMC 终止的 `SpectrumResult`。 |
| `solveSParametersWithPerfectBoundary(PerfectBoundary boundary) const` | 仅 S11 非零的四块 `SParameterResult`。 |
| `solveSParametersAnalyticContinuation(blochKxReduced, blochKyReduced, periodUm=nullopt) const` | 实数或复数直接 Bloch 波矢的模态 S 参数；可显式指定纯均匀堆栈的周期。 |
| `findAbsorptivityPeak(wavelengthMinUm, wavelengthMaxUm, polarization, gridPoints=65, refinements=5, workers=1) const` | 全区间逐级加密的吸收峰搜索。 |
| `solveZeroOrderAmplitudes() const` | 当前状态 `ZeroOrderAmplitudeResult`。 |
| `solveZeroOrderAmplitudesBatchOnly(wavelengthsUm[, workers]) const` | 零阶 Jones 振幅批量结果。 |
| `solveDirectionalThermalChannels() const` | 当前状态 `DirectionalThermalChannelResult`。 |
| `solveDirectionalThermalChannelsBatchOnly(wavelengthsUm[, workers]) const` | 定向热通道批量结果。 |
| `solveSpectrumThermalBatchForAngles(thetaDegs, phiDeg, wavelengthsUm, polarizations, workers) const` | 联合返回 `SpectrumThermalBatchResult`。 |
| `solveForwardReverseSpectrum(wavelengths, polarizations, angles, phiDeg, workersPerAngle=0) const` | 原生正反向光谱，参数约束见文末模块接口说明。 |
| `makeFieldPlaneRequest(const FieldSamplingOptions& options={}) const` | 将自动采样选项解析为完整坐标请求，不执行求解。 |
| `solveFieldGrid(const FieldPlaneRequest& request) const` | 返回自动推导截面的紧凑 `FieldGridResult`。 |
| `solveFieldGrid(request, const PlaneWaveExcitation& excitation) const` | 保留物理 s/p 振幅、入射级次与方向的场重载。 |
| `solveIncidentSpectrum(const PlaneWaveExcitation& excitation) const` | 任意配置单平面波的 `SpectrumResult`。 |
| `solveExcitedFieldGrid(const FieldPlaneRequest& request, const FieldExcitation& excitation) const` | 波束、Fourier 场与流源的相干叠加。 |
| `solveExcitedPowerDensity(const std::vector<Vec3>& points, const FieldExcitation& excitation) const` | 任意点相干 `std::vector<PowerDensity>`。 |
| `solveExcitedLayerAbsorption(const FieldExcitation& excitation, const AbsorptionOptions& options={}) const` | 相干中央单元 `std::vector<LayerAbsorption>`，含侧面通量和内部源做功。 |
| `solveSourceResponse(sources, planeOffset, quadrature=16, bloch={}, blochPoints={}, workers=1) const` | 原生源响应矩阵，参数约束见文末模块接口说明。 |
| `sampleMaterials(const std::vector<Vec3>& points) const` | `std::vector<MaterialSample>`；只查几何和材料。 |
| `solveDiffractionAmplitudes(Complex sAmplitude=1, Complex pAmplitude=0) const` / `solveDiffractionAmplitudes(const PlaneWaveExcitation&) const` | `std::vector<DiffractionAmplitude>`。 |
| `solvePowerFlux(int layerIndex, Real zOffset, Complex sAmplitude=1, Complex pAmplitude=0) const` / `solvePowerFlux(layerIndex, zOffset, const PlaneWaveExcitation&) const` | `PowerFluxResult`；层编号 -1 为上半空间，有限层数为下半空间。 |
| `solvePowerDensity(const std::vector<Vec3>& points, Complex sAmplitude=1, Complex pAmplitude=0) const` / `solvePowerDensity(points, const PlaneWaveExcitation&) const` | `std::vector<PowerDensity>`。 |
| `solveLayerAbsorption(int gaussX=10, int gaussY=10, int gaussZ=16, Complex sAmplitude=1, Complex pAmplitude=0, std::optional<Vec2> periodUm=std::nullopt) const` | `std::vector<LayerAbsorption>`。另有 `(gaussX,gaussY,gaussZ,const PlaneWaveExcitation&,periodUm=std::nullopt)` 重载。 |
| `layerEigenmodes(std::size_t layer, Vec2 period, Complex bx=0, Complex by=0) const` | 单层 `ModeSolution`。 |
| `blochModes(Vec2 period, Complex bx=0, Complex by=0, int branch=0, bool fieldData=true) const` | 周期栈 `ModeSolution`，`fieldData` 控制是否构造场快照。 |

方括号中的 `[, workers]` 表示头文件同时提供无 workers 和显式 workers 两个重载。
批量返回顺序见本文 [Batch Spectra](#batch-spectra) 及各方法说明。

## C++ 厚度复用

`RcwaSolver::prepareStackSolver() const` 返回 `PreparedStackSolver`（见
`rcwa/prepared.hpp`）。也可用 `PreparedStackSolver(const SolverState&)` 构造。
它持有不可变共享数据，可独立于原 solver 生存并用于并发读取。

底层 `ThicknessScatteringPlan::tryEvaluateSelected(thicknesses, topIn, bottomIn, topOut, bottomOut)`
返回 `std::optional<SMatrix>`，四个块按给定端口列表排列。各列表可为空或乱序，
索引须互异且在范围内。只投影外部端口，内部连接保留全部模式；全均匀堆栈按独立谐波求值。
检测到需完整条件数处理的大系数时返回 `nullopt`，调用者使用 `evaluate` 及既有振幅处理。
镜像与导体路径复用原完整算法后投影，不保证获得相同加速。
`PreparedStackSolver::solveSpectrum/solveSpectrumBatch` 自动使用该接口，保留原偏振及逐阶功率输出。

准备阶段将冻结状态移入快照；更换厚度不会重复复制已拥有的图案或采样材料数组。
`layerWithThickness(LayerSpec layer, Real thicknessUm)` 按值接收层：传左值保留原层，
传 `std::move(layer)` 复用其数据。预计算 Fourier 层在厚度不变时保持共享，
厚度改变时复制后修改，避免影响其他快照；厚度须有限且非负。

普通 `Material` 的副本共享色散函数、输入数据及受锁保护的波长缓存。自定义色散函数
应只由波长和固定模型参数决定，并支持并发调用；缓存未命中时在锁外求值，因此同一波长
可能并发求值多次，异常与非法张量不会写入缓存。常量材料保持内联存储。

`makeStackBuilder(state, periodOverride)` 借用 `state.layers`，状态须在 builder 使用期间
存活且不被修改；禁止传临时状态。几何查询不要求有效的默认波长或入射角，实际采样参数
在 `prepare()` 校验，显式周期、批量波长/角度与解析延拓参数按对应接口覆盖。

`ComputationScope` 借用选项并在析构时恢复之前的线程上下文，不接受临时选项。
`runIndexedJobs` 将当前上下文传入所有工作线程；嵌套任务及异常退出不会泄漏计算策略。

| 方法 | 说明 |
| --- | --- |
| `save(const std::filesystem::path& path, const std::string& metadata={}) const` | 保存完整冻结状态；可附带应用层元数据。 |
| `static load(const std::filesystem::path& path, std::string* metadata=nullptr)` | 返回 PreparedStackSolver；可回读应用元数据；C++ 激励仍由调用方传入。 |
| `thicknesses() const` | 准备时有限层厚度的只读引用。 |
| `geometry() const` | 固定 `StackGeometry` 的只读引用。 |
| `modalBasisBuilds() const` | 准备阶段有限层模态构建数量。 |
| `solveSParameters(const std::vector<Real>& thicknessesUm) const` | `SParameterResult`。 |
| `solveSpectrum(const std::vector<Real>& thicknessesUm, const std::vector<Polarization>& polarizations) const` | 包含每阶功率的 `std::vector<SpectrumResult>`。 |
| `solveSpectrumBatch(const std::vector<std::vector<Real>>& profiles, const std::vector<Polarization>& polarizations, int workers=1) const` | profile 主序、偏振次序。 |
| `withProfile(textures, thicknessesUm, superstrateTexture={}, substrateTexture={}, shiftsUm={}) const` | 从有限层及两个外介质构造新 profile；可更换均匀端口和逐层平移，固定横向波矢复用普通纹理模态。 |
| `withModules(const std::vector<ProfileModule>& modules) const` | 展开重复层序及 `shiftUm` 对应的几何、算子、模态，返回可求近场/功率/吸收的新对象。 |
| `solveModules(const std::vector<ProfileModule>& modules) const` | 按 `shiftUm` 整体平移各模块，二进制重复后返回 `SParameterResult`；跨模块/重复单元的导体接缝展开联合求解。 |
| `solveComplexThickness(const std::vector<Complex>& thicknessesUm) const` | 固定本征模态的复厚度 S。 |
| `solveTruncated(const std::vector<Real>& thicknessesUm, Real cutoff) const` | `TruncatedScattering`，包含四块 S 与每层上下行保留数量。 |
| `solveFieldGrid(thicknessesUm, request, excitation) const` | 复用纹理与模态的 `FieldGridResult`；完整类型见 `rcwa/prepared.hpp`。 |
| `solvePowerFlux(thicknessesUm, layer, z, excitation) const` | `PowerFluxResult`，包含有符号通量和逐阶通量。 |
| `solvePowerDensity(thicknessesUm, points, excitation) const` | `std::vector<PowerDensity>`，复用深度场与空间相位。 |
| `solveLayerAbsorption(thicknessesUm, gx, gy, gz, excitation) const` | `std::vector<LayerAbsorption>`。 |
| `solveDiffractionAmplitudes(thicknessesUm, excitation) const` | `std::vector<DiffractionAmplitude>`。 |
| `solveDiffractionJones(thicknessesUm, std::optional<bool> fromBottom=false, HarmonicIndex incidentOrder={}) const` | `std::vector<DiffractionJonesResult>`；`std::nullopt` 返回双侧入射，厚度 profile 只级联一次。 |
| `solveIncidentSpectrum(thicknessesUm, excitation) const` | 完整配置激励的 `SpectrumResult`。 |
| `solveDirectionalThermalChannels(thicknessesUm) const` | 顶部零级 `DirectionalThermalChannelResult`。 |
| `solveObservables(thicknessesUm, excitation) const` | `PreparedObservables`，含 `spectrum` 和 `thermal`，共享一次 S。 |
| `solveObservablesBatch(profiles, excitation, int workers=1) const` | profile 顺序的 `std::vector<PreparedObservables>`。 |

方法必须显式传入完整厚度向量，按有限层顺序排列，单位 um；
长度须匹配，每项须有限且非负，允许零厚度。波长、入射、材料、纹理或谐波基改变后须重新准备。

使用 `ProfileModule::shiftUm`，字段顺序为 `textures, thicknessesUm, repetitions, shiftUm`。

`precomputePatternedLayer2d` 保留 `PrecomputedPeriodicLayer2D::sourceMaterials`，
热通道接口拒绝缺少来源材料的预计算层。有源材料可计算普通散射，
热通道及联合观测接口会拒绝有源材料。

`PreparedStackSolver::load` 可读取 Python 保存的冻结归档，并通过 `metadata` 输出参数
回读应用元数据；原生激励仍由调用方提供。

## C++ 主要输入与结果类型

| 类型 | 关键字段/职责 |
| --- | --- |
| `Tensor3` | 行主序 `3x3` 复张量；提供 `diagonal`、`isotropic` 和 `(r,c)` 访问。 |
| `FourierConvergenceOptions` | 偏振分解、`VectorField`/`Normal`/`Jones` 基、Lanczos 参数、采样分辨率及 `analyticCircularGeometry`。 |
| `Material` | `constant`、`fromIndex`、`tabulatedIndex`、`fromNkFile`、`dispersive`、`anisotropic`、`anisotropicDispersive`、`air`、`vacuum` 工厂，以及 epsilon/mu/tensor/passivity 查询。 |
| `UniformLayer` | `material`, `thicknessUm`。 |
| `GratingLayer` | ridge/groove 材料、fill、x/y 周期、偏移和厚度。 |
| `AdaptiveTaperedGratingLayer` | 顶/底填充率、自适应误差和切片范围。 |
| `AdaptiveProfiledGratingLayer` | `FillFactorProfilePoint` 列表与自适应切片参数。 |
| `PeriodicLayer2D` | 单胞周期、采样数、材料单元与厚度；`originUm` 为采样网格的物理平移，默认零。 |
| `PiecewiseMaterialGrid` | Li 场恢复用局部分区网格；`originFraction` 是按周期归一化的整体平移，默认零，不改变网格材料单元。 |
| `PatternedLayer2D` | background、`PatternRegion` 列表、周期、采样控制与厚度。 |
| `PrecomputedPeriodicLayer2D` | 完整 `TensorFourierMatrices` 与来源材料，用于复用。 |
| `SpectrumAnglePolarization` | `thetaDeg`, `polarization`。 |
| `SpectrumResult` | `rOrders`, `tOrders`, `centerIdx`, `R0`, `T0`, `rTotal`, `tTotal`, `conservation`, 状态和 `N`。 |
| `SpectrumTotalsResult` | 不含逐级次数组的轻量 `SpectrumResult`。 |
| `SParameterResult` | `S11/S12/S21/S22`、`orders`、`centerIdx`、状态和 `N`。 |
| `ZeroOrderAmplitudeResult` | `R/T` 两个 `2x2` TE/TM 复振幅矩阵及状态。 |
| `DirectionalThermalChannelResult` | TE/TM/LCP/RCP 的吸收、发射、入射/出射散射功率及状态。 |
| `SpectrumThermalBatchResult` | `spectra` 与 `thermalChannels` 两个向量。 |
| `FieldSamplingOptions` | 自动平面、可选边界/周期、点数、固定坐标、半空间留白、目标分辨率、分量和 workers。 |
| `FieldPlaneRequest` | 平面、u/v 范围与点数、固定坐标、分量列表、workers。 |
| `FieldGridResult` | `[component][v][u]` 连续复场、u/v 坐标、层索引和状态元数据。 |

## C++ 材料模型函数

`Material` 的完整方法、模型参数结构、工厂函数及被动性结果见本文 [Materials](#materials)。

## C++ 头文件索引

当前实现按职责归入 24 个 `.cpp`，均位于 `src/rcwa/`；对应声明位于
`include/rcwa/`。下表也是源码定位索引，CMake 源文件列表按相同功能分组。
`types.hpp` 只有头文件。分类表示功能归属，不表示各组是独立链接库。

| 分类 | 头文件 / 实现文件 | 职责与边界 |
| --- | --- | --- |
| 基础类型 | `types.hpp` / 无 `.cpp` | `Real/Complex`、向量、谐波、偏振和有限值检查。 |
| 数值计算 | `matrix.hpp` / `matrix.cpp` | 稠密、对角及带状矩阵；BLAS 乘法、LU、SVD、条件数、普通与广义本征问题。处理矩阵运算，不解释层结构。 |
| 数值计算 | `sparse.hpp` / `sparse.cpp` | CSR 存储、稀疏乘法、PARDISO 线性求解、移位本征对及稀疏乘法策略。部分本征对接口不替代 RCWA 的完整模态基。 |
| 计算资源 | `computation.hpp` / `computation.cpp` | 线程数策略、任务调度、工作线程异常传播、计算策略作用域、磁盘矩阵与分块 LU/级联、SHA-256、材料文件溯源和扫描断点存储。调度模板位于本模块头文件；材料色散公式属于 `material`。 |
| 计算资源 | `modal_cache.hpp` / `modal_cache.cpp` | 模态缓存键、序列化、有效性检查与持久化。记录已经求得的模态，不负责本征求解；缓存随构建身份变化失效。 |
| 材料与物理 | `material.hpp` / `material.cpp` | 材料张量、内置色散模型、表格材料插值、折射率和无源性检查。材料插值与散射矩阵插值有不同数据及约束。 |
| 材料与物理 | `physics.hpp` / `physics.cpp` | 出射平方根、复横向波矢延拓分支、各向同性纵向波数、导纳、Fresnel 界面及薄膜参考解。 |
| 几何与离散 | `pattern.hpp` / `pattern.cpp` | 横截面形状、区域覆盖、周期包裹、采样、几何预计算以及形状相关的 Fourier 积分和法向场构造；调用公共 Li 分解。 |
| 几何与离散 | `geometry.hpp` / `geometry.cpp` | `LayerSpec`、渐变层切片、晶格推断、深度定位、`StackBuilder` 和 `PreparedStack`；按材料/几何调度单层模态与缓存，不求解整栈边界振幅。 |
| 几何与离散 | `fourier.hpp` / `fourier.cpp` | 谐波基和截断、FFT 计划、Fourier 系数、Toeplitz 卷积、分段卷积、张量算子组装与 Lanczos 平滑。形状积分留在 `pattern`。 |
| 几何与离散 | `li_factorization.hpp` / `li_factorization.cpp` | 均匀、层状、二维标量/张量 Li 因子分解；统一 Q 块、逆规则和有序 L2L1 算法。 |
| 模态与能带 | `layer.hpp` / `layer.cpp` | 单层 Maxwell/Berreman 本征求解、标量/张量降阶、通量归一化、模式方向、传播相位与 `LayerModes`；包含紧耦合的局部对称降阶快路径。 |
| 模态与能带 | `modes.hpp` / `modes.cpp` | `ModeSolution` 求解快照、周期单元 Bloch 模态、坐标映射、不变量层和 `MappedStack`。复用 `layer` 的单层求解；模态空间场重构实现在 `field.cpp`。 |
| 模态与能带 | `conductor.hpp` / `conductor.cpp` | 理想导体内部板、矩形孔/无限狭缝、解析孔模、导体层连接及孔内场和功率。普通栈的外端口 PEC/PMC 终止运算位于 `smatrix`。 |
| 模态与能带 | `symmetry.hpp` / `symmetry.cpp` | 显式镜像条件验证、奇偶子空间、本征问题分块、镜像端口、`MirrorScatteringPlan` 和原端口基恢复。镜像散射与镜像模态共用本模块。 |
| 模态与能带 | `bands.hpp` / `bands.cpp` | 一至三维路径采样、导模色散、开放结构复频能带与周期层栈的模态匹配。 |
| 模态与能带 | `pwem.hpp` / `pwem.cpp` | 1D/2D/3D 无限周期光子晶体平面波展开，标量 Ez/Hz 和横向矢量 H 本征问题；接口与采样约定见本文 [PWEM 接口](#pwem-接口)。 |
| 散射连接 | `smatrix.hpp` / `smatrix.cpp` | 界面连接、Redheffer 级联、厚度散射计划、端口选择、S/G/传输矩阵转换、Bloch 矩阵铅笔、边界终止、衍射/热通道、S 插值，以及整栈振幅连续性方程。 |
| 散射连接 | `scalar_stack.hpp` / `scalar_stack.cpp` | 检查均匀标量栈的适用条件，调用薄膜解并形成衍射结果。条件不满足时返回空可选值，由调用方进入通用路径。 |
| 激励与观测 | `excitation.hpp` / `excitation.cpp` | 平面波偏振和入射振幅、波束角谱、电/磁流源、源界面跳跃、按源位置切层、源响应矩阵与自洽反馈。 |
| 激励与观测 | `field.hpp` / `field.cpp` | 空间场采样、连续界面重构、模态场、场投影/重叠、物理衍射振幅/Jones、Poynting 通量、体损耗及层吸收积分；共享场算子和物理振幅归一化。 |
| 激励与观测 | `spectrum.hpp` / `spectrum.cpp` | 单点普通光谱、波长/角度/偏振扫描、缓存调度、零阶振幅与热通道扫描、吸收峰搜索、零极点/围道/Q/峰宽分析和正反向光谱组合。 |
| 应用与编排 | `solver.hpp` / `solver.cpp` | `RcwaSolver` 状态、参数设置、加层操作及 S 参数/理想外边界的入口编排。该类的光谱、场、模态和准备栈方法按功能在各自 `.cpp` 中实现。 |
| 应用与编排 | `engine.hpp` / `engine.cpp` | `StackEngine` 统一一次求解所需的状态和 `StackBuilder`，连接准备、散射与效率接口。保留轻量编排职责，不复制数值内核。 |
| 应用与编排 | `prepared.hpp` / `prepared.cpp` | 固定波长和入射条件，冻结材料与模态，复用纹理、界面及厚度计划；支持 profile/模块组合、厚度扫描和准备栈近场。 |
| 应用与编排 | `results.hpp` / `results.cpp` | 光谱、S 参数、零阶振幅和热通道结果类型；统一移动矩阵、整理阶次/元数据和输出量。只组装已求解数据，不隐式准备或求解栈。 |

同一个类的方法可以由不同实现文件定义。寻找 `RcwaSolver` 的声明从
`solver.hpp` 开始，寻找其算法实现按上表进入 `spectrum.cpp`、`field.cpp`、
`modes.cpp` 或 `prepared.cpp`；这使每个功能的入口和内部计算保持在一起。

主要计算关系如下。图中是功能调用路径，省略了底层矩阵运算、结果组装和缓存调用。

```mermaid
flowchart TD
    A[Solver / Python bindings] --> B[Spectrum: wavelength / angle / polarization]
    A --> C[Field: spatial sampling / power]
    A --> D[Prepared: thickness / profile reuse]
    B --> E[Engine / Geometry: stack preparation]
    C --> E
    D --> E
    E --> F[Material / Pattern / Fourier / Li]
    F --> G[Layer / Conductor: layer modes]
    G --> H[SMatrix / Symmetry: stack scattering]
    H --> B
    H --> C
    A --> I[Modes: layer / cell eigenmodes]
    I --> E
    I --> J[Bands: tracking / group velocity]
```

几个容易混淆的边界：

- `pattern` 处理一个周期横截面的区域几何，`geometry` 组织沿 z 的层序、晶格和准备过程；与具体形状紧耦合的 Fourier 积分保留在 `pattern`，通用 Fourier/Li 算法复用各自模块。
- `layer` 输出单层传播模态；`modes` 面向用户组织本征解、坐标映射和周期单元；`bands` 负责多个解之间的连续跟踪及导数。
- `geometry` 的 `PreparedStack` 是一次参数下的模态数据；`prepared` 的 `PreparedStackSolver` 是可跨调用复用的厚度/profile 求解对象。
- `smatrix` 求连接和端口响应，`excitation` 描述入射与源，`field` 用振幅重构空间物理量，`spectrum` 调度光谱及共振分析。`solveIncidentSpectrum` 留在 `field.cpp`，因为它与任意物理平面波的振幅、通量归一化共用实现。
- `symmetry` 管理用户指定的镜像子空间及其端口散射；`layer` 内的自动对称降阶与本征矩阵组装紧耦合，仍作为本征求解器的内部实现。两者适用条件不同。
- `engine` 文件较短，但它承载独立的求解编排对象；文件是否保留取决于职责和复用关系，不按行数判断。`scalar_stack` 同理，集中管理一种有严格适用条件的物理快路径。

低层接口的声明归属也与实现一致：`StackAmplitudes` 和 `solveStackAmplitudes`
在 `smatrix.hpp`，`makeIncidentAmplitudes` 在 `excitation.hpp`。结果组装使用
`makeSParameterResult(SMatrix, const StackGeometry&, wavelengthUm, thetaDeg, phiDeg)`；
调用方先完成散射求解，再将 S 矩阵移动到结果中。接口没有旧位置的转发声明。

正反向光谱和源响应提供完整的公共 C++ 求解入口：

| `RcwaSolver` 方法 | 行为 |
| --- | --- |
| `solveForwardReverseSpectrum(wavelengths, polarizations, angles, phiDeg, workersPerAngle=0) const` | 返回 `vector<PairedSpectrumRow>`；校验非空、不重复波长与偏振，以及两个非零相反角。偏振为 TE/TM/LCP/RCP，两个角须能以配对容差区分。一次联合扫描后在 C++ 内配对、转换辐射功率并验证守恒；按波长、偏振名称排序。正的线程数乘以两个角后受硬件并发上限限制，0 自动。 |
| `solveSourceResponse(sources, planeOffset, quadrature=16, bloch={}, blochPoints={}, workers=1) const` | 返回复响应矩阵；直接通过原生场求解计算各源在接收区域上下偏移面的平均响应。保留每个源的 `host`、电/磁流、空间分布和 Bloch/BZ 参数。复用通用 `sourceResponseMatrix` 积分，不经过 Python 回调。 |

需要自定义场求解器时，使用接收回调的 `sourceResponseMatrix` 公共接口。

`smatrix.hpp` 的 `projectThermalChannels(channels, harmonicCount, centerIndex)`
返回 TE/TM/LCP/RCP 顺序的四个 `ThermalChannelPower`，包括 absorption、emissivity、
incident 和 outgoing。圆偏振投影保留 TE/TM 相干项；`results` 接收这四个已投影通道，
只附加输出布局和元数据。`geometry.hpp` 的 `layerWithThickness(layer, thicknessUm)`
统一进行有限非负厚度检查、普通层复制和预计算层复制，供源切层及准备栈共用。

场的物理偏振归一化与衍射 Jones 分量统一使用 `physics` 模块中 `rcwa::outgoingSqrt` 的出射分支；
极小虚部不会被容差抹去。复横向波矢的解析延拓继续
使用 `modalContinuationSqrt`，两种物理分支保持独立。

若应用只需要建模和求解，不应直接组合 `matrix.hpp`、`fourier.hpp`、`layer.hpp`
和 `engine.hpp`；这些接口暴露是为了算法测试、诊断和扩展，内部维度与模态排序可随
实现优化而变化。

## 热辐射接口

头文件 `rcwa/thermal.hpp` 提供原生热交换接口，复用既有 `SolverState`、层模态、S 矩阵、材料被动性与任务调度。Python 建模和物理约定见 [热储库与多体建模](thermal_api.md#热储库与多体建模)。

| 类型或函数 | 参数与返回值 |
| --- | --- |
| `ThermalBody` | 持有 `SolverState state` 和 `Vec2 shiftUm`；不改变原张量坐标 |
| `ThermalSystem(bodies, gapsUm)` | 按全局 +z 排列物体，每相邻物体一个非负真空间隙 |
| `ThermalSystem::prepare(wavelengthUm, wavevectorUmInv)` | 返回不可变 `ThermalPoint`，保留该频率/波矢的单体散射与源关联 |
| `ThermalSystem::transmission(wavelengthsUm, wavevectorsUmInv, gapProfilesUm={}, workers=1)` | 返回 `ThermalTransmission`；`gapProfilesUm` 为空时使用构造时的间隙 |
| `ThermalSystem::gaps()` | 返回构造时的间隙配置 |
| `ThermalPoint::transmission(gapProfilesUm)` | 复用单体散射计算多组间隙；配置列表不能为空 |
| `ThermalPoint::gapCorrelation(gapsUm, gap, pointsUm, temperaturesK)` | 每采样点返回 6×6 物理 E/H 关联矩阵，单位见 [真空间隙热场](thermal_api.md#真空间隙热场) |
| `ThermalPoint::gapCrossCorrelation(gapsUm, gap, pointsUm, otherGap, otherPointsUm, temperaturesK)` | 等长点列表的复两点关联，允许跨间隙 |
| `ThermalPoint::bodyExcess(gapsUm, body, pointsUm, temperaturesK)` | 返回 `ThermalField`：内部超额关联 `correlation` 和净热沉积积分核 `loss`，参考温度为该物体温度 |
| `ThermalSystem::planar()` | 是否所有物体均为只保留零阶谐波的均匀平面结构 |
| `thermalLayerGroups(body, boundaries)` | 按有限层边界索引分成连续热储库；零间隙重接原界面 |
| `planckEnergy(omegaRadS, temperatureK)` | 热 Planck 能量，单位 J，不含零点项 |
| `planckTemperatureDerivative(omegaRadS, temperatureK)` | 固定频率的温度导数，单位 J/K |
| `integrateThermalWavevectors(transmission, kWeights)` | 权重积分 dkx·dky，单位 um^-2，不含 `(2π)^-2`；返回 K，单位 m^-2 |
| `integrateThermalExchange(omegaRadS, omegaWeights, kernelsPerM2, temperaturesK)` | 角频率权重不含 `(2π)^-1`；返回 `ThermalExchange`，光学状态固定 |
| `solveThermalBalance(power, temperatures, fixed, time=0, tolerance=1e-6, maxIterations=40)` | `power(time, temperatures)` 返回净热流 W/m²；返回 `ThermalBalance`，含温度、残差、完整 Jacobian、迭代与求值次数 |
| `evolveThermalTemperatures(rate, temperatures, fixed, times, absoluteTolerance=1e-3, relativeTolerance=1e-5, maxStep=0, maxSteps=10000)` | `rate` 返回 K/s；隐式 Euler 与步长加倍。`ThermalHistory.temperatures` 为 `[time][reservoir]`，另含接受、拒绝步数与求值次数 |
| `integrateThermalAdaptive(evaluate, edges, absoluteTolerance, relativeTolerance, maxIntervals=256)` | `evaluate(x)` 返回固定长度实向量；返回 `ThermalIntegral` 的积分 `value`、估计误差 `error`、区间/求值数及 `converged` |

`ThermalTransmission` 的 `total/te/tm` 为连续扁平数组，顺序为 `[gap profile][wavelength][k point][source][receiver]`；`balanceResidual` 顺序为 `[gap profile][wavelength][k point]`。坐标字段为 `wavelengthsUm`、`wavevectorsUmInv`、`gapsUm`、`reservoirs`。`total` 是完整通道和；`te/tm` 为接收侧投影，偏振耦合时不代表独立非负通道。源与接收端相同的条目置零。

`samplePreparedFieldResponse(state, stack, cache, points, top, bottom)` 将 `top/bottom` 的每列视为
一个同时存在上下入射的独立场景，返回每点的 `6×K` 场响应及局部 ε/μ 张量。
底层模态、纵向分量和 Li 恢复支持多列运算；精确相等的深度共享一次重建，
仅保留当前深度的中间响应并按原点顺序输出。`ThermalPoint::bodyExcess` 复用该通用接口。

波矢积分结果顺序为 `[gap profile][wavelength][source][receiver]`；调用频率积分时每次传入一组 gap 的 `[frequency][source][receiver]` 核。`ThermalExchange::directed` 按 `[source][receiver]` 给出 W/m²；`net` 为每储库净吸热 W/m²；`photonsNet` 为净光子通量 m^-2 s^-1；`conductance` 按 `[receiver][temperature source]` 给出 W/(m² K)。

两端真空外环境作为独立储库追加在物体之后；非真空外侧半空间并入对应端部物体。内部相邻端口必须是真空，所有物体必须共享相同物理 Fourier 波矢。频率和波矢接口使用实数；精确真空 Rayleigh 截止报错。积分只覆盖调用者提供的范围，不自动证明尾部或谐波收敛。完整适用边界见 [支持范围](thermal_api.md#支持范围)。

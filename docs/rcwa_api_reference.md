# ASYRCWA 完整接口文档

本文档描述 ASYRCWA 当前公开的 Python 与 C++ 应用接口。除参数名另有说明外，
所有长度使用微米（um），角度使用度（deg），频率接口采用归一化频率
`Frequency = 1 / wavelength_um`。电磁场统一采用 `exp(-i omega t)` 时间约定。

生产配置使用双精度 MKL LAPACKE/CBLAS，并在采样 Fourier 路径中使用 FFTW。
光谱统一通过 Redheffer S 矩阵级联；均匀层使用紧凑 TMM/ Berreman 传播，
图案层使用 Cartesian RCWA 模态与同一 S 矩阵接口。

本文档是公开应用接口的维护位置：构建与启动步骤见 `../README.md`，Li Fourier
分解的实现约定见 `../include/rcwa/fourier.hpp` 与 `../include/rcwa/li_factorization.hpp`。`include/rcwa` 中供后端实现使用的矩阵、
本征模和 Fourier 组装函数在文末按头文件索引；稳定的用户入口是 Python
`asyrcwa.Simulation` 与 C++ `rcwa::RcwaSolver`。

## 快速索引

| Section | Use |
| --- | --- |
| [C++ API](#c-api) | Direct use of `rcwa::RcwaSolver` from C++. |
| [C++ S-Parameter API](#c-s-parameter-api) | Complex scattering-amplitude matrices for retained channels. |
| [C++ Field API](#c-field-api) | Near-field plane requests and field result layout. |
| [Python API](#python-api) | RETICOLO-aligned `asyrcwa.New(...)` workflow. |
| [Python Materials](#python-materials) | Scalar, tensor, dispersive, and built-in material model inputs. |
| [Python Geometry Regions](#python-geometry-regions) | Layer, grating, and `SetRegion...` geometry entry points. |
| [Python Spectrum API](#python-spectrum-api) | `GetSpectrum`, `GetSpectrumForAngles`, and structured-array fields. |
| [Python S-Parameter API](#python-s-parameter-api) | `GetSParameters`, `GetZeroOrderAmplitudes`, and structured-array fields. |
| [Python Field API](#python-field-api) | Compact `GetFieldGrid`/`GetFieldPlane` workflows and outputs. |
| [物理振幅与局部功率](#physical-order-amplitudes-and-local-power) | Jones、通量、体损耗与材料采样。 |
| [准备栈](#python-prepared-stack-api) | 固定纹理的厚度扫描、模块组合与近场。 |
| [完整 Python 签名索引](#完整-python-签名索引) | 当前绑定的构造函数和 `Simulation` 方法。 |
| [Python 辅助模块](#python-辅助模块) | `asyrcwa.spectrum`、`material_response` 与运行时工具。 |
| [Python 扩展 API](#python-扩展-api) | 准备栈组合、端口截断、复根、磁盘矩阵、场投影、映射与扫描恢复。 |
| [Bloch 模态与能带](#asymmetric-fourier-ranges-and-bloch-eigenmodes) | 非对称截断、周期本征模、能带跟踪与群速度。 |
| [计算策略](#computation-policies-mirrors-disk-cache-and-sparse-matrices) | 镜像、模态磁盘缓存及稀疏矩阵。 |
| [连续场重建](#continuous-interface-fields) | Li 一致的界面场及其适用边界。 |
| [公共原生扩展](#公共原生扩展) | C++ 数值分析、映射、磁盘运算与持久存储入口。 |
| [C++ 完整高层接口](#c-完整高层接口) | `RcwaSolver`、输入结构和结果结构的完整方法清单。 |
| [C++ 头文件索引](#c-头文件索引) | 全部 C++ 模块分类、实现位置、职责边界与调用关系。 |
| [Supported Boundary](#supported-boundary) | Explicitly supported and rejected configurations. |

签名索引集中维护方法名和默认值；主题章节说明物理约定、返回结构与用例。
代码块中的 `sim` 表示已配置的 `Simulation`，`np` 表示 NumPy；未展示建模的片段需接在相应建模示例之后。

## C++ API

Include the solver header:

```cpp
#include "rcwa/solver.hpp"
```

### Basic Spectrum Solve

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
follow in `AddLayer` order toward `+z`, and the substrate starts after the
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

### Solver Configuration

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

### Materials

Common material constructors:

```cpp
auto air = rcwa::Material::constant("Air", {1.0, 0.0});
auto si = rcwa::Material::fromIndex("Si", {3.48, 0.0});
auto tensor = rcwa::Material::anisotropic(
    "uniaxial",
    rcwa::Tensor3::diagonal({2.25, 0.0}, {2.25, 0.0}, {2.56, 0.0}));
```

Use `Material::dispersive()` or `Material::anisotropicDispersive()` when the
permittivity depends on wavelength.

### Layer Types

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

All patterned and conductor layers in one solve must use the same `x/y` lattice. Mixed
periods are rejected. Later regions override earlier regions.

Internal ideal conductors use `ConductorLayer` / `ConductorAperture` from
`rcwa/conductor.hpp`, appended with `RcwaSolver::addConductorLayer`. They impose
PEC (`E_t=0`) or PMC (`H_t=0`) boundary conditions directly; no large finite
permittivity is introduced. Empty `apertures` gives a solid plate with zero
transmission from either side. Layers may have zero or positive thickness and
may be interleaved with dielectric layers or other conductor layers.
Touching layers impose both layers' aperture constraints on a common Fourier
tangential field, following V10's `retcouche`/`retc`/`retss` G-matrix equations.
This includes direct PEC-to-PMC contact. No additional modes are introduced on
the geometric aperture intersection. At low truncations, different-size holes
can consequently give total reflection despite having a geometric overlap;
agreement with V10 at fixed orders does not establish physical convergence.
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
and `GetExcitedFieldGrid` (`Waves.KParallel` or `SourceBloch`). The two
halfspaces must have finite nonzero isotropic epsilon/mu; finite dielectric
layers may have anisotropic tensors. For complex wavevectors the forward and
dual aperture Fourier integrals are evaluated independently, as in V10's
`sc/scm` formulation, rather than taking a Hermitian adjoint at the same Bloch
wavevector. The exceptional nonzero slit waveguide vector satisfying
`kx^2+ky^2=0` is rejected because the present aperture TE/TM basis coalesces
there; it is not a TEM mode. This restriction does not apply to homogeneous
dielectric layers, which use independent Cartesian polarizations in that case.

The solver uses TE/TM waveguide modes (including the slit TEM mode), analytic
sine/cosine-to-Fourier overlaps, and stable two-port scattering. Exact aperture
cutoff is evaluated with a regularized limiting expression. `modeOrderX/Y`
specify the maximum standing-wave index; zero automatically selects
`2 * corresponding Fourier order + 1`, matching V10's count of Fourier orders
along that axis (for example, `Orders=(2,2)` selects maximum indices `(5,5)`).
Infinite directions use the retained
Bloch harmonics. Increase both Fourier orders and aperture mode orders when
checking convergence. Zero-thickness screens also allow more aperture modes
than exterior channels; redundant constraints use a consistent minimum-norm
solve. If the aperture Fourier span fills all exterior channels, a screen can
become fully transmitting at that truncation, as in V10. Inspect convergence
of both bases before interpreting a screen or a touching-layer junction.

```python
sim.AddConductorLayer(Name="screen", Thickness=0.2, Boundary="PEC")
sim.AddConductorAperture(
    Layer="screen", Material="air", Center=(0.0, 0.0),
    Widths=(0.4, 0.3), ModeOrders=(2, 2),
)
# Widths=(0.4, float("inf")) instead creates an infinite y-directed slit.
rows = sim.GetSpectrum(Wavelengths=[1.3], Polarizations=["TE", "TM"])
```

Spectrum, diffraction, S-parameters, passive thermal channels, and field-grid
APIs use this internal-layer route. Fields inside apertures are reconstructed
from analytic waveguide modes, with exactly zero fields inside the conductor.
`GetLayerModes` exposes `aperture_gamma` and `S11/S12/S21/S22`; its `W`, `gamma`,
and `phase` describe auxiliary homogeneous ports (`port_basis` identifies
these), not physical material modes. `GetLayerFourierMatrices` rejects an ideal
conductor because it has no finite material tensor convolution.
The older `GetSpectrumWithPerfectBoundary` API continues to terminate only the
bottom port; it is separate from inserting a `ConductorLayer` inside a stack.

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
piecewise-constant grid. `metadata.analyticDirectConvolution` (Python:
`analytic_direct_convolution`) identifies the exact direct coefficients;
`factorizationUsesSampledGeometry` / `requiresJointConvergence` stay true when
the Li blocks or polarization vector field still depend on discretization.
A closed-form direct transform alone does not eliminate the joint geometry /
harmonic convergence study. Kottke uses its own subpixel averaging formulation.

Axis-aligned rectangles and crosses keep exact cell partitions for both direct
convolution and ordered Li factorization. Circles keep the
existing area-normalized RETICOLO rectangle route by default; their explicit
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
Python `SetRegionRing` additionally fills that hole with `HoleMaterial`.

### Batch Spectra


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

### SpectrumResult

`SpectrumResult` contains diffraction-order and total power data:

| Field | Meaning |
| --- | --- |
| `rOrders`, `tOrders` | Reflection and transmission efficiencies for retained orders. |
| `centerIdx` | Index of the zero diffraction order. |
| `R0`, `T0` | Zero-order reflection and transmission efficiencies. |
| `rTotal`, `tTotal` | Total reflected/transmitted interface flux, normalized by incident flux. Transmission includes power entering a lossy substrate. |
| `conservation` | Power conservation diagnostic returned by the solver. |
| `wavelengthUm`, `thetaDeg`, `phiDeg` | Solve state used for the row. |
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

`solveFieldPlane(request)` returns row-oriented `FieldPlaneResult` output.
Both solve methods accept a `FieldPlaneRequest`; use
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

const rcwa::FieldPlaneResult field = solver.solveFieldPlane(request);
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

`FieldPlaneResult.samples` is ordered by `iv`, then `iu`, then requested
component order.

## Field Scale

The solver's native modal state uses normalized magnetic fields.

- `E`, `Ex`, `Ey`, and `Ez` return electric-field components in the solver's
  normalized amplitude scale.
- `H`, `Hx`, `Hy`, and `Hz` return the normalized magnetic components used by
  the modal solver.

Do not put `|E|` and `|H|` on one shared plot scale unless the magnetic field
has been intentionally converted for that post-processing workflow.

## Python API

### Python 导入约定

公开函数统一使用简短名称，支持顶层导入和按职责导入，两者指向同一个函数对象：

```python
from asyrcwa import New, wl_grid, solve_fr, plot_fr, root, big_eps
from asyrcwa.analysis import proj_field, proj_modes, src_response, feedback
from asyrcwa.modes import conv1d, inv_op, inv_s, map_k, map_modes
```

| 分类 | 公开函数 |
| --- | --- |
| 创建与波长 | `New`、`wl_grid` |
| 光谱后处理 | `solve_fr`、`combine_fr`、`summarize_fr`、`plot_fr`、`peak` |
| 材料 | `tensors`、`tensors_batch`、`eps_ratio`、`wsm_gamma`、`inas_gamma`、`big_eps` |
| 场与源 | `proj_modes`、`proj_field`、`overlap`、`src_response`、`feedback` |
| 共振 | `root`、`zeros_poles`、`winding`、`qfactor`、`q_thickness` |
| 模态 | `conv1d`、`inv_op`、`inv_s`、`cascade`、`map_k`、`maxwell`、`map_modes` |
| 存储与插值 | `file_hash`、`fingerprint`、`interp_s` |
| 运行环境 | `setup_env`、`build_dir`、`ext_dir`、`load_backend`、`timer` |

`fr` 表示 forward/reverse，`proj` 表示 projection，`src` 表示 source，
`inv` 表示 invariant，`map` 表示 coordinate mapping，`eps` 表示 epsilon。
类型保留完整名称，例如 `Simulation`、`CoordinateMap`、`DiskWorkspace`。
`Simulation` 方法按本文签名索引调用。

短名是当前公开接口，原长函数名不作为兼容入口。`__all__` 明确限定每个模块的公开导出。
原生计算函数直接绑定到 C++，没有为改名新增 Python 转发层；其 `help()` 可能显示底层
绑定名称，参数大小写和关键字约束仍按下文签名执行。`load_backend()` 返回底层扩展模块，
用于诊断或直接访问原生绑定。

Import the pybind module:

```python
import numpy as np
import asyrcwa
```

Use the single top-level interface for uniform multilayers, gratings, and
metasurfaces:

```python
sim = asyrcwa.New(
    Lattice=(8.3, 8.3),
    Orders=(6, 6),
)
```

Every finite layer is created by `AddLayer(Name, Thickness, Material)`. A layer
with no regions is uniform and is sent to the TMM/Berreman backend. Calling one
or more `SetRegion...` methods on that same layer makes it patterned and sends
it to RCWA. There are no separate Multilayer, Grating, or Metasurface front-end
classes, factories, or construction gates.

`New()` without arguments creates a zeroth-order setup suitable for a uniform
multilayer. Periodic structures pass `Lattice` and explicit `Orders` to the
same factory.

`Lattice` may be a positive scalar period or a two-value `(period_x_um, period_y_um)`
sequence. `Orders=(Nx, Ny)` selects the symmetric rectangular range. Use
`SetHarmonicRanges` for [asymmetric ranges](#asymmetric-fourier-ranges-and-bloch-eigenmodes).

Configuration methods and defaults are listed in the [Python signature index](#完整-python-签名索引).

The Python frontend defaults to RETICOLO rectangular `li=1` ordered
factorization with no Lanczos smoothing and the stable scattering-matrix stack
recurrence. `SetFourierConvergenceOptions` exposes the optional S4-style
convergence controls; geometry-cell resolution remains automatic unless an
explicit `Resolution` is supplied.

### Python Stack Setup

The construction rule is identical for every structure. A uniform multilayer
uses `New()` and `AddLayer` only:

```python
sim = asyrcwa.New()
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

For a 2D patterned layer, pass the lattice and orders to the same `New()`
factory. Add its background with `AddLayer`, then add regions:

```python
sim = asyrcwa.New(Lattice=(8.3, 8.3), Orders=(6, 6))
sim.SetMaterial("Air", 1.0 + 0.0j)
sim.SetMaterial("Si", 3.48**2 + 0.0j)

sim.SetSuperstrate("Air")
sim.SetSubstrate("Air")
sim.AddLayer("Si_nanopore", 2.3, "Si")
sim.SetRegionRectangle(
    "Si_nanopore",
    "Air",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(1.2, 1.2),
)
sim.SetExcitationPlanewave((5.0, 0.0))
```

For circular incidence, pass equal-magnitude s/p amplitudes with a `+90` or
`-90` degree relative phase. The Python bridge maps these to the native
`LCP`/`RCP` coherent paths:

```python
sim.SetExcitationPlanewave(
    (5.0, 0.0),
    sAmplitude=1 / np.sqrt(2),
    pAmplitude=1j / np.sqrt(2),   # LCP
)
```

A 1D binary lamellar grating uses exactly the same construction. Add the groove
material as the layer background and describe the ridge with an axis-aligned
rectangle spanning the y period:

```python
sim = asyrcwa.New(
    Lattice=5.5,
    Orders=(20, 0),
    )
sim.SetMaterial("Air", 1.0 + 0.0j)
sim.SetMaterial("Si", 3.48**2 + 0.0j)
sim.AddLayer("Si_grating", 0.65, "Air")
sim.SetRegionRectangle(
    "Si_grating",
    "Si",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(0.5 * 3.355, 0.5 * 5.5),
)
```

The rectangle center is the former ridge offset. Tapered or profiled structures
are expressed explicitly as multiple `AddLayer` slices, each followed by its
own `SetRegionRectangle` or `SetRegionCircle`. This keeps one visible stack
construction model instead of hidden structure-specific builders.

### Python Materials

`SetMaterial(Name, Epsilon, Mu=None)` accepts:

| Input | Meaning |
| --- | --- |
| complex scalar | Constant isotropic permittivity. |
| complex scalar plus `Mu` | Constant isotropic permittivity and permeability. |
| `3 x 3` NumPy array | Constant anisotropic permittivity tensor. |
| `3 x 3` epsilon plus `3 x 3` `Mu` | Constant anisotropic epsilon and mu tensors. |
| dict | One of the material dictionaries below. |

Supported material dictionaries:

```python
{"kind": "vacuum"}
{"kind": "constant", "epsilon": 12.0 + 0.0j, "mu": 1.0 + 0.0j}
{"kind": "index", "n": 3.48 + 0.0j}
{"kind": "tabulated_index", "wavelength_um": wavelength, "n": n, "k": k, "extrapolation": "error"}
{"kind": "tensor", "epsilon": eps_3x3, "mu": mu_3x3}
{"kind": "builtin", "model": "Drude", "parameters": {"eps_inf": 3.4, "wp_rad_s": 1.39e16, "gamma_rad_s": 2.7e13}}
{"kind": "builtin", "model": "PhononPolariton", "parameters": {"eps_inf": [4.0, 5.2, 2.4], "wt_cm_inv": [818.0, 545.0, 962.0], "wl_cm_inv": [974.0, 851.0, 1010.0], "gamma_cm_inv": [4.0, 4.0, 2.0]}}
{"kind": "builtin", "model": "YIG", "parameters": {"eps_inf": 4.0, "g": 0.1, "dir": [0.0, 1.0, 0.0]}}
{"kind": "builtin", "model": "WSM", "parameters": {"ef_ev": 0.15}}
{"kind": "builtin", "model": "BP", "parameters": {"n_cm2": 5.0e13, "eta_ev": 0.01}}
{"kind": "builtin", "model": "GrapheneKubo", "parameters": {"ef_ev": 0.3}}
{"kind": "builtin", "model": "InAsMagneto", "parameters": {"B_T": 3.0}}
{"kind": "builtin", "model": "CdTeLorentzDrude", "parameters": {"B_T": 3.0}}
{"kind": "builtin", "model": "InSbLorentzDrude", "parameters": {"B_T": 3.0}}
```

`tabulated_index` accepts equal-length, strictly increasing one-dimensional
arrays and linearly interpolates the complex refractive index `n + i*k` before
forming epsilon. Wavelengths are in microns. `n` and `k` must be finite and
non-negative. The default `extrapolation="error"` rejects wavelengths outside
the supplied table; `"clamp"` explicitly holds the nearest endpoint value.

For an nk text file, register the material directly without loading or parsing
it in Python:

```python
sim.SetMaterialNK("Au", "materials/Au_Johnson-Christy.txt")
sim.SetMaterialNK("sample", "path/to/material_nk_nm.txt", WavelengthUnit="nm")
```

Every file line is exactly three whitespace-separated numeric columns,
`wavelength n k`, starting on the first line. Headers and column names are not
used. Wavelengths must be strictly increasing and contain at least two
samples. `WavelengthUnit` is `"um"` by default and also accepts `"nm"`;
`Extrapolation` is `"error"` by default and also accepts `"clamp"`. File
parsing, validation, interpolation of `n + i*k`, and conversion to epsilon are
all performed by the C++ backend.

`SetMaterialModel(Name, Model, Parameters=None)` is the built-in material
entry point. `Parameters` must be a dictionary whenever the selected built-in
model has variable physical parameters.

The scalar Drude model accepts `gamma=0` for the lossless limit
used in idealized paper comparisons. Negative damping is rejected.

Parameter dictionaries are strict: an unknown key or a non-finite numeric
value raises `ValueError`.

Built-in materials are grouped by calculation model, not by one-off material
names. Use the same model name and change the parameter dictionary for
different parameter sets:

| Category | Model names | Notes |
| --- | --- | --- |
| Fixed/model-defined isotropic | `Air`, `Si`, `Ge`, `MoS2` | no parameter dictionary needed; wavelength response follows the built-in model |
| Metal Drude | `Drude` | use parameters for any Drude metal |
| Anisotropic phonon polariton | `PhononPolariton` | three-axis Lorentz oscillator with optional in-plane rotation |
| Magneto-optical garnet | `YIG` | constant gyrotropic tensor |
| Weyl semimetal | `WSM` | xz gyrotropy convention |
| Black phosphorus Drude sheet | `BP` | anisotropic BP effective thin-layer tensor |
| Magnetized InAs | `InAsMagneto` | magnetization along y |
| Magnetized CdTe | `CdTeLorentzDrude` | Lorentz-Drude tensor |
| Magnetized InSb | `InSbLorentzDrude` | Lorentz-Drude tensor |
| Graphene Kubo | `GrapheneKubo` | full local Kubo conductivity model |

All three carrier magneto-optical models use the same signed field convention.
For positive `B_T` (`+B_y`) and positive carrier density, their
xz Hall block is oriented as `epsilon_xz = -i*g` and
`epsilon_zx = +i*g` (with complex dispersive `g` as defined by the selected
model). Reversing `B_T` reverses both off-diagonal entries. This
statement is part of the public coordinate convention; examples must not
reinterpret the sign differently for InAs, CdTe, or InSb.

The YIG model uses
`epsilon = eps_inf*I - i*g*[m_hat]_x`, where
`[m_hat]_x` is the cross-product matrix of the normalized solver-coordinate
magnetization direction. For `dir=(0, +1, 0)`, this gives
`epsilon_xz=-i*g` and `epsilon_zx=+i*g`. Reversing the direction reverses all
off-diagonal entries. Both dielectric parameters may be complex.

Example Drude parameter dictionaries:

```python
AG_DRUDE_PARAMETERS = {
    "eps_inf": 3.4,
    "wp_rad_s": 1.39e16,
    "gamma_rad_s": 2.7e13,
}
AL_DRUDE_PARAMETERS = {
    "eps_inf": 1.0,
    "wp_rad_s": 2.24e16,
    "gamma_rad_s": 1.24e14,
}

sim.SetMaterialModel("Ag", "Drude", AG_DRUDE_PARAMETERS)
sim.SetMaterialModel("Al", "Drude", AL_DRUDE_PARAMETERS)
```

Example alpha-MoO3 phonon-polariton parameter dictionary:

```python
MOO3_PARAMETERS = {
    "eps_inf": (4.0, 5.2, 2.4),
    "wt_cm_inv": (818.0, 545.0, 962.0),
    "wl_cm_inv": (974.0, 851.0, 1010.0),
    "gamma_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0.0,
}

sim.SetMaterialModel("MoO3", "PhononPolariton", MOO3_PARAMETERS)
```

The short parameter names are the only accepted names.

```python
sim.SetMaterialModel("YIG", "YIG", {
    "eps_inf": 4.0, "g": 0.1, "dir": (0.0, 1.0, 0.0),
})
sim.SetMaterialModel("WSM", "WSM", {
    "b_m_inv": 2.0e9, "dir": (0.0, 0.0, 1.0), "vf_m_s": 0.83e5,
    "xi": 3.0, "eps_b": 6.2, "T_K": 300.0,
    "g": 2.0, "tau_fs": 1000.0, "ef_ev": 0.15,
})
sim.SetMaterialModel("BP", "BP", {
    "n_cm2": 5.0e13, "eta_ev": 0.01, "thickness_nm": 1.0,
    "gap_ev": 2.0, "a_nm": 0.223, "twist_deg": 0.0,
})
sim.SetMaterialModel("InAs", "InAsMagneto", {
    "B_T": 4.0, "eps_inf": 12.37, "n_cm3": 7.8e17,
    "m_eff": 0.033, "gamma_rad_s": 1.55e11,
})
sim.SetMaterialModel("CdTe", "CdTeLorentzDrude", {
    "B_T": 3.0, "eps_inf": 7.1, "n_cm3": 3.0e17, "m_eff": 0.09,
    "wt_rad_s": 2.652e13, "gamma_rad_s": 1.24e12,
})
sim.SetMaterialModel("InSb", "InSbLorentzDrude", {
    "B_T": 3.0, "eps_inf": 15.68, "n_cm3": 5.8e17, "m_eff": 0.014,
    "wt_rad_s": 3.376e13, "gamma_rad_s": 2.017e12,
})
sim.SetMaterialModel("Graphene", "GrapheneKubo", {
    "ef_ev": 0.3, "T_K": 300.0, "gamma_ev": 0.010, "thickness_nm": 0.34,
})
```

`gamma_ev` is the carrier-scattering energy used in the paper-style Kubo
formula (`tau = hbar/gamma`). Use either `gamma_ev` or `tau_ps`, never both.
The conversion uses the SI `hbar` value in eV ps.
`GrapheneKubo` is currently inserted as a finite-thickness isotropic layer;
`thickness_nm` therefore participates in the result. It is an effective-layer
approximation and is not identical to a zero-thickness conductive-sheet
boundary condition. For a paper that specifies a surface current jump, report
the thickness sensitivity and do not label the result as an exact sheet-model
reproduction.

Parameter keys:

| Model | Keys | Units |
| --- | --- | --- |
| `GrapheneKubo` | `ef_ev`, `T_K`, `tau_ps` or `gamma_ev`, `thickness_nm` | eV, K, ps or eV, nm |
| `Drude` | `eps_inf`, `wp_rad_s`, `gamma_rad_s` | dimensionless, rad/s, rad/s |
| `PhononPolariton` | `eps_inf`, `wt_cm_inv`, `wl_cm_inv`, `gamma_cm_inv`, `twist_deg` | three-axis values: dimensionless epsilon, cm^-1 frequencies/damping, rotation in degrees |
| `YIG` | `eps_inf`, `g`, `dir` | tensor values and normalized x/y/z direction |
| `WSM` | `b_m_inv`, `dir`, `vf_m_s`, `xi`, `eps_b`, `T_K`, `g`, `tau_fs`, `ef_ev` | SI values as named |
| `BP` | `n_cm2`, `eta_ev`, `thickness_nm`, `gap_ev`, `a_nm`, `twist_deg` | cm^-2, eV, nm, eV, nm, deg |
| `InAsMagneto` | `B_T`, `eps_inf`, `n_cm3`, `m_eff`, `gamma_rad_s` | T, dimensionless, cm^-3, m*/me, rad/s |
| `CdTeLorentzDrude`, `InSbLorentzDrude` | `B_T`, `eps_inf`, `n_cm3`, `m_eff`, `wt_rad_s`, `gamma_rad_s` | T, dimensionless, cm^-3, m*/me, rad/s, rad/s |

`Drude` requires `wp_rad_s` and `gamma_rad_s`; `GrapheneKubo` requires `ef_ev`;
`PhononPolariton` requires all four three-axis arrays. Other listed parameters
have defaults in `material.hpp`. Use explicit `InAsMagneto`, `CdTeLorentzDrude`
and `InSbLorentzDrude` model names for unambiguous tensor queries. The current
registration code also resolves `Drude` to `InAsMagneto` when the material name
contains `inas`, and resolves `LorentzDrude` by `insb`/`cdte` in the material
name (CdTe otherwise). A standalone `tensors` query has no material
name; do not assume those generic names select the same model there.

### Python PML materials

`SetPMLMaterial(Name, BaseMaterial, StretchX=1+0j, StretchY=1+0j, StretchZ=1+0j)`
registers a coordinate-stretched copy of an existing material. For
`s=(StretchX,StretchY,StretchZ)` and `d=sx*sy*sz`, both tensors transform as
`tensor_new[i,j] = d * tensor_base[i,j] / (s[i]*s[j])`. Stretch factors must be
finite and nonzero. Dispersion is retained; replacing the base registration
later does not update the already-created copy.

```python
sim.SetMaterial("host", 2.25)
sim.SetPMLMaterial("absorber", "host", StretchZ=1+0.5j)
sim.AddLayer("absorber_layer", 0.5, "absorber")
```

This creates a constitutive material, not an automatic mesh boundary, thickness
or spatial grading. Add its layers/regions explicitly and check truncation
and thickness convergence. Complex stretching need not satisfy thermodynamic
passivity checks, and anisotropic PML material is not a lossless incident port.
C++ equivalents: `coordinateStretchMaterial(base, sx, sy, sz, name="")` and
`pmlMaterial(base, sx, sy, sz, name="")` in `rcwa/material.hpp`.

### Python Geometry Regions

The region methods and built-in pattern structures are documented in this
section. Runnable patterned-layer constructions are available in the repository's
`../examples/` directory.

Regions are added to an existing layer and replace the layer background inside
the region. Later regions override earlier regions where they overlap.

Full signatures and geometry constraints are listed once in [region methods](#二维区域).

Angles are in degrees. Polygon vertices are local coordinates before rotation
and translation by `Center`.

`SetRegionCircle(..., Rectangles=N)` follows the RETICOLO V9 `res0` default:
`N >= 2` equal-angle nested rectangles approximate the circle and are
normalized so their union has exactly the circle area. Increasing `N` is the
circle-geometry convergence control and does not change the retained basis.

Tapered and profiled structures are built explicitly as ordinary layers. For
each z slice call `AddLayer`, then attach its rectangle, circle, or polygon with
the corresponding `SetRegion...` method.

Full-height or full-width scalar lamellar rectangles use analytic 1D Li
factorization. A single full-height or full-width tensor rectangle also
delegates to the corresponding x-normal or y-normal analytic tensor lamellar
Li route. Genuinely 2D axis-aligned rectangle and cross tensors use exact cell Fourier
integrals and RETICOLO `li=1` y-then-x factorization. Circles use the same path
after RETICOLO's area-normalized nested-rectangle construction. Rotated
rectangles and oblique polygons prefer exact direct Fourier integration when
contained and disjoint; their ordered Li blocks still use a uniform cell grid.
For these arbitrary shapes, increase the layer cell grid and
harmonic orders together and verify convergence of R/T/A and requested fields.

### Python Spectrum API

```python
rows = sim.GetSpectrum(
    np.linspace(16.4, 17.6, 500),
    ["TE", "TM"],
    Workers=20,
)
```

`GetSpectrum(Wavelengths, Polarizations=None, Workers=1)` returns a NumPy
structured array. `Wavelengths` must be one-dimensional. `Polarizations` may be
`None`, a string, or a sequence containing `"TE"`, `"TM"`, `"Both"`, `"LCP"`,
or `"RCP"`. `None` uses the legacy polarization label inferred from
`SetExcitationPlanewave`; the initial default is `["TE"]`. This API and the
named polarization/angle scans evaluate top, zero-order illumination. They
do not preserve an arbitrary complex s/p vector, `Order`, or `FromBottom`.
Use `GetIncidentSpectrum` for the configured physical excitation.

Rows are wavelength-major and preserve the requested polarization order.

`GetIncidentSpectrum(Wavelengths, Workers=1)` returns a dictionary containing
one-dimensional arrays `lambda_um`, `R0`, `T0`, `R`, `T`, `A`, and an
`excitation` dictionary. Every wavelength uses the stored complex amplitudes,
port and incident order. `R`/`T` sum all outgoing diffraction orders relative
to that incident side; `R0`/`T0` always refer to outgoing `(0,0)`, even for a
nonzero incident order. `A=1-R-T` is the finite-stack power deficit; power
entering an absorbing substrate is counted in T. Zero input power is rejected
because normalized efficiencies are undefined. `Workers=0` chooses available
CPU concurrency; wavelength results preserve input order.

```python
sim.SetExcitationPlanewave((17, 0), .7+.2j, .3-.1j,
                          Order=(-1, 0), FromBottom=True)
spectrum = sim.GetIncidentSpectrum([.81, .83, .85], Workers=2)
```

For high-throughput forward/reverse angle sweeps, prefer the multi-angle batch
API:

```python
rows = sim.GetSpectrumForAngles(
    np.linspace(16.4, 17.6, 500),
    [+5.0, -5.0],
    ["TE", "TM"],
    Phi=0.0,
    Workers=20,
)
```

`GetSpectrumForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0,
Workers=1)` returns the same structured dtype as `GetSpectrum`. Rows are
angle-major, then wavelength-major, then polarization-major. The method keeps
one C++ work queue for all angle/wavelength jobs and lets one `Simulation`
share cached patterned-layer Fourier blocks across the requested angles.

When both spectra and exact directional thermal channels are required, use
the fused backend call:

```python
spectrum, thermal = sim.GetSpectrumAndDirectionalThermalChannelsForAngles(
    wavelengths,
    [+5.0, -5.0],
    ["TE", "TM"],
    Phi=0.0,
    Workers=20,
)
```

This returns the same spectrum and thermal dtypes as the standalone APIs, but
prepares each wavelength/angle stack once and performs one exact scattering
cascade. The backend retains every internal diffraction/Maxwell mode and
solves only the exterior radiative incident columns and observable outgoing
rows required by the requested spectrum and complete two-port thermal
row/column deficits. This is an exact projection of the finite-order RCWA
system; it does not discard an internal mode or replace emissivity by a
reverse-angle approximation. The high-level `solve_fr` helper uses this fused
path exclusively.

For per-angle polarization requests, use:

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

`GetSpectrumForAnglePolarizationPairs(Wavelengths, Angles, Polarizations,
Phi=0.0, Workers=1)` accepts one polarization string for all angles or one
polarization per angle. Rows are request-major, then wavelength-major. Matching
angles are solved once with the union of requested polarizations, which avoids
duplicate normal-incidence solves in LCP/RCP half-angle scans. This is a
general batch API; it is not tied to any particular example.

Structured-array fields:

| Field | Meaning |
| --- | --- |
| `lambda_um` | Wavelength. |
| `pol` | Polarization label. |
| `theta_deg`, `phi_deg` | Incidence angles. |
| `harmonics` | Number of retained harmonics. |
| `R0`, `T0` | Zero-order reflection and transmission. |
| `R`, `T` | Total reflection and transmission. |
| `A` | `1 - R - T`. |
| `conservation` | `R + T`; compare with 1 only for a lossless finite stack. |

`GetSpectrum` calls the C++ batch wavelength API. The Python bridge caches
precomputed patterned-layer Fourier matrices by material dependency: changing
a wavelength-dependent uniform layer such as `WSM`, `InAs`, or `Ag` does not
force unrelated patterned geometry layers such as `Si/Air` pores to rebuild
their sampled Fourier blocks.

Spectrum and diffraction power queries select the required exterior channels
while retaining all internal Fourier modes. A single patterned layer between
uniform stacks uses loaded boundary elimination; general multilayers use
rectangular exterior-port cascades. Thermal queries retain all radiative
incident channels on both sides, including TE/TM coherence. Zero-order complex
amplitude queries share this selection, while `GetSParameters` continues to
return the complete complex S matrix. Ill-conditioned cases retain the full
solve and continuity fallback.

For circular-dichroism spectra, request both handednesses explicitly:

```python
rows = sim.GetSpectrum(
    np.linspace(16.4, 17.6, 500),
    ["LCP", "RCP"],
    Workers=20,
)
cd = rows[rows["pol"] == "LCP"]["A"] - rows[rows["pol"] == "RCP"]["A"]
```

For angle-resolved circular dichroism where LCP and RCP are sampled at
different angle sets, prefer `GetSpectrumForAnglePolarizationPairs` so shared
angles reuse one S-matrix solve.

For diffraction-order-resolved output, use the matching order APIs:

```python
orders = sim.GetDiffractionOrders(wavelengths, ["TE", "TM"], Workers=20)
orders_by_angle = sim.GetDiffractionOrdersForAngles(
    wavelengths,
    angles,
    ["TE"],
    Phi=0.0,
    Workers=20,
)
orders_by_pair = sim.GetDiffractionOrdersForAnglePolarizationPairs(
    wavelengths,
    angles,
    polarizations,
    Phi=0.0,
    Workers=20,
)
```

These methods use the same solve ordering as the corresponding total-spectrum
methods, but expand each solve row into one row per retained diffraction order.
Returned fields are `lambda_um`, `pol`, `theta_deg`, `phi_deg`, `harmonics`,
`order_index`, `m`, `n`, `R`, and `T`.

The minimal spectrum example in `../README.md` and the paper-reproduction
scripts in `../examples/` show complete structure construction and result
post-processing.

### Python prepared stack API

`sim.PrepareStack(Wavelength=None, Theta=None, Phi=None)` 返回独立的 `PreparedStack`
对象；`None` 使用仿真当前波长或角度。它冻结当前材料在该波长处的取值、横向纹理、
周期、谐波、计算选项、入射角和有限层顺序。该工作流对应 V10 的 `res1` 准备纹理、
`res2/retc` 改变传播厚度：扫描时更新传播相位和 S 级联，不重新计算材料/Fourier
矩阵、求层本征模或解界面连续条件。

```python
prepared = sim.PrepareStack(Wavelength=.8, Theta=17., Phi=23.)
print(prepared.layer_names, prepared.thicknesses_um)
profiles = [prepared.thicknesses_um, [0.2] * len(prepared.layer_names)]
rows = prepared.GetSpectrumBatch(profiles, ["TE", "TM"], Workers=2)
orders = prepared.GetDiffractionOrders(profiles[1], ["TE", "TM"])
s = prepared.GetSParameters(profiles[1])
```

| 属性或方法 | 参数与结果 |
| --- | --- |
| `layer_names` | 从上到下的有限层名称，不包含上下半空间。 |
| `thicknesses_um` | 准备时各有限层厚度的副本；修改该 Python 列表不改变对象。 |
| `modal_basis_builds` | 准备阶段未通过同栈纹理复用获得的有限层模态数量；不含上下半空间，也不等于底层 LAPACK 调用数。查询不重做准备。 |
| `GetSpectrum(Thicknesses=None, Polarizations=None)` | 与 `Simulation.GetSpectrum` 相同的结构化数组字段，按请求偏振顺序排列。 |
| `GetDiffractionOrders(Thicknesses=None, Polarizations=None)` | 与已有衍射 API 相同的字段，偏振主序、衍射阶次序。 |
| `GetSParameters(Thicknesses=None)` | 与 `Simulation.GetSParameters` 相同的全部四个 S 块复振幅结构化数组。 |
| `GetSpectrumBatch(ThicknessProfiles, Polarizations=None, Workers=1)` | 每个 profile 只级联一次 S，共享给该 profile 的全部请求偏振；结果为 profile 主序、偏振次序。 |
| `WithProfile(Textures, Thicknesses)` | 按当前准备对象的有限层索引重排/重复纹理，返回新准备对象，不重新求本征模。 |
| `WithModules(Modules)` | 模块字典含 `Textures/Thicknesses/Repetitions`，展开层序返回新对象，可用于近场。 |
| `GetModuleSParameters(Modules)` | 二进制重复各模块并组合，不展开重复层序；上下外介质可不同。 |
| `GetSParametersComplexThickness(Thicknesses)` | 固定模态分支的复厚度延拓；返回四块复 S 的结构化数组。 |
| `GetScattering(Thicknesses=None, *, Cutoff=0, TopIn=None, BottomIn=None, TopOut=None, BottomOut=None)` | 四块复数组、外端口索引和内部保留模态数；0 不作内部截断。 |
| `GetFieldGrid(Thicknesses=None, *, Plane, Bounds, Points, fixed_um, Components='E', Polarization=None, Workers=1)` | 复用模态及 Fourier 块，`values` 为 `(components,v,u)`。仅支持单个 TE/TM/LCP/RCP 标签（包括默认偏振）；四个采样关键字必须提供。 |

`Thicknesses` 是按 `layer_names` 排列的完整一维厚度向量，单位微米；长度必须匹配，
每项必须有限且非负。零厚度合法。`None` 使用准备时的厚度。`ThicknessProfiles`
是这些向量的序列或二维 NumPy 数组；空序列返回空结果。批量结果没有新增 profile
编号字段，调用者需保留输入顺序，例如两个偏振时 `rows['R'].reshape(-1, 2)`。

偏振语义与 `GetSpectrum` 一致：从上方零阶入射，支持 `TE/TM/Both/LCP/RCP`，
`None` 使用准备时的默认偏振标签；不保留任意复 s/p 激励、非零入射阶或底部入射。
`Workers=0` 自动选择外层线程数，正整数指定上限。对象可并发读取，求解时释放 GIL；
原 `Simulation` 后续修改或销毁不影响已准备对象。变更波长、角度、材料、纹理、
基组时必须重新 `PrepareStack`；已有纹理的层序变化可使用 `WithProfile/WithModules`。

支持普通均匀/周期/张量材料层，包括有限介电常数金属。理想 PEC/PMC 孔层会明确报错，
其散射算子不能直接套用普通模态相位更新。新 profile 会复制已解模态并解新的相邻界面；
近场调用会重新解激励振幅，不重新求本征模。准备对象保存模态与界面 S 矩阵，
会占用额外内存；病态 S 触发已有连续
条件求解回退时，仍更新全部内部层传播相位，该分支不保证通常的扫描加速。

各方法的参数、端口约定与例子见 [Python 扩展 API](#python-扩展-api)。

### Python peak-search API

For an independent RCWA peak in a narrow bracket, use:

```python
peak = sim.FindAbsorptivityPeak(
    (15.54, 15.63),
    "TE",
    Theta=-8.0,
    Phi=0.0,
    GridPoints=65,
    Refinements=5,
    Workers=14,
)
```

The backend refines the complete wavelength bracket at every level, so a peak
between the initial samples is not discarded and multiple resonances compete
at the final resolution. It returns the final `R`, `T`, `A`, and wavelength.
If the maximum is on a bracket boundary, that sampled boundary result is
returned; enlarge the bracket when an interior resonance is required. For a
resonance with linewidth `Delta lambda`, choose a final grid spacing well below
`Delta lambda` (for example `GridPoints=129, Refinements=6` over a bracket that
is known to contain one peak), then repeat with a finer setting to verify the
peak position and height are stable.

### Python S-Parameter API

```python
s = sim.GetSParameters(16.9, Theta=5.0, Phi=0.0)
```

`GetSParameters(Wavelength, Theta=None, Phi=None)` returns one structured row
per complex matrix entry in `S11`, `S12`, `S21`, and `S22`. If `Theta` or `Phi`
is omitted, the current `SetExcitationPlanewave` angles are used.

`GetSParametersAnalyticContinuationAtGamma(Wavelength)` provides the same full
amplitude matrix at the Gamma point while intentionally bypassing real-power
normalization of the exterior channels. It is restricted to zero tangential
wavevector and is intended for complex-frequency pole maps. For a
nondispersive system, choose a real reference frequency and multiply every
region's relative epsilon and mu, including both exterior half spaces, by the
complex frequency ratio before calling this method. Ordinary spectra must keep
using `GetSParameters` or `GetSpectrum`.

Structured-array fields:

| Field | Meaning |
| --- | --- |
| `lambda_um`, `theta_deg`, `phi_deg` | Solve state. |
| `harmonics` | Number of retained harmonics. |
| `block` | `S11`, `S12`, `S21`, or `S22`. |
| `out_port`, `in_port` | Port numbers, with `1` as the superstrate/top side and `2` as the substrate/bottom side. |
| `out_m`, `out_n`, `out_pol` | Output diffraction order and TE/TM channel. |
| `in_m`, `in_n`, `in_pol` | Input diffraction order and TE/TM channel. |
| `value_re`, `value_im` | Complex amplitude coefficient. |
| `magnitude`, `phase_rad` | Magnitude and phase of the coefficient. |

These values are amplitudes. To compare with `GetSpectrum`, convert amplitudes
to power with the appropriate incident/reflected/transmitted flux weights; do
not treat `|S|^2` as a transmission efficiency when the two ports have
different media.

#### Bottom perfect boundary

`GetSpectrumWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`,
`GetDiffractionOrdersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`
and `GetSParametersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`
terminate the bottom interface with `asyrcwa.PerfectBoundary.PEC` or `.PMC`.
`Boundary` is an enum, not the string used by `AddConductorLayer`.
The methods return the ordinary spectrum, diffraction or S-parameter dtype;
the spectrum has one row, uses the current named polarization, and has zero T.
For S parameters only S11 is nonzero; the bottom port is removed physically,
although all four square blocks remain in the returned array. To insert a
plate inside the stack, use `AddConductorLayer` as described under [Layer Types](#layer-types).

For wavelength sweeps that only need the zero diffraction order, use the lighter
batch helper:

```python
a = sim.GetZeroOrderAmplitudes(
    np.linspace(1.0, 3.5, 251),
    Theta=0.0,
    Phi=0.0,
    Workers=20,
)
```

`GetZeroOrderAmplitudes(Wavelengths, Theta=None, Phi=None, Workers=1)` returns
one structured row per zero-order complex amplitude in the `R` and `T` 2x2
TE/TM blocks. Rows are wavelength-major, then block-major, then output/input
polarization. The block convention is row=`out_pol`, column=`in_pol`, with
polarization order `TE`, `TM`.

Structured-array fields:

| Field | Meaning |
| --- | --- |
| `lambda_um`, `theta_deg`, `phi_deg` | Solve state. |
| `harmonics` | Number of retained harmonics. |
| `block` | `R` for reflected zero order or `T` for transmitted zero order. |
| `out_pol`, `in_pol` | Output and input TE/TM channel labels. |
| `value_re`, `value_im` | Complex amplitude coefficient. |
| `magnitude`, `phase_rad` | Magnitude and phase of the coefficient. |

This helper is intended for Jones-matrix spectra, circular conversion plots,
phase retardance, and paper reproduction workflows. It avoids materializing the
full `S11/S12/S21/S22` matrices for every wavelength.

For directional thermal radiation, use the power-normalized complete two-port
channel deficits rather than substituting reverse-angle absorptivity for
emissivity:

```python
channels = sim.GetDirectionalThermalChannels(
    np.linspace(10.0, 12.0, 401),
    Theta=-1.0,
    Phi=60.0,
    Workers=20,
    Polarizations=["TE", "TM", "LCP", "RCP"],
)
```

`GetDirectionalThermalChannels(Wavelengths, Theta=None, Phi=None, Workers=1,
Polarizations=None)` returns the upward zero-order channels requested through
`Polarizations`. The default is `TE` and `TM`; request
`LCP` or `RCP` explicitly when needed. Circular rows retain the coherent TE-TM
cross term; they are not an incoherent average. `absorptivity` is the column deficit and `emissivity` is the row
deficit of the flux-normalized complete scattering matrix. Both sums include
every propagating diffraction and polarization channel at both lossless
exterior ports. A lossy semi-infinite substrate is part of the absorbing body,
so its complex-`kz` modes are excluded from the radiative-port sum.

The thermal APIs require a passive, local, linear stack. Under the project-wide
`exp(-i*omega*t)` convention, every material is checked using the complete
Hermitian loss operators `(epsilon-epsilon^H)/(2i)` and
`(mu-mu^H)/(2i)`, including off-diagonal tensor terms. A materially negative
eigenvalue raises an error naming the material; ordinary spectrum and
S-parameter APIs continue to support active media. Opaque manually constructed
`PrecomputedPeriodicLayer2D` blocks are rejected by thermal APIs unless their
`sourceMaterials` are retained by `precomputePatternedLayer2d`.

`I-S^H S` and `I-S S^H` describe one passive body (or a stack whose emitting
constituents share one temperature). They are not a substitute for summing the
separate fluctuating-current correlations of layers held at different
temperatures. This scope follows Beenakker's scattering formulation of thermal
emission (DOI `10.1103/PhysRevLett.81.1829`), the general fluctuational-
electrodynamics trace formulation (DOI `10.1103/PhysRevB.86.115423`), and the
adjoint Kirchhoff law for nonreciprocal emitters (DOI
`10.1103/PhysRevX.12.021023`).

Returned fields are `lambda_um`, `pol`, `theta_deg`, `phi_deg`, `harmonics`,
`absorptivity`, `emissivity`, `incident_scattering`, and
`outgoing_scattering`. The identities are
`absorptivity = 1 - incident_scattering` and
`emissivity = 1 - outgoing_scattering`, up to roundoff. For a target outgoing
direction `(+theta, phi)`, evaluate the emissivity rows at the time-reversed
wavevector, represented by `(-theta, phi)` or equivalently
`(+theta, phi + 180 deg)`.

The high-level `asyrcwa.spectrum.solve_fr` helper performs these forward and
reverse calls automatically. Its `A` and `emissivity_same_channel` fields are
therefore thermal channel deficits, not the generally invalid shortcut
`A(-theta)`. The paired `A_reverse` and `emissivity_reverse_channel` fields
expose the exact opposite physical channel without reconstructing it from
reflectance. For a semi-infinite absorbing substrate, `solve_fr` reports only
radiative far-field transmission; power entering that substrate contributes to
`A`.

### Python Field API

For plotting and numerical post-processing, use `GetFieldGrid`. The compact
form inherits the excitation configured by `SetExcitationPlanewave` and derives
the sampling plane, unit-cell bounds, finite-stack depth, and point counts:

```python
sim.SetExcitationPlanewave((5.0, 0.0), sAmplitude=0j, pAmplitude=1.0)
field = sim.GetFieldGrid(16.9, "Hy")

x_um = field["x_um"]
z_um = field["z_um"]
hy = field["Hy"]                 # complex array shaped (z, x)
hy_magnitude = field["magnitude"]
```

Only the wavelength and desired component are needed in the usual case. Both
may also be omitted: the current wavelength and `"E"` are the defaults.

Omitting `Polarization` preserves the configured **complex amplitudes**, port
and order. Scaling both amplitudes scales E/H by that complex factor and
power/loss by its squared magnitude. An explicit polarization overrides only
the s/p amplitudes for that call, retaining the incident port and order.
It does not mutate the simulation. `GetFieldGrid` reports `polarization="Coherent"`
and an `excitation` dictionary for inherited illumination. The compact
`GetFieldPlane` rows use `pol="User"` for inherited illumination (the string
field remains four characters wide).

Automatic behavior:

- `Plane="auto"` chooses the active one-dimensional periodic direction. For a
  two-dimensional basis it chooses `"xz"` or `"yz"` from the incidence
  azimuth; at normal incidence the default is `"xz"`.
- A cross section spans one periodic cell laterally and all finite layers from
  `z=0` to the final interface. An `xy` plane spans one x/y cell at the middle
  of the finite stack.
- Point counts preserve the section aspect ratio, use 201 points on its longest
  axis, and never undersample the retained lateral Fourier orders.
- `Polarization`, `Theta`, and `Phi` inherit the current excitation.
- `Workers=0` automatically uses the available CPU concurrency.

The compact signature is:

```text
sim.GetFieldGrid(
    Wavelength=None,
    Components="E",
    *,
    Plane="auto",
    Bounds=None,
    Points=None,
    fixed_um=None,
    Padding=None,
    Polarization=None,
    Theta=None,
    Phi=None,
    Workers=0,
)
```

`Components` accepts one name or a sequence. Valid values are `"E"`, `"Ex"`,
`"Ey"`, `"Ez"`, `"H"`, `"Hx"`, `"Hy"`, and `"Hz"`. Valid polarizations are
`"TE"`, `"TM"`, `"Both"`, `"LCP"`, and `"RCP"`.

Overrides remain concise. This example includes incident-side air, selects an
explicit resolution, and relies on all other defaults:

```python
field = sim.GetFieldGrid(
    16.9,
    "Hy",
    Points=(241, 301),
    Padding=(2.0, 0.0),
)
```

`Padding=(before_um, after_um)` extends an automatically bounded `xz/yz`
section into the superstrate and substrate. A scalar applies equal padding to
both sides. `Bounds=((u_min, u_max), (v_min, v_max))` replaces all automatic
bounds and cannot be combined with `Padding`. `Points` accepts a positive
integer for both variable axes or an `(u_points, v_points)` pair. Setting an
axis count to `1` samples the center of its automatically derived range.

`GetFieldGrid` returns `values` in `[component, v, u]` order and also exposes
each requested component by name without the component dimension. For a single
component, `magnitude` is its absolute value. Coordinate fields such as
`x_um`, `y_um`, and `z_um` follow the selected plane. The result also contains
`layer_names`, `layer_thickness_um`, `interfaces_z_um`, and
`stack_bounds_z_um`, so plotting code does not need to reconstruct the stack.

`GetFieldPlane` supports the same compact arguments when a structured row array
is more convenient:

```python
rows = sim.GetFieldPlane(16.9, "Hy", Points=(1, 501))
```

It returns the following fields:

Field structured-array fields:

| Field | Meaning |
| --- | --- |
| `lambda_um`, `pol`, `theta_deg`, `phi_deg` | Solve state. |
| `plane`, `component` | Requested plane and component. |
| `iu`, `iv` | Grid indices. |
| `layer_index` | `-1` in the superstrate, `0..n-1` in finite layers, `n` in the substrate. |
| `x_um`, `y_um`, `z_um` | Global coordinates. |
| `z_local_um` | Local depth in the containing region. |
| `value_re`, `value_im` | Complex component value. |
| `magnitude` | Absolute value of the returned component. |

Use the compact form and override only the defaults that are meaningful for the
particular figure or analysis.

### Physical order amplitudes and local power

These methods follow S4's naming and layer/offset conventions. They use the
exact complex `sAmplitude,pAmplitude` from `SetExcitationPlanewave`; they do
not reduce an arbitrary coherent pair to a polarization label. Named spectrum
scans use polarization labels; field grids preserve the configured excitation
when `Polarization` is omitted.

```python
sim.SetWavelength(0.83)
sim.SetExcitationPlanewave(Angles=(21,37), sAmplitude=0.7+0.2j, pAmplitude=0.3-0.1j)
orders = sim.GetDiffractionAmplitudes()
forward, backward = sim.GetPowerFlux(Layer="film", zOffset=0.15)
flux_orders = sim.GetPowerFluxByOrder(Layer="film", zOffset=0.15)
point = sim.GetPowerDensity(Position=(0.12, -0.08, 0.15))
grid = sim.GetPowerDensityGrid(Plane="xz", Bounds=((-0.6,0.6),(0.01,0.29)),
                               Points=(81,41), fixed_um=0)
layers = sim.GetLayerAbsorption(Quadrature=(16,16,24))
```

`GetDiffractionAmplitudes(Wavelength=None)` returns a list of dictionaries,
including evanescent orders. `order=(m,n)` and `side` (`reflection` or
`transmission`) identify each row. `k` is the complex **wavevector/k0**, not a
unit direction. `E` and `H` are the physical Cartesian complex field vectors
at the top (reflected) or bottom (transmitted) interface at x=y=0. They obey
`k x E=mu*H`, `k x H=-epsilon*E` with normalized H. `Jones=(s,p)` are physical
electric amplitudes in `s=(-ky,kx,0)/kt`, `p=s x k/sqrt(epsilon*mu)`; at normal
incidence s=(0,1,0). Thus `E=Jones[0]*s+Jones[1]*p`. These are not V10's
flux-normalized amplitudes. `theta_deg` is measured from the outward normal
and `phi_deg` from +x; theta is NaN for evanescent or attenuated waves.
`propagating` requires a nonzero real kz. `efficiency` is signed outward
normal Poynting flux divided by incident flux, evaluated at the interface;
it includes interface power entering a lossy substrate. Zero incident power
gives NaN efficiency. Exterior Jones outputs currently require isotropic
scalar materials; internal dielectric layers may have full tensors.

`GetDiffractionJones(Wavelength=None, FromBottom=False, IncidentOrder=(0,0))`
returns one row per retained reflected/transmitted order. Rows contain `order`,
`side`, `k`, `theta_deg`, `phi_deg`, and `propagating`, with two complex `2x2`
matrices: `Jones` maps physical incident electric `(s,p)` amplitudes to output
`(s,p)` amplitudes; `power_Jones` uses unit-flux channels, so squared column
magnitudes sum to the diffraction efficiency for unit TE/TM incidence.
Evanescent or absorbing output ports have NaN `power_Jones`; their physical
`Jones` remains available. Both incident polarizations share one prepared
modal stack and one S-matrix cascade. The current s/p amplitudes are ignored.

`FromBottom=True` selects substrate incidence without changing geometry or
transverse momentum. The angles still define the **zero-order momentum in the
superstrate**, as in `GetSParameters`; the bottom incidence angle consequently
differs if its index differs. `IncidentOrder` selects a retained propagating
order at that same Bloch momentum. Jones conversion requires isotropic exterior
media, a positive lossless incident medium, and no exact exterior Rayleigh
cutoff. Normal-incidence s is +y; p is `s x k/n` for each wave, including upward
waves. These basis and coordinate conventions must be converted before comparing
complex entries directly with V10. C++: `solveDiffractionJones(fromBottom,
incidentOrder)` and `DiffractionJonesResult` in `results.hpp`.

`GetRepeatedSParameters(Repetitions, Wavelength=None)` returns the same structured
S-parameter rows as `GetSParameters`, for the **entire finite stack repeated**
`Repetitions` times. It constructs the cell once and uses O(log Repetitions)
Redheffer products; it does not expand layers or form an unstable transfer
matrix. Both exterior epsilon/mu tensors must be identical at this wavelength
so connected ports share one ordered basis. The intervening reference medium
has zero thickness. Zero repetitions returns the through connection (S11=S22=0,
S12=S21=I). Repetitions must fit an unsigned 64-bit integer. This is a far-field
S-matrix operation; it does not mutate the simulation or provide repeated-cell
near fields. C++: `solveRepeatedSParameters(repetitions)`, `repeatSMatrix`, and
`cascadeSMatrix`. Low-level cascade callers must supply identical adjacent port
bases. Nested profile descriptions, unequal external terminations and field
reconstruction of a compressed repeated stack remain separate extensions.

`GetPowerFlux(Layer=None,zOffset=0)` returns normalized `[R,T]` for the configured
complex s/p amplitudes, incident port, and incident order when `Layer` is
omitted; nonzero offset requires a layer. With a finite layer name or index,
or `"Superstrate"` / `"Substrate"`, it returns signed cell-average
`[forward,backward]` at the local offset. Finite offsets must be within the
layer. Exterior offsets are measured from their adjacent interface. The sum
is the physical net flux along +z. Interference between the two modal groups
is allocated symmetrically; in absorbing media neither group should be
interpreted as an independent positive power. `GetPowerFluxByOrder` returns
`orders`, `forward`, `backward`, `net`, `incident`. Inside a patterned layer
these are Fourier contributions, not independent propagating waves.
Inside conductor holes `GetPowerFlux` integrates orthogonal waveguide modes
analytically; exact cutoff makes directional splitting undefined and raises
an error, while net layer absorption remains available. The by-order method
rejects conductor layers since aperture modes are not diffraction orders.

`GetPowerDensity(Position,Wavelength=None)` returns `Poynting=(Px,Py,Pz)`,
`electric_loss`, `magnetic_loss`, and their sum `loss`. `GetPowerDensityGrid`
accepts optional `Wavelength`, and keyword `Plane`, `Bounds`, `Points`,
`fixed_um` with the same geometric defaults as `GetFieldGrid`. Its arrays
have shape `(v,u,3)` for Poynting and `(v,u)` for loss; `u_um`, `v_um`,
`plane`, `fixed_um` identify the coordinates. Loss uses the full tensors:
`P=Re(E x H*)/2`, `q=k0*Im(E^H epsilon E + H^H mu H)/2`. Hermitian
gyrotropy does not create artificial absorption. H means Z0 times SI H.
Flux is a cell average (multiply by cell area to get cell-integrated power);
q is per micrometer. For SI E in V/m, divide flux by Z0 for W/m^2 and multiply
q by 1e6/Z0 for W/m^3. Interfaces follow the field API's layer-side convention;
sample strictly inside a material for unambiguous volume density.

`GetLayerAbsorption(Wavelength=None,Quadrature=(10,10,16))` returns one
dictionary per finite layer. `top_flux-bottom_flux=absorbed`, and `fraction`
is absorbed/incident flux. `volume_integral` is an independent Gauss integral
of local q, normalized by cell area; `integration_residual=volume_integral-
absorbed`. Dielectric surface flux uses exact Fourier orthogonality; conductor
surface flux uses exact aperture-mode orthogonality. `z_um`, `z_weights_um`,
`loss_by_z` expose depth integration. `loss_by_zx` averages over y and
`loss_by_zy` over x, with respective `(z,x)` / `(z,y)` shapes; transverse
nodes and weights are in `x_um`, `y_um`, `x_weights_um`, `y_weights_um`.
Weights integrate lengths, not normalized coordinates.

`by_material` maps each sampled material name to `electric`, `magnetic`,
`volume_integral` (their sum), and `fraction` (volume integral / positive
incident flux). Separate regions with the same name are merged within each
layer. These contributions sum to the layer's `volume_integral`, including
magnetic and full-tensor losses. They need not sum to the surface-flux
`absorbed` at finite truncation: the difference remains in
`integration_residual`. Ideal-conductor interiors contribute no volume loss;
aperture materials are included. Zero incident amplitudes give zero losses
and NaN normalized fractions.

Material lookup, tensor evaluation and material accumulator selection are
performed before depth integration. Dielectric spatial synthesis reuses
separable x/y phase tables, with O((nx+ny)N) storage and exponential evaluations
instead of evaluating exponentials at all nx*ny*nz*N combinations. Depth
coefficients and the existing field reconstruction remain shared with the
field API; conductor fields retain their analytic aperture-mode path.

Gauss orders must be 1..256. Integration splits at axis-aligned rectangle,
lamellar, sampled-cell and aperture boundaries; curved/rotated boundaries
require independent quadrature refinement. Local E/H use the same selected
reconstruction as `GetFieldGrid`. The default Fourier synthesis can produce
different patterned-volume and surface losses at finite Fourier order;
`SetFieldReconstruction("Continuous")` enables Li-consistent lamellar and
piecewise-grid 2D fields for scalar/diagonal material tensors.
Refine Fourier orders and quadrature
independently; the residual is never forcibly corrected. Opaque precomputed
C++ Fourier blocks cannot supply spatial material loss without geometry.
These postprocessing methods use the configured single plane wave, with
coherent s/p amplitudes, either incident port, and a retained propagating order;
coherent beam/current-source and complex-Bloch power postprocessing is not
part of this API.

### Material sampling without a field solve

`GetMaterialAt(Position, Wavelength=None)` samples the local constitutive
material at `(x,y,z)` in micrometers. It returns complex `(3,3)` `epsilon` and
`mu`, `material`, `layer_index`, `z_local_um`, `lambda_um`, and
`perfect_boundary` (`None`, `"PEC"`, or `"PMC"`). Finite layer indices are
zero-based, with -1 for the superstrate and the number of finite layers for
the substrate. An interface belongs to the upper finite layer, following
the field depth locator; sample away from boundaries for volume analysis.

`GetMaterialGrid(Wavelength=None, *, Plane="auto", Bounds=None, Points=None,
fixed_um=None)` uses the field API's plane and coordinate defaults. Its
`epsilon` and `mu` arrays have shape `(v,u,3,3)`. The `(v,u)` arrays
`material_id` and `layer_index` identify materials and layers; `materials`
maps material IDs to names. `perfect_boundary` is 0 for ordinary material,
1 for PEC, and 2 for PMC. In an ideal-conductor interior the material ID is
-1 and both tensors contain NaN: an ideal boundary has no finite local
epsilon/mu. Apertures return their filling material. Coordinates are
`u_um`, `v_um`, `plane`, `fixed_um`; `lambda_um` records the evaluation wavelength.

Sampling uses the original geometry, including periodic wrapping, native
curved/rotated shapes and last-region precedence; it does not sample a Fourier
approximation. Each material object's dispersive tensors are evaluated once
per call. No Fourier matrices or eigenmodes are constructed, so evanescent
incident orders, Rayleigh cutoffs and unsupported field-reconstruction options
do not prevent geometry inspection. C++: `sampleMaterials(points)` returns
`MaterialSample` values and rejects opaque precomputed Fourier layers when
their interior is queried because they lack material geometry.

### Coherent beams and impressed currents

`GetExcitedFieldGrid(Excitation, Wavelength=None, Components="E", *, Plane="auto",
Bounds=None, Points=None, fixed_um=None, Workers=0, SamplePoints=None)` returns the same compact
field layout as `GetFieldGrid`. It coherently sums complex E/H **before** computing
`E` or `H` magnitudes. The ordinary configured plane wave is not added implicitly.
`theta_deg` and `phi_deg` are `None`, since a superposition has no single angle.
The C++ counterpart is `RcwaSolver::solveExcitedFieldGrid(request, excitation)`;
definitions are in `rcwa/excitation.hpp` and implementation in `src/rcwa/excitation.cpp`.

`SamplePoints` optionally supplies explicit `(P,3)` coordinates. In that case
the grid is only a storage layout, with `values` shaped `(components,P,1)`.
Prefer `GetExcitedFields(Excitation, Points, Wavelength=None, Workers=0)` when
only Cartesian E/H samples are needed: it returns a `(P,6)` complex array.

```python
field = sim.GetExcitedFieldGrid(
    {"Beams": [{"Profile": "Gaussian", "Widths": (0.8, 1.1),
                "Center": (0.1, -0.2, 0.2), "KParallel": (0.15, -0.08),
                "Electric": (1.0, 0.0), "NA": 0.85, "Quadrature": (16, 48)}]},
    1.37, ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"],
    Plane="xy", Bounds=((-1, 1), (-1, 1)), Points=(101, 101), fixed_um=0.5,
)
```

All lengths are in micrometers. Depth z points down, and time dependence is
`exp(-i*omega*t)`. A beam defines tangential electric field at its reference plane
`Center[2]`; `Electric=(Ex,Ey)` may be complex. `Gaussian` widths are the 1/e
**amplitude radii**. `Rectangle` widths are full widths of a finite plane-wave
window. `KParallel=(kx/k0,ky/k0)` sets the carrier, with phase referenced to
`Center`. `FromBottom=True` injects from the substrate instead of the superstrate.
Arbitrary coherent angular spectra can also be supplied as `Waves`, a list of
`{"KParallel": (kx/k0,ky/k0), "Electric": (Ex,Ey), "ReferenceZ": z,
"FromBottom": False}`. The reference-plane wave convention is
`E_t(x,y,z_ref)=(Ex,Ey)*exp(i*k0*(kx*x+ky*y))`.

Beam Fourier amplitudes are analytic: `pi*wx*wy*exp(-((qx*wx)^2+(qy*wy)^2)/4)`
for Gaussian and `wx*wy*sinc(qx*wx/2)*sinc(qy*wy/2)` for Rectangle, where
`sinc(t)=sin(t)/t`. They are integrated coherently with measure
`d(kx_phys)*d(ky_phys)/(2*pi)^2`. Longitudinal fields follow Maxwell transversality,
and each angular component is propagated through the full stack. `NA` selects
the disk `|k_parallel| <= NA*k0`; its exterior must be positive, lossless and
isotropic, and `NA <= n`. `Quadrature=(radial,azimuthal)` defaults to `(12,48)`.
Increase it independently of `Orders` until the complex fields converge.
Finite NA band-limits both profiles, so the waist amplitude and sharp rectangular
edges are not artificially renormalized. Explicit `Waves` can include evanescent
components away from exact exterior Rayleigh cutoff.

Explicit `Waves.KParallel` and `SourceBloch` accept complex pairs; the
finite-beam carrier and its propagating-disk quadrature remain real. Complex
transverse continuation uses V10's default Maystre sheet in isotropic
halfspaces: `q=exp(i*pi/4)*sqrt(-i*(epsilon*mu-kx^2-ky^2))`, where q and kx/ky
are normalized by k0. In particular, a continued propagating wave may have
`Im(q)<0`; replacing it by a decaying root changes the boundary condition.
This is a specified analytic sheet, not automatic tracking across its branch
cut. Real wavevectors retain the ordinary outgoing/flux convention.
Complex source profiles retain their full analytic Gaussian/sinc transforms.

`GetSParametersAnalyticContinuation(Wavelength, BlochWavevector)` uses reduced
coordinates `(kx_phys*ax/(2*pi), ky_phys*ay/(2*pi))`, including the `Lattice`
specified for a uniform-only stack. It returns modal amplitude coefficients,
not power efficiencies for complex incidence. The modal normalization uses
real norms/flux magnitudes, so individual S entries in this basis must not be
assumed holomorphic; physical fields are the appropriate comparison quantity.
For example, normalized wavevector `(.17+.035j,.11-.02j)` at wavelength 1.37
and lattice `(1.2,1.1)` corresponds to
`BlochWavevector=((.17+.035j)*1.2/1.37,(.11-.02j)*1.1/1.37)`.

This is the exact vector angular-spectrum principle used by V10's plane-wave
superposition paths. It does **not** reproduce the scalar-waist Fresnel approximation
in `retfaisceau` or automatically select its special vortex/polarization presets;
those are different field definitions. Arbitrary such vector spectra can be
expressed through `Waves`.

```python
field = sim.GetExcitedFieldGrid(
    {"Sources": [
        {"Position": (0.12, -0.07, 0.3), "Electric": (1, 0, 0)},
        {"Position": (-0.1, 0.05, 0.4), "Magnetic": (0, 1j, 0)},
    ], "SourceBlochPoints": (12, 12)},
    1.37, ["Ex", "Ey", "Ez"], Plane="xy",
    Bounds=((-1, 1), (-1, 1)), Points=(101, 101), fixed_um=0.6,
)
```

`Sources` contains electric and/or magnetic impressed currents with convention
`curl E = i*k0*mu*H - M`, `curl H = -i*k0*epsilon*E + J`; H is impedance-normalized.
`Electric` and `Magnetic` are integrated three-component source amplitudes,
not dipole moments or incident field amplitudes. In SI units the equivalent
normalized electric current is `Z0*J_SI`; coordinates here use micrometers.
`Profile="Point"` is the default. `Gaussian` or `Rectangle` with `Widths`
gives a unit-integral transverse current distribution concentrated at the same
z plane. Thus their Fourier coefficients have no extra profile area multiplier.
Use these profiles for extended sheet/interface sources. Complex source amplitudes
control relative phases; all listed sources are solved together.

Interior source planes split propagation exactly without inserting artificial
material. For normal currents, `Host="material_name"` selects the microscopic
embedding tensor at an interface or in a patterned layer; it is inferred only
strictly inside a homogeneous layer. Tangential currents need no Host. For local
host tensors, put `jz=Jz/epsilon_zz`, `mz=Mz/mu_zz`. The Fourier jumps from above
to below are
`(kx*jz+mu_yz*mz-My, ky*jz-mu_xz*mz+Mx,
kx*mz-epsilon_yz*jz+Jy, ky*mz+epsilon_xz*jz-Jx)` in `(Ex,Ey,Hx,Hy)` order,
where kx/ky are normalized by k0. Point-source Fourier factors are
`exp(-i*k_parallel*r_source)/cell_area`. These are V10 `rets`' Maxwell jump
equations after its coordinate, magnetic-source sign and area conventions are
converted explicitly; no large-permittivity source approximation is used.

`SourceBloch=(bx,by)` defaults to `(0,0)` and denotes reduced Bloch coordinates
`k_parallel*period/(2*pi)`. A single solve describes **Bloch-periodic copies** of
the specified currents. `SourceBlochPoints=(Nx,Ny)` with both counts positive
instead uses midpoint quadrature over the first Brillouin zone to approximate
an isolated source distribution in the infinite periodic structure. It ignores
`SourceBloch`. Both Bloch-grid density and Fourier `Orders` need convergence
checks, especially in lossless structures near grazing channels or poles.
The result records `source_representation` explicitly. Beams already use a
continuous angular spectrum and are not periodic Gaussian envelopes.

Sources must lie within the finite stack or on its outer interfaces; add an
explicit finite host layer to place a source in an exterior halfspace. Sampling
exactly on a current plane is rejected because sheet fields have jumps and
normal currents include delta distributions. Sample above or below the plane.
Internal ideal-conductor aperture sources and injection between touching ideal
conductors require an aperture Green-function extension and are rejected.
Source-power/self-field regularization, spontaneous-emission rates, PML coordinate
maps, and V10 `retoc` plasmon/asymptotic decomposition are not provided by this API.
In patterned media this API follows `SetFieldReconstruction`, consistently
with `GetFieldGrid`. The default Fourier fields can differ from V10's local
D/epsilon postprocessing at finite truncation; Continuous enables that
reconstruction for supported lamellar and 2D piecewise-grid media.

## 完整 Python 签名索引

本节逐项列出 `asyrcwa` 当前导出的应用接口。签名来自实际编译后的 pybind11
模块；大写参数名与绑定保持一致。`Simulation` 没有公开构造器，必须通过下列工厂
函数创建。修改材料、几何或谐波阶数会使相关层缓存失效；RETICOLO Fourier
策略由后端固定，不作为 Python 输入参数。

### 顶层构造与函数

| 签名 | 返回值与用途 |
| --- | --- |
| `New(Lattice=1.0, Orders=None)` | 唯一仿真工厂；均匀多层、光栅和二维超表面均返回同一个 `Simulation`。`Orders` 使用 RETICOLO 矩形阶数范围。 |
| `tensors(Model, Wavelength_um, Parameters=None)` | 计算内置色散模型，返回 `{"epsilon": complex[3,3], "mu": complex[3,3]}`。 |
| `tensors_batch(Model, Wavelengths_um, Parameters=None)` | 一次构造模型并批量求张量，返回 `epsilon/mu` 两个 `complex128[L,3,3]` 数组。 |
| `wl_grid(start_um, stop_um, points)` | 返回等间距 `float64` 一维数组；`points>=1`，等于 1 时仅含 start，否则含两端点。允许递减范围；求解器另行要求正波长。 |

`Orders` 传入时应写成 `(OrderX, OrderY)`；后端固定使用 RETICOLO 的矩形索引范围。

### 状态、材料与激励

| `Simulation` 方法 | 说明 |
| --- | --- |
| `SetMaterial(Name, Epsilon, Mu=None)` | 注册或替换材料。标量为各向同性值；NumPy `3x3` 复数组为张量；`Mu` 缺省时使用材料对象中的值或单位磁导率。 |
| `SetMaterialNK(Name, Path, WavelengthUnit="um", Extrapolation="error")` | 直接注册三列 `wavelength n k` 文本文件；文件从第一行开始就是数值数据，不需要表头。读取、校验、插值和介电常数转换均由 C++ 后端完成。 |
| `SetMaterialModel(Name, Model, Parameters=None)` | 以可选参数字典注册内置色散材料。未知模型、未知参数键和缺失必填物理参数会抛出 `ValueError`。 |
| `SetSuperstrate(Material)` | 设置入射半空间；材料必须已注册。远场功率接口要求其各向同性、无损且折射率实部为正。 |
| `SetSubstrate(Material)` | 设置透射半空间；材料必须已注册，可为有损或各向异性材料。 |
| `SetWavelength(Wavelength)` | 设置单状态接口使用的正波长，单位 um。 |
| `SetFrequency(Frequency)` | 设置归一化频率并令 `wavelength_um = 1 / Frequency`；不是 Hz 接口。 |
| `SetExcitationPlanewave(Angles, sAmplitude=1+0j, pAmplitude=0j, Order=0, *, FromBottom=False)` | 设置 `(theta_deg, phi_deg)`、物理 s/p 复电场振幅、入射级次与端口；`Order=m` 等价于 `(m,0)`，也接受 `(m,n)`。场、功率、吸收和 `GetIncidentSpectrum` 共用完整配置。 |
| `SetHarmonicOrders(OrderX, OrderY)` | 切换到显式非负阶数模式并清空图案层缓存。 |
| `SetHarmonicRanges(X, Y=(0,0))` | 含端点的非对称整数范围，见 [Bloch eigenmodes](#asymmetric-fourier-ranges-and-bloch-eigenmodes)。 |
| `SetPMLMaterial(Name, BaseMaterial, StretchX=1+0j, StretchY=1+0j, StretchZ=1+0j)` | 注册坐标拉伸材料，见 [PML materials](#python-pml-materials)。 |
| `SetFieldReconstruction(Method)` | `Fourier`（默认）或 `Continuous`，见 [Continuous interface fields](#continuous-interface-fields)。 |
| `SetSymmetry(X=None, Y=None, Polarization=None, Automatic=True)` | 镜像策略，见 [Computation policies](#computation-policies-mirrors-disk-cache-and-sparse-matrices)。 |
| `SetCache(Directory="", ReadOnly=False)` | 设置磁盘模态缓存；空目录字符串关闭持久缓存。 |
| `SetSparseProducts(Enabled=True)` | 启用符合稀疏条件的矩阵乘法；默认策略为关闭。 |

入射约定：z 向下，时间因子为 `exp(-iωt)`；s 沿 `(-ky,kx,0)`，
法向入射时 s 沿 +y，p 为 `s × k/n`。顶部入射在 z=0 定义振幅，底部入射
在有限堆栈总厚度处定义振幅。`Angles` 始终定义上包层零级波的 Bloch 横向动量；
选择 `(m,n)` 后增加 `(m*lambda/period_x,n*lambda/period_y)`。
`FromBottom=True` 保持该横向动量，改变传播方向，因此不同包层折射率下的实际入射角不同。
所选级次必须保留在 Fourier 基中且可传播，入射包层必须各向同性、正值、无损；
精确外部 Rayleigh 截止仍明确报错。旧命名偏振扫描仍使用上入射零级语义。
C++ 对应 `PlaneWaveExcitation`、`solveIncidentSpectrum` 和场/功率/吸收重载；
均匀结构需要通过 `setPeriod({px,py})` 设置非零级次所用的周期。

材料名是结构中的引用键。重新注册同名材料后，依赖它的预计算图案层会按色散性和
依赖关系失效；已经添加的层不需要重新添加。

### 统一层与图案结构

| `Simulation` 方法 | 说明 |
| --- | --- |
| `AddLayer(Name, Thickness, Material)` | 追加有限层并指定背景材料；没有区域时自动走均匀层 TMM。 |

普通材料层的构造见 [Python Stack Setup](#python-stack-setup)；理想导体层使用 `AddConductorLayer`。

### 二维区域

后添加的区域覆盖先添加区域。`Center=(x_um, y_um)`；`Angle` 为绕局部原点的逆时针
角度；多边形 `Vertices` 是应用旋转和平移前的局部坐标。

| `Simulation` 方法 | 说明 |
| --- | --- |
| `SetRegionCircle(Layer, Material, Center, Radius, Rectangles=10)` | 添加圆，`Radius > 0`；`Rectangles` 为 RETICOLO V9 默认等角嵌套矩形数，范围 `[2,4096]`。 |
| `SetRegionRectangle(Layer, Material, Center, Angle, Halfwidths)` | 添加旋转矩形，`Halfwidths=(hx, hy)`。 |
| `SetRegionPolygon(Layer, Material, Center, Angle, Vertices)` | 添加简单多边形；顶点至少 3 个，不应自相交。 |
| `SetRegionEllipse(Layer, Material, Center, Angle, Radii, Vertices=96)` | 原生椭圆，`Radii=(rx, ry)`，优先解析直接卷积；Vertices 仅控制边界辅助近似。 |
| `SetRegionRegularPolygon(Layer, Material, Center, Angle, Sides, Radius)` | 添加正多边形，`Sides >= 3`。 |
| `SetRegionTriangle(Layer, Material, Center, Angle, Radius)` | 正三角形便捷接口。 |
| `SetRegionCross(Layer, Material, Center, Angle, ArmLength, ArmWidth)` | 原生十字区域；轴对齐时直接卷积和 Li 分解使用精确分区，旋转后优先解析直接卷积。 |
| `SetRegionRing(Layer, Material, HoleMaterial, Center, OuterRadius, InnerRadius)` | 原生圆环及孔材料内圆，优先解析直接卷积；要求 `0 <= InnerRadius < OuterRadius`。 |
| `SetRegionRoundedRectangle(Layer, Material, Center, Angle, Halfwidths, CornerRadius, VerticesPerCorner=16)` | 原生圆角矩形，优先解析直线与圆弧级数积分；Li 分解仍需采样收敛。 |
| `SetRegionCapsule(Layer, Material, Center, Angle, Length, Radius, VerticesPerCap=32)` | 原生胶囊形，Length 为以 Center 为中心的总长；优先解析直接卷积，Li 分解仍需采样收敛。 |
| `AddConductorLayer(Name, Thickness, Boundary="PEC")` | 添加内部理想导体层；支持 PEC/PMC，未添加孔时为实心板。 |
| `AddConductorAperture(Layer, Material, Center, Widths, ModeOrders=(0,0))` | 添加互不重叠的轴对齐矩形孔；Widths 为全尺寸，大于周期（含正无穷）表示该方向无限长。孔内使用均匀、无源、各向同性材料。 |
| `SetRegionTrapezoid(Layer, Material, Center, Angle, BottomWidth, TopWidth, Height)` | 等腰梯形，宽高为全尺寸；优先解析边界积分。 |
| `SetRegionStripe(Layer, Material, Center, Angle, Width)` | 添加跨越周期单胞的条带。 |

### Fourier 收敛

`SetFourierConvergenceOptions(PolarizationDecomposition=False, PolarizationBasis="VectorField", SubpixelSmoothing=False, LanczosSmoothing=False, LanczosPower=1, LanczosWidth=1.0, Resolution=8, AnalyticCircularGeometry=False)`
设置收敛选项。

Python 前端默认使用 RETICOLO `li=1` ordered-Li。调用
`SetFourierConvergenceOptions(...)` 可显式启用偏振分解、Lanczos 平滑和解析圆盘
Fourier 变换。`AnalyticCircularGeometry=True` 保留原有圆形层的闭式圆盘选项。
原生椭圆、圆环、圆角矩形、胶囊形和多边形默认优先解析直接卷积，重叠或跨单胞边界时保守回退。
解析直接卷积不代表 Li 分解脱离采样；可检查 `analytic_direct_convolution` 和
`factorization_uses_sampled_geometry`。`PolarizationBasis`
可取 `VectorField`/`VL`、`Normal`/`NV` 或 `Jones`。

曲线及斜边界的 Li 块仍需联合检查几何分辨率和 `Orders` 收敛。

### 诊断、Fourier 块与缓存

| `Simulation` 方法 | 返回值 |
| --- | --- |
| `GetHarmonicBasis()` | 结构化数组，字段为 `order_index, m, n`。 |
| `GetWavevectorMatrices(Wavelength=None, Theta=None, Phi=None)` | 返回求解状态、`orders`、复数 `Kx/Ky` 对角矩阵及 `kx_diag/ky_diag`。 |
| `GetLayerFourierMatrices(Layer, Wavelength=None)` | 返回普通材料卷积块、Li Q 块、zz 逆块及因子分解元数据。 |
| `GetLayerModes(Layer, Wavelength=None, Theta=None, Phi=None)` | 返回层模态矩阵 `W`、传播常数 `gamma`、传播相位 `phase` 与模态路径标志。 |
| `PrecomputeLayerCache(Layer=None, Wavelength=None)` | 预热一个或全部图案层缓存，并返回与 `GetLayerCacheInfo` 相同的列表。 |
| `GetLayerCacheInfo(Layer=None)` | 返回一个或全部图案层的缓存状态列表；均匀层不在列表中。 |
| `GetComputationInfo()` | 当前执行选项和累积缓存/对称/稀疏计数，见 [Computation policies](#computation-policies-mirrors-disk-cache-and-sparse-matrices)。 |

`GetWavevectorMatrices` 字典字段：

| 字段 | 类型与含义 |
| --- | --- |
| `wavelength_um`, `theta_deg`, `phi_deg` | 实际使用的状态。 |
| `period_x_um`, `period_y_um`, `harmonics` | 晶格周期与保留谐波数 `N`。 |
| `orders` | 长度 `N` 的 `(order_index,m,n)` 结构化数组。 |
| `Kx`, `Ky` | `complex128[N,N]` 归一化切向波矢对角矩阵。 |
| `kx_diag`, `ky_diag` | 对角元素的一维视图副本。 |

`GetLayerFourierMatrices` 字典字段：

| 字段 | 类型与含义 |
| --- | --- |
| `layer`, `wavelength_um`, `harmonics`, `orders` | 层名、状态与谐波基。 |
| `eps`, `mu` | 普通卷积块字典；键为 `xx,xy,xz,yx,yy,yz,zx,zy,zz`，值为 `complex128[N,N]`。 |
| `li_eps_q`, `li_mu_q` | Li 正确乘积规则后的 Q 块，键和尺寸同上。 |
| `li_eps_q_zz_inverse`, `li_mu_q_zz_inverse` | 纵向消元使用的 `complex128[N,N]` 逆块。 |
| `metadata` | `valid`、`harmonic_count`、`factorization_complete`、标量/对角快路径、采样适用性及 formulation 信息。 |

`GetLayerModes` 的 `kind` 可能为 `UniformBerreman`、`LamellarRcwa`、
`PatternedRcwa` 等后端路径名。`W` 的列是模态状态向量，`gamma` 是对应传播常数，
`phase` 是穿过该层厚度后的相位因子；这些量是诊断数据，模态列次序不承诺跨版本
稳定。

缓存信息字典包含 `layer`、`kind`、`region_count`、
`has_precomputed_tensor_cache`、`has_geometry_cache`、`sample_count_x/y`、
`material_slot_count` 和 `cached_material_dependencies`。解析 Fourier 路径可能直接
建立张量缓存而不建立采样几何缓存，因此 `has_geometry_cache=False` 不等于未缓存。

### 求解方法完整清单

| `Simulation` 方法 | 返回值与行顺序 |
| --- | --- |
| `GetSpectrum(Wavelengths, Polarizations=None, Workers=1)` | 总功率结构化数组；波长主序、偏振次序。 |
| `PrepareStack(Wavelength=None, Theta=None, Phi=None)` | 冻结已解纹理和层序，返回可跨调用扫描厚度的 `PreparedStack`。 |
| `GetDiffractionOrders(Wavelengths, Polarizations=None, Workers=1)` | 逐衍射级次功率；每个光谱行展开为 `N` 行。 |
| `GetSpectrumForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0, Workers=1)` | 角度主序、波长次序、偏振末序。 |
| `GetDiffractionOrdersForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0, Workers=1)` | 与上一接口相同的求解顺序，再按级次展开。 |
| `GetSpectrumForAnglePolarizationPairs(Wavelengths, Angles, Polarizations, Phi=0.0, Workers=1)` | 请求主序、波长次序；`Polarizations` 可为单字符串或与 `Angles` 等长。 |
| `GetDiffractionOrdersForAnglePolarizationPairs(Wavelengths, Angles, Polarizations, Phi=0.0, Workers=1)` | 配对请求的逐级次版本。 |
| `GetSpectrumAndDirectionalThermalChannelsForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0, Workers=1)` | 返回 `(spectrum, thermal)`，共享一次准备和完整散射级联。 |
| `FindAbsorptivityPeak(WavelengthBracket, Polarization, Theta=None, Phi=None, GridPoints=65, Refinements=5, Workers=1)` | 返回峰值字典；全区间逐级加密，边界最大值按边界采样点返回。 |
| `GetSParameters(Wavelength, Theta=None, Phi=None)` | 四个两端口 S 块的全部复振幅元素。 |
| `GetDiffractionJones(Wavelength=None, FromBottom=False, IncidentOrder=(0,0))` | Physical and power-normalized 2x2 Jones matrices for every retained order. |
| `GetRepeatedSParameters(Repetitions, Wavelength=None)` | Logarithmic cascade of a finite cell with identical exterior materials. |
| `GetSParametersAnalyticContinuation(Wavelength, BlochWavevector)` | 在实数或复数 `(kx*ax/2pi, ky*ay/2pi)` 处返回模态振幅 S 参数；复波矢采用文中指定的 Maystre 分支，不作为功率效率。 |
| `GetSParametersAnalyticContinuationAtGamma(Wavelength)` | 上一接口在 Gamma 点的便捷形式。 |
| `GetZeroOrderAmplitudes(Wavelengths, Theta=None, Phi=None, Workers=1)` | 每波长 8 行：R/T 各自的 `2x2` TE/TM Jones 振幅。 |
| `GetDirectionalThermalChannels(Wavelengths, Theta=None, Phi=None, Workers=1, Polarizations=None)` | 完整功率归一化 S 矩阵的列/行亏损；默认返回 TE、TM。 |
| `GetFieldGrid(Wavelength=None, Components="E", *, Plane="auto", Bounds=None, Points=None, fixed_um=None, Padding=None, Polarization=None, Theta=None, Phi=None, Workers=0)` | 返回自动推导截面与范围的紧凑复场网格，并提供分量名、坐标名和层界面键。 |
| `GetFieldPlane(Wavelength=None, Components="E", *, Plane="auto", Bounds=None, Points=None, fixed_um=None, Padding=None, Polarization=None, Theta=None, Phi=None, Workers=0)` | 与上一接口使用相同自动参数，返回逐点结构化数组。 |
| `GetIncidentSpectrum(Wavelengths, Workers=1)` | 完整物理激励的功率字典，见 [Python Spectrum API](#python-spectrum-api)。 |
| `GetSpectrumWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)` | 底部理想边界的单状态总功率，见 [Bottom perfect boundary](#bottom-perfect-boundary)。 |
| `GetDiffractionOrdersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)` | 底部理想边界的逐级次功率。 |
| `GetSParametersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)` | 底部理想边界的 S 参数。 |
| `GetDiffractionAmplitudes(Wavelength=None)` | 各级次 Cartesian/Jones 振幅，见 [Physical order amplitudes and local power](#physical-order-amplitudes-and-local-power)。 |
| `GetPowerFlux(Layer=None, zOffset=0.0)` | 未指定层时为 `[R,T]`，指定层时为局部有符号通量。 |
| `GetPowerFluxByOrder(Layer, zOffset=0.0)` | 逐 Fourier 阶通量字典。 |
| `GetPowerDensity(Position, Wavelength=None)` | 单点 Poynting 与损耗字典。 |
| `GetPowerDensityGrid(Wavelength=None, *, Plane="auto", Bounds=None, Points=None, fixed_um=None)` | 网格 Poynting 与损耗。 |
| `GetLayerAbsorption(Wavelength=None, Quadrature=(10,10,16))` | 层表面通量差与独立体积分。 |
| `GetMaterialAt(Position, Wavelength=None)` | 单点材料张量，见 [Material sampling](#material-sampling-without-a-field-solve)。 |
| `GetMaterialGrid(Wavelength=None, *, Plane="auto", Bounds=None, Points=None, fixed_um=None)` | 网格材料张量与材料编号。 |
| `GetExcitedFieldGrid(Excitation, Wavelength=None, Components="E", *, Plane="auto", Bounds=None, Points=None, fixed_um=None, Workers=0, SamplePoints=None)` | 相干波束、Fourier 场及电磁流激励，见 [Coherent beams and impressed currents](#coherent-beams-and-impressed-currents)。 |
| `GetExcitedFields(Excitation, Points, Wavelength=None, Workers=0)` | 任意采样点 `(P,6)` 复场。 |
| `GetLayerEigenmodes(Layer, BlochVector=(0,0), Wavelength=None)` | 无限延伸单层模态，见 [Bloch eigenmodes](#asymmetric-fourier-ranges-and-bloch-eigenmodes)。 |
| `GetBlochModes(BlochVector=(0,0), Wavelength=None, Branch=0)` | 沿 z 周期重复有限栈的 `ModeSolution`。 |
| `GetBandStructure(Wavelengths, BlochVectors, Branch=0, Track=True, Unwrap=True, DegeneracyTolerance=1e-7, MinimumOverlap=0.5, TrackingAxis="Wavelength")` | 模态跟踪、解缠与有效性数组。 |
| `GetGroupVelocity(BlochVector=(0,0), Wavelength=None, RelativeStep=1e-4, Tolerance=1e-4)` | 群速度与数值导数诊断字典。 |

支持 `Workers` 的批量和场接口接受 `0` 自动选择并发数，正整数指定线程上限，负数报错。
耗时的原生求解阶段释放 Python GIL；参数转换及 Python 回调仍需 GIL。为了避免外层任务线程
与 MKL/OMP 内层线程过度订阅，默认运行时把 BLAS 线程数设为 1，可用
`RCWA_BLAS_THREADS` 显式调整。

### 统一错误约定

- 后端参数校验通常抛出 `ValueError`；绑定类型/关键字不匹配抛出 `TypeError`，越界可抛出 `IndexError`。
- 未注册材料、未知层名、错误结构族调用和不受支持的物理配置同样以带上下文的
  `ValueError`/`RuntimeError` 抛出，不会静默选择近似算法。
- `theta` 必须满足 `-90 < theta < 90`；`phi` 按 360 度周期归一化。
- 光谱/衍射批量接口的空波长或角度输入返回空结果；峰值搜索、投影、模态和工作流辅助函数各自有非空约束。
- 返回的 NumPy 数组和字典矩阵拥有独立存储，修改它们不会反向修改求解器状态。

## Python 辅助模块

### `asyrcwa` 运行时工具

这些函数由 `asyrcwa.__all__` 导出，主要用于定位扩展和控制示例脚本：

| 签名 | 说明 |
| --- | --- |
| `setup_env()` | 配置 DLL 搜索目录以及 MKL/OMP 线程环境。导入 `asyrcwa` 时已自动调用。 |
| `build_dir()` | 返回当前选择的 CMake 构建目录 `pathlib.Path`。优先读取 `RCWA_BUILD_DIR`。 |
| `ext_dir()` | 返回包含 `rcwa_cpp` 扩展的目录。`RCWA_EXTENSION_DIR` 优先级最高。 |
| `load_backend()` | 加载并检查编译扩展；扩展过旧或缺少必需方法时抛出 `RuntimeError`。 |
| `timer(label)` | 上下文管理器，退出时打印 `[time] label: ...s`。 |

命令 `python -m asyrcwa` 打印实际加载的后端文件和模块目录，适合排查加载了错误
构建产物的问题。

### `asyrcwa.spectrum`

| 签名 | 说明 |
| --- | --- |
| `peak(wavelengths_um, values, *, window_um=None)` | 二次插值峰位并线性插值半高宽；返回 `PeakMetrics`。 |
| `solve_fr(*, rcwa, build_simulation, wavelengths_um, polarizations, angles_deg, phi_deg, workers_per_angle=0)` | 一次构建结构并联合求解正反角光谱与精确热通道；`0` 表示按硬件自动并发。 |
| `combine_fr(raw, forward_channels, reverse_channels, *, forward_angle_deg, reverse_angle_deg)` | 校验并合并已有结构化数组。 |
| `summarize_fr(spectrum, polarizations, *, include_peak_values=False)` | 打印每种偏振最大 `\|A-e\|`。 |
| `plot_fr(axes, spectrum, polarizations, *, markers=None)` | 在已有 Matplotlib axes 上绘制 A、e 和 eta。 |

`PeakMetrics` 是原生绑定的只读结果对象，字段为 `wavelength_um`、`value`、`fwhm_um`、
`left_half_max_um`、`right_half_max_um`。峰位位于窗口边界、样本少于 3、波长非严格
递增或两侧没有半高交点时，`peak` 会拒绝返回误导性线宽。

正反向合并数组字段为 `lambda_um, pol, theta_deg, phi_deg, harmonics, R, T, A,
R_reverse, T_reverse, A_reverse, emissivity_same_channel,
emissivity_reverse_channel, eta, conservation, reverse_conservation`，其中
`eta = abs(A - emissivity_same_channel)`。此合并表的 `conservation` 为
`R+T+A`，`reverse_conservation` 为反向对应值；与普通光谱表的 `R+T` 定义不同。
`angles_deg` 必须是非零、等幅异号的两个角度；波长和偏振均须非空且不重复。

### `asyrcwa.material_response`

| 签名 | 说明 |
| --- | --- |
| `tensors(Model, Wavelength_um, Parameters=None)`、`tensors_batch(Model, Wavelengths_um, Parameters=None)` | 单波长/批量 epsilon、mu 张量；与顶层导出为同一原生函数。 |
| `eps_ratio(Model, Wavelengths_um, Parameters=None, Numerator=(0,2), Denominator=(0,0))` | 逐波长返回 `abs(epsilon[Numerator]) / abs(epsilon[Denominator])`；无需传入后端模块。波长校验和运算均由 C++ 完成。 |
| `wsm_gamma(wavelengths_um, parameters=None)` | `eps_ratio` 对 `WSM` 模型的便捷调用。 |
| `inas_gamma(wavelengths_um, parameters=None)` | `eps_ratio` 对 `InAsMagneto` 模型的便捷调用。 |
| `big_eps(wavelength_um, *, refractive_index_a=2.36, refractive_index_b_nm=413.0, extinction_a_nm=1660.0, extinction_b=15.2, gyration_prefactor=100.0, gyration_decay_per_nm=0.011, gyration_floor=0.0, magnetization_sign=1.0)` | 返回 Yan 等人 (2023) 使用的 BIG `complex128[3,3]` 经验张量。 |

## Python 扩展 API

以下接口由公共 C++ 算法实现，Python 负责调用与数据转换。长度单位为微米，z 轴向下。

### 纹理库、任意 profile 与模块近场

```python
import numpy as np
import asyrcwa

sim = asyrcwa.New(Lattice=(1, 1), Orders=(2, 2))
sim.SetMaterial('air', 1)
sim.SetMaterial('fill', (2 + .03j)**2)
sim.SetMaterial('glass', 2.25)
sim.SetSubstrate('glass')
sim.AddLayer('pattern', .12, 'air')
sim.SetRegionRectangle('pattern', 'fill', Center=(0, 0), Angle=0,
                       Halfwidths=(.225, .275))
sim.AddLayer('gap', .08, 'air')
sim.SetFieldReconstruction('Continuous')
sim.SetSymmetry(X=0, Y=0, Automatic=False)
base = sim.PrepareStack(Wavelength=.83)

profile = base.WithProfile(Textures=[0, 1, 0], Thicknesses=[.12, .08, .24])
rows = profile.GetSpectrum(Polarizations=['TE', 'TM'])
modules = [dict(Textures=[0, 1], Thicknesses=[.12, .08], Repetitions=3)]
s = base.GetModuleSParameters(modules)  # 二进制重复，只求外部 S
expanded = base.WithModules(modules)   # 展开各有限层，供内部场使用
field = expanded.GetFieldGrid(
    Plane='xz', Bounds=((-0.5, 0.5), (.001, .599)), Points=(81, 61),
    fixed_um=.1, Components=['Ex', 'Ey', 'Ez', 'Hx', 'Hy', 'Hz'],
    Polarization='TE', Workers=1,
)
print(expanded.modal_basis_builds)  # 0：新 profile 没有重新求纹理本征模
```

`Textures` 是**调用该方法的准备对象**中的有限层索引，从 0 开始；上下半空间不计入。
允许重排、重复和空 profile；模块的 `Repetitions` 默认 1，可为 0。
`GetModuleSParameters` 的复杂度随重复次数按二进制幂增长，不需要上下外部介质相同。
`WithModules` 会展开层序并保存对应模态，巨大重复次数只需 S 时应使用前者。

冻结状态、厚度约束、返回形状与近场支持范围统一见 [Python prepared stack API](#python-prepared-stack-api)。

### 对称、端口与截断

镜像平面的适用条件和统计字段见 [Computation policies](#computation-policies-mirrors-disk-cache-and-sparse-matrices)。

```python
full = profile.GetScattering()
small = profile.GetScattering(
    Cutoff=1e-8, TopIn=[0, 3], BottomIn=[2], TopOut=[1, 4], BottomOut=[5],
)
print(small['S11'].shape)  # (2, 2)
print(small['retained_down'], small['retained_up'])
```

`GetScattering(Thicknesses=None, *, Cutoff=0, TopIn=None, BottomIn=None,
TopOut=None, BottomOut=None)` 返回复数 NumPy `S11/S12/S21/S22`、四组实际端口索引、
每层上下行保留模态数和阈值。约定为：

```text
[top outgoing   ]   [S11 S12] [top incoming   ]
[bottom outgoing] = [S21 S22] [bottom incoming]
```

四组索引均指完整外部单向模态列（不是 `(m,n)` 阶次对），范围为 `0..2N-1`；
顺序按给定列表保持，不能重复；`None` 表示全选，`[]` 表示空端口。
外端口可用 `GetLayerModes` 的 W 和 `GetSParameters` 的阶次/偏振字段解释。
外部选择是输出子矩阵；它本身不会避免完整外部 S 的生成。

内部 `0 <= Cutoff < 1` 按每层厚度及正反向衰减分别筛选，0 不截断。
强反射或共振可能放大被删通道的影响；检查更小 Cutoff 与 0 的复振幅、R/T 和近场结果。
不能将阈值当作输出误差上界。

### 复根、零极点与 Q

以下函数从 `asyrcwa.analysis` 导入：

| 签名 | 返回值 |
| --- | --- |
| `root(function, initial, *, tolerance=1e-11, residual_tolerance=1e-10, max_iterations=60, bounds=None, analytic=True)` | `RootResult`；`initial` 为单个复数或初始点序列。 |
| `zeros_poles(function, bounds, *, zero_attempts=12, pole_attempts=12, seed=0, tolerance=1e-11, residual_tolerance=1e-10, max_iterations=60, analytic=True)` | 字典 `zeros/poles/attempts`；每次尝试含 `kind/accepted/result`，`result` 为 `RootResult`。有限次搜索不保证找全。 |
| `winding(function, contour, *, max_phase_step=pi/2)` | 闭合轮廓内零点数减极点数；相邻采样相位变化过大时报错。 |
| `qfactor(pole, *, variable="frequency")` | 正实部衰减极点的 Q；`variable` 为 `frequency` 或 `wavelength`。 |
| `q_thickness(wavelengths, thickness_poles, height=None)` | 字典 `Q/wavelength_pole/height`；缺省目标高度是输入极点实部的均值。 |

`RootResult.history` 是 `(z, function(z))` 对的列表；`residual` 是函数值绝对值。
`PeakMetrics` 和 `peak` 同时在此模块导出，定义见 [asyrcwa.spectrum](#asyrcwaspectrum)。
计数轮廓至少含 4 个点且首尾相同，逆时针为正方向；函数不能在采样点上为零或非有限值。
`0 < max_phase_step < pi`。Q 的定义为频率极点 `Re(pole)/(-2*Im(pole))`，
波长极点 `Re(pole)/(2*Im(pole))`。

```python
from asyrcwa.analysis import root, qfactor

result = root(
    lambda z: (z - (2 - .01j)) / (z + 1),
    initial=[1.8 - .02j, 2.1 - .02j, 2.05 - .03j],
)
if not result.converged:
    raise RuntimeError((result.status, result.residual))
q = qfactor(result.root, variable='frequency')
```

`RootResult` 提供 `root/value/residual/error/iterations/converged/status/history`，error 是最近步长估计。
`analytic=False` 用实部/虚部的局部 Jacobian；`bounds=(xmin,xmax,ymin,ymax)` 限定搜索区域。
回调自身的异常会传递，不会被当作成功或零点。

`prepared.GetSParametersComplexThickness(Thicknesses)` 接受每层复厚度，保持已准备的
材料和本征分支。以某个耦合到极点的透射元素的倒数为目标，可以搜索厚度极点。
`q_thickness(wavelengths, thickness_poles, height=None)` 按 V10 `retq`
从 2 或 3 个不同实波长对应的复厚度极点插值得到目标实厚度的波长极点和 Q。

轮廓计数须加密轮廓检查稳定性，有限相位步长检查不能排除采样间漏掉绕转。
衰减频率极点应有 Im<0，波长极点 Im>0；`qfactor` 会检查符号。
固定材料的复厚度延拓不等于任意色散材料的复频率延拓。

### 磁盘矩阵与散射组合

`asyrcwa.workflow.DiskWorkspace(directory=None, *, memory_budget=67108864, block_size=128)`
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

```python
from asyrcwa.workflow import DiskWorkspace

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

`work.scattering(prepared.GetScattering())` 导入四块 S；`work.cascade(upper, lower)`
执行磁盘分块 Redheffer。相接的上下行端口必须表示相同模式、顺序、归一化和参考面；
只满足矩阵维度相同并不保证物理上可连接。需要时先显式加入界面基变换。
一次级联共用一次 LU 求解多个 RHS，允许上下行端口数量不同。

工作区只删除自己新建的临时子目录；上下文退出后矩阵失效，不支持并发写入。
该模块没有将 C++ 本征分解移到磁盘；现有 `SetCache` 仍是独立的持久模态缓存。

### 任意采样场、Fourier 入射与源反馈

从 `asyrcwa.analysis` 导入；`P` 为点数，`C` 为分量数，`M` 为模态/源数，`N` 为谐波数。

| 签名 | 输入/返回约定 |
| --- | --- |
| `proj_modes(samples, basis, *, weights=None, rcond=None)` | 输入 `(P,C)` 与 `(P,C,M)`；返回字典，`coefficients` 为 `(M,)`，另有 `relative_residual/rank/condition`。`rcond` 控制 SVD 秩截断，`None` 用后端默认阈值。 |
| `proj_field(points, electric, orders, *, period, bloch=(0,0), weights=None, method="least_squares", reference_z=0, from_bottom=False)` | 输入 `(P,2)` 坐标、`(P,2)` 切向电场、`(N,2)` 整数阶次；返回 `(N,2)` 系数及可直接调用的激励字典。 |
| `overlap(first, second, weights, normal=(0,0,1), reciprocity=False)` | 两组 `(P,6)` 场与 `(P,)` 权重，返回复数重叠积分。 |
| `src_response(simulation, sources, *, wavelength, plane_offset, quadrature=16, bloch=(0,0), bloch_points=(0,0), workers=1)` | `simulation` 必须是 `asyrcwa.New()` 返回的原生仿真对象；返回 `(M,M)` 复响应矩阵；`plane_offset` 必填且为正。Bloch 参数遵循电磁流激励约定。各源仍按独立场解计算，但每次解在 C++ 内完成。 |
| `feedback(response, susceptibility, drive)` | 输入两个 `(M,M)` 矩阵及 `(M,)` 向量，返回反馈结果字典。 |

投影权重为每个采样点的有限正实数权重，缺省最小二乘权重为等权。
`proj_modes` 报告秩亏，`proj_field` 的最小二乘路径在不能分辨全部请求谐波时抛出异常。

```python
from asyrcwa.analysis import proj_field

xy = np.array([[-.3, -.2], [.2, -.2], [-.3, .25], [.2, .25]])
electric = np.tile([0, 1], (len(xy), 1))  # Ex/Ey
projection = proj_field(
    xy, electric, [[0, 0]], period=(1, 1), reference_z=0,
)
points = np.c_[xy, np.full(len(xy), .05)]
fields = sim.GetExcitedFields(projection["excitation"], points, Wavelength=.83)
assert fields.shape == (len(xy), 6)
```

`GetExcitedFields(Excitation, Points, Wavelength=None, Workers=0)` 的 Points 是 `(P,3)`
任意坐标，结果为复场 `(P,6)`，列依次 Ex/Ey/Ez/Hx/Hy/Hz。`GetExcitedFieldGrid` 仍可用于规则网格。
新增激励字典形式为 `FourierFields=[dict(Orders=..., Electric=..., BlochReduced=(0,0),
ReferenceZ=0, FromBottom=False)]`：Electric 是每个保留谐波的 `(Ex,Ey)` 复振幅。
所有这些谐波在同一个 Bloch 求解中相干注入；参考面相位被显式传播到外部接口。

投影默认 `method='least_squares'`，支持非均匀采样；`method='quadrature'` 要求
`weights` 是覆盖完整单胞、总和等于面积的积分权重。输入包含 Bloch 相位。
返回字典包含 `coefficients`、`relative_residual`、`rank`、`condition`，
以及可直接送入求解器的 `excitation`。
这种切向 E 入射假定给定传播方向；对上下行混合采样场，应给出 E/H 模态基并用
`proj_modes` 分解。
`overlap(first, second, weights, normal=(0,0,1), reciprocity=False)` 提供 Hermitian
功率 overlap；`reciprocity=True` 使用无共轭 Lorentz 配对。

```python
from asyrcwa.analysis import src_response, feedback

uniform = asyrcwa.New(Lattice=(1, 1), Orders=(0, 0))
uniform.SetMaterial('air', 1)
uniform.AddLayer('air', 1, 'air')
sources = [dict(Position=[0, 0, z], Electric=[1, 0, 0],
                Profile='Gaussian', Widths=[.2, .3]) for z in (.3, .7)]
g = src_response(uniform, sources, wavelength=1.37,
                           plane_offset=1e-7, quadrature=8)
response = feedback(g, .1*np.eye(2), [1, 0])
```

每个源字典是一条固定电/磁流基，接收端按该源的 Point/Gaussian/Rectangle 归一化分布积分。
`Gij = integral(conj(Ji) Ej + conj(Mi) Hj)`；源面值取 z±plane_offset 平均。
`feedback` 解 `(I-chi G)a=drive`，返回 amplitudes、field、相对残差、条件数和
`supplied_power=-0.5*Re(aᴴGa)`，单位沿用后端。
必须分别检查 plane_offset、谐波与积分阶数收敛；点源自项不代表无限阶正则化 LDOS。
当前每个源单独求解，未宣称多个源共享一次全部界面分解；Python 不再参与每个采样点的场回调。

### 坐标映射与专用倾斜传播

从 `asyrcwa.modes` 导入。下表的 `/` 表示按位置调用；`N` 为二维保留谐波数。

| 签名 | 返回值与约束 |
| --- | --- |
| `conv1d(Boundaries, Values, Order, Period)` | 基 `-Order..Order` 上的复卷积矩阵；边界严格递增、覆盖一个周期，`len(Boundaries)=len(Values)+1`。关键字首字母保持大写。 |
| `CoordinateMap(period, center, width, strength=0)` | 一维映射对象，四个构造参数均为只读属性；`period>0`，`0<=width<=period`。 |
| `map.coefficients(values, /)` | 按输入形状返回复 Fourier 系数，输入为无量纲 Fourier 阶次差。 |
| `map.derivative(wavevectors, *, apodize=True)` | 返回映射导数矩阵；输入为按相邻间隔 `2*pi/period` 排列的一维复波矢（rad/um）。 |
| `map.physical(values, /)`、`map.numerical(values, /)` | 实数数组输入；返回同形状复物理坐标/实数数值坐标。逆变换只支持 `strength=0`。 |
| `inv_op(boundaries, epsilon, mu_x, mu_z, *, order, period, wavelength, bloch=0, angle_deg=0, coordinate_map=None)` | 返回 `(operator,beta)`；令 `L=2*order+1`，形状为 `(2L,2L)` 和 `(L,)`。 |
| `inv_s(boundaries, epsilon, mu_x, mu_z, *, thickness, order, period, wavelength, bloch=0, angle_deg=0, coordinate_map=None, top=(1,1), bottom=(1,1))` | 字典 `S11/S12/S21/S22/top_modes/bottom_modes/eigenvalues/beta/eigen_residual`。S 块为 `(L,L)`。 |
| `cascade(upper, lower, /)` | 对含四个复 S 块的字典作 Redheffer 级联；相接模式、参考面和归一化须一致。 |
| `map_k(orders, *, period, wavelength, bloch=(0,0), maps=(None,None))` | 返回两个 `(N,N)` 的 `Kx/Ky`；`orders` 可为 `(N,2)` 整数数组或 `GetHarmonicBasis()` 结果。 |
| `maxwell(tensors, kx, ky, /)` | 从 Li 张量块与 `(N,N)` 波矢矩阵建立 `(4N,4N)` Maxwell 算子。 |
| `map_modes(tensors, *, period, wavelength, bloch=(0,0), maps=(None,None))` | 返回 `MappedModes`，只读 `gamma` 为 `(4N,)`、`vectors` 为 `(4N,4N)`、`residual` 为标量。 |
| `MappedStack(tensors, *, period, wavelength, bloch=(0,0), maps=(None,None))` | `tensors` 包含两个半空间和中间有限层，`modes` 为各层模态列表。 |
| `mapped.scattering(thicknesses, /)` | 传入全部有限层的非负厚度，返回四个 `(2N,2N)` S 块字典。 |

`tensors` 使用 `GetLayerFourierMatrices` 的 `li_eps_q/li_mu_q` 与两个 zz 逆块；
求模态/建栈时还需 `orders`。这里 `bloch` 是 `k_phys*period/(2*pi)`，
`beta` 为 rad/um；`Kx/Ky` 与 `MappedModes.gamma` 为除以 `k0` 后的无量纲量。

```python
from asyrcwa.modes import CoordinateMap, inv_s

tilted = inv_s(
    [-.5, -.16, .30, .5], [1, 4+.04j, 1], [1, 1.2+.01j, 1], [1, 1.2+.01j, 1],
    thickness=.19, order=3, period=1, wavelength=.83, bloch=.13, angle_deg=31,
)
mapping = CoordinateMap(period=1, center=.5, width=.2, strength=.6)
```

`inv_op(boundaries, epsilon, mu_x, mu_z, *, order, period, wavelength,
bloch=0, angle_deg=0, coordinate_map=None)` 及 `inv_s` 的 TE 物理参数依次为
εy、μx、μz；状态为 `[F,q]`，`F=Ey`，`q=(1/(k0 μx))*dF/dz`。
TM 通过 ε/μ 对偶，F=Hy。`top/bottom=(epsilon,mu)` 为外部标量介质参数。
无映射时外部 F 归一化为 1；与 C++ S 比较需按其 W 归一化转换。

倾斜使用旋转后的各向异性算子和底面 Fourier 平移，没有将层离散成 staircase。
倾斜与坐标映射联用会拒绝；截止或增益导致方向无法可靠划分时也会报错。
`CoordinateMap` 的 center 是物理无穷远的数值像，width 是实映射区间长度，strength 对应
V10 的复映射强度。`physical/numerical` 提供坐标正反变换；材料几何应在数值坐标中指定。

二维矢量映射复用现有 Li Fourier 块：

```python
from asyrcwa.modes import MappedStack

mapped_sim = asyrcwa.New(Lattice=(1, 1), Orders=(1, 1))
mapped_sim.SetMaterial('air', 1)
mapped_sim.SetMaterial('fill', 4+.02j)
mapped_sim.AddLayer('top_reference', 0, 'air')
mapped_sim.AddLayer('pattern', .2, 'air')
mapped_sim.SetRegionRectangle('pattern', 'fill', Center=(.03, -.04), Angle=0,
                              Halfwidths=(.22, .26))
mapped_sim.AddLayer('bottom_reference', 0, 'air')
tensors = [mapped_sim.GetLayerFourierMatrices(name, .83)
           for name in ('top_reference', 'pattern', 'bottom_reference')]
mapped = MappedStack(tensors, period=(1, 1), wavelength=.83,
                     maps=(mapping, CoordinateMap(1, .5, .3, .7)))
mapped_s = mapped.scattering([.2])
```

`tensors` 按顶部外介质、有限层、底部外介质排列；所有层使用相同有序 Fourier 基。
`MappedStack.modes` 提供 gamma、vectors 和归一化特征方程 residual；S 的外端口是这些映射
本征基。映射须延伸到外部介质，不能直接套用普通平面波衍射效率归一化。
目前提供一维倾斜与二维坐标映射，尚无一般二维倾斜专用传播。

### 材料来源、插值与断点恢复

以下接口来自 `asyrcwa.workflow`：

| 签名 | 返回值与用途 |
| --- | --- |
| `file_hash(path, /)` | 文件内容 SHA-256 十六进制字符串。 |
| `fingerprint()` | 加载的扩展二进制及包内 Python 文件的联合指纹。 |
| `MaterialProvenance.capture(name, path, *, citation, valid_range_um, wavelength_unit="um", extrapolation="error")` | 不可变材料来源记录，含绝对路径、hash、引用、单位、有效范围和外插策略。 |
| `material.validate(wavelengths=None)`、`material.install(simulation, *, wavelengths=None)` | 校验内容/波长；后者再调用 `SetMaterialNK`，均无返回值。 |
| `material.metadata()` | 返回元数据字典。 |
| `ScanCheckpoint(path, configuration, *, solver_id=None)` | 打开或创建目录式检查点；默认求解器身份来自 `fingerprint()`。 |
| `checkpoint.get(point)`、`checkpoint.put(point, result)` | 读取数组或 `None`；提交不可变结果记录。已有点只校验旧记录后保留旧值，后续 `put` 不比较也不覆盖新提交值。 |
| `checkpoint.run(points, evaluate)` | 按输入顺序迭代 `(point,result)`；仅对未缓存点调用 `evaluate`。 |
| `checkpoint.close()` | 关闭存储；也支持 `with` 管理生命周期。 |

配置和点键必须可用 JSON 编码，且不能包含 NaN/Infinity。结果必须可用
`np.save(..., allow_pickle=False)` 编码；对象数组不可存储。
`capture` 可记录 `um/nm/m`，但当前 `install` 所调用的 `SetMaterialNK` 只接受 `um/nm`；
米单位数据需先转换文件并重新 capture。有效范围始终以微米填写。

```python
from asyrcwa.workflow import MaterialProvenance, ScanCheckpoint, interp_s

# material.nk 为已有的 wavelength/n/k 三列数据，范围与文献由调用者填写。
material = MaterialProvenance.capture(
    'sample', 'material.nk', citation='data source and version',
    valid_range_um=(.4, .8), wavelength_unit='nm', extrapolation='error',
)
material.install(sim, wavelengths=[.5, .7])
metadata = material.metadata()
```

材料数据内容、单位与有效范围不会从文件名猜测。`validate(wavelengths)` 校验来源 hash 和
指定波长；`install` 不改变后续 Simulation 的所有查询规则，批次波长须继续验证。
`extrapolation='clamp'` 允许边界值延伸，但不能因此扩大文献的实验有效范围。

`interp_s(x, scattering, points, axis=0, method='cubic',
representation='reciprocal', reference=None)` 默认用于末两维为 `(2,2)` 且 `S12=S21` 的
标量互易端口，用 V10 的 `t0/t`、`t0*rh/t`、`t0*rb/t` 表示。
不同外阻抗应先使用合适的功率端口归一化；透射零点需拆分区间或换表示。
`representation='phase'` 按矩阵元素插值幅值和 unwrap 相位，也支持更大矩阵。
两种表示均不保证采样间的被动性，应加密尖锐共振区间；不允许外插。

`x` 为严格递增实数样本；`axis` 必须满足 `0 <= axis < scattering.ndim-2`，不接受负数。
`points` 只能是标量或一维数组：标量移除样本轴，数组将该轴长度替换为点数，其他轴顺序不变。
`reference` 是互易表示的参考样本索引，`None` 使用 `len(x)//2`；它不是参考散射矩阵。

`method='cubic'` 对齐本机 MATLAB R2024a：均匀网格使用 cubic convolution 与二次端点延拓，
非均匀网格使用 cubic spline。MATLAB R2020b 以前的 cubic 语义不同，可显式用 `pchip`；
也支持 `linear`、`spline`。多维表可沿参数轴逐次插值。

```python
configuration = dict(wavelength=.83, lattice=[1, 1], orders=[2, 2],
                     materials={'air': 1, 'fill': [4-.03**2, .12], 'glass': 2.25},
                     rectangle_halfwidths=[.225, .275], incidence=[0, 0],
                     textures=[0, 1, 0], symmetry=[0, 0], polarizations=['TE', 'TM'])
with ScanCheckpoint('thickness_scan.checkpoint', configuration) as checkpoint:
    for height, result in checkpoint.run(
        [.1, .2, .3],
        lambda h: profile.GetSpectrum([h, .08, h], Polarizations=['TE', 'TM']),
    ):
        print(height, result['R'])
```

configuration 必须完整描述物理模型、选项、结果约定及材料 metadata；对象不会自动解析
用户 callback 的闭包。默认还记录本机加载的扩展二进制和 Python 数值模块指纹。
配置/求解器变更会拒绝读取同一个 checkpoint。只有成功返回的数值数组会逐点提交，
再次运行只计算未完成点；结果通过无 pickle 的 NPY blob 与 SHA-256 校验存储。
当前 checkpoint 是 C++ 管理的目录，每条记录原子发布；不支持旧 SQLite 文件。
不要用固定 `solver_id` 绕过正常构建身份校验，除非调用者自行承担版本管理。

## Asymmetric Fourier ranges and Bloch eigenmodes

```python
S.SetHarmonicRanges(X=(-10, 20), Y=(-1, 2))  # inclusive bounds
texture = S.GetLayerEigenmodes(Layer="grating", BlochVector=(0.1, 0.0))
cell = S.GetBlochModes(BlochVector=(0.1, 0.0), Wavelength=1.2, Branch=0)
neff = cell.effective_indices
fields = cell.GetFields(Mode=0, Points=[(0, 0, 0), (0, 0, .1)])
periodic = cell.GetFields(Mode=0, Points=[(0, 0, .1)], PeriodicPart=True)
bands = S.GetBandStructure(Wavelengths=[1.0, 1.1, 1.2],
                           BlochVectors=[(0, 0), (.1, 0)])
```

Ranges contain all integer pairs in the specified rectangle and must include
zero in each direction. They may have even or odd counts. `SetHarmonicOrders`
restores the symmetric convention. All convolution matrices, wavevectors,
source/field reconstruction and zero-order indexing use the actual basis.
Ordered Li factorization uses the actual rectangular extent before inversion;
it does not invert a larger symmetric matrix and crop the result. Explicit
mirrors incompatible with this basis raise an error. The C++ equivalents are
`HarmonicRanges`, `makeHarmonicBasisRanges`, and `RcwaSolver::setHarmonicRanges`.

`BlochVector` is the real or complex pair `(kx*period_x/(2*pi),
ky*period_y/(2*pi))`, independent of the incident planewave angles. The current
wavelength is used when `Wavelength` is omitted. `GetLayerEigenmodes` returns
the **unfolded** `kz/k0` values of a layer extended uniformly along z. Its field
origin is that layer's top and its z coordinate may extend beyond the original
finite thickness. It supports dielectric epsilon/mu tensors; conductor
waveguide eigenvalues remain available as `GetLayerModes()['aperture_gamma']`.
Reference-port vectors are never presented as conductor aperture eigenmodes.

`GetBlochModes` repeats the complete finite stack along z, whose total positive
thickness is `period_z_um`. The configured exterior halfspaces do not belong to
this infinite medium. Matching auxiliary reference ports at both cell faces
close the periodic eigenproblem; their material does not represent a physical
spacer. The solver builds the cell S matrix, then solves the generalized QZ
problem directly, without inverting a transmission block or constructing an
exponentially ill-conditioned transfer matrix. With this library's ports,

```
[S21   0] v = lambda [I  -S22] v,    v = [a_top; b_top].
[-S11  I]            [0   S12]
```

The low-level C++ `computeBlochModes` now returns this QZ solution, including
homogeneous `alpha`/`beta` and backward `residuals`. Its legacy `transfer` member
is left empty. `sMatrixToTransferMatrix` remains available explicitly and uses
the corrected forward ordering `[a_bottom;b_bottom]=T*[a_top;b_top]`, requiring
invertible transmission `S12`. Its blocks are not RETICOLO's internal port
layout; callers should use the documented field/port ordering.

The convention is `exp(-i*omega*t)` and positive z downwards:
`F(z+h)=lambda*F(z)`, `lambda=exp(i*k0*neff*h)`.
`Branch=0` returns a principal Brillouin representative; adding an integer
`Branch` adds `Branch*wavelength/h` to every effective index. Opposite signs at
the +/-pi boundary represent the same factor. The `alpha,beta` QZ representation
is used internally to compute logarithms without overflowing their quotient.
Zero/infinite/indeterminate roots have `finite=False`, NaN effective indices,
and cannot produce fields. A small backward residual does not certify forward
accuracy for ill-conditioned roots; high-order strongly evanescent modes still
require convergence and precision checks.

Both methods return a `ModeSolution` snapshot with:

- `effective_indices`, `tangential_modes`, `fluxes`, `directions`, and `finite`.
- Cell solutions also provide `multipliers`, `residuals`, and `period_z_um`.
  Layer solutions have empty `multipliers`/`residuals` and zero `period_z_um`.
- `wavelength_um` records the evaluation wavelength.

Columns are normalized to unit Euclidean norm of the tangential Fourier field
at z=0, with the largest component real and positive. These are eigenmodes,
not unit-incident or unit-power scattering responses. Eigenvectors within
degenerate subspaces need not have reproducible individual polarizations.
`fluxes` gives centered-cell mean `0.5*Re(Ex*conj(Hy)-Ey*conj(Hx))` at z=0;
complex transverse Bloch vectors use analytical mixed-harmonic overlap
integrals. `directions` is +1/-1 for decay toward positive/negative z, otherwise
the flux sign, and 0 when unresolved. This is a local sorting diagnostic,
not a causal continuation prescription for active media.

`GetFields` returns an `(Npoints,6)` complex array ordered Ex,Ey,Ez,Hx,Hy,Hz.
Longitudinal components use the same factorized material operators as Maxwell's
eigensystem. A repeated-cell solution propagates within the cell using stable
scattering amplitudes and applies its Bloch factor outside that cell, including
negative z. Exact interfaces use the lower material side. `PeriodicPart=True`
removes `exp(i*(kx*x+ky*y+kz*z))`; it returns a function periodic in all repeated
directions and avoids multiplying separately overflowing cell factors.
Snapshots retain solved modes/operators, so multiple field samples do not
repeat an eigensolve, and simulation reconfiguration does not alter old results.

`GetBandStructure` computes the complex dispersion **kz(omega,kx,ky)**. Its
`effective_indices` and `residuals` arrays have shape
`(len(Wavelengths), len(BlochVectors), mode_count)` and include all sectors:

```python
bands = S.GetBandStructure(
    Wavelengths=np.linspace(.7, 1.6, 101), BlochVectors=[(0, 0), (.1, 0)],
    Track=True, Unwrap=True, Branch=0, TrackingAxis="Wavelength",
    DegeneracyTolerance=1e-7, MinimumOverlap=.5)
velocity = S.GetGroupVelocity(
    Wavelength=.9, BlochVector=(.1, 0), RelativeStep=1e-4, Tolerance=1e-4)
```

Tracking is enabled by default. It uses a globally optimal one-to-one assignment
of tangential Fourier modes, with symmetric projections onto orthonormal
degenerate subspaces. It transports a continuous basis inside each subspace,
so arbitrary QZ rotations at a semisimple crossing do not exchange band labels.
`DegeneracyTolerance` compares complex `kz*h` modulo `2*pi`; it is independent
of the tolerance used for the group-velocity eigenproblem. Transport bases of
near-degenerate clusters are bookkeeping gauges, not new physical eigenmodes.
`MinimumOverlap` is the minimum squared subspace projection, between 0 and 1.

`TrackingAxis="Wavelength"` follows strictly monotonic wavelengths separately
at each transverse vector. `TrackingAxis="BlochVector"` follows the supplied
vector path separately at each wavelength. Labels are local to each scan line;
the method does not label a two-dimensional grid globally. `Unwrap=True`
continues **physical kz**, adding multiples of `2*pi/h` to the nearest previous
representative; `Branch` sets the initial representative. `Track=False`
restores independent real/imaginary sorting and ignores `Unwrap`.

Additional arrays of the same shape are `mode_indices` (indices into the raw
`GetBlochModes` result), `overlaps`, `cluster_sizes`, `cluster_ids` (local cluster
labels), and `resolved`. Rank loss, insufficient overlap, or competing clusters
mark a label unresolved; that uncertainty persists downstream. The first
sample chooses a deterministic gauge within each degenerate space, not a unique
physical polarization. Finite samples cannot certify a crossing hidden between
points; refine the path and check label convergence. Unwrapping also assumes
adjacent physical kz changes are smaller than half a reciprocal period.
Unresolved roots retain NaN values. Returned wavelengths, transverse vectors,
branch, tracking axis and ordering record the scan convention.

`GetGroupVelocity` evaluates the local vector gradient `grad_k(omega)/c` without
differencing independently sorted eigenvalues. Let `D0=dkz/dk0`, `Dx=dkz/dkx`,
`Dy=dkz/dky`, with `k0=omega/c` and all wavevectors in radians/micrometer:

```
v_group/c = (-Dx/D0, -Dy/D0, 1/D0).
```

The frequency derivative holds **physical kx,ky fixed**, reevaluating all
dispersive materials. The QZ pencil is differentiated with a fixed auxiliary
port basis, using central differences at two step sizes and Richardson
extrapolation. Left/right eigenvectors project its derivatives into each
semisimple eigenspace. Shared derivative eigenvectors resolve distinct slopes
at a differentiable degeneracy. Noncommuting directional derivatives, such as
a biaxial optic-axis cone, have no unique vector gradient and are rejected.
The method uses one cell QZ solve plus 12 perturbed S-matrix assemblies; it
does not run QZ on those perturbed cell pencils or reconstruct modal fields.

The result contains:

- `dispersion_velocity_over_c`: complex `(mode_count,3)` derivative velocities,
  ordered x,y,z. These are not energy-transport velocities in absorbing media.
- `group_velocity_over_c`: the same shape, with real-valued entries only when
  transverse wavevectors, kz and the velocity are locally real within tolerance;
  otherwise NaN. The array retains complex dtype for consistency with matrices.
- `kz_derivatives`: complex `(mode_count,3)` entries `(D0,Dx,Dy)`.
- `effective_indices`, `mode_vectors`, `wavelength_um`, `bloch_vector`:
  principal-branch eigenvalues and the normalized tangential derivative basis.
  At exact degeneracy use `mode_vectors` to identify the resolved slopes;
  arbitrary original QZ polarizations need not diagonalize the derivatives.
- `derivative_valid`, `propagating`, `estimated_error`, `status`: per-mode
  diagnostics. Status is `ok`, `complex_dispersion`, `unresolved_root`,
  `defective_or_ill_conditioned`, `direction_dependent_degeneracy`,
  `derivative_not_converged`, or `singular_frequency_derivative`.

`RelativeStep` multiplies k0 and must lie in `(0,.1)`. `estimated_error` combines
step refinement and one-sided derivative consistency, propagates uncertainty
through division by D0, then divides the largest component error by
`max(1,max(abs(v/c)))`. `Tolerance` controls acceptance. The one-sided check
rejects material-table kinks without extra stack solves. Estimates exclude
Fourier truncation and eigenvalue conditioning errors; verify harmonic and
step convergence near band edges. Material tables must cover the perturbed
wavelength interval. Invalid derivatives remain NaN. This is a local derivative
of the frequency-domain dispersion, not a fixed-3D-k frequency eigensolver.

## Computation policies: mirrors, disk cache and sparse matrices

```python
S.SetSymmetry(X=0.13, Y=-0.09, Automatic=True)
S.SetCache(Directory=".rcwa-modal-cache", ReadOnly=False)
S.SetSparseProducts(Enabled=True)
info = S.GetComputationInfo()
```

`SetSymmetry(X=None, Y=None, Polarization=None, Automatic=True)` replaces the
mirror policy. Coordinates are in micrometers. A reflection must preserve the
harmonic set, transverse Bloch vector, and epsilon/mu Fourier tensors; invalid
requests raise an error. Displaced planes include Fourier translation phases,
and magnetic components use axial-vector parity. Two sectors per mirror (four
for two mirrors) are solved separately. For ordinary material stacks, explicit
mirror sectors now remain separate through interface solves, propagation and
S cascades; the exterior result is transformed back to the original port basis.
Full modes are retained for coherent fields. `GetComputationInfo()` reports
`symmetry_interfaces`, `symmetry_cascades` and `symmetry_max_port`.
When a compact uniform modal block has no reliable inverse (including exact
Rayleigh cutoffs), the stack retains the complete interface path to avoid a
singular parity-to-exterior basis conversion. No artificial loss is added.
Uniform layers retain their compact
4x4 formulation. PEC/PMC aperture geometries are validated but currently use
their existing complete waveguide solver without additional mirror splitting.

`Polarization="TE"` or `"TM"` optionally selects unit incident s or p amplitude.
It does not delete modes. A later `SetExcitationPlanewave` may replace these
amplitudes. With no explicit planes, `Automatic=True` retains the existing
automatic y-mirror split and angle reuse. `Automatic=False` disables automatic
optimizations; explicit planes remain active. These conditions follow RETICOLO
V10 `res0.m` (`parm.sym.x/y/pol`) without requiring its internal sector layout.

`SetCache(Directory="", ReadOnly=False)` disables disk caching by default.
A nonempty directory enables persistent modal records for ordinary dielectric
layers, including anisotropic and complex-Bloch calculations. Stack solves and
`GetLayerModes` use the cache; another process running the same build can reuse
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
including incremental rebuild changes; they are not RETICOLO `aa` interchange files.
`GetComputationInfo()` returns cumulative `cache_hits`, `cache_misses`,
`cache_writes`, `cache_rejected`, `symmetry_blocks`, and `sparse_products`, plus
active options. Worker copies share counters; execution policies are scoped per
thread and separate simulations have separate counters.

`SetSparseProducts` is opt-in. Eligible modal matrix products with at most 1/8
exact nonzeros use MKL CSR multiplication; other products retain BLAS. No small
nonzero coefficient is discarded. Conversion costs can outweigh the savings;
benchmark the actual geometry. General 2D Fourier convolutions are dense and
do not gain a universal sparse speedup.

The separate immutable CSR utility supports general complex matrices:

```python
A = rcwa_cpp.SparseMatrix.FromDense(dense_array)
# Or: SparseMatrix(Rows, Columns, RowPointers, ColumnIndices, Values)
# CSR indices: zero-based, sorted and unique within each row.
product = A.Multiply(RHS)  # RHS is two-dimensional
solution = A.Solve(RHS)   # PARDISO with backward-residual validation
values, vectors = A.Eigenpairs(
    Shift=8.2+0.3j, Count=4, Subspace=24,
    Tolerance=1e-10, MaxIterations=100)
```

`ToDense()`, `shape`, and `nnz` expose contents and dimensions. `Eigenpairs` uses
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

## Continuous interface fields

```python
sim.SetFieldReconstruction("Continuous")
sim.SetWavelength(.83)
field = sim.GetFieldGrid(.83, ["Ex", "Ey", "Ez"])
absorption = sim.GetLayerAbsorption(Quadrature=(40, 1, 20))
sim.SetFieldReconstruction("Fourier")  # Default: direct Fourier synthesis.
```

C++: `solver.setFieldReconstruction(rcwa::FieldReconstruction::Continuous)`.

`Continuous` reconstructs normal D/B using the solver's Li inverse-rule
operators, then divides by the local normal epsilon/mu. Field grids/planes,
`GetExcitedFieldGrid`, `ModeSolution.GetFields`, power density and volume
absorption share this reconstruction. Mode snapshots retain the setting at
creation. Scattering amplitudes and modal flux definitions are unchanged.

The supported geometry includes x/y lamellar rectangles, C++ `GratingLayer`,
2D piecewise material grids and `PeriodicLayer2D` samples, with scalar or diagonal
epsilon/mu. Each transverse strip uses the same Li factorization and exact-cell
or midpoint Fourier weights as its modal material representation. Curved and
rotated shapes use their retained grid approximation; refine that grid separately
from Fourier order. Conical incidence and magnetic materials are supported.
Uniform layers and ideal-conductor aperture fields retain their analytic paths.
Normal material entries must be nonzero.

Continuous mode rejects nondiagonal patterned tensors, opaque precomputed Fourier
blocks without material geometry, and smoothed/nondefault Fourier formulations.
Precomputed blocks with retained compatible geometry are supported. Applicability
is determined from geometry, **not** retained harmonic directions. The Python
facade retains material geometry when Continuous is selected.

Exact boundary points follow the geometry membership convention; use limits
from either side to test continuity. Fourier-order convergence is still
required.

## 公共原生扩展

以下算法均属于静态库 `rcwa`，可直接在 C++ 中使用。绑定只转换参数和数组，
Python 模块不再实现这些数值算法，也不依赖 SciPy。

| C++ 入口（命名空间 `rcwa`） | 参数/结果约定 |
| --- | --- |
| `piecewiseConvolution(boundaries, values, order, period)` | 返回 `Matrix`，与 Python 分段卷积相同。 |
| `projectModes(samples, basis, components, weights={}, rcond=-1)` | `samples` 为 `P×C`，`basis` 为 `(P*C)×M` 的按点/分量展平矩阵；返回 `LeastSquaresResult`，系数为 `M×1`。 |
| `projectFieldSamples(points, electric, orders, period, bloch={}, weights={}, quadrature=false)` | 返回 `LeastSquaresResult`，系数为 `N×2`；激励字典是 Python 绑定追加的结果。 |
| `fieldOverlap(first, second, weights, normal, reciprocity=false)` | 场数组按点展平为 `6P`，返回 `Complex`。 |
| `sourceResponseMatrix(sources, planeOffset, quadrature, evaluate)` | 回调签名 `Matrix(std::size_t source, const std::vector<Vec3>& points)`，返回 `P×6` 场；函数返回源响应 `Matrix`。 |
| `solveSourceFeedback(response, susceptibility, drive)` | 返回 `FeedbackResult`，含 amplitudes/field/relativeResidual/suppliedPower/condition。 |
| `findComplexRoot(function, seeds, options={})` | `seeds` 为复数向量，`RootOptions` 默认值与 Python 根搜索一致；返回 `RootResult`。 |
| `findZerosPoles(function, bounds, zeroAttempts=12, poleAttempts=12, seed=0, options={})` | `ZerosPolesResult`，包含零点、极点和 `RootAttempt` 列表。 |
| `contourCount(function, contour, maxPhaseStep=pi/2)`、`qualityFactor(pole, wavelength=false)` | 返回整数计数/实数 Q。 |
| `qualityFromThicknessPoles(wavelengths, poles, height=std::nullopt)` | 返回 `(wavelengthPole,height)`，Q 需另调 `qualityFactor(wavelengthPole,true)`。 |
| `measurePeak(x, y, window=std::nullopt)` | 返回 `PeakMetrics`，成员名使用 camelCase。 |
| `interpolateScattering(samples, table, points, matrixRows, matrixColumns, method="cubic", representation="reciprocal", reference=std::nullopt)` | `table` 按样本作行，其余轴展平作列；返回同样布局的 `Matrix`。 |
| `mappedWavevectors(orders, period, wavelength, bloch={}, maps={})`、`mappedMaxwellOperator(tensors,kx,ky)`、`mappedModes(tensors,kx,ky)` | `maps` 为两项可选 `CoordinateMap`；数组布局和归一化见 Python 映射接口。 |
| `invariantOperator(const InvariantLayer&)`、`invariantScattering(layer, thickness, top={1,1}, bottom={1,1})` | `InvariantLayer` 汇集分段材料、阶数、周期、波长、角度、Bloch 和可选 mapping。 |
| `MappedStack(tensors, orders, period, wavelength, bloch={}, maps={})` | 显式传入公共有序谐波基；`modes()` 和 `scattering(thicknesses)`。 |
| `DiskWorkspace(directory={}, memoryBudget=67108864, blockSize=128)` | 公共磁盘矩阵工作区；C++ `read/write/block` 使用起点与尺寸，Python 使用半开范围。`DiskScattering` 为按 S11/S12/S21/S22 排列的四项数组。 |
| `ScanStore(directory, configuration, solverId)` | 字符串键和二进制字符串载荷；`get(point)` 返回 `optional<string>`，`put(point,payload)` 首次发布后保留旧值，`close()` 关闭。 |
| `sha256Bytes(bytes)`、`fileSha256(path)`、`solverFingerprint(files)`、`validateMaterialProvenance(path,hash,range,wavelengths,clamp=false)` | 原生校验与来源记录工具；不依赖 Python 序列化。 |
| `combineDirectionalSpectra(spectrum,forwardChannels,reverseChannels,forwardAngle,reverseAngle)` | 输入 `DirectionalSpectrumRow` 向量，返回 `PairedSpectrumRow` 向量。 |
| `materialTensorComponentRatio(material,wavelengths,numerator={0,2},denominator={0,0})` | 按波长返回张量分量模值比 `std::vector<Real>`。 |
| `bismuthIronGarnetEpsilon(wavelengthUm,parameters={})` | 接受 `BismuthIronGarnetParameters`，返回 `Tensor3`；参数默认值与 Python BIG 辅助函数一致。 |
| `trackBandFrame(solution, options={}, previous=nullptr)` | 按 `BandTrackingOptions` 跟踪单个 `ModeSolution`，返回 `BandFrame`；迭代调用以串联波长或 Bloch 路径。 |
| `cellGroupVelocity(state, period, bx, by, center, options={})` | `center` 必须使用 `getBlochModes(...,fieldData=false,derivatives=true)` 构造；返回 `GroupVelocityResult`，参数见 `bands.hpp`。 |

头文件位置见 [C++ 头文件索引](#c-头文件索引)。Python 推荐使用按职责组织的模块。
`load_backend()` 返回的扩展模块保留原生名称：`PiecewiseConvolution`、`FieldOverlap`、
`SolveSourceFeedback`、`MaterialTensorComponentRatio` 分别对应公开短名
`conv1d`、`overlap`、`feedback`、`eps_ratio`。原生 `solver_fingerprint(files, /)` 接受文件列表，
公开 `fingerprint()` 自动收集当前求解器文件。原生 `validate_material_provenance`
接收 `(path,hash,range,wavelengths,clamp)` 五个位置参数，公开应用使用 `MaterialProvenance.validate`。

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
Python `ScanCheckpoint` 只负责编解码 JSON/NPY 和调度用户回调。

光谱加速根据均匀层、图案层、张量结构、镜像对称性和外端口需求分流，
不会检查算例名、材料名或某个算例的尺寸/波长常量；不满足适用条件时使用通用求解路径。

## C++ 完整高层接口

应用代码通常只需包含：

```cpp
#include "rcwa/solver.hpp"
```

### `rcwa::RcwaSolver` 配置与结构方法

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

### `rcwa::RcwaSolver` 求解方法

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
| `solveDiffractionJones(bool fromBottom=false, HarmonicIndex incidentOrder={}) const` | `std::vector<DiffractionJonesResult>`，见 [Physical order amplitudes](#physical-order-amplitudes-and-local-power)。 |
| `solveSpectrumWithPerfectBoundary(PerfectBoundary boundary) const` | 底部 PEC/PMC 终止的 `SpectrumResult`。 |
| `solveSParametersWithPerfectBoundary(PerfectBoundary boundary) const` | 仅 S11 非零的四块 `SParameterResult`。 |
| `solveSParametersAnalyticContinuation(blochKxReduced, blochKyReduced, periodUm=nullopt) const` | 实数或复数直接 Bloch 波矢的模态 S 参数；可显式指定纯均匀堆栈的周期。 |
| `solveSParametersAnalyticContinuationAtGamma() const` | Gamma 点解析延拓。 |
| `findAbsorptivityPeak(wavelengthMinUm, wavelengthMaxUm, polarization, gridPoints=65, refinements=5, workers=1) const` | 全区间逐级加密的吸收峰搜索。 |
| `solveZeroOrderAmplitudes() const` | 当前状态 `ZeroOrderAmplitudeResult`。 |
| `solveZeroOrderAmplitudesBatchOnly(wavelengthsUm[, workers]) const` | 零阶 Jones 振幅批量结果。 |
| `solveDirectionalThermalChannels() const` | 当前状态 `DirectionalThermalChannelResult`。 |
| `solveDirectionalThermalChannelsBatchOnly(wavelengthsUm[, workers]) const` | 定向热通道批量结果。 |
| `solveSpectrumThermalBatchForAngles(thetaDegs, phiDeg, wavelengthsUm, polarizations, workers) const` | 联合返回 `SpectrumThermalBatchResult`。 |
| `solveForwardReverseSpectrum(wavelengths, polarizations, angles, phiDeg, workersPerAngle=0) const` | 原生正反向光谱，参数约束见文末模块接口说明。 |
| `makeFieldPlaneRequest(const FieldSamplingOptions& options={}) const` | 将自动采样选项解析为完整坐标请求，不执行求解。 |
| `solveFieldGrid(const FieldPlaneRequest& request) const` | 返回自动推导截面的紧凑 `FieldGridResult`。 |
| `solveFieldPlane(const FieldPlaneRequest& request) const` | 返回自动推导截面的逐点 `FieldPlaneResult`。 |
| `solveFieldGrid(request, const PlaneWaveExcitation& excitation) const` / `solveFieldPlane(request, excitation) const` | 保留物理 s/p 振幅、入射级次与方向的场重载。 |
| `solveIncidentSpectrum(const PlaneWaveExcitation& excitation) const` | 任意配置单平面波的 `SpectrumResult`。 |
| `solveExcitedFieldGrid(const FieldPlaneRequest& request, const FieldExcitation& excitation) const` | 波束、Fourier 场与流源的相干叠加。 |
| `solveSourceResponse(sources, planeOffset, quadrature=16, bloch={}, blochPoints={}, workers=1) const` | 原生源响应矩阵，参数约束见文末模块接口说明。 |
| `sampleMaterials(const std::vector<Vec3>& points) const` | `std::vector<MaterialSample>`；只查几何和材料。 |
| `solveDiffractionAmplitudes(Complex sAmplitude=1, Complex pAmplitude=0) const` / `solveDiffractionAmplitudes(const PlaneWaveExcitation&) const` | `std::vector<DiffractionAmplitude>`。 |
| `solvePowerFlux(int layerIndex, Real zOffset, Complex sAmplitude=1, Complex pAmplitude=0) const` / `solvePowerFlux(layerIndex, zOffset, const PlaneWaveExcitation&) const` | `PowerFluxResult`；层编号 -1 为上半空间，有限层数为下半空间。 |
| `solvePowerDensity(const std::vector<Vec3>& points, Complex sAmplitude=1, Complex pAmplitude=0) const` / `solvePowerDensity(points, const PlaneWaveExcitation&) const` | `std::vector<PowerDensity>`。 |
| `solveLayerAbsorption(int gaussX=10, int gaussY=10, int gaussZ=16, Complex sAmplitude=1, Complex pAmplitude=0, std::optional<Vec2> periodUm=std::nullopt) const` | `std::vector<LayerAbsorption>`。另有 `(gaussX,gaussY,gaussZ,const PlaneWaveExcitation&,periodUm=std::nullopt)` 重载。 |
| `getLayerEigenmodes(std::size_t layer, Vec2 period, Complex bx=0, Complex by=0) const` | 单层 `ModeSolution`。 |
| `getBlochModes(Vec2 period, Complex bx=0, Complex by=0, int branch=0, bool fieldData=true, bool derivatives=false) const` | 周期栈 `ModeSolution`；后两个开关控制场快照与导数数据。 |

方括号中的 `[, workers]` 表示头文件同时提供无 workers 和显式 workers 两个重载。
所有批量返回顺序与同名 Python 接口一致。

### C++ 厚度复用

`RcwaSolver::prepareStackSolver() const` 返回 `PreparedStackSolver`（见
`rcwa/prepared.hpp`）。也可用 `PreparedStackSolver(const SolverState&)` 构造。
它持有不可变共享数据，可独立于原 solver 生存并用于并发读取。

| 方法 | 说明 |
| --- | --- |
| `thicknesses() const` | 准备时有限层厚度的只读引用。 |
| `geometry() const` | 固定 `StackGeometry` 的只读引用。 |
| `modalBasisBuilds() const` | 准备阶段有限层模态构建数量，语义同 Python 属性。 |
| `solveSParameters(const std::vector<Real>& thicknessesUm) const` | `SParameterResult`。 |
| `solveSpectrum(const std::vector<Real>& thicknessesUm, const std::vector<Polarization>& polarizations) const` | 包含每阶功率的 `std::vector<SpectrumResult>`。 |
| `solveSpectrumBatch(const std::vector<std::vector<Real>>& profiles, const std::vector<Polarization>& polarizations, int workers=1) const` | profile 主序、偏振次序。 |
| `withProfile(textures, thicknessesUm) const` | 以有限层索引构造新 profile，返回 `PreparedStackSolver`。 |
| `withModules(const std::vector<ProfileModule>& modules) const` | 展开重复层序，返回可求近场的新对象。 |
| `solveModules(const std::vector<ProfileModule>& modules) const` | 二进制重复模块后返回 `SParameterResult`。 |
| `solveComplexThickness(const std::vector<Complex>& thicknessesUm) const` | 固定本征模态的复厚度 S。 |
| `solveTruncated(const std::vector<Real>& thicknessesUm, Real cutoff) const` | `TruncatedScattering`，包含四块 S 与每层上下行保留数量。 |
| `solveFieldGrid(thicknessesUm, request, excitation) const` | 复用纹理与模态的 `FieldGridResult`；完整类型见 `rcwa/prepared.hpp`。 |

C++ 方法必须显式传入完整厚度向量；输入约束和适用边界同 Python。

### C++ 主要输入与结果类型

| 类型 | 关键字段/职责 |
| --- | --- |
| `Tensor3` | 行主序 `3x3` 复张量；提供 `diagonal`、`isotropic` 和 `(r,c)` 访问。 |
| `FourierConvergenceOptions` | 偏振分解、`VectorField`/`Normal`/`Jones` 基、Lanczos 参数、采样分辨率及 `analyticCircularGeometry`。 |
| `Material` | `constant`、`fromIndex`、`tabulatedIndex`、`fromNkFile`、`dispersive`、`anisotropic`、`anisotropicDispersive`、`air`、`vacuum` 工厂，以及 epsilon/mu/tensor/passivity 查询。 |
| `UniformLayer` | `material`, `thicknessUm`。 |
| `GratingLayer` | ridge/groove 材料、fill、x/y 周期、偏移和厚度。 |
| `AdaptiveTaperedGratingLayer` | 顶/底填充率、自适应误差和切片范围。 |
| `AdaptiveProfiledGratingLayer` | `FillFactorProfilePoint` 列表与自适应切片参数。 |
| `PeriodicLayer2D` | 单胞周期、采样数、材料单元与厚度。 |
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
| `FieldPlaneResult` | 平面、状态、点数与按 `iv -> iu -> component` 排列的 `samples`；坐标和分量存于每个样本中。 |
| `FieldGridResult` | `[component][v][u]` 连续复场、u/v 坐标、层索引和状态元数据。 |

### C++ 材料模型函数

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
`PhononPolariton`、`YIG`、`WSM`、`BP`、`InAsMagneto`、
`CdTeLorentzDrude`、`InSbLorentzDrude`；无参数内置材料还包括 `Air`、`Si`、
`Ge` 和 `MoS2`。Python 参数键以前文 [Python Materials](#python-materials) 表为准。

`materialPassivity(epsilon, mu)` 和 `Material::passivity(wavelengthUm)` 返回
`MaterialPassivityResult`，包含 epsilon/mu 损耗算子的最小本征值、数值容差和
`passive` 标志。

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
| 几何与离散 | `li_factorization.hpp` / `li_factorization.cpp` | 均匀、层状、二维标量/张量 Li 因子分解；统一 Q 块、逆规则和 RETICOLO 有序 L2L1 算法。 |
| 模态与能带 | `layer.hpp` / `layer.cpp` | 单层 Maxwell/Berreman 本征求解、标量/张量降阶、通量归一化、模式方向、传播相位与 `LayerModes`；包含紧耦合的局部对称降阶快路径。 |
| 模态与能带 | `modes.hpp` / `modes.cpp` | `ModeSolution` 求解快照、周期单元 Bloch 模态、坐标映射、不变量层和 `MappedStack`。复用 `layer` 的单层求解；模态空间场重构实现在 `field.cpp`。 |
| 模态与能带 | `conductor.hpp` / `conductor.cpp` | 理想导体内部板、矩形孔/无限狭缝、解析孔模、导体层连接及孔内场和功率。普通栈的外端口 PEC/PMC 终止运算位于 `smatrix`。 |
| 模态与能带 | `symmetry.hpp` / `symmetry.cpp` | 显式镜像条件验证、奇偶子空间、本征问题分块、镜像端口、`MirrorScatteringPlan` 和原端口基恢复。镜像散射与镜像模态共用本模块。 |
| 模态与能带 | `bands.hpp` / `bands.cpp` | 模态匹配、简并子空间跟踪、相位连续性、广义本征问题导数和群速度。对连续扫描中的模态进行分析。 |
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

Python `solve_fr` 只调用 `build_simulation(rcwa)` 建模并传参给原生入口；
不再在 NumPy 中筛选正反角热通道。`src_response` 直接绑定原生仿真对象，
不再接受仅仿造 `GetExcitedFields` 方法的任意 Python 对象。需要自定义场求解器时，
C++ 仍可使用接收回调的 `sourceResponseMatrix` 公共接口。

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

## Supported Boundary

Current material and patterning support:

- Uniform layers support isotropic and anisotropic epsilon/mu tensors.
- 1D and 2D patterned layers support isotropic or anisotropic epsilon/mu
  tensors. Tensor permeability is Fourier-factorized and solved by the full
  periodic tensor eigenproblem when the scalar-mu fast path is not valid.
- Scalar 1D lamellar layers use Li inverse-rule blocks only in the interface
  normal direction.
- `PatternedLayer2D` uses exact cell partitions for direct and factorized blocks
  of axis-aligned tensor rectangles and crosses;
  circles use area-normalized RETICOLO rectangles by default, while
  `analyticCircularGeometry` retains the legacy scalar disk option.
  Native ellipses, rings, rounded rectangles, capsules and polygons prefer analytic direct convolution while
  their ordered-Li blocks retain the geometry convergence requirement. Other shapes converge
  with the configured rectilinear grid. Ordered y-then-x factorization is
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
- `PrecomputedPeriodicLayer2D` inputs must provide complete factorized epsilon
  and mu Q blocks plus their zz-inverse blocks. Missing blocks raise an error;
  the solver no longer substitutes ordinary material convolution implicitly.

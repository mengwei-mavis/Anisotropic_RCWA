# RCWA API Reference / API 使用文档

This document describes the public C++ and Python interfaces for the RCWA
solver. Length units are microns unless a parameter name says otherwise.
Angles are in degrees.

The supported production route is double precision MKL LAPACKE/CBLAS plus
FFTW-backed sampled Fourier blocks. Spectrum solves default to Redheffer
S-matrix cascading and can alternatively use the enhanced transmittance-matrix
recurrence of Moharam et al., JOSA A 12, 1077-1086 (1995).

本文档是公开接口的维护位置：写调用方法、参数、返回字段和支持边界；构建步骤放在
`../README.md`，算法和源码实现路径放在 `anisotropic_rcwa_route.md`；内置图案说明
统一放在本文的 pattern geometry 章节。

## Quick Index

| Section | Use |
| --- | --- |
| C++ API | Direct use of `rcwa::RcwaSolver` from C++. |
| C++ S-Parameter API | Complex scattering-amplitude matrices for retained channels. |
| C++ Field API | Near-field plane requests and field result layout. |
| Python API | S4-style `asyrcwa.New(...)` workflow. |
| Python Materials | Scalar, tensor, dispersive, and built-in material model inputs. |
| Python Geometry Regions | Layer, grating, and `SetRegion...` geometry entry points. |
| Python Spectrum API | `GetSpectrum`, `GetSpectrumForAngles`, and structured-array fields. |
| Python S-Parameter API | `GetSParameters`, `GetZeroOrderAmplitudes`, and structured-array fields. |
| Python Field API | `GetFieldPlane` signature and structured-array fields. |
| Supported Boundary | Explicitly supported and rejected configurations. |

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

`solve()` is a compatibility alias for `solveSpectrumOnly()`.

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

| Method | Description |
| --- | --- |
| `setWavelength(lambda_um)` | Sets the active wavelength. |
| `setIncidence(theta_deg, phi_deg = 0.0)` | Sets finite incident angles with `-90 < theta_deg < 90`; `phi_deg` is periodic. |
| `setHarmonicCount(harmonic_count, truncation = Circular)` | Builds a basis containing approximately `harmonic_count` retained orders; circular selection uses the physical reciprocal-lattice metric. |
| `setHarmonicOrders(order_x, order_y, truncation = Circular)` | Builds a basis from explicit order limits; the circular reciprocal-space disk is inscribed in those limits. |
| `setPolarization(pol)` | Sets `TE`, `TM`, `Both`, `LCP`, or `RCP` for single-solve entry points. |
| `setStackingAlgorithm(algorithm)` | Selects `ScatteringMatrix` (default) or `EnhancedTransmittanceMatrix`. |
| `stackingAlgorithm()` | Returns the active finite-layer stacking algorithm. |
| `setSuperstrate(material)` | Sets the incident half space. |
| `setSubstrate(material)` | Sets the transmission half space. |
| `addUniformLayer(material, thickness_um)` | Adds a finite uniform layer. |
| `addGratingLayer(grating)` | Adds a 1D binary lamellar grating layer. |
| `addAdaptiveTaperedGratingLayer(layer)` | Expands a z-tapered 1D grating into adaptive lamellar midpoint slices. |
| `addAdaptiveProfiledGratingLayer(layer)` | Expands an arbitrary piecewise-linear fill-factor profile into adaptive lamellar slices. |
| `addPeriodicLayer2d(layer)` | Adds a sampled 2D periodic layer. |
| `addPatternedLayer2d(layer)` | Adds a shape-based 2D patterned layer. |
| `addPrecomputedPeriodicLayer2d(layer)` | Adds a precomputed Fourier-block 2D periodic layer. |
| `clearLayers()` | Removes all finite layers. |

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
| `PatternedLayer2D` | Background plus circle, rectangle, or polygon regions. |
| `PrecomputedPeriodicLayer2D` | Cached tensor Fourier matrices for repeated solves. |

All patterned layers in one solve must use the same `x/y` lattice. Mixed
periods are rejected.

For `PatternedLayer2D`, later regions override earlier regions.

Analytic Fourier blocks are tried first. Single circle, rectangle, and simple
polygon regions, plus circle/rectangle/simple-polygon compositions where every
overlap is either disjoint or fully nested, use analytic coefficients for both
scalar and tensor materials. Same-material axis-aligned two-rectangle unions
and the special lamellar full-height/full-width routes remain analytic.
Partial overlaps that cannot be expressed safely, self-intersecting polygons,
or unsupported cross-cell shapes fall back to sampled Fourier blocks.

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

`SpectrumAnglePolarization` contains `theta_deg` and `polarization`. Result
order is request-major, then wavelength-major. Internally, equal `theta_deg`
requests are grouped, so the example above solves the normal direction once
and computes LCP/RCP from the same prepared stack and TE/TM incident channels.
The same grouping is available with diffraction-order output through
`solveSpectrumBatchForAnglePolarizations()`.

### SpectrumResult

`SpectrumResult` contains diffraction-order and total power data:

| Field | Meaning |
| --- | --- |
| `R_orders`, `T_orders` | Reflection and transmission efficiencies for retained orders. |
| `center_idx` | Index of the zero diffraction order. |
| `R0`, `T0` | Zero-order reflection and transmission efficiencies. |
| `R_total`, `T_total` | Sum over propagating diffraction orders. |
| `conservation` | Power conservation diagnostic returned by the solver. |
| `wavelength_um`, `theta_deg`, `phi_deg` | Solve state used for the row. |
| `N` | Number of retained harmonics. |

Absorption is usually computed by callers as `1 - R_total - T_total`.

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
`solve_spectrum_*` APIs.

## C++ Field API

Near fields use one public entry point:

```cpp
rcwa::FieldPlaneRequest request;
request.plane = rcwa::FieldPlane::XZ;
request.u_min_um = -4.15;
request.u_max_um = 4.15;
request.u_points = 161;
request.v_min_um = 0.0;
request.v_max_um = 7.1;
request.v_points = 181;
request.fixed_um = 0.0;
request.components = {rcwa::FieldComponent::E, rcwa::FieldComponent::H};
request.workers = 8;

const rcwa::FieldPlaneResult field = solver.solveFieldPlane(request);
```

The request uses global coordinates, with `z = 0` at the top of the first
finite layer. Negative `z` samples the incident half space. `z` beyond the
finite stack samples the transmission half space.

Plane coordinate mapping:

| Plane | `u` axis | `v` axis | `fixed_um` |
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

Import the pybind module:

```python
import numpy as np
import asyrcwa
```

Choose one of the three structure-specific top-level interfaces:

```python
multilayer = asyrcwa.Multilayer()
grating = asyrcwa.Grating(
    Lattice=5.5,
    Orders=(20, 0),
    LatticeTruncation="Parallelogramic",
)
metasurface = asyrcwa.Metasurface(
    Lattice=(8.3, 8.3),
    Harmonics=81,
    LatticeTruncation="Circular",
)
```

| Interface | Intended geometry | Structure construction |
| --- | --- | --- |
| `Multilayer()` | Laterally uniform isotropic or anisotropic stacks | `AddLayer` |
| `Grating(...)` | 1D lamellar and adaptively sliced gratings | `AddLayer`, `AddGratingLayer`, `AddAdaptive...GratingLayer` |
| `Metasurface(...)` | 2D periodic patterned layers and sliced 3D inclusions | `AddLayer`, `AddPatternedLayer`, `SetRegion...`, `AddCone`, `AddConicalFrustum` |

All three return `Simulation` objects and expose exactly the same calculation
methods: spectra, angle batches, diffraction orders, S parameters, directional
thermal channels, and field planes use identical calls. `GetStructureType()`
returns `"Multilayer"`, `"Grating"`, or `"Metasurface"` for diagnostics.
Construction methods from another structure family are rejected early. Uniform
`AddLayer` entries remain available in all three interfaces because gratings
and metasurfaces commonly include homogeneous spacer and substrate-side films.

`New(...)` remains as an unrestricted compatibility interface, and
`NewMultilayer()`, `NewGrating(...)`, and `NewMetasurface(...)` are compatibility
aliases. New code should use the three named top-level interfaces.

`Lattice` may be a scalar period or a two-value `(period_x_um, period_y_um)`
sequence. Use `Harmonics=N` for count-based truncation or `Orders=(Nx, Ny)` for
explicit order limits. `LatticeTruncation` accepts `"Circular"` or
`"Parallelogramic"`; `"Parallelogram"` and `"Rectangular"` are accepted aliases
for parallelogramic truncation. Circular truncation ranks orders by
`(m / period_x_um)^2 + (n / period_y_um)^2`, preserving complete degenerate
reciprocal-radius shells. With explicit orders, the retained physical disk is
the largest one contained in both requested axis limits. Consequently, on a
rectangular lattice `Orders=(Nx, Ny)` generally retains a different count than
an index-space ellipse; choose `Nx / period_x_um` approximately equal to
`Ny / period_y_um` when both limits should touch the same physical disk.

Configuration methods can be called after construction:

| Method | Description |
| --- | --- |
| `SetWavelength(Wavelength)` | Sets the active wavelength for single-state methods. |
| `SetFrequency(Frequency)` | Sets the active wavelength to `1 / Frequency`. |
| `SetLatticeTruncation(LatticeTruncation)` | Changes the periodic-interface truncation mode and clears patterned-layer caches. |
| `SetHarmonics(Harmonics)` | Switches a grating, metasurface, or legacy simulation to count-based harmonic selection. |
| `SetHarmonicOrders(OrderX, OrderY)` | Switches a grating, metasurface, or legacy simulation to explicit order limits. |
| `SetStackingAlgorithm(Algorithm)` | Selects `"SMatrix"` (default) or `"EnhancedTMatrix"`. Aliases `"Redheffer"` and `"ETM"` are accepted. |
| `GetStackingAlgorithm()` | Returns the canonical active name, `"SMatrix"` or `"EnhancedTMatrix"`. |
| `SetLayerSampleGrid(Layer, SampleCountX, SampleCountY)` | Overrides the sampled Fourier grid for one patterned layer. |
| `SetFourierFormulation(Formulation)` | Selects `Default`, `PolBasisVL`, `PolBasisNV`, `PolBasisJones`, or `Kottke`. |
| `SetFourierOptions(Formulation, LanczosSmoothing, LanczosPower, LanczosWidth, Resolution)` | Sets the formulation and smoothing controls atomically. |
| `GetFourierOptions()` | Returns the active formulation, basis, smoothing, and grid controls. |

When a 2D pattern falls back to sampling, the default grid is conservative: at least
`max(8 * order_x + 1, 8 * order_y + 1, 65)`. Tensor-material boundaries use
the higher default `max(16 * max(order_x, order_y) + 1, 129)`. Explicit
`SetLayerSampleGrid` values take precedence only for sampled fallback routes;
analytic Fourier routes ignore the sample grid.

The stacking algorithm is selected independently of Fourier factorization:

```python
sim.SetStackingAlgorithm("EnhancedTMatrix")
assert sim.GetStackingAlgorithm() == "EnhancedTMatrix"
```

`EnhancedTMatrix` implements the full-solution recurrence in Eqs. (28)-(32)
of Moharam et al. The diagonal decay matrices remain on linear-solve right-hand
sides, so their exponentially growing inverses are never formed. The backend
applies the recurrence in both directions when a complete two-port result is
needed by `GetSParameters` or the directional thermal APIs. `GetFieldPlane`
continues to use its simultaneous global boundary solve for internal layer
amplitudes; it is independent of this far-field stacking selection.

Fourier factorization is selected in the backend from the retained harmonic
basis, layer geometry, and material tensors, never from incident polarization.
The Python-facing setup still asks for
`Harmonics=N` or `Orders=(Nx, Ny)`; non-magnetic scalar patterned layers keep a
uniform `mu` factorization block internally instead of rebuilding redundant
`mu` Fourier matrices.

### S4-compatible convergence formulations

The advanced Fourier formulations are opt-in; `Default` preserves the existing
analytic Fourier/Li behavior. A compact setup is:

```python
sim.SetFourierOptions(
    Formulation="PolBasisNV",
    LanczosSmoothing=True,
    LanczosPower=1,
    LanczosWidth=1.0,
    Resolution=8,
)
```

The available formulations are:

| Formulation | Backend behavior |
| --- | --- |
| `Default` | Analytic material convolution where possible; directional Li inverse rule for lamellar layers; ordered Li `L2*L1` for genuinely 2D sampled/tensor factorization. |
| `PolBasisVL` | Smooth real tangent-vector field with global normalization and in-plane proper Fourier factorization. |
| `PolBasisNV` | Pointwise unit normal/tangent field and projector factorization. |
| `PolBasisJones` | Complex Jones-vector change of basis around the direct and inverse material rules. |
| `Kottke` | Interface-normal, fill-fraction-aware subpixel tensor averaging before the FFT. |

The convergence implementation was source-audited against S4 revision
`7fd00a231610bff51f5c7de5f723e3956eab7453`. For orthogonal lattices,
`PolBasisVL/NV/Jones` follows the periodic 1-form Dirichlet minimization and
contour-intersection constraints of S4's `pattern_generate_flow_field_rect`,
then uses the block constructions in `fmm_PolBasisVL.cpp`,
`fmm_PolBasisNV.cpp`, or `fmm_PolBasisJones.cpp`. `Kottke` follows
`FMMGetEpsilon_Kottke` and `Pattern_DiscretizeCell`: circle, rotated-rectangle,
and simple-polygon pixels use geometric intersection areas before the
Kottke-Farjadpour-Johnson tau-tensor average. Partially overlapping shapes,
which S4's containment model does not accept, remain an explicit sampled
fallback. The implementation is independently expressed for this proprietary codebase;
no GPL S4 source text is incorporated.

`PolBasis*` follows S4's scalar-material limitation and raises an explicit error
for tensor patterned boundaries. `Kottke` supports scalar and tensor materials.
As in S4's formulation selection, Kottke takes priority over polarization
decomposition and does not additionally apply Lanczos smoothing. For a 1D
lamellar geometry all three polarization bases reduce to the exact directional
Li rule.

The same controls are also available through S4-style individual methods:

```python
sim.UsePolarizationDecomposition(True)
sim.UseNormalVectorBasis(True)       # or UseJonesVectorBasis(True)
sim.UseLanczosSmoothing(True)
sim.SetLanczosSmoothingWidth(1.0, Power=1)
sim.UseSubpixelSmoothing(False)
sim.SetResolution(8)
```

Changing any of these options invalidates patterned-layer Fourier caches.
`GetLayerFourierMatrices(...)['metadata']` reports `fourier_formulation`,
`lanczos_smoothing_applied`, `formulation_resolution`,
`tensor_factorization_applicability`,
`factorization_uses_sampled_geometry`, and `requires_joint_convergence`.
`CoordinateAligned` means that the Cartesian-facet applicability condition of
Li's anisotropic formulation is satisfied; it does not remove finite harmonic
error. `CurvedOrOblique` is explicitly a convergence route rather than a
finite-order strict equivalence claim. An explicitly
precomputed C++ layer is immutable and therefore retains the options with which
it was created. Geometry-aware formulations operate on `PatternedLayer2D` and
analytic grating layers. A raw `PeriodicLayer2D` material-cell array has already
discarded the boundary geometry needed by Kottke/PolBasis and therefore rejects
advanced options explicitly instead of silently applying a different rule.

### Python Stack Setup

For a stack containing only laterally uniform layers, use `Multilayer()`. It
fixes the basis to the single zeroth-order channel and rejects later attempts to
change harmonic orders or add periodic geometry:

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

`Multilayer()` uses the same calculation API as the two periodic interfaces, so
constant anisotropic tensors, dispersive material models, directional thermal
channels, and field-plane reconstruction remain available.

For a 2D patterned layer, start from `Metasurface(...)`, declare the layer
background with `AddPatternedLayer`, and then add regions:

```python
sim = rcwa.Metasurface(Lattice=(8.3, 8.3), Orders=(6, 6))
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

Start from `Grating(...)` and use `AddGratingLayer` for a 1D binary lamellar
grating. This maps directly to
the C++ `GratingLayer` path instead of the general sampled 2D patterned-layer
path:

```python
sim = rcwa.Grating(
    Lattice=5.5,
    Orders=(20, 0),
    LatticeTruncation="Parallelogramic",
)
sim.AddGratingLayer(
    "Si_grating",
    Thickness=0.65,
    RidgeMaterial="Si",
    GrooveMaterial="Air",
    FillFactor=3.355 / 5.5,
    Period=5.5,
    RidgeOffset=0.0,
)
```

`FillFactor=0` and `FillFactor=1` are simplified internally to uniform layers.
If `Period` or `PeriodY` is omitted, the simulation lattice period is used.
`RidgeOffset` is the x-position of the ridge center relative to the unit-cell
center, in microns. A nonzero value follows the modified-RCWA deformable-layer
model by applying the translation phase directly to the grating Fourier
coefficients, so displacement sweeps do not need a sampled geometry rebuild.
After a layer has been added, `SetGratingLayerOffset("Si_grating", offset_um)`
updates that center displacement.

Use `AddAdaptiveTaperedGratingLayer` for a 1D grating whose ridge fill factor
changes linearly through the layer thickness, such as a sidewall-sloped or
trapezoidal lamellar grating. This is a practical VarRCWA-inspired path: the
continuous taper is expanded into midpoint `GratingLayer` slices, and the slice
count is selected from the requested maximum fill-factor change per slice. It
does not yet implement the full high-order perturbative varRCWA scattering
operator.

```python
sim.AddAdaptiveTaperedGratingLayer(
    "Si_trapezoid",
    Thickness=0.65,
    RidgeMaterial="Si",
    GrooveMaterial="Air",
    TopFillFactor=0.42,
    BottomFillFactor=0.62,
    Period=0.7,
    FillStepTolerance=0.02,
    MinSlices=4,
    MaxSlices=128,
    RidgeOffset=0.0,
)
```

`TopFillFactor` is sampled at the incident side of the layer, and
`BottomFillFactor` is sampled at the substrate side. The generated internal
layers are named `name_0`, `name_1`, and so on in top-to-bottom order.

Use `AddAdaptiveProfiledGratingLayer` when the sidewall or process profile is
not linear. `FillProfile` is a top-to-bottom sequence of
`(z_fraction, fill_factor)` pairs. The profile must start at `z_fraction=0`,
end at `z_fraction=1`, and be strictly increasing in between. Each interval is
treated as linear, and intervals with larger fill-factor changes receive more
slices before `MaxSlices` clamps the total.

```python
sim.AddAdaptiveProfiledGratingLayer(
    "etched_profile",
    Thickness=0.65,
    RidgeMaterial="Si",
    GrooveMaterial="Air",
    FillProfile=[
        (0.0, 0.40),
        (0.18, 0.47),
        (0.55, 0.61),
        (1.0, 0.58),
    ],
    Period=0.7,
    FillStepTolerance=0.015,
    MinSlices=6,
    MaxSlices=160,
    RidgeOffset=0.0,
)
```

`SetLayer(Name, Thickness, Material)` is currently an alias for `AddLayer`.
`AddConicalFrustum` and `AddCone` are convenience stack builders: they expand a
conical solid into many thin circular patterned layers. Each slice uses the
analytic circle Fourier route, while the continuous z taper is represented by
the requested number of slices.

```python
sim.AddConicalFrustum(
    "Si_post",
    Thickness=1.0,
    Background="Air",
    Material="Si",
    Center=(0.0, 0.0),
    BottomRadius=0.35,
    TopRadius=0.15,
    Slices=48,
)

sim.AddCone(
    "Si_cone",
    Thickness=1.0,
    Background="Air",
    Material="Si",
    Center=(0.0, 0.0),
    BaseRadius=0.35,
    Slices=48,
    ApexOnTop=True,
)
```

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
{"kind": "builtin", "model": "Drude", "parameters": {"eps_inf": 3.4, "wp": 1.39e16, "gamma": 2.7e13}}
{"kind": "builtin", "model": "PhononPolariton", "parameters": {"epsilon_inf": [4.0, 5.2, 2.4], "omega_to_cm_inv": [818.0, 545.0, 962.0], "omega_lo_cm_inv": [974.0, 851.0, 1010.0], "damping_cm_inv": [4.0, 4.0, 2.0]}}
{"kind": "builtin", "model": "YIG", "parameters": {"diagonal_epsilon": 4.0, "offdiagonal_gyration": 0.1, "magnetization_direction": [0.0, 1.0, 0.0]}}
{"kind": "builtin", "model": "WSM", "parameters": {"fermi_energy_ev": 0.15}}
{"kind": "builtin", "model": "BP", "parameters": {"carrier_density_cm2": 5.0e13, "scattering_rate_mev": 10.0}}
{"kind": "builtin", "model": "GrapheneKubo", "parameters": {"fermi_energy_ev": 0.3}}
{"kind": "builtin", "model": "InAsMagneto", "parameters": {"magnetic_field_t": 3.0}}
{"kind": "builtin", "model": "CdTeLorentzDrude", "parameters": {"magnetic_field_t": 3.0}}
{"kind": "builtin", "model": "InSbLorentzDrude", "parameters": {"magnetic_field_t": 3.0}}
```

`tabulated_index` accepts equal-length, strictly increasing one-dimensional
arrays and linearly interpolates the complex refractive index `n + i*k` before
forming epsilon. Wavelengths are in microns. `n` and `k` must be finite and
non-negative. The default `extrapolation="error"` rejects wavelengths outside
the supplied table; `"clamp"` explicitly holds the nearest endpoint value.

`SetMaterialModel(Name, Model, Parameters=None)` is the built-in material
entry point. `Parameters` must be a dictionary whenever the selected built-in
model has variable physical parameters. The old scalar `parameter` key and
scalar third argument were removed.

The scalar Drude model accepts `damping_rate_rad_s=0` for the lossless limit
used in idealized paper comparisons. Negative damping is rejected.

Parameter dictionaries are strict: an unknown key, a non-finite numeric
value, two aliases for the same quantity, or the same physical quantity in
two unit systems raises `ValueError`. This is intentional so a misspelled
paper parameter cannot be silently replaced by a model default.

Built-in materials are grouped by calculation model, not by one-off material
names. Use the same model name and change the parameter dictionary for
different parameter sets:

| Category | Model names | Notes |
| --- | --- | --- |
| Fixed isotropic | `Air`, `Vacuum`, `Si`, `Silicon`, `Ge`, `Germanium` | no parameter dictionary needed |
| Metal Drude | `Drude`, `MetalDrude`, `Metal_Drude` | use parameters for Ag, Al, or any other Drude metal; element-specific Drude model names from older revisions are not supported |
| Anisotropic phonon polariton | `PhononPolariton`, `Phonon_Polariton`, `LorentzPhonon`, `Lorentz_Phonon` | three-axis Lorentz oscillator specified by x/y/z TO, LO, damping wavenumbers, with optional in-plane tensor rotation |
| Magneto-optical garnet | `YIG`, `CeYIG`, `Ce:YIG`, `MagnetoOpticalYIG`, `MagnetoOpticYIG` | constant gyrotropic tensor with complex diagonal permittivity, complex gyration, and arbitrary magnetization direction |
| Weyl semimetal | `WSM`, `Weyl_Semimetal`, `Weyl-Semimetal` | tensor orientation is fixed to the solver's xz gyrotropy convention |
| Black phosphorus Drude sheet | `BP`, `BlackPhosphorus`, `BlackPhosphorusDrude`, `Phosphorene`, `PhosphoreneDrude` | anisotropic BP surface conductivity from the Zanbouri et al. 2025 absorber paper, converted to an effective thin-layer tensor |
| Magnetized InAs | `InAsMagneto`, `InAs_Magneto`, `InAs` | magnetization is fixed along the y axis; paper-specific n-InAs variants from older revisions were removed |
| Magnetized CdTe | `CdTeLorentzDrude`, `CdTe_Lorentz_Drude`, `CdTeMagneto`, `CdTe` | Lorentz-Drude tensor with transverse optical resonance; magnetization is fixed along the y axis |
| Magnetized InSb | `InSbLorentzDrude`, `InSb_Lorentz_Drude`, `InSbMagneto`, `InSb` | Lorentz-Drude tensor with transverse optical resonance; magnetization is fixed along the y axis |
| Graphene Kubo | `GrapheneKubo` | full local Kubo conductivity model |

All three carrier magneto-optical models use the same signed field convention.
For positive `magnetic_field_t` (`+B_y`) and positive carrier density, their
xz Hall block is oriented as `epsilon_xz = -i*g` and
`epsilon_zx = +i*g` (with complex dispersive `g` as defined by the selected
model). Reversing `magnetic_field_t` reverses both off-diagonal entries. This
statement is part of the public coordinate convention; examples must not
reinterpret the sign differently for InAs, CdTe, or InSb.

The YIG model uses
`epsilon = diagonal_epsilon*I - i*offdiagonal_gyration*[m_hat]_x`, where
`[m_hat]_x` is the cross-product matrix of the normalized solver-coordinate
magnetization direction. For `magnetization_direction=(0, +1, 0)`, this gives
`epsilon_xz=-i*g` and `epsilon_zx=+i*g`. Reversing the direction reverses all
off-diagonal entries. Both dielectric parameters may be complex.

Example Drude parameter dictionaries:

```python
AG_DRUDE_PARAMETERS = {
    "eps_inf": 3.4,
    "plasma_frequency_rad_s": 1.39e16,
    "damping_rate_rad_s": 2.7e13,
}
AL_DRUDE_PARAMETERS = {
    "eps_inf": 1.0,
    "plasma_frequency_rad_s": 2.24e16,
    "damping_rate_rad_s": 1.24e14,
}

sim.SetMaterialModel("Ag", "Drude", AG_DRUDE_PARAMETERS)
sim.SetMaterialModel("Al", "Drude", AL_DRUDE_PARAMETERS)
```

Example alpha-MoO3 phonon-polariton parameter dictionary:

```python
MOO3_PARAMETERS = {
    "epsilon_inf": (4.0, 5.2, 2.4),
    "omega_to_cm_inv": (818.0, 545.0, 962.0),
    "omega_lo_cm_inv": (974.0, 851.0, 1010.0),
    "damping_cm_inv": (4.0, 4.0, 2.0),
    "twist_deg": 0.0,
}

sim.SetMaterialModel("MoO3", "PhononPolariton", MOO3_PARAMETERS)
```

Example Ce:YIG parameter dictionary:

```python
CEYIG_PARAMETERS = {
    "diagonal_epsilon": 4.0,
    "offdiagonal_gyration": 0.1,
    "magnetization_direction": (0.0, 1.0, 0.0),
}

sim.SetMaterialModel("CeYIG", "YIG", CEYIG_PARAMETERS)
```

Example WSM and y-magnetized InAs parameter dictionaries:

```python
WSM_PARAMETERS = {
    "node_separation_m_inv": 2.0e9,
    "fermi_velocity_m_s": 0.83e5,
    "cutoff_xi": 3.0,
    "background_epsilon": 6.2,
    "temperature_k": 300.0,
    "degeneracy": 2.0,
    "tau_fs": 1000.0,
    "fermi_energy_ev": 0.15,
}
INAS_PARAMETERS = {
    "magnetic_field_t": 4.0,
    "eps_inf": 12.37,
    "carrier_density_cm3": 7.8e17,
    "effective_mass_ratio": 0.033,
    "damping_rate_rad_s": 1.55e11,
}

sim.SetMaterialModel("WSM", "WSM", WSM_PARAMETERS)
sim.SetMaterialModel("InAs", "InAsMagneto", INAS_PARAMETERS)
```

Example black-phosphorus parameter dictionary:

```python
BP_PARAMETERS = {
    # Zanbouri et al. 2025 use N = 1e13 to 10e13 cm^-2 and eta = 10 meV.
    "carrier_density_cm2": 5.0e13,
    "scattering_rate_mev": 10.0,
    # Effective thin-layer thickness used to convert surface conductivity to epsilon.
    "thickness_nm": 1.0,
    "twistDeg": 0.0,
}

sim.SetMaterialModel("BP", "BP", BP_PARAMETERS)
```

Example y-magnetized CdTe Lorentz-Drude parameter dictionary:

```python
CDTE_PARAMETERS = {
    "magnetic_field_t": 3.0,
    "eps_inf": 7.1,
    "carrier_density_cm3": 3.0e17,
    "effective_mass_ratio": 0.09,
    "transverse_resonance_rad_s": 2.652e13,
    "damping_rate_rad_s": 1.24e12,
}

sim.SetMaterialModel("CdTe", "CdTeLorentzDrude", CDTE_PARAMETERS)
```

Example y-magnetized InSb Lorentz-Drude parameter dictionary:

```python
INSB_PARAMETERS = {
    "magnetic_field_t": 3.0,
    "eps_inf": 15.68,
    "carrier_density_m3": 5.8e23,
    "effective_mass_ratio": 0.014,
    "transverse_resonance_rad_s": 3.376e13,
    "damping_rate_rad_s": 2.017e12,
}

sim.SetMaterialModel("InSb", "InSbLorentzDrude", INSB_PARAMETERS)
```

Graphene uses the complete local Kubo model. Custom settings must be passed
as a named dictionary:

```python
sim.SetMaterialModel("Graphene", "GrapheneKubo", {
    "fermi_energy_ev": 0.3,
    "temperature_k": 300.0,
    "tau_ps": 1.0,
    "thickness_nm": 0.34,
})

sim.SetMaterial("Graphene", {
    "kind": "builtin",
    "model": "GrapheneKubo",
    "parameters": {
        "fermi_energy_ev": 0.3,
        "tau_ps": 1.0,
        "thickness_nm": 0.34,
    },
})
```

Graphene parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| Fermi energy / chemical potential | `fermi_energy_ev`, `fermi_ev`, `ef_ev`, `chemical_potential_ev`, `mu_c_ev`, `chemical_potential`, `mu_c` | eV | `1.0` |
| Temperature | `temperature_k`, `temperature` | K | `300` |
| Relaxation time | `relaxation_time_s`, `tau_s`, `tau`, `relaxation_time_ps`, `tau_ps`, `relaxation_time_fs`, `tau_fs` | s, ps, or fs by key | `0.5 ps` |
| Effective thickness | `thickness_m`, `graphene_thickness_m`, `thickness_nm`, `graphene_thickness_nm`, `thickness_um`, `graphene_thickness_um` | m, nm, or um by key | `0.34 nm` |

Drude parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| High-frequency permittivity | `eps_inf`, `epsilon_inf`, `eps_infinity` | dimensionless | `1.0` |
| Plasma angular frequency | `plasma_frequency_rad_s`, `omega_p_rad_s`, `wp_rad_s`, `wp` | rad/s | required |
| Damping angular frequency | `damping_rate_rad_s`, `gamma_rad_s`, `gamma`, `relaxation_rate_rad_s` | rad/s | required |

PhononPolariton parameter keys (each axis tuple is ordered x/y/z):

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| High-frequency permittivity | `epsilon_inf`, `eps_inf` | dimensionless | required |
| Transverse optical phonon wavenumber | `omega_to_cm_inv`, `transverse_wavenumber_cm_inv` | cm^-1 | required |
| Longitudinal optical phonon wavenumber | `omega_lo_cm_inv`, `longitudinal_wavenumber_cm_inv` | cm^-1 | required |
| Phonon damping wavenumber | `damping_cm_inv`, `gamma_cm_inv` | cm^-1 | required |
| In-plane dielectric-tensor rotation | `twist_deg`, `rotation_deg` | degrees, counterclockwise from solver +x toward +y | `0.0` |

YIG parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| Diagonal relative permittivity | `diagonal_epsilon`, `epsilon_diagonal`, `epsilon`, `eps` | dimensionless, real or complex | `4.0` |
| Off-diagonal gyration | `offdiagonal_gyration`, `off_diagonal_gyration`, `offdiagonal_b`, `off_diagonal_b`, `gyration`, `b` | dimensionless, real or complex | `0.0` |
| Magnetization direction | `magnetization_direction`, `magnetic_field_direction`, `bias_direction` | normalized internally, solver x/y/z | `(0, 1, 0)` |

WSM parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| Weyl-node separation | `node_separation_m_inv`, `b_m_inv`, `b` | 1/m | `2.0e9` |
| Fermi velocity | `fermi_velocity_m_s`, `v_f_m_s`, `vf_m_s`, `v_f` | m/s | `0.83e5` |
| Cutoff | `cutoff_xi`, `xi_c`, `xi` | dimensionless | `3.0` |
| Background permittivity | `background_epsilon`, `eps_b`, `epsilon_b` | dimensionless | `6.2` |
| Temperature | `temperature_k`, `temperature` | K | `300` |
| Degeneracy | `degeneracy`, `g` | dimensionless | `2.0` |
| Relaxation time | `relaxation_time_s`, `tau_s`, `tau`, `relaxation_time_fs`, `tau_fs` | s or fs by key | `1000 fs` |
| Fermi energy | `fermi_energy_ev`, `fermi_ev`, `ef_ev` | eV | `0.15` |

Black phosphorus parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| 2D carrier density | `carrier_density_cm2`, `density_cm2`, `n_cm2`, `N_cm2`, `N`, `carrier_density_m2`, `density_m2`, `n_m2` | cm^-2 or m^-2 by key | `1.0e13 cm^-2` |
| Scattering rate | `scattering_rate_ev`, `eta_ev`, `damping_ev`, `scattering_rate_mev`, `eta_mev`, `damping_mev` | eV or meV by key | `10 meV` |
| Effective thickness | `thickness_m`, `bp_thickness_m`, `thickness_nm`, `bp_thickness_nm`, `thickness_um`, `bp_thickness_um` | m, nm, or um by key | `1.0 nm` |
| Bandgap Delta | `bandgap_ev`, `delta_ev`, `Delta_ev` | eV | `2.0` |
| Lattice constant a | `lattice_constant_m`, `a_m`, `lattice_constant_nm`, `a_nm` | m or nm by key | `0.223 nm` |
| In-plane dielectric-tensor twist | `twist_deg`, `rotation_deg` (`twistDeg` retained for compatibility) | degrees, counterclockwise from solver +x toward +y | `0.0` |

InAsMagneto parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| Magnetic field along y | `magnetic_field_t`, `b_t`, `B_t`, `B` | T | `0.0` |
| High-frequency permittivity | `eps_inf`, `epsilon_inf`, `eps_infinity` | dimensionless | `12.37` |
| Carrier density | `carrier_density_cm3`, `density_cm3`, `n_cm3`, `carrier_density_m3`, `density_m3`, `n_m3` | cm^-3 or m^-3 by key | `7.8e17 cm^-3` |
| Effective mass ratio | `effective_mass_ratio`, `m_eff_over_me`, `mstar` | m*/me | `0.033` |
| Damping angular frequency | `damping_rate_rad_s`, `gamma_rad_s`, `gamma`, `relaxation_rate_rad_s` | rad/s | `1.55e11` |

CdTeLorentzDrude parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| Magnetic field along y | `magnetic_field_t`, `b_t`, `B_t`, `B` | T | `0.0` |
| High-frequency permittivity | `eps_inf`, `epsilon_inf`, `eps_infinity` | dimensionless | `7.1` |
| Carrier density | `carrier_density_cm3`, `density_cm3`, `n_cm3`, `carrier_density_m3`, `density_m3`, `n_m3` | cm^-3 or m^-3 by key | `3.0e17 cm^-3` |
| Effective mass ratio | `effective_mass_ratio`, `m_eff_over_me`, `mstar` | m*/me | `0.09` |
| Transverse resonance angular frequency | `transverse_resonance_rad_s`, `omega_t_rad_s`, `omega_t` | rad/s | `2.652e13` |
| Damping/collision angular frequency | `damping_rate_rad_s`, `collision_frequency_rad_s`, `gamma_rad_s`, `gamma`, `relaxation_rate_rad_s` | rad/s | `1.24e12` |

InSbLorentzDrude parameter keys:

| Parameter | Accepted keys | Unit | Default |
| --- | --- | --- | --- |
| Magnetic field along y | `magnetic_field_t`, `b_t`, `B_t`, `B` | T | `0.0` |
| High-frequency permittivity | `eps_inf`, `epsilon_inf`, `eps_infinity` | dimensionless | `15.68` |
| Carrier density | `carrier_density_cm3`, `density_cm3`, `n_cm3`, `carrier_density_m3`, `density_m3`, `n_m3` | cm^-3 or m^-3 by key | `5.8e17 cm^-3` |
| Effective mass ratio | `effective_mass_ratio`, `m_eff_over_me`, `mstar` | m*/me | `0.014` |
| Transverse resonance angular frequency | `transverse_resonance_rad_s`, `omega_t_rad_s`, `omega_t` | rad/s | `3.376e13` |
| Damping/collision angular frequency | `damping_rate_rad_s`, `collision_frequency_rad_s`, `gamma_rad_s`, `gamma`, `relaxation_rate_rad_s` | rad/s | `2.017e12` |

### Python Geometry Regions

The region methods and built-in pattern structures are documented in this
section. A visual gallery can be generated with
`python examples\run_builtin_pattern_gallery.py`.

Regions are added to an existing layer and replace the layer background inside
the region. Later regions override earlier regions where they overlap.

| Method | Main parameters |
| --- | --- |
| `SetRegionCircle` | `Center`, `Radius` |
| `SetRegionRectangle` | `Center`, `Angle`, `Halfwidths` |
| `SetRegionPolygon` | `Center`, `Angle`, `Vertices` |
| `SetRegionEllipse` | `Center`, `Angle`, `Radii`, `Vertices=96` |
| `SetRegionRegularPolygon` | `Center`, `Angle`, `Sides`, `Radius` |
| `SetRegionTriangle` | `Center`, `Angle`, `Radius` |
| `SetRegionCross` | `Center`, `Angle`, `ArmLength`, `ArmWidth` |
| `SetRegionRing` | `Center`, `OuterRadius`, `InnerRadius`, `HoleMaterial` |
| `SetRegionRoundedRectangle` | `Center`, `Angle`, `Halfwidths`, `CornerRadius`, `VerticesPerCorner=16` |
| `SetRegionCapsule` | `Center`, `Angle`, `Length`, `Radius`, `VerticesPerCap=32` |
| `SetRegionStripe` | `Center`, `Angle`, `Width` |

Angles are in degrees. Polygon vertices are local coordinates before rotation
and translation by `Center`.

Stack-builder methods:

| Method | Main parameters |
| --- | --- |
| `AddAdaptiveTaperedGratingLayer` | `Thickness`, `RidgeMaterial`, `GrooveMaterial`, `TopFillFactor`, `BottomFillFactor`, `Period=None`, `PeriodY=None`, `FillStepTolerance=0.02`, `MinSlices=1`, `MaxSlices=256`, `RidgeOffset=0.0` |
| `AddAdaptiveProfiledGratingLayer` | `Thickness`, `RidgeMaterial`, `GrooveMaterial`, `FillProfile`, `Period=None`, `PeriodY=None`, `FillStepTolerance=0.02`, `MinSlices=1`, `MaxSlices=256`, `RidgeOffset=0.0` |
| `AddConicalFrustum` | `Thickness`, `Background`, `Material`, `Center`, `BottomRadius`, `TopRadius`, `Slices=32` |
| `AddCone` | `Thickness`, `Background`, `Material`, `Center`, `BaseRadius`, `Slices=32`, `ApexOnTop=True` |

`AddAdaptiveTaperedGratingLayer("name", ...)` creates 1D grating slices named
`name_0`, `name_1`, and so on. `FillStepTolerance` controls the largest
top-to-bottom fill-factor change represented by each slice before clamping to
`MinSlices` and `MaxSlices`.

`AddAdaptiveProfiledGratingLayer("name", ...)` uses the same slice naming and
adaptive controls, but distributes slices per profile interval. It is the
preferred entry point for SEM-derived profiles, rounded etch profiles, or any
nonlinear taper that is still describable as a 1D binary grating at each
`z_fraction`.

`AddConicalFrustum("name", ...)` creates layers named `name_0`, `name_1`, and
so on in top-to-bottom stack order. `TopRadius` is used at the incident side
and `BottomRadius` at the substrate side. The radius of each slice is sampled
at the slice mid-plane, so increasing `Slices` improves the z-direction taper
resolution.

Full-height or full-width scalar lamellar rectangles use analytic 1D Li
factorization. A single full-height or full-width tensor rectangle also
delegates to the corresponding x-normal or y-normal analytic tensor lamellar
Li route. Simple circle/rectangle/polygon combinations use analytic
Fourier indicators first, including tensor materials when the region logic is
disjoint or nested. Genuinely 2D sampled materials use ordered Li `L2*L1`.
For analytic tensor geometry, ordinary material convolutions retain the exact
indicator coefficients while the composite functions between the two partial
Fourier transforms are evaluated from the geometry sample cache. Unsupported
compositions sample the complete material geometry with FFTW. Use
`SetLayerSampleGrid` to control sampled composite-function accuracy.
For tensor circles, rotated rectangles, and oblique polygon facets, increase
the layer sample grid and harmonic orders together and verify convergence of
both R/T/A and the requested field components.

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
or `"RCP"`. `None` uses the current `SetExcitationPlanewave` polarization;
the initial default is `["TE"]`.

Rows are wavelength-major and preserve the requested polarization order.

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
| `conservation` | Solver power-conservation diagnostic. |

`GetSpectrum` calls the C++ batch wavelength API. The Python bridge caches
precomputed patterned-layer Fourier matrices by material dependency: changing
a wavelength-dependent uniform layer such as `WSM`, `InAs`, or `Ag` does not
force unrelated patterned geometry layers such as `Si/Air` pores to rebuild
their sampled Fourier blocks.

`GetPowerFlux(Layer=None, zOffset=0.0)` is a compatibility helper. In the
current binding it ignores `Layer` and `zOffset` and returns a two-element
array `[R, T]` for the active wavelength, incidence, and polarization. Use
`GetSpectrum` for wavelength-resolved spectra and `GetFieldPlane` for spatial
field sampling.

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

For a compact local script that exercises totals, diffraction orders,
angle/polarization batches, S-parameters, and zero-order amplitudes together,
run `examples/run_python_api_interfaces.py`.

### Python peak-search API

For an independent RCWA peak in a narrow, single-maximum bracket, use:

```python
peak = sim.FindAbsorptivityPeak(
    (15.54, 15.63),
    "TE",
    Theta=-8.0,
    Phi=0.0,
    GridPoints=13,
    Refinements=3,
    Workers=14,
)
```

The backend performs successively refined wavelength batches and returns the
final `R`, `T`, `A`, and wavelength. A boundary maximum is rejected instead of
being silently reported as an interior resonance.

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
`Polarizations`. The backwards-compatible default is `TE` and `TM`; request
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

`GetFieldPlane` returns a structured array of field samples:

```python
field = sim.GetFieldPlane(
    16.9,
    "TM",
    5.0,
    0.0,
    ["E", "H"],
    "xz",
    -4.15,
    4.15,
    161,
    0.0,
    7.1,
    181,
    0.0,
    Workers=8,
)
```

Signature:

```python
sim.GetFieldPlane(
    Wavelength,
    Polarization,
    Theta,
    Phi,
    Components,
    Plane,
    u_min_um,
    u_max_um,
    u_points,
    v_min_um,
    v_max_um,
    v_points,
    fixed_um,
    Workers=1,
)
```

Valid planes are `"xy"`, `"xz"`, and `"yz"`. Valid components are `"E"`,
`"Ex"`, `"Ey"`, `"Ez"`, `"H"`, `"Hx"`, `"Hy"`, and `"Hz"`.
Valid polarizations are `"TE"`, `"TM"`, `"Both"`, `"LCP"`, and `"RCP"`.

Example `xy` plane:

```python
field_xy = sim.GetFieldPlane(
    0.66,
    "TM",
    0.0,
    0.0,
    ["E"],
    "xy",
    -0.175,
    0.175,
    161,
    -0.175,
    0.175,
    161,
    1.60,
    Workers=8,
)
```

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

### Utility Functions

`asyrcwa.wavelength_grid(start_um, stop_um, points)` returns an evenly spaced
NumPy array. `points` must be positive.

## Supported Boundary

Current material and patterning support:

- Uniform layers support isotropic and anisotropic epsilon/mu tensors.
- 1D and 2D patterned layers support isotropic or anisotropic epsilon/mu
  tensors. Tensor permeability is Fourier-factorized and solved by the full
  periodic tensor eigenproblem when the scalar-mu fast path is not valid.
- Scalar 1D lamellar layers use Li inverse-rule blocks only in the interface
  normal direction.
- `PatternedLayer2D` uses analytic Fourier blocks first, including for simple
  scalar and anisotropic tensor patterns. Genuinely 2D tensor and sampled routes
  build factorized blocks with ordered `L2*L1`; circular bases are projected only
  after the ordered transform is complete. The inverse of the factorized `Qzz`
  block is used for longitudinal-field elimination.
- Full-height/full-width lamellar gratings retain the directional Li inverse
  rule and uniform multilayers retain their compact analytic propagation path.
- TE, TM, LCP, and RCP spectra at one wavelength/angle share the same prepared
  Li-factorized modal stack. High-contrast discontinuities should still be
  checked by increasing `SetLayerSampleGrid` and harmonic order together.
- Sampled 2D layers require enough samples to cover the retained
  order-difference range.
- Curved or oblique anisotropic interfaces are supported as sampled convergence
  paths, not as unconditional finite-order strict equivalents. Their metadata
  reports `CurvedOrOblique` and `requires_joint_convergence=true`.
- `PrecomputedPeriodicLayer2D` inputs must provide complete factorized epsilon
  and mu Q blocks plus their zz-inverse blocks. Missing blocks raise an error;
  the solver no longer substitutes ordinary material convolution implicitly.

These restrictions are part of the public contract: unsupported configurations
raise explicit errors instead of silently using an incorrect factorization.

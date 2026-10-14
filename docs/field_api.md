# sRCWA 场、功率与源 API

[前端调用返回值逐项表](#前端调用返回值逐项表)：每个公开调用的返回类型、所有字段和嵌套结构。

场采样、物理振幅、功率与损耗、相干激励、内部电流及 Continuous 场恢复。

[API 总索引](rcwa_api_reference.md) · [使用指南](../README.md) · [材料 API](materials_api.md)

除参数另有说明外，长度和波长使用微米（um），角度使用度（deg），时间约定为 `exp(-i omega t)`。片段中的 `sim` 为已配置的 `Simulation`，`np` 为 NumPy；省略建模的片段需接在相应示例之后。

## 目录

- [Field Scale](#field-scale)
- [Python Field API](#python-field-api)
- [Physical order amplitudes and local power](#physical-order-amplitudes-and-local-power)
- [Material sampling without a field solve](#material-sampling-without-a-field-solve)
- [Coherent beams and impressed currents](#coherent-beams-and-impressed-currents)
- [Arbitrary internal currents and source observables](#arbitrary-internal-currents-and-source-observables)
- [相干光束与源的功率](#相干光束与源的功率)
- [任意采样场、Fourier 入射与源反馈](#任意采样场fourier-入射与源反馈)
- [Continuous interface fields](#continuous-interface-fields)

## Field Scale

The solver's native modal state uses normalized magnetic fields.

- `E`, `Ex`, `Ey`, and `Ez` return electric-field components in the solver's
  normalized amplitude scale.
- `H`, `Hx`, `Hy`, and `Hz` return the normalized magnetic components used by
  the modal solver.

Do not put `|E|` and `|H|` on one shared plot scale unless the magnetic field
has been intentionally converted for that post-processing workflow.

## Python Field API

For plotting and numerical post-processing, use `fieldGrid`. The compact
form inherits the excitation configured by `setExcitationPlanewave` and derives
the sampling plane, unit-cell bounds, finite-stack depth, and point counts:

```python
sim.setExcitationPlanewave((5.0, 0.0), sAmplitude=0j, pAmplitude=1.0)
field = sim.fieldGrid(16.9, "Hy")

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
It does not mutate the simulation. `fieldGrid` reports `polarization="Coherent"`
and an `excitation` dictionary for inherited illumination. The compact
`fieldPlane` rows use `pol="User"` for inherited illumination (the string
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
sim.fieldGrid(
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
field = sim.fieldGrid(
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

`fieldGrid` returns `values` in `[component, v, u]` order and also exposes
each requested component by name without the component dimension. For a single
component, `magnitude` is its absolute value. Coordinate fields such as
`x_um`, `y_um`, and `z_um` follow the selected plane. The result also contains
`layer_names`, `layer_thickness_um`, `interfaces_z_um`, and
`stack_bounds_z_um`, so plotting code does not need to reconstruct the stack.

### 场网格参数与返回形状

| 输入 | 类型、取值与单位 |
| --- | --- |
| `Wavelength` | `float`，正波长 `um`；`None` 使用当前 `setWavelength`。 |
| `Components` | 字符串或字符串序列；允许 `E,H,Ex,Ey,Ez,Hx,Hy,Hz`，保留请求顺序，E/H 各为一个模长分量。 |
| `Plane` | `"xy"`、`"xz"`、`"yz"` 或 `"auto"`；`auto` 根据结构和 `fixed_um` 推导。 |
| `Bounds` | `((u_min,u_max),(v_min,v_max))`，两个有限实区间，不能与 `Padding` 同时给出。 |
| `Points` | 正整数 `M` 或 `(U,V)`；每个轴等间隔采样，轴长度为 1 时取中心点。 |
| `fixed_um` | 固定坐标的实数 `um`；`xy` 固定 z，`xz` 固定 y，`yz` 固定 x。 |
| `Padding` | 一个实数或 `(before,after)`，仅用于自动截面的外部延伸，单位 `um`。 |

若请求 C 个分量，`values.shape == (C,V,U)`；每个动态分量键为 `(V,U)`。`"E"` 和 `"H"` 各代表一个模长分量，不会展开成三个 Cartesian 分量。`layer_index` 和 `z_local_um` 都是长度 V 的一维数组。

返回字典的每个固定键、嵌套键、条件键和类型均在[场网格完整字段](#场网格完整字段)中逐行列出。普通 `fieldGrid` 包含 `excitation`；`excitedFieldGrid` 不返回该单平面波字典，而返回 `source_representation`，且 `theta_deg/phi_deg` 为 `None`。

`fieldPlane` 返回 `(C*V*U,)` 结构化数组，每个分量每个点一行，完整 dtype 见[逐点场字段](#逐点场字段)。单分量时可 reshape(V,U)。

例如单层空气/有损薄膜在 `Points=(5,5)`、`Components="Ex"` 时，
`field["values"].shape == (1,5,5)`、`field["Ex"].shape == (5,5)`，并且
`field["interfaces_z_um"] == [0.0, 0.18]`。同一输入的外部通量返回
`array([0.00515638, 0.88190134])`，表示 `[R,T]`；在薄膜内部点
`(0,0,0.09)` 的返回字典形如
`{"Poynting": [0,0,0.46755146], "electric_loss": 0.13160980,
"magnetic_loss": 0.0, "loss": 0.13160980}`。这些数值采用求解器归一化场单位，
用于说明类型和数量级。

`fieldPlane` supports the same compact arguments when a structured row array
is more convenient:

```python
rows = sim.fieldPlane(16.9, "Hy", Points=(1, 501))
```

It returns the following fields:

Field structured-array fields:

| Field | Meaning |
| --- | --- |
| `lambda_um`, `pol`, `theta_deg`, `phi_deg` | solve state. |
| `plane`, `component` | Requested plane and component. |
| `iu`, `iv` | Grid indices. |
| `layer_index` | `-1` in the superstrate, `0..n-1` in finite layers, `n` in the substrate. |
| `x_um`, `y_um`, `z_um` | Global coordinates. |
| `z_local_um` | Local depth in the containing region. |
| `value_re`, `value_im` | Complex component value. |
| `magnitude` | Absolute value of the returned component. |

Use the compact form and override only the defaults that are meaningful for the
particular figure or analysis.

## Physical order amplitudes and local power

These methods follow S4's naming and layer/offset conventions. They use the
exact complex `sAmplitude,pAmplitude` from `setExcitationPlanewave`; they do
not reduce an arbitrary coherent pair to a polarization label. Named spectrum
scans use polarization labels; field grids preserve the configured excitation
when `Polarization` is omitted.

```python
sim.setWavelength(0.83)
sim.setExcitationPlanewave(Angles=(21,37), sAmplitude=0.7+0.2j, pAmplitude=0.3-0.1j)
orders = sim.diffractionAmplitudes()
forward, backward = sim.powerFlux(Layer="film", zOffset=0.15)
flux_orders = sim.powerFluxByOrder(Layer="film", zOffset=0.15)
point = sim.powerDensity(Position=(0.12, -0.08, 0.15))
grid = sim.powerDensityGrid(Plane="xz", Bounds=((-0.6,0.6),(0.01,0.29)),
                               Points=(81,41), fixed_um=0)
layers = sim.layerAbsorption(Quadrature=(16,16,24))
```

这些接口的输入和返回类型如下：

| 接口 | 输入 | 返回类型与形状 |
| --- | --- | --- |
| `diffractionAmplitudes(Wavelength=None)` | 无额外数组；使用当前复 s/p、端口和入射级次。 | `list[dict]`，每个保留级次和每一侧一项；`order` 为 `(m,n)`，`k/E/H/Jones` 为复向量，`efficiency` 为实标量。 |
| `powerFlux(Layer=None, zOffset=0)` | `Layer` 为名称、非负整数索引或 `Superstrate/Substrate`；`zOffset` 为层内 `um`。 | `float64[2]`；外部为 `[R,T]`，层内为 `[forward,backward]`。 |
| `powerFluxByOrder(Layer,zOffset)` | 必须指定有限层和层内位置。 | `dict`：`orders` 长度 `N` 的 `(m,n)` 列表，`forward/backward` 长度 `N` 的浮点列表，`net/incident` 浮点标量。 |
| `powerDensity(Position)` | `Position` 为 `(x,y,z)` 三个有限实数 `um`；z 从有限层顶部起算。 | `dict`：`Poynting` 为长度 3 的 `list[float]`，`electric_loss/magnetic_loss/loss` 为标量。 |
| `powerDensityGrid` | 与 `fieldGrid` 相同的 `Plane/Bounds/Points/fixed_um`。 | `Poynting.shape == (V,U,3)`，各损耗数组 shape `(V,U)`，另有 `u_um/v_um/plane/fixed_um`。 |
| `layerAbsorption` | `Quadrature=(gx,gy,gz)`，每项整数 `1..256`；可选 `Subdivisions` 和 `ReturnDensity`。 | `list[dict]`，一层一项；`top_flux-bottom_flux == absorbed`，`loss_density`（若请求）为 `(nz,ny,nx)`。 |

`powerDensity` 和 `layerAbsorption` 使用求解器归一化单位：`Poynting` 是
`Re(E×H*)/2`，损耗是每微米体积损耗；若 E 使用 SI 的 V/m，按本节开头的
`Z0` 换算规则才能得到 W/m² 或 W/m³。负的 `integration_residual` 或接近零的
负损耗通常是有限阶 Fourier/求积舍入误差，不能直接截断为零后再判断收敛。

每个 `layerAbsorption` 字典的完整键为：`Layer`、`top_flux`、`bottom_flux`、
`absorbed`、`fraction`、`volume_integral`、`source_work`、`integration_residual`、
`z_um`、`quadrature_error`、`quadrature_refinements`、`quadrature_converged`、
`lateral_outgoing`、`by_material`、`z_weights_um`、`loss_by_z`、`x_um`、`y_um`、
`x_weights_um`、`y_weights_um`、`loss_by_zx`、`loss_by_zy`、`loss_density`。
其中 `by_material` 是材料名到完整四键 `electric`、`magnetic`、`volume_integral`、
`fraction` 的字典；`loss_density` 未请求时为 `None`，请求时为
`float64[nz,ny,nx]`。

各字段的确切 Python 类型为：`Layer: str`；`top_flux`、`bottom_flux`、`absorbed`、
`fraction`、`volume_integral`、`source_work`、`integration_residual`、
`quadrature_error`、`lateral_outgoing: float`；`quadrature_refinements: int`、
`quadrature_converged: bool`；`z_um`、`z_weights_um`、`loss_by_z`、`x_um`、`y_um`、
`x_weights_um`、`y_weights_um: list[float]`；`loss_by_zx: float64[nz,nx]`、
`loss_by_zy: float64[nz,ny]`。`by_material: dict[str,dict]` 中每个材料字典的
`electric`、`magnetic`、`volume_integral`、`fraction` 均为 `float`。

`diffractionAmplitudes(Wavelength=None)` returns a list of dictionaries,
including evanescent orders. `order=(m,n)` and `side` (`reflection` or
`transmission`) identify each row. `k` is the complex **wavevector/k0**, not a
unit direction. `E` and `H` are the physical Cartesian complex field vectors
at the top (reflected) or bottom (transmitted) interface at x=y=0. They obey
`k x E=mu*H`, `k x H=-epsilon*E` with normalized H. `Jones=(s,p)` are physical
electric amplitudes in `s=(-ky,kx,0)/kt`, `p=s x k/sqrt(epsilon*mu)`; at normal
incidence s=(0,1,0). Thus `E=Jones[0]*s+Jones[1]*p`. These are not internal
flux-normalized amplitudes. `theta_deg` is measured from the outward normal
and `phi_deg` from +x; theta is NaN for evanescent or attenuated waves.
`propagating` requires a nonzero real kz. `efficiency` is signed outward
normal Poynting flux divided by incident flux, evaluated at the interface;
it includes interface power entering a lossy substrate. Zero incident power
gives NaN efficiency. Exterior Jones outputs currently require isotropic
scalar materials; internal dielectric layers may have full tensors.

`diffractionJones(Wavelength=None, FromBottom=False, IncidentOrder=(0,0))`
returns one row per retained reflected/transmitted order. Rows contain `order`,
`from_bottom`, `side`, `k`, `theta_deg`, `phi_deg`, and `propagating`, with two complex `2x2`
matrices: `Jones` maps physical incident electric `(s,p)` amplitudes to output
`(s,p)` amplitudes; `power_Jones` uses unit-flux channels, so squared column
magnitudes sum to the diffraction efficiency for unit TE/TM incidence. Rows also
include `E` and `H` arrays with shape `(3,2)` (Cartesian component, incident
TE/TM), `efficiency=[TE_total,TM_total]`, and `polarization_efficiency` with
shape `(2,2)` (output s/p, incident TE/TM). The convenience tuples
`efficiency_TE` and `efficiency_TM` give the output `(s,p)` efficiencies for
TE and TM input respectively (the corresponding matrix columns).
Evanescent or absorbing output ports have NaN `power_Jones`; efficiencies are
zero for lossless evanescent orders and NaN for absorbing output media. Their
physical `Jones`, `E`, and `H` remain available. Both incident polarizations share one prepared
modal stack and one S-matrix cascade. The current s/p amplitudes are ignored.

`FromBottom=True` selects substrate incidence without changing geometry or
transverse momentum. The angles still define the **zero-order momentum in the
superstrate**, as in `sParameters`; the bottom incidence angle consequently
differs if its index differs. `IncidentOrder` selects a retained propagating
order at that same Bloch momentum. Jones conversion requires isotropic exterior
media, a positive lossless incident medium, and no exact exterior Rayleigh
cutoff. Normal-incidence s is +y; p is `s x k/n` for each wave, including upward
waves. These basis and coordinate conventions must be converted before comparing
complex entries directly with another solver. C++: `solveDiffractionJones(fromBottom,
incidentOrder)` and `DiffractionJonesResult` in `results.hpp`.

`diffractionResult(Wavelength=None, IncidentOrder=(0,0))` is the Reticolo
`res2`-style convenience form. It returns the rows for both top and bottom
incidence from one prepared stack, with the same Jones matrices and direct
TE/TM order efficiencies. It has the same isotropic, lossless-port requirements
as `diffractionJones`.

`repeatedSParameters(Repetitions, Wavelength=None)` returns the same structured
S-parameter rows as `sParameters`, for the **entire finite stack repeated**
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

`powerFlux(Layer=None,zOffset=0)` returns normalized `[R,T]` for the configured
complex s/p amplitudes, incident port, and incident order when `Layer` is
omitted; nonzero offset requires a layer. With a finite layer name or index,
or `"Superstrate"` / `"Substrate"`, it returns signed cell-average
`[forward,backward]` at the local offset. Finite offsets must be within the
layer. Exterior offsets are measured from their adjacent interface. The sum
is the physical net flux along +z. Interference between the two modal groups
is allocated symmetrically; in absorbing media neither group should be
interpreted as an independent positive power. `powerFluxByOrder` returns
`orders`, `forward`, `backward`, `net`, `incident`. Inside a patterned layer
these are Fourier contributions, not independent propagating waves.
Inside conductor holes `powerFlux` integrates orthogonal waveguide modes
analytically; exact cutoff makes directional splitting undefined and raises
an error, while net layer absorption remains available. The by-order method
rejects conductor layers since aperture modes are not diffraction orders.

`powerDensity(Position,Wavelength=None)` returns `Poynting=(Px,Py,Pz)`,
`electric_loss`, `magnetic_loss`, and their sum `loss`. `powerDensityGrid`
accepts optional `Wavelength`, and keyword `Plane`, `Bounds`, `Points`,
`fixed_um` with the same geometric defaults as `fieldGrid`. Its arrays
have shape `(v,u,3)` for Poynting and `(v,u)` for loss; `u_um`, `v_um`,
`plane`, `fixed_um` identify the coordinates. Loss uses the full tensors:
`P=Re(E x H*)/2`, `q=k0*Im(E^H epsilon E + H^H mu H)/2`. Hermitian
gyrotropy does not create artificial absorption. H means Z0 times SI H.
Flux is a cell average (multiply by cell area to get cell-integrated power);
q is per micrometer. For SI E in V/m, divide flux by Z0 for W/m^2 and multiply
q by 1e6/Z0 for W/m^3. Interfaces follow the field API's layer-side convention;
sample strictly inside a material for unambiguous volume density.

`layerAbsorption(Wavelength=None, Quadrature=(10,10,16), *,
LayerQuadrature=None, Subdivisions=(1,1,1), ReturnDensity=False,
MaxRefinements=0, AbsoluteTolerance=1e-8, RelativeTolerance=1e-4)` returns one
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
lamellar, sampled-cell and aperture boundaries. Rotated rectangles, ellipses
and polygon extrema now seed conservative projected cuts; curved/oblique
interfaces still require independent quadrature refinement. Local E/H use the same selected
reconstruction as `fieldGrid`. The default Fourier synthesis can produce
different patterned-volume and surface losses at finite Fourier order;
`setFieldReconstruction("Continuous")` enables Li-consistent lamellar and
piecewise-grid 2D fields, including full tensors. Coupled 2D tensors require
a fixed overall Li sequence; circular modal bases retain the full rectangular recovery envelope.
Refine Fourier orders and quadrature
independently; the residual is never forcibly corrected. Opaque precomputed
C++ Fourier blocks cannot supply spatial material loss without geometry.
These postprocessing methods use the configured single plane wave, with
coherent s/p amplitudes, either incident port, and a retained propagating order;
coherent beam/current-source and complex-Bloch power postprocessing is not
part of this API.

`LayerQuadrature` optionally has one entry per finite layer: an `(gx,gy,gz)`
tuple or `{"Orders": (gx,gy,gz), "Subdivisions": (sx,sy,sz)}`. Missing dictionary
values inherit the global settings. Gauss orders are 1..256; subdivisions are
1..4096 and divide each geometry interval uniformly before Gauss integration.
Layer counts and values are validated before modal work. This also applies to
prepared stacks and `sourceObservables`.

`MaxRefinements` optionally doubles each layer's composite subdivisions and
compares volume, per-material electric/magnetic losses and integrated
surface/side fluxes and source work until the requested
`AbsoluteTolerance + RelativeTolerance*scale` is reached. Results expose
`quadrature_error`, `quadrature_refinements`, and `quadrature_converged`.
The surface-flux `integration_residual` is kept separate and is never used as
the refinement target.
Uniform materials still need transverse refinement when neighboring patterns
populate multiple diffraction orders. An axis is skipped only for a uniform
layer whose retained transverse wavevectors are identical and real.
The same controller applies to `layerAbsorption`, its prepared counterpart,
`excitedLayerAbsorption` and `sourceObservables`. Flux/work comparisons
prevent lossless coherent fields from passing solely because volume loss is zero.
All source slices in an original layer share the same refined transverse grid.
With `MaxRefinements=0`, no refinement is performed, the error is
NaN, and `quadrature_converged=False` denotes an unchecked result. Estimates
compare sampled grids; independently increase Fourier and geometry resolution
and inspect the material loss when the geometry is small or sharply varying.

`ReturnDensity=True` returns unaveraged `loss_density` with shape `(nz,ny,nx)`;
otherwise it is `None` and no volume array is allocated. A zero-thickness layer
returns an empty z axis. `x/y/z_weights_um` integrate lengths; the weighted sum
of the volume array divided by cell area equals `volume_integral`. The density
is sampled once and reused for all marginals and material integrals.

```python
loss = sim.layerAbsorption(
    LayerQuadrature=[{"Orders": (8,8,12), "Subdivisions": (1,1,4)}, (8,8,8)],
    ReturnDensity=True,
)
```

For prepared profile composition, let `L=len(prepared.layer_names)`. Texture
indices `0..L-1` retain their previous meaning; `L` and `L+1` denote the current
superstrate and substrate, which can also become finite layers. Optional
`SuperstrateTexture`/`SubstrateTexture` select homogeneous textures for the new
ports; omitted values retain the current ports. Patterned semi-infinite media
are outside the physical plane-wave port API and are rejected. The new object's
texture pool is its new finite layers followed by its new ports; keep the original
prepared object to reuse its entire library across different profiles.

All compositions preserve wavelength and **transverse Bloch wavevector**.
Changing the incident refractive index therefore changes the physical angle;
the angle metadata is updated for a positive propagating isotropic top port.
It does not preserve the old angle by silently rebuilding all modes. Thickness,
field and loss calls on the new object use the selected material and cached basis.

```python
# Finite texture 0 is homogeneous glass, texture 1 is a patterned film.
p = sim.prepareStack()
q = p.withProfile([1, len(p.layer_names)], [.25, .1],
                  SuperstrateTexture=0, SubstrateTexture=len(p.layer_names)+1)
```

## Material sampling without a field solve

`materialAt(Position, Wavelength=None)` samples the local constitutive
material at `(x,y,z)` in micrometers. It returns complex `(3,3)` `epsilon` and
`mu`, `material`, `layer_index`, `z_local_um`, `lambda_um`, and
`perfect_boundary` (`None`, `"PEC"`, or `"PMC"`). Finite layer indices are
zero-based, with -1 for the superstrate and the number of finite layers for
the substrate. An interface belongs to the upper finite layer, following
the field depth locator; sample away from boundaries for volume analysis.

`materialGrid(Wavelength=None, *, Plane="auto", Bounds=None, Points=None,
fixed_um=None)` uses the field API's plane and coordinate defaults. Its
`epsilon` and `mu` arrays have shape `(v,u,3,3)`. The `(v,u)` arrays
`material_id` and `layer_index` identify materials and layers; `materials`
is a `list[str]` whose index is the material ID. `perfect_boundary` is 0 for ordinary material,
1 for PEC, and 2 for PMC. In an ideal-conductor interior the material ID is
-1 and both tensors contain NaN: an ideal boundary has no finite local
epsilon/mu. Apertures return their filling material. Coordinates are
`u_um`, `v_um`, `plane`, `fixed_um`; `lambda_um` records the evaluation wavelength.

因此 `materialGrid` 的返回值是包含以下全部固定键的 `dict`：

| 字段 | Python 类型与 shape |
| --- | --- |
| `u_um`, `v_um` | `numpy.float64[U]`、`numpy.float64[V]`，分别为平面两个可变轴坐标。 |
| `plane` | `str`，`"xy"`、`"xz"` 或 `"yz"`。 |
| `fixed_um` | `float`，固定轴坐标（µm）。 |
| `epsilon`, `mu` | `numpy.complex128[V,U,3,3]`。 |
| `material_id`, `layer_index`, `perfect_boundary` | `numpy.int32[V,U]`；边界编码为普通材料 `0`、PEC `1`、PMC `2`。 |
| `materials` | `list[str]`，列表索引对应 `material_id`。 |
| `lambda_um` | `float`，实际采样波长（µm）。 |

Sampling uses the original geometry, including periodic wrapping, native
curved/rotated shapes and last-region precedence; it does not sample a Fourier
approximation. Each material object's dispersive tensors are evaluated once
per call. No Fourier matrices or eigenmodes are constructed, so evanescent
incident orders, Rayleigh cutoffs and unsupported field-reconstruction options
do not prevent geometry inspection. C++: `sampleMaterials(points)` returns
`MaterialSample` values and rejects opaque precomputed Fourier layers when
their interior is queried because they lack material geometry.

## Coherent beams and impressed currents

`excitedFieldGrid(Excitation, Wavelength=None, Components="E", *, Plane="auto",
Bounds=None, Points=None, fixed_um=None, Workers=0, SamplePoints=None)` returns the same compact
field layout as `fieldGrid`. It coherently sums complex E/H **before** computing
`E` or `H` magnitudes. The ordinary configured plane wave is not added implicitly.
`theta_deg` and `phi_deg` are `None`, since a superposition has no single angle.
The C++ counterpart is `RcwaSolver::solveExcitedFieldGrid(request, excitation)`;
definitions are in `rcwa/excitation.hpp` and implementation in `src/rcwa/excitation.cpp`.

`SamplePoints` optionally supplies explicit `(P,3)` coordinates. In that case
the grid is only a storage layout, with `values` shaped `(components,P,1)`.
Prefer `excitedFields(Excitation, Points, Wavelength=None, Workers=0)` when
only Cartesian E/H samples are needed: it returns a `(P,6)` complex array.

```python
field = sim.excitedFieldGrid(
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
transverse continuation uses the default analytic sheet in isotropic
halfspaces: `q=exp(i*pi/4)*sqrt(-i*(epsilon*mu-kx^2-ky^2))`, where q and kx/ky
are normalized by k0. In particular, a continued propagating wave may have
`Im(q)<0`; replacing it by a decaying root changes the boundary condition.
This is a specified analytic sheet, not automatic tracking across its branch
cut. Real wavevectors retain the ordinary outgoing/flux convention.
Complex source profiles retain their full analytic Gaussian/sinc transforms.

`sParametersAnalyticContinuation(Wavelength, BlochWavevector)` uses reduced
coordinates `(kx_phys*ax/(2*pi), ky_phys*ay/(2*pi))`, including the `Lattice`
specified for a uniform-only stack. It returns modal amplitude coefficients,
not power efficiencies for complex incidence. The modal normalization uses
real norms/flux magnitudes, so individual S entries in this basis must not be
assumed holomorphic; physical fields are the appropriate comparison quantity.
For example, normalized wavevector `(.17+.035j,.11-.02j)` at wavelength 1.37
and lattice `(1.2,1.1)` corresponds to
`BlochWavevector=((.17+.035j)*1.2/1.37,(.11-.02j)*1.1/1.37)`.

This is the exact vector angular-spectrum principle used by the plane-wave
superposition paths. It does **not** reproduce the scalar-waist Fresnel approximation
or automatically select special vortex/polarization presets;
those are different field definitions. Arbitrary such vector spectra can be
expressed through `Waves`.

```python
field = sim.excitedFieldGrid(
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
`exp(-i*k_parallel*r_source)/cell_area`. These are the Maxwell jump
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
Internal ideal-conductor aperture sources support tangential electric currents
in PEC holes and tangential magnetic currents in PMC holes. Their centers must
lie strictly inside an opening. Injection at a touching conductor/conductor
interface must satisfy both apertures. Normal currents, the complementary
current type, and conductor/dielectric or exterior-conductor faces are rejected.
Source power and spectral self response are available through `sourceObservables`
below; the pointwise field API still rejects source planes. PML coordinate maps
and plasmon/asymptotic decomposition are not provided by this API.
In patterned media this API follows `setFieldReconstruction`, consistently
with `fieldGrid`. The default Fourier fields can differ from local
D/epsilon postprocessing at finite truncation; Continuous enables that
reconstruction for supported lamellar and 2D piecewise-grid media.

## Arbitrary internal currents and source observables

Every source dictionary also accepts either:

- `FourierTransform`: a callable receiving a complex `(N,2)` array of transverse
  spatial frequencies in **cycles/µm**, including the Bloch shift. It returns a
  length-N complex array: the normalized centered profile transform. It replaces
  `Profile/Widths` and multiplies `Electric/Magnetic`. The callback is invoked once
  per retained basis, with the GIL held; native solving runs without the GIL.
- `Orders` and `Coefficients`: retained `(m,n)` pairs and matching complex `(K,6)`
  integrated Fourier currents ordered `[Jx,Jy,Jz,Mx,My,Mz]`. Unlisted orders are
  zero; duplicates/out-of-basis orders are rejected. This replaces the complete
  profile and current amplitudes, so omit `Electric/Magnetic/Profile/Widths`.

Both routes retain `Position`: transverse position multiplies the centered
transform by `exp(-i*q·position)`, and z selects the source plane. Both divide
integrated coefficients by cell area exactly once. Transforms, coefficients,
positions and currents must be finite. Normal Fourier currents obey the same
explicit `Host` requirement as the built-in source profiles. Distributed currents
remain sheets at specified z; arbitrary z distributions can be discretized as
multiple sheets with their z quadrature weights included in the currents.

```python
sources = [{"Position": (0,0,.3), "Electric": (1,0,0),
            "FourierTransform": lambda q: np.exp(-np.pi**2*(.4**2*q[:,0]**2 + .7**2*q[:,1]**2))}]
obs = sim.sourceObservables(sources, Wavelength=1.37,
    Quadrature=(8,8,12), ReturnDensity=True, ReferenceSelf=True)
```

`sourceObservables(Sources, Wavelength=None, *, SourceBloch=(0,0),
Quadrature=(10,10,16), LayerQuadrature=None, Subdivisions=(1,1,1),
ReturnDensity=False, ReferenceSelf=False, SourceBlochPoints=(0,0),
MaxRefinements=0, AbsoluteTolerance=1e-8, RelativeTolerance=1e-4)` computes
coherent source-only response and power. `SourceBloch` is real: complex Bloch
fields do not have the same cell-orthogonal power normalization.

该接口返回普通字典的完整固定键为 `response`、`source_power`、`supplied_power`、
`top_outgoing`、`bottom_outgoing`、`absorbed`、`balance_residual`、
`radiative_efficiency`、`absorbed_fraction`、`reference_self_response`、
`scattered_self_response`、`emission_enhancement`、`self_term`、
`source_representation`、`density_representation`、`layers`。其中 `response` 是
`complex128[M,M]`；`source_power`、`reference_self_response`、`scattered_self_response`
和 `emission_enhancement` 是 Python `list`（元素分别为 `float`、`complex`、
`complex`、`float`）。`source_power` 长度恒为 `M`；后三项在 `ReferenceSelf=True`
时长度为 `M`，在 `ReferenceSelf=False` 时均为空列表 `[]`。其余功率字段为 `float`；
`layers` 是与 `layerAbsorption` 完全相同字段集合的列表。

| Result | Meaning |
|---|---|
| `response[i,j]` | Work-conjugate response at source i due to source j; includes the current amplitudes supplied in both source dictionaries. Multiple columns share one stack factorization. |
| `source_power[i]` | `-0.5*real(sum(response[i,:]))`; includes coherent cross-source work, which can be negative for an individual driven source. |
| `supplied_power` | Sum of source powers. |
| `top_outgoing`, `bottom_outgoing` | Signed net outward power through the two exterior interfaces, integrated over cell area. In lossy exterior media this is interface power, not far-field radiated power. |
| `absorbed`, `balance_residual` | Finite-layer flux absorption and `supplied_power-top_outgoing-bottom_outgoing-absorbed`; neither is forced to close numerically. |
| `radiative_efficiency`, `absorbed_fraction` | Outgoing-interface power and absorbed power divided by positive supplied power; otherwise NaN. The first is a radiation efficiency only for appropriate lossless exterior ports. |
| `layers` | Original finite layers, with the same quadrature/marginals/optional density as `layerAbsorption`. Internal source splits are merged. `absorbed=top_flux-bottom_flux+source_work`; fractions normalize by total supplied power. |
| `reference_self_response`, `scattered_self_response` | With `ReferenceSelf=True`, a homogeneous Host reference at the **same Fourier truncation and Bloch sampling**, and `response[i,i]-reference[i]`. Explicit Host is required at interfaces/in patterned layers. |
| `emission_enhancement` | Diagonal supplied power relative to the corresponding homogeneous reference when reference power is positive; excludes coherent cross-source terms. |

The self term is explicitly `SymmetricFourierTrace`: the average of the two
one-sided tangential Fourier traces, paired with the Maxwell interface jump.
For tangential currents this is `integral(conj(J)·E+conj(M)·H)`; normal currents
use the work-conjugate distributional jump including host tensor coupling.
This avoids arbitrary finite offsets. A point source's total reactive self field
can diverge with harmonic order, especially in absorbing hosts; it is **not** an
analytic removal of the coincident continuum singularity. Reference subtraction
provides the scattered self response; finite profiles and both Fourier/geometry
convergence remain essential. `emission_enhancement` is a reference-normalized
classical current observable, not an automatically normalized quantum lifetime.

Global source powers are cell-integrated; the layer dictionaries retain the
existing cell-averaged convention. multiply layer fluxes, `source_work` and volume
integrals by cell area before comparing with global powers. Loss-density arrays
retain the existing local units. This distinction matters for non-unit cells.

`SourceBlochPoints=(Nx,Ny)` uses first-zone midpoint quadrature for an isolated
source distribution. Integrated powers average **powers**, as required by Bloch
Parseval; self responses average complex responses. Returned density is the
lattice sum of isolated-source density folded into a cell, not the local density
of the coherent isolated field in one selected cell. Metadata identifies
`BrillouinZoneQuadrature` and `LatticeSummedIsolated`. Use `excitedFieldGrid`
for that coherent spatial field. Both Bloch quadrature and harmonics must converge.
With `MaxRefinements>0`, all Bloch samples use a common spatial grid at each
refinement; powers and loss densities are averaged before checking convergence.
This refines spatial integration only, leaving the Bloch grid fixed. A single
Bloch solve reuses its modal stack and source amplitudes during refinement;
multiple Bloch samples are traversed again at each level to bound modal storage.
Internal conductor sources and exact exterior Rayleigh cutoff retain the existing
explicit restrictions. The older `srcResponse` keeps its offset spatial receiver
quadrature; arbitrary Fourier profiles use `sourceObservables` instead.

## 相干光束与源的功率

以下接口使用与 `excitedFields/excitedFieldGrid` 相同的 `Excitation` 字典，
可以混合 `Waves`、`Beams`、`FourierFields` 和 `Sources`；也支持已有的 `SourceBloch/SourceBlochPoints`。
先相干累加全部复 E/H，再计算 Poynting 和完整 ε/μ 的电、磁耗散，保留不同角谱分量间的干涉项。

```python
excitation = dict(
    Beams=[dict(Profile='Gaussian', Widths=(.8, .8), Center=(0, 0, -.2),
                Electric=(1, 0), NA=.7, Quadrature=(4, 12))],
)
power = sim.excitedPowerDensity(excitation, [(0, 0, .1), (.2, 0, .1)], Wavelength=.83)
layers = sim.excitedLayerAbsorption(
    excitation, Wavelength=.83, Quadrature=(10, 10, 16), ReturnDensity=True)
for layer in layers:
    print(layer['Layer'], layer['volume_integral'], layer['integration_residual'])
```

`excitedPowerDensity(Excitation, Points, Wavelength=None)` 接收非空 `(P,3)` 物理坐标，
返回 `Poynting`（`P×3`）及 `electric_loss/magnetic_loss/loss`（各 `P` 个值）。
源面上的点仍明确拒绝；须指定面上方或下方的距离。可在前后半空间及有限层内取点。

`excitedLayerAbsorption(Excitation, Wavelength=None, *, Quadrature=(10,10,16),
LayerQuadrature=None, Subdivisions=(1,1,1), ReturnDensity=False, MaxRefinements=0,
AbsoluteTolerance=1e-8, RelativeTolerance=1e-4)` 返回与普通层吸收相同的列表、
材料分解、积分节点、边缘分布及可选 `loss_density[z,y,x]`。每层计算范围为中央单元
`x∈[-Px/2,Px/2]、y∈[-Py/2,Py/2]`，所有积分功率除以单元面积，单位约定同普通层吸收。
原层顺序保留，内部源产生的临时切片自动合并。
`MaxRefinements>0` 复用普通吸收接口的求积控制与诊断字段，但收敛判断还检查
上下表面通量、侧面通量和源做功。每个原层的全部源切片一起加密，确保密度数组
与 x/y 轴一致。不同角谱分量先相干合成 E/H，再计算功率和判断空间求积收敛；
角谱、谐波、几何精度仍需独立检查。每轮重新流式遍历激励，额外计算成本随加密轮数增长。

该接口返回的每层字典字段与 `layerAbsorption` 完全相同，类型和 shape 也完全一致：
`Layer: str`、所有通量/损耗/误差为 `float`，求积诊断为 `int`/`bool`，节点和一维边缘
分布为 `list[float]`，`loss_by_zx: float64[nz,nx]`、`loss_by_zy: float64[nz,ny]`，
`loss_density` 在 `ReturnDensity=False` 时为 `None`、否则为 `float64[nz,ny,nx]`。
相干源接口中 `fraction` 以及材料项的 `fraction` 按约定为 `NaN`；`source_work` 与
`lateral_outgoing` 仍然保留并参与 `absorbed` 的定义。

| 字段 | 有限单元的定义 |
|---|---|
| `top_flux/bottom_flux` | 该层上、下表面内侧的有符号 z 向平均 Poynting。 |
| `lateral_outgoing` | 四个侧面的净向外功率除以单元面积；净流入时可为负。普通周期平面波接口此项为零。 |
| `source_work` | 严格位于原层内部的源面通量跳变；来自总相干场，包含源与外部照明的干涉。 |
| `absorbed` | `top_flux-bottom_flux-lateral_outgoing+source_work`。 |
| `volume_integral` | 独立积分的电/磁材料耗散，未强行修正为通量结果。 |
| `integration_residual` | `volume_integral-absorbed`，供谐波、几何、角谱和积分精度联合收敛检查。 |
| `fraction`、材料 `fraction` | 此接口均为 NaN；不将有限窗口中的一般相干功率擅自归一化为单通道吸收率。 |

恰在原层交界面上的源不计入任一层的 `source_work`，各层使用各自内侧通量；
需要全局源做功、独立电流—场响应或发射效率时，使用 `sourceObservables` 的明确源定义。
`SourceBlochPoints` 下本接口计算**中央单元内相干合成的孤立源近似场**，
不是 `sourceObservables` 的全晶格求和（Parseval）密度或全空间总功率。
有限复 Bloch 也可计算本地功率；横向增长/衰减通过侧面通量体现，不套用实 Bloch 周期正交性。

场与功率共用角谱/源注入实现。逐个消费 Bloch 求解，模态存储不随角谱点数同时增长；
相干场缓冲随全部积分点数增长，即使 `ReturnDensity=False` 也需要该缓冲。
沿用已有材料和场恢复限制：二维非对角 Continuous 的固定顺序要求、孔道内部源仅限
PEC 切向电流/PMC 切向磁流且中心须严格在开口内、
精确外部 Rayleigh 截止等不因新增功率接口而被放宽。
C++ 对应 `solveExcitedPowerDensity(points, excitation)` 和
`solveExcitedLayerAbsorption(excitation, options)`。

## 任意采样场、Fourier 入射与源反馈

从 `sRCWA.analysis` 导入；`P` 为点数，`C` 为分量数，`M` 为模态/源数，`N` 为谐波数。

| 签名 | 输入/返回约定 |
| --- | --- |
| `projModes(samples, basis, *, weights=None, rcond=None)` | 输入 `(P,C)` 与 `(P,C,M)`；返回字典，`coefficients` 为 `(M,)`，另有 `relative_residual/rank/condition`。`rcond` 控制 SVD 秩截断，`None` 用后端默认阈值。 |
| `projField(points, electric, orders, *, period, bloch=(0,0), weights=None, method="least_squares", reference_z=0, from_bottom=False)` | 输入 `(P,2)` 坐标、`(P,2)` 切向电场、`(N,2)` 整数阶次；返回 `(N,2)` 系数及可直接调用的激励字典。 |
| `overlap(first, second, weights, normal=(0,0,1), reciprocity=False)` | 两组 `(P,6)` 场与 `(P,)` 权重，返回复数重叠积分。 |
| `srcResponse(simulation, sources, *, wavelength, plane_offset, quadrature=16, bloch=(0,0), bloch_points=(0,0), workers=1)` | `simulation` 必须是 `sRCWA.new()` 返回的原生仿真对象；返回 `(M,M)` 复响应矩阵；`plane_offset` 必填且为正。Bloch 参数遵循电磁流激励约定。各源仍按独立场解计算，但每次解在 C++ 内完成。 |
| `feedback(response, susceptibility, drive)` | 输入两个 `(M,M)` 矩阵及 `(M,)` 向量，返回反馈结果字典。 |

这些 Python 分析函数的返回字段是固定的：

| 函数 | 完整返回字段（类型/形状） |
| --- | --- |
| `projModes` | `dict`：`coefficients: complex128[M]`、`relative_residual: float`、`rank: int`、`condition: float`。 |
| `projField` | `dict`：`coefficients: complex128[N,2]`、`relative_residual: float`、`rank: int`、`condition: float`、`excitation: dict`。`excitation` 完整键为 `FourierFields`，其每项含 `Orders: list[(m,n)]`、`Electric: list[(Ex,Ey)]`、`BlochReduced: [complex,complex]`、`ReferenceZ: float`、`FromBottom: bool`。 |
| `overlap` | Python `complex` 标量；不会返回额外诊断字段。 |
| `srcResponse` | `numpy.complex128[M,M]`；行是接收源、列是驱动源，复数响应包含全部源电/磁流归一化。 |
| `feedback` | `dict`：`amplitudes: complex128[M]`、`field: complex128[M]`、`relative_residual: float`、`supplied_power: float`、`condition: float`。 |

`projModes` 的 `basis` 形状 `(P,C,M)` 会被按点/分量展开；`projField` 的 `orders`
形状为 `(N,2)`，输出 `coefficients[n,0/1]` 分别是该级次的 `Ex/Ey` 复振幅。
所有数组都是后端独立副本；`rank` 是 SVD 截断后的数值秩，`condition` 是相应最小/最大
奇异值比的倒数诊断，不能当作物理场误差上界。

投影权重为每个采样点的有限正实数权重，缺省最小二乘权重为等权。
`projModes` 报告秩亏，`projField` 的最小二乘路径在不能分辨全部请求谐波时抛出异常。

```python
from sRCWA.analysis import projField

xy = np.array([[-.3, -.2], [.2, -.2], [-.3, .25], [.2, .25]])
electric = np.tile([0, 1], (len(xy), 1))  # Ex/Ey
projection = projField(
    xy, electric, [[0, 0]], period=(1, 1), reference_z=0,
)
points = np.c_[xy, np.full(len(xy), .05)]
fields = sim.excitedFields(projection["excitation"], points, Wavelength=.83)
assert fields.shape == (len(xy), 6)
```

`excitedFields(Excitation, Points, Wavelength=None, Workers=0)` 的 Points 是 `(P,3)`
任意坐标，结果为复场 `(P,6)`，列依次 Ex/Ey/Ez/Hx/Hy/Hz。`excitedFieldGrid` 仍可用于规则网格。
新增激励字典形式为 `FourierFields=[dict(Orders=..., Electric=..., BlochReduced=(0,0),
ReferenceZ=0, FromBottom=False)]`：Electric 是每个保留谐波的 `(Ex,Ey)` 复振幅。
所有这些谐波在同一个 Bloch 求解中相干注入；参考面相位被显式传播到外部接口。

投影默认 `method='least_squares'`，支持非均匀采样；`method='quadrature'` 要求
`weights` 是覆盖完整单胞、总和等于面积的积分权重。输入包含 Bloch 相位。
返回字典包含 `coefficients`、`relative_residual`、`rank`、`condition`，
以及可直接送入求解器的 `excitation`。
这种切向 E 入射假定给定传播方向；对上下行混合采样场，应给出 E/H 模态基并用
`projModes` 分解。
`overlap(first, second, weights, normal=(0,0,1), reciprocity=False)` 提供 Hermitian
功率 overlap；`reciprocity=True` 使用无共轭 Lorentz 配对。

```python
from sRCWA.analysis import srcResponse, feedback

uniform = sRCWA.new(Lattice=(1, 1), Orders=(0, 0))
uniform.setMaterial('air', 1)
uniform.addLayer('air', 1, 'air')
sources = [dict(Position=[0, 0, z], Electric=[1, 0, 0],
                Profile='Gaussian', Widths=[.2, .3]) for z in (.3, .7)]
g = srcResponse(uniform, sources, wavelength=1.37,
                           plane_offset=1e-7, quadrature=8)
response = feedback(g, .1*np.eye(2), [1, 0])
```

每个源字典是一条固定电/磁流基，接收端按该源的 Point/Gaussian/Rectangle 归一化分布积分。
`Gij = integral(conj(Ji) Ej + conj(Mi) Hj)`；源面值取 z±plane_offset 平均。
`feedback` 解 `(I-chi G)a=drive`，返回 amplitudes、field、相对残差、条件数和
`supplied_power=-0.5*Re(aᴴGa)`，单位沿用后端。
必须分别检查 plane_offset、谐波与积分阶数收敛；点源自项不代表无限阶正则化 LDOS。
当前每个源单独求解，未宣称多个源共享一次全部界面分解；Python 不再参与每个采样点的场回调。

## Continuous interface fields

```python
sim.setFieldReconstruction("Continuous")
sim.setWavelength(.83)
field = sim.fieldGrid(.83, ["Ex", "Ey", "Ez"])
absorption = sim.layerAbsorption(Quadrature=(40, 1, 20))
sim.setFieldReconstruction("Fourier")  # Default: direct Fourier synthesis.
```

C++: `solver.setFieldReconstruction(rcwa::FieldReconstruction::Continuous)`.

`Continuous` reconstructs normal D/B using the solver's Li inverse-rule
operators, then solves the local constitutive relation. Field grids/planes,
`excitedFieldGrid`, `ModeSolution.fields`, power density and volume
absorption share this reconstruction. Mode snapshots retain the setting at
creation. Scattering amplitudes and modal flux definitions are unchanged.

The supported geometry includes x/y lamellar rectangles, C++ `GratingLayer`,
2D piecewise material grids and `PeriodicLayer2D` samples. Lamellar geometry
supports full complex epsilon/mu tensors, including transverse-longitudinal
coupling. Both material tensors must vary along the same single axis. Recovery is
`E_n = (D_n - sum(epsilon[n,t]*E_t, t != n))/epsilon[n,n]`, and likewise for H/B.
The local z-downward, `exp(-i*omega*t)` convention is used throughout; no tensor
entry or magnetic component receives an extra coordinate sign change.
Single-component requests also reconstruct the coupled tangential components.

Genuinely 2D geometry also supports full complex epsilon/mu tensors.
The existing frontend is unchanged; after defining the tensor materials and geometry:

```python
sim.setFieldReconstruction("Continuous")
sim.setFourierConvergenceOptions(LiOrder="YThenX")  # or "XThenY"
loss = sim.layerAbsorption(Wavelength=.83, Quadrature=(12, 12, 16))
print(loss[0]["volume_integral"], loss[0]["integration_residual"])
```

Scalar/diagonal tensors retain the existing strip recovery. Coupled tensors
use the modal `YThenX` or `XThenY` sequence: synthesize the outer mixed field
`(D_outer, E_inner, E_z)`, undo its local strip transform, then recover
`E_inner = (D_inner - epsilon[inner,outer]*E_outer - epsilon[inner,z]*E_z)/epsilon[inner,inner]`.
H/B uses the same construction with mu. All cross terms remain present, and
single-component requests also compute the coupled components they depend on.
This path uses a full rectangular recovery envelope, including asymmetric ranges.
With a circular modal basis, the retained electric/magnetic coefficients are
zero-extended, while the outer D/B coefficients are generated from the full
Li operator before projection. All generated coefficients survive inner recovery
and spatial synthesis. The eigensolve and scattering matrices keep their original
retained basis. Recovery uses additional matrices and buffers proportional to
the enclosing rectangle; its memory is not covered by the scattering-workspace budget.
Python `new(Orders=...)` defaults to rectangular ranges; select circular truncation
with `setHarmonicOrders(..., Truncation="Circular")`.
`Auto` and per-component orders still require diagonal materials.

Each strip uses the same Li factorization and exact-cell
or midpoint Fourier weights as its modal material representation. Curved and
rotated shapes use their retained grid approximation; refine that grid separately
from Fourier order. Conical incidence and magnetic materials are supported.
Uniform layers and ideal-conductor aperture fields retain their analytic paths.
Normal material entries must be nonzero.

Continuous mode rejects opaque precomputed Fourier blocks without material
geometry and smoothed/nondefault Fourier formulations.
Precomputed blocks with retained compatible geometry are supported; analytic
lamellar precomputation retains its exact material intervals. Applicability
is determined from geometry, **not** retained harmonic directions. The Python
facade retains material geometry when Continuous is selected.

Exact boundary points follow the geometry membership convention; use limits
from either side to test continuity. For coupled 2D recovery, the inner-axis
normal D/B and tangential E/H traces are continuous at finite rectangular order;
the outer-axis traces and local Maxwell residuals still require harmonic
convergence. Agreement of integrated absorption and flux is not a proof that
local hotspots or resonant peaks have converged. Refine geometry and quadrature
independently as well, especially for sampled or curved interfaces.

## 前端调用返回值逐项表

数组写为 `dtype[shape]`，均指 NumPy ndarray；列表明确写 `list`。N 为谐波数，L 为有限层数，P 为任意采样点数，C 为请求的场分量数量，U/V 为网格轴长，M 为源数或拟合模态数。点号表示嵌套字典路径，`[]` 表示列表中的每项。

| 调用 | 返回类型 / shape | 完整字段表 / 含义 |
| --- | --- | --- |
| `Simulation.fieldGrid(...)` | `dict` | [场网格完整字段](#场网格完整字段)，含 excitation 和结构元数据 |
| `Simulation.excitedFieldGrid(...)` | `dict` | 场网格字段，替换角度为 None；无 excitation，新增 source_representation |
| `Simulation.fieldPlane(...)` | 结构化 `ndarray[C*V*U]` | [逐点场字段](#逐点场字段) |
| `Simulation.excitedFields(...)` | `complex128[P,6]` | 列 Ex,Ey,Ez,Hx,Hy,Hz；无字典字段 |
| `Simulation.diffractionAmplitudes(...)` | `list[dict]`，2N 项 | [物理振幅字段](#物理振幅字段) |
| `Simulation.diffractionJones(...)` | `list[dict]`，2N 项 | [衍射 Jones 字段](#衍射-jones-字段) |
| `Simulation.diffractionResult(...)` | `list[dict]`，4N 项 | 衍射 Jones 字段，两侧入射分别返回反射/透射级次 |
| `Simulation.powerFlux(...)` | `float64[2]` | 无 Layer 为 R,T；指定层为 forward,backward |
| `Simulation.powerFluxByOrder(...)` | `dict` | [逐阶通量字段](#逐阶通量字段) |
| `Simulation.powerDensity(...)` | `dict` | [单点功率密度字段](#单点功率密度字段) |
| `Simulation.powerDensityGrid(...)` | `dict` | [功率网格字段](#功率网格字段) |
| `Simulation.excitedPowerDensity(...)` | `dict` | [相干点功率字段](#相干点功率字段) |
| `Simulation.layerAbsorption(...)` | `list[dict]`，L 项 | [层吸收完整字段](#层吸收完整字段) |
| `Simulation.excitedLayerAbsorption(...)` | `list[dict]`，L 项 | 层吸收完整字段；fraction 为 NaN |
| `Simulation.materialAt(...)` | `dict` | [单点材料字段](#单点材料字段) |
| `Simulation.materialGrid(...)` | `dict` | [材料网格完整字段](#材料网格完整字段) |
| `Simulation.sourceObservables(...)` | `dict` | [源观测完整字段](#源观测完整字段) |
| `projModes(...)` | `dict` | [模态投影字段](#模态投影字段) |
| `projField(...)` | `dict` | [场投影字段](#场投影字段) |
| `overlap(...)` | `complex` | 重叠积分；无字段 |
| `srcResponse(...)` | `complex128[M,M]` | 行接收源，列驱动源；无字段 |
| `feedback(...)` | `dict` | [源反馈字段](#源反馈字段) |

### 场网格完整字段

表中已列出固定、条件和动态字段。excitedFieldGrid 不返回 excitation；普通 fieldGrid 不返回 source_representation。显式 SamplePoints 时 U=1、V=P，坐标数组仅作存储布局，物理点请保留输入。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `values` | `complex128[C,V,U]` | 分量、v、u 顺序 |
| `u_um` | `float64[U]` | u 轴 µm |
| `v_um` | `float64[V]` | v 轴 µm |
| `layer_index` | `int32[V]` | 每个 v 行所属层；不是 V×U 数组 |
| `z_local_um` | `float64[V]` | 每个 v 行的层内 z |
| `components` | `tuple[str,...]` | C 个分量名；E/H 各代表一个模长分量 |
| `u_axis` | `str` | 物理坐标轴名 x/y/z |
| `v_axis` | `str` | 物理坐标轴名 x/y/z |
| `fixed_axis` | `str` | 物理坐标轴名 x/y/z |
| `fixed_um` | `float` | 固定轴坐标 |
| `plane` | `str` | xy/xz/yz |
| `wavelength_um` | `float` | 波长 µm |
| `polarization` | `str` | 偏振标签或 Coherent |
| `theta_deg` | `float 或 None` | 普通接口为角度，相干接口为 None |
| `phi_deg` | `float 或 None` | 普通接口为角度，相干接口为 None |
| `harmonics` | `int` | 谐波数 |
| `{u_axis}_um` | `float64[U]` | 与 u_um 共享数组 |
| `{v_axis}_um` | `float64[V]` | 与 v_um 共享数组 |
| `{fixed_axis}_um` | `float` | 固定坐标 |
| `{component}` | `complex128[V,U]` | 每个请求分量 Ex/Ey/Ez/Hx/Hy/Hz/E/H 的动态键 |
| `magnitude` | `float64[V,U]` | 仅单分量请求存在 |
| `layer_names` | `tuple[str,...]` | L 个有限层名称 |
| `layer_thickness_um` | `float64[L]` | 层厚 |
| `interfaces_z_um` | `float64[L+1]` | 层界面 |
| `stack_bounds_z_um` | `tuple[float,float]` | 有限栈 z 范围 |
| `excitation` | `dict` | 普通平面波接口存在 |
| `excitation.sAmplitude` | `complex` | s 振幅 |
| `excitation.pAmplitude` | `complex` | p 振幅 |
| `excitation.FromBottom` | `bool` | 底部入射 |
| `excitation.Order` | `tuple[int,int]` | 入射阶次 |
| `source_representation` | `str` | 仅 excitedFieldGrid：None/BlochPeriodic/BrillouinZoneQuadrature（均为字符串） |

### 逐点场字段

每行一个分量的一个采样点。多分量请求不能直接 reshape(V,U)。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长 |
| `pol` | `U4` | 偏振标签 |
| `theta_deg` | `float64` | 角度 |
| `phi_deg` | `float64` | 角度 |
| `plane` | `U2` | xy/xz/yz |
| `component` | `U4` | 分量 |
| `iu` | `int32` | 网格索引 / 层索引 |
| `iv` | `int32` | 网格索引 / 层索引 |
| `layer_index` | `int32` | 网格索引 / 层索引 |
| `x_um` | `float64` | 物理/层内坐标 |
| `y_um` | `float64` | 物理/层内坐标 |
| `z_um` | `float64` | 物理/层内坐标 |
| `z_local_um` | `float64` | 物理/层内坐标 |
| `value_re` | `float64` | 复场实部 / 虚部 / 模长 |
| `value_im` | `float64` | 复场实部 / 虚部 / 模长 |
| `magnitude` | `float64` | 复场实部 / 虚部 / 模长 |

### 物理振幅字段

返回列表的每项是下表完整字典。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `order` | `tuple[int,int]` | (m,n) |
| `side` | `str` | reflection/transmission |
| `k` | `list[complex]` | 长度 3；波矢/k0、电场、阻抗归一化磁场 |
| `E` | `list[complex]` | 长度 3；波矢/k0、电场、阻抗归一化磁场 |
| `H` | `list[complex]` | 长度 3；波矢/k0、电场、阻抗归一化磁场 |
| `Jones` | `list[complex]` | 长度 2；物理 s,p 电振幅 |
| `propagating` | `bool` | 传播标志 |
| `theta_deg` | `float` | 方向角 deg |
| `phi_deg` | `float` | 方向角 deg |
| `efficiency` | `float` | 有符号外向功率/入射功率 |

### 衍射 Jones 字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `order` | `tuple[int,int]` | (m,n) |
| `from_bottom` | `bool` | 入射端口 |
| `port` | `str` | 出射端口 top/bottom |
| `side` | `str` | reflection/transmission |
| `k` | `list[complex]` | 3 个归一化波矢分量 |
| `Jones` | `complex128[2,2]` | 物理 Jones；行输出 s/p，列输入 TE/TM |
| `power_Jones` | `complex128[2,2]` | 功率归一化 Jones |
| `E` | `complex128[3,2]` | 行 x/y/z、列 TE/TM |
| `H` | `complex128[3,2]` | 行 x/y/z、列 TE/TM |
| `efficiency` | `list[float]` | 长度 2，各入射偏振的总效率 |
| `polarization_efficiency` | `float64[2,2]` | 输出偏振分解效率 |
| `efficiency_TE` | `tuple[float,float]` | TE 入射的两输出偏振效率 |
| `efficiency_TM` | `tuple[float,float]` | TM 入射的两输出偏振效率 |
| `propagating` | `bool` | 传播标志 |
| `theta_deg` | `float` | 角度 deg |
| `phi_deg` | `float` | 角度 deg |

### 逐阶通量字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `orders` | `list[tuple[int,int]]` | N 个谐波 |
| `forward` | `list[float]` | N 个向下通量贡献 |
| `backward` | `list[float]` | N 个向上有符号贡献 |
| `net` | `float` | 总净通量 |
| `incident` | `float` | 参考入射通量 |

### 单点功率密度字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `Poynting` | `list[float]` | 长度 3，Px/Py/Pz |
| `electric_loss` | `float` | 电损耗 / 磁损耗 / 两者之和 |
| `magnetic_loss` | `float` | 电损耗 / 磁损耗 / 两者之和 |
| `loss` | `float` | 电损耗 / 磁损耗 / 两者之和 |

### 功率网格字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `u_um` | `float64[U]` | u 坐标 |
| `v_um` | `float64[V]` | v 坐标 |
| `plane` | `str` | xy/xz/yz |
| `fixed_um` | `float` | 固定坐标 |
| `Poynting` | `float64[V,U,3]` | Px/Py/Pz |
| `electric_loss` | `float64[V,U]` | 电 / 磁 / 总损耗 |
| `magnetic_loss` | `float64[V,U]` | 电 / 磁 / 总损耗 |
| `loss` | `float64[V,U]` | 电 / 磁 / 总损耗 |

### 相干点功率字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `Poynting` | `float64[P,3]` | Px/Py/Pz |
| `electric_loss` | `float64[P]` | 电 / 磁 / 总损耗 |
| `magnetic_loss` | `float64[P]` | 电 / 磁 / 总损耗 |
| `loss` | `float64[P]` | 电 / 磁 / 总损耗 |

### 层吸收完整字段

layerAbsorption、excitedLayerAbsorption、PreparedStack.layerAbsorption 及 sourceObservables.layers 均使用此逐层结构。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `Layer` | `str` | 层名 |
| `top_flux` | `float` | 上/下通量、吸收、比例、体积分、源做功及积分残差 |
| `bottom_flux` | `float` | 上/下通量、吸收、比例、体积分、源做功及积分残差 |
| `absorbed` | `float` | 上/下通量、吸收、比例、体积分、源做功及积分残差 |
| `fraction` | `float` | 上/下通量、吸收、比例、体积分、源做功及积分残差 |
| `volume_integral` | `float` | 上/下通量、吸收、比例、体积分、源做功及积分残差 |
| `source_work` | `float` | 上/下通量、吸收、比例、体积分、源做功及积分残差 |
| `integration_residual` | `float` | 上/下通量、吸收、比例、体积分、源做功及积分残差 |
| `z_um` | `list[float]` | nz 个积分节点 µm |
| `quadrature_error` | `float` | 求积误差 |
| `quadrature_refinements` | `int` | 加密次数 |
| `quadrature_converged` | `bool` | 是否达到求积容差 |
| `lateral_outgoing` | `float` | 侧面净外向功率 |
| `by_material` | `dict[str,dict]` | 按实际材料名索引 |
| `by_material.{name}` | `dict` | 该材料的四个功率积分字段如下 |
| `by_material.{name}.electric` | `float` | 材料电/磁损耗、体积分及比例 |
| `by_material.{name}.magnetic` | `float` | 材料电/磁损耗、体积分及比例 |
| `by_material.{name}.volume_integral` | `float` | 材料电/磁损耗、体积分及比例 |
| `by_material.{name}.fraction` | `float` | 材料电/磁损耗、体积分及比例 |
| `z_weights_um` | `list[float]` | 长度 nz；积分权重 / z 边缘损耗 |
| `loss_by_z` | `list[float]` | 长度 nz；积分权重 / z 边缘损耗 |
| `x_um` | `list[float]` | 长度 nx；坐标 / 权重 |
| `x_weights_um` | `list[float]` | 长度 nx；坐标 / 权重 |
| `y_um` | `list[float]` | 长度 ny；坐标 / 权重 |
| `y_weights_um` | `list[float]` | 长度 ny；坐标 / 权重 |
| `loss_by_zx` | `float64[nz,nx]` | 沿 y 平均 |
| `loss_by_zy` | `float64[nz,ny]` | 沿 x 平均 |
| `loss_density` | `float64[nz,ny,nx] 或 None` | ReturnDensity 决定是否存密度，键始终存在 |

### 单点材料字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `epsilon` | `complex128[3,3]` | 相对材料张量 |
| `mu` | `complex128[3,3]` | 相对材料张量 |
| `material` | `str 或 None` | 导体内部为 None |
| `perfect_boundary` | `str 或 None` | PEC/PMC/None |
| `layer_index` | `int` | 有限层从 0 开始，上半空间 -1，下半空间 L |
| `z_local_um` | `float` | 层内深度 |
| `lambda_um` | `float` | 波长 |

### 材料网格完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `u_um` | `float64[U]` | u 坐标 |
| `v_um` | `float64[V]` | v 坐标 |
| `plane` | `str` | xy/xz/yz |
| `fixed_um` | `float` | 固定坐标 |
| `epsilon` | `complex128[V,U,3,3]` | 相对材料张量 |
| `mu` | `complex128[V,U,3,3]` | 相对材料张量 |
| `material_id` | `int32[V,U]` | 索引 materials，导体内部 -1 |
| `materials` | `list[str]` | 材料名列表 |
| `layer_index` | `int32[V,U]` | 层索引 |
| `perfect_boundary` | `int32[V,U]` | 0 普通材料，1 PEC，2 PMC |
| `lambda_um` | `float` | 波长 |

### 源观测完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `response` | `complex128[M,M]` | 接收源 × 驱动源 |
| `source_power` | `list[float]` | M 个源功率 |
| `supplied_power` | `float` | 总供能、两侧外向功率、吸收、残差、辐射效率、吸收比例 |
| `top_outgoing` | `float` | 总供能、两侧外向功率、吸收、残差、辐射效率、吸收比例 |
| `bottom_outgoing` | `float` | 总供能、两侧外向功率、吸收、残差、辐射效率、吸收比例 |
| `absorbed` | `float` | 总供能、两侧外向功率、吸收、残差、辐射效率、吸收比例 |
| `balance_residual` | `float` | 总供能、两侧外向功率、吸收、残差、辐射效率、吸收比例 |
| `radiative_efficiency` | `float` | 总供能、两侧外向功率、吸收、残差、辐射效率、吸收比例 |
| `absorbed_fraction` | `float` | 总供能、两侧外向功率、吸收、残差、辐射效率、吸收比例 |
| `reference_self_response` | `list[complex]` | ReferenceSelf=True 时 M 个自响应；False 时 [] |
| `scattered_self_response` | `list[complex]` | ReferenceSelf=True 时 M 个自响应；False 时 [] |
| `emission_enhancement` | `list[float]` | ReferenceSelf=True 时 M 个相对发射增强；False 时 [] |
| `self_term` | `str` | SymmetricFourierTrace |
| `source_representation` | `str` | BlochPeriodic/BrillouinZoneQuadrature |
| `density_representation` | `str` | PeriodicCell/LatticeSummedIsolated |
| `layers` | `list[dict]` | 逐层所有字段见层吸收完整字段 |

### 模态投影字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `coefficients` | `complex128[M]` | 拟合系数 |
| `relative_residual` | `float` | 相对残差 |
| `rank` | `int` | 数值秩 |
| `condition` | `float` | 条件数 |

### 场投影字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `coefficients` | `complex128[N,2]` | 每阶 Ex/Ey 系数 |
| `relative_residual` | `float` | 相对残差 |
| `rank` | `int` | 数值秩 |
| `condition` | `float` | 条件数 |
| `excitation` | `dict` | 可传给场求解器 |
| `excitation.FourierFields` | `list[dict]` | 长度 1 |
| `excitation.FourierFields[].Orders` | `list[tuple[int,int]]` | N 个阶次 |
| `excitation.FourierFields[].Electric` | `list[tuple[complex,complex]]` | N 个 Ex/Ey 振幅 |
| `excitation.FourierFields[].BlochReduced` | `list[complex]` | 长度 2 |
| `excitation.FourierFields[].ReferenceZ` | `float` | 参考平面 z |
| `excitation.FourierFields[].FromBottom` | `bool` | 底部入射标志 |

### 源反馈字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `amplitudes` | `complex128[M]` | 自洽源振幅 / 响应场 |
| `field` | `complex128[M]` | 自洽源振幅 / 响应场 |
| `relative_residual` | `float` | 残差 / 源供能 / 条件数 |
| `supplied_power` | `float` | 残差 / 源供能 / 条件数 |
| `condition` | `float` | 残差 / 源供能 / 条件数 |

# sRCWA · 场、功率与源

本文说明 Python 场采样、衍射振幅、功率与损耗、相干激励、内部电流以及连续界面场恢复接口。每个公开调用的返回类型、字段和嵌套结构，集中列在[返回值逐项表](#前端调用返回值逐项表)中。C++ 类型与原生签名见 [C++ API](cpp_api.md)。

[API 总览](rcwa_api_reference.md) · [使用指南](../README.md) · [仿真与建模](simulation_api.md) · [材料](materials_api.md) · [光谱](spectrum_api.md)

除参数另有说明外，长度和波长使用微米（um），角度使用度（deg），时间约定为 `exp(-i omega t)`。片段中的 `sim` 为已配置的 `Simulation`，`np` 为 NumPy；省略建模的片段需接在相应示例之后。

## 目录

- [真空间隙热场](#真空间隙热场)

- [场的归一化](#场的归一化)
- [单点复场查询](#单点复场查询)
- [Python 场接口](#python-场接口)
- [物理级次振幅与局部功率](#物理级次振幅与局部功率)
- [不求解场的材料采样](#不求解场的材料采样)
- [零厚度导电片](#零厚度导电片)
- [相干波束与外加电流](#相干波束与外加电流)
- [任意内部电流与源观测](#任意内部电流与源观测)
- [相干光束与源的功率](#相干光束与源的功率)
- [任意采样场、Fourier 入射与源反馈](#任意采样场fourier-入射与源反馈)
- [连续界面场](#连续界面场)
- [第二阶段科研计算](#第二阶段科研计算)

> **阅读顺序**　先用 `fields` 或 `fieldGrid` 检查复场，再用 `powerFlux`、`powerDensity` 和 `layerAbsorption` 做功率核对。需要叠加多个波束或内部源时，改用 `excitedFieldGrid` 与 `sourceObservables`。

<a id="field-scale"></a>
## 场的归一化

求解器的模态状态使用归一化磁场。

- `Ex`、`Ey`、`Ez` 是复电场分量，`E` 是三者的欧氏模长。
- `Hx`、`Hy`、`Hz` 是乘以真空阻抗 `Z₀` 后的复磁场分量，`H` 是该归一化向量的模长。
- `sim.fields(x,y,z)` 返回两个三分量复向量，`E`/`H` 模长选择器只用于网格接口。

除非已在后处理中主动换算磁场单位，否则不要把 `|E|` 和 `|H|` 放在同一纵轴尺度上。

## 单点复场查询

`sim.fields(x, y, z)` 在一个全局笛卡尔坐标处返回 `(E, H)`，用法对应 S4 的点场查询：

```python
import sRCWA

sim = sRCWA.new()
sim.setMaterial("Film", 4.0)
sim.addLayer("film", 0.2, "Film")
sim.setWavelength(1.55)
sim.setExcitationPlanewave((20, 0), sAmplitude=1, pAmplitude=0.5j)
E, H = sim.fields(0.1, 0.2, 0.05)
Ex, Ey, Ez = E
Hx, Hy, Hz = H
```

- `x/y/z` 为有限实数，单位 µm；z 沿堆栈向下，有限堆栈顶面为 z=0。
  可查询上半空间、有限层和下半空间；界面归属与 `fieldGrid` 相同。
- `E`、`H` 各为 shape `(3,)` 的复数 NumPy 数组，顺序为 x、y、z。
  返回总场复振幅，包含相位；H 使用与 `fieldGrid` 相同的归一化磁场单位。
  返回数组拥有独立存储，修改它们不会改变仿真。
- 自动沿用当前波长、角度、完整复数 s/p 振幅、`Order`、`FromBottom`
  和 `setFieldReconstruction` 设置，不改变这些状态。
- 批量绘制截面用 `fieldGrid`，以便一次求解采样整个网格；相干多光束或内部电磁流
  使用 `excitedFieldGrid(..., SamplePoints=...)`。

精确 Rayleigh 截止及其他场重建限制与 `fieldGrid` 一致。

## Python 场接口

绘图和数值后处理优先使用 `fieldGrid`。

自动行为如下。

- `Plane="auto"` 选择有效的一维周期方向。二维基组根据入射方位选择 `"xz"` 或 `"yz"`，正入射时默认使用 `"xz"`。
- 截面横向覆盖一个周期单元，纵向覆盖从 `z=0` 到末界面的所有有限层。`xy` 平面位于有限堆栈的中部。
- 未指定点数时保持截面长宽比，最长轴使用 201 个点，且不会低于保留横向 Fourier 阶数所需的采样数。
- `Polarization`、`Theta` 和 `Phi` 默认继承当前激励。
- `Workers=0` 自动使用可用 CPU 并发数。

简洁签名如下：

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

`Components` 可以是单个名称或名称序列。允许值为 `"E"`、`"Ex"`、`"Ey"`、`"Ez"`、`"H"`、`"Hx"`、`"Hy"` 和 `"Hz"`。允许的偏振为 `"TE"`、`"TM"`、`"Both"`、`"LCP"` 和 `"RCP"`。

示例只覆盖采样分辨率，其余参数使用默认值：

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

`fieldGrid` 返回的 `values` 轴顺序为 `[component, v, u]`，并按名称提供每个分量的二维数组。单分量请求时，`magnitude` 是该分量的绝对值。`x_um`、`y_um`、`z_um` 等坐标字段遵循所选平面。结果同时包含 `layer_names`、`layer_thickness_um`、`interfaces_z_um` 和 `stack_bounds_z_um`，绘图代码不需要重新构造堆栈。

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


例如单层空气/有损薄膜在 `Points=(5,5)`、`Components="Ex"` 时，
`field["values"].shape == (1,5,5)`、`field["Ex"].shape == (5,5)`，并且
`field["interfaces_z_um"] == [0.0, 0.18]`。归一化 R/T 从
`sim.incidentSpectrum([wavelength])` 的 `R`、`T` 数组读取；在薄膜内部点
`(0,0,0.09)` 的返回字典形如
`{"Poynting": [0,0,0.46755146], "electric_loss": 0.13160980,
"magnetic_loss": 0.0, "loss": 0.13160980}`。这些数值采用求解器归一化场单位，
用于说明类型和数量级。

建议使用简洁签名，只覆盖当前图形或分析真正需要的默认值。

<a id="physical-order-amplitudes-and-local-power"></a>
## 物理级次振幅与局部功率

这些接口沿用 S4 的命名、层和偏移约定。它们使用 `setExcitationPlanewave` 中的完整复数 `sAmplitude,pAmplitude`，不会把任意相干振幅压缩为单个偏振标签。光谱扫描使用命名偏振，场网格省略 `Polarization` 时保留当前激励。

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
| `powerFlux(Layer, zOffset=0)` | 必须指定有限层名/索引或 `Superstrate/Substrate`；`zOffset` 为相对该区域参考界面的 µm。 | `float64[2]`，始终为有符号 `[forward,backward]`，和为净通量；不做入射功率归一化。 |
| `powerFluxByOrder(Layer,zOffset=0)` | 指定有限层名/索引或 `Superstrate/Substrate` 和局部位置。 | `dict`：`orders` 长度 `N` 的 `(m,n)` 列表，`forward/backward` 长度 `N` 的浮点列表，`net/incident` 浮点标量。 |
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

`diffractionAmplitudes(Wavelength=None)` 返回字典列表，包含倏逝级次。`order=(m,n)` 与 `side`（`reflection` 或 `transmission`）标识每行。`k` 是复数**波矢除以 k0**，不是单位方向。`E` 和 `H` 是 `x=y=0` 界面处的笛卡尔复场向量，分别位于顶部反射侧或底部透射侧，并满足 `k×E=mu*H`、`k×H=-epsilon*E`。`Jones=(s,p)` 是物理电场振幅，`s=(-ky,kx,0)/kt`、`p=s×k/sqrt(epsilon*mu)`，正入射时 `s=(0,1,0)`，因此 `E=Jones[0]*s+Jones[1]*p`。这些不是内部通量归一化振幅。`theta_deg` 从外法线量起，`phi_deg` 从 +x 量起，倏逝或衰减波的 theta 为 NaN。`propagating` 要求 kz 为非零实数。`efficiency` 是界面处有符号外法向 Poynting 通量除以入射通量，包含进入有损基底的界面功率。入射功率为零时效率为 NaN。外部 Jones 输出要求标量各向同性材料，内部介质层可以使用完整张量。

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
superstrate**, as in `S`; the bottom incidence angle consequently
differs if its index differs. `IncidentOrder` selects a retained propagating
order at that same Bloch momentum. Jones conversion requires isotropic exterior
media, a positive lossless incident medium, and no exact exterior Rayleigh
cutoff. Normal-incidence s is +y; p is `s x k/n` for each wave, including upward
waves. These basis and coordinate conventions must be converted before comparing
complex entries directly with another solver. 原生接口见 [C++ 场与观测约定](cpp_api.md#场与观测约定)。

`FromBottom=None` requests both top and bottom incidence, in that order,
through the same `diffractionJones` entry. It returns `4N` rows from one modal
preparation and one S-matrix cascade; `False` (default) or `True` returns `2N`
rows for the selected port. Both incident ports must be positive, lossless
and isotropic when requesting both directions.

`repeatedSParameters(Repetitions, Wavelength=None)` returns the same structured
S-parameter rows as `S`, for the **entire finite stack repeated**
`Repetitions` times. It constructs the cell once and uses O(log Repetitions)
Redheffer products; it does not expand layers or form an unstable transfer
matrix. Both exterior epsilon/mu tensors must be identical at this wavelength
so connected ports share one ordered basis. The intervening reference medium
has zero thickness. Zero repetitions returns the through connection (S11=S22=0,
S12=S21=I). Repetitions must fit an unsigned 64-bit integer. This is a far-field
S-matrix operation; it does not mutate the simulation or provide repeated-cell
near fields. 原生重复与级联接口见 [C++ 场与观测约定](cpp_api.md#场与观测约定)。 Nested profile descriptions, unequal external terminations and field
reconstruction of a compressed repeated stack remain separate extensions.

`powerFlux(Layer,zOffset=0)` requires an explicit finite layer name/index or
`"Superstrate"` / `"Substrate"`. Omitting `Layer` raises `TypeError`; passing
`None` raises `ValueError`. It always returns signed cell-average
`[forward,backward]` at the local offset, using the configured complex s/p
amplitudes, incident port and order. For normalized R/T use
`incidentSpectrum([wavelength])` and read its `R` and `T` arrays. Finite offsets must be within the
layer. Exterior offsets are measured from their adjacent interface. The sum
is the physical net flux along +z. Interference between the two modal groups
is allocated symmetrically; in absorbing media neither group should be
interpreted as an independent positive power. `powerFluxByOrder` returns
`orders`, `forward`, `backward`, `net`, `incident`. Inside a patterned layer
these are Fourier contributions, not independent propagating waves.
### 局部通量与归一化 R/T

下面是可独立运行的空气/玻璃界面示例。`powerFlux` 给出沿全局 +z 的有符号通量，
反射分量为负；`incidentSpectrum` 给出相对入射功率的无量纲效率。

```python
import sRCWA

sim = sRCWA.new()
sim.setMaterial("Glass", 2.25)
sim.setSubstrate("Glass")
sim.setWavelength(0.8)
sim.setExcitationPlanewave((0, 0), sAmplitude=2, pAmplitude=0)
incident, reflected = sim.powerFlux("Superstrate")
transmitted, incoming_bottom = sim.powerFlux("Substrate")
efficiency = sim.incidentSpectrum([0.8])
R, T = efficiency["R"][0], efficiency["T"][0]
# R = 0.04, T = 0.96；通量随振幅模平方缩放，R/T 不随整体振幅缩放。
```

### 通量与损耗的补充约定

在导体孔道内，`powerFlux` 对正交波导模态做解析积分。处于精确截止时，方向分解没有定义，接口会报错，但仍可计算层的净吸收。逐级次接口不接受导体层，因为孔道模态不是衍射级次。

`powerDensity(Position,Wavelength=None)` 返回 `Poynting=(Px,Py,Pz)`、`electric_loss`、`magnetic_loss` 及其和 `loss`。`powerDensityGrid` 接受可选 `Wavelength`，并使用与 `fieldGrid` 相同的 `Plane`、`Bounds`、`Points` 和 `fixed_um` 几何默认值。Poynting 数组形状为 `(v,u,3)`，损耗数组形状为 `(v,u)`，`u_um`、`v_um`、`plane`、`fixed_um` 标识坐标。损耗使用完整张量，`P=Re(E×H*)/2`，`q=k0*Im(E^H epsilon E + H^H mu H)/2`。厄米旋磁项不会产生虚假吸收。H 表示乘以 `Z0` 的 SI 磁场。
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
Fourier blocks cannot supply spatial material loss without geometry.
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

<a id="material-sampling-without-a-field-solve"></a>
## 不求解场的材料采样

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
do not prevent geometry inspection. 原生材料采样接口见 [C++ 场与观测约定](cpp_api.md#场与观测约定)。

<a id="coherent-beams-and-impressed-currents"></a>
## 零厚度导电片

`sim.sheetResponse(Sheets, Wavelength=None, ReturnS=False)` 使用当前平面波配置求解一次散射。
`Sheets` 为非空字典，键是从上到下的整数界面编号。L 个有限层有 L+1 个界面，
0 在第一层上方，L 在最后一层下方。没有有限层时，0 就是两半空间之间的界面。
值为均匀面电导 σ，单位 S，可用复标量或全局 x、y 坐标下的 2×2 复数组。
多张同位置的纯电导片可将电导相加。该调用不改变模型，其他求解入口不会自动加入这些片。

```python
import sRCWA
from sRCWA.catalog import grapheneConductivity

sim = sRCWA.new()
sim.setMaterial("Air", 1.)
sim.setSuperstrate("Air")
sim.setSubstrate("Air")
sim.setExcitationPlanewave((0., 0.), sAmplitude=1., pAmplitude=0.)
sigma = grapheneConductivity(10., dict(ef_ev=.3, T_K=300., gamma_ev=.01))
result = sim.sheetResponse({0: sigma}, Wavelength=10., ReturnS=True)
print(result["R"], result["T"], result["A"], result["balance_residual"])
print(result["sheets"][0])
```

法向 +z 指向下方，电流 J = σ Eₜ，切向 E 连续，归一化磁场 h = Z₀H 满足
hₓ(下)−hₓ(上) = Z₀Jᵧ，hᵧ(下)−hᵧ(上) = −Z₀Jₓ。方程中直接使用界面总场。
对每个 Fourier 分量计算 ½ Re(Eₜ† Z₀σ Eₜ)，相加后除以入射通量得到面吸收率。

| 字段 | 含义 |
|---|---|
| `R`, `T` | 相对入射侧的反射与透射功率比。有损出射半空间的 T 表示进入该半空间的净功率 |
| `layer_fractions` | 按模型顺序排列的有限层吸收率，由层两端的净通量差给出 |
| `sheets[i]["fraction"]` | 面电流做功给出的第 i 个界面吸收率 |
| `sheets[i]["flux_difference"]` | 该界面上下两侧净通量差除以入射通量，独立核对面电流做功 |
| `sheets[i]["electric_residual"]`, `magnetic_residual` | 各 Fourier 分量中切向 E 连续性与 h 跃变方程的最大绝对残差，随入射振幅缩放 |
| `A`, `balance_residual` | 有限层吸收率与面吸收率之和，以及 1−R−T−A |
| `S` | 仅 ReturnS=True 时返回原生模态基的 S11、S12、S21、S22 复矩阵。含倏逝通道，未经功率归一化 |

此入口适用于局域、面内均匀的纯电导片，体层可以有周期图案。支持上下侧入射和
相干 s/p 振幅。入射端须为正、无损、各向同性介质，入射级次须可传播。
精确 Rayleigh 截止和理想导体孔道不在支持范围内。未加入热涨落面源。
被动电导要求 (σ+σ†)/2 半正定；求解器保留有源输入的符号，不裁剪负吸收。

## 相干波束与外加电流

`excitedFieldGrid(Excitation, Wavelength=None, Components="E", *, Plane="auto",
Bounds=None, Points=None, fixed_um=None, Workers=0, SamplePoints=None)` 返回与 `fieldGrid` 相同的紧凑网格结构。接口先相干叠加复数 E/H，再计算 `E` 或 `H` 模长。当前配置的普通平面波不会自动加入。由于叠加场没有唯一入射角，`theta_deg` 和 `phi_deg` 为 `None`。
原生相干激励接口见 [C++ 场与观测约定](cpp_api.md#场与观测约定)。

`SamplePoints` optionally supplies explicit `(P,3)` coordinates. In that case
the grid is only a storage layout, with `values` shaped `(components,P,1)`.
Request six Cartesian components and transpose `values[:, :, 0]`
for a `(P,6)` E/H array, as shown in the projection example.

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

<a id="arbitrary-internal-currents-and-source-observables"></a>
## 任意内部电流与源观测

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

以下接口使用与 `excitedFieldGrid` 相同的 `Excitation` 字典，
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
原生功率接口见 [C++ 场与观测约定](cpp_api.md#场与观测约定)。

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
grid = sim.excitedFieldGrid(
    projection["excitation"], Wavelength=.83,
    Components=("Ex", "Ey", "Ez", "Hx", "Hy", "Hz"), SamplePoints=points,
)
fields = grid["values"][:, :, 0].T
assert fields.shape == (len(xy), 6)
```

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

<a id="continuous-interface-fields"></a>
## 连续界面场

## 第二阶段科研计算

### Maxwell 应力和光力

`sim.opticalForce(Wavelength=None, Upper=None, Lower=None, UpperZ=0, LowerZ=0)`
在上下两个真空截面计算时间平均 Maxwell 应力张量。返回的 `pressure_pa` 是
`lower_stress_pa - upper_stress_pa` 的 z 法向截面差，`force_n` 乘以一个晶胞
`area_um2` 后得到每晶胞的力。应力张量使用 SI Pa，力使用 N。截面必须位于
均匀真空超层、基底或真空有限层内，且 `Upper < Lower`。不在色散材料内部定义
应力，也不把材料内部的 Minkowski、Lorentz 和 Abraham 形式混合。

正入射真空理想镜的 z 压强应为 (2I/c)。周期图案可以用各传播级次的动量差独立
复核。上下截面平移不应改变无源稳态结果。倏逝级次只影响近场应力，不作为外部远场
动量级次输出。

### 偶极角谱、收光和 Purcell

`sim.dipoleRadiation(Source, Wavelength, SourceBlochPoints=(Nx,Ny), Side="top", NA=...)`
要求点电流、无损正实各向同性外部端口和均匀源宿主。它对第一布里渊区做中点求积，
并在光锥和 NA 边界处分段。返回 `top` / `bottom` 数组的列为
`(m,n,kx/k0,ky/k0,theta_deg,phi_deg,solid_angle_sr,power,power_per_sr)`。
`power` 是每单元的积分功率，`power_per_sr` 是立体角密度。

`purcell = supplied_power / reference_power`，参考功率来自相同宿主、相同偶极矩
和相同 Bloch 求积的均匀结构。它不是把奇异点自场直接采样得到的值。
`collection_efficiency` 以源做功为分母，`radiated_fraction` 以两侧辐射功率
为分母。有限 NA 只选择所选 `Side` 上满足 (sqrt{(k_x/k_0)^2+(k_y/k_0)^2}le NA)
的传播级次。提高 `SourceBlochPoints` 和 Fourier 阶数分别检查角谱求积与场收敛。

### 多工况联合逆向设计

`sRCWA.workflow.optimizeDesign` 将波长、入射角和制造偏差组合成独立场景。
`evaluate(x, wavelength_um, (theta_deg, phi_deg), offset)` 必须返回
`(score, gradient_wrt_x)`。目标是权重归一化的平均分数，`beta>0` 时使用平滑
最小值，逐渐强调最差场景。每次只保留一个场景的反向图，制造偏差由调用者作用到
实际结构变量。

```python
from sRCWA.workflow import optimizeDesign

result = optimizeDesign(
    evaluate, initial, bounds,
    wavelengths=[0.8, 1.0],
    angles=[(0, 0), (30, 17)],
    tolerances=[(-0.01,), (0.01,)],
    beta=20, iterations=30,
)
print(result["design"], result["scores"].shape, result["status"])
```

`history` 记录每次接受的目标值。它是有界的一阶搜索器，不替代工艺约束、
Fourier 收敛扫描和独立的有限差分检查。不同波长、角度或偏差共享的变量必须由
回调显式映射。非有限分数、梯度长度不一致、初值越界和权重形状错误会直接报错。

```python
sim.setFieldReconstruction("Continuous")
sim.setWavelength(.83)
field = sim.fieldGrid(.83, ["Ex", "Ey", "Ez"])
absorption = sim.layerAbsorption(Quadrature=(40, 1, 20))
sim.setFieldReconstruction("Fourier")  # Default: direct Fourier synthesis.
```

原生恢复设置见 [C++ 场与观测约定](cpp_api.md#场与观测约定)。

`Continuous` reconstructs normal D/B using the solver's Li inverse-rule
operators, then solves the local constitutive relation. Field grids/planes,
`excitedFieldGrid`, `ModeSolution.fields`, power density and volume
absorption share this reconstruction. Mode snapshots retain the setting at
creation. Scattering amplitudes and modal flux definitions are unchanged.

The supported geometry includes x/y lamellar rectangles and
2D piecewise or sampled material grids. Lamellar geometry
supports full complex epsilon/mu tensors, including transverse-longitudinal
coupling. Both material tensors must vary along the same single axis. Recovery is
`E_n = (D_n - sum(epsilon[n,t]*E_t, t != n))/epsilon[n,n]`, and likewise for H/B.
The local z-downward, `exp(-i*omega*t)` convention is used throughout; no tensor
entry or magnetic component receives an extra coordinate sign change.
Single-component requests also reconstruct the coupled tangential components.

Genuinely 2D geometry also supports full complex epsilon/mu tensors.
The existing frontend is unchanged; after defining the tensor materials and geometry:

```python
sim = sRCWA.new(Lattice=(1., 1.), Orders=(2,2))
sim.setMaterial("film", 2.25 + .05j)
sim.addLayer("pattern", .2, "Vacuum")
sim.setRegionRectangle("pattern", "film", Center=(0,0), Angle=0, Halfwidths=(.2,.3))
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
| `Simulation.fields(x,y,z)` | `tuple[ndarray,ndarray]`；各为 `complex128[3]`（双精度构建） | E=(Ex,Ey,Ez)，H=(Hx,Hy,Hz)；[单点复场查询](#单点复场查询) |
| `Simulation.fieldGrid(...)` | `dict` | [场网格完整字段](#场网格完整字段)，含 excitation 和结构元数据 |
| `Simulation.excitedFieldGrid(...)` | `dict` | 场网格字段，替换角度为 None；无 excitation，新增 source_representation |
| `Simulation.diffractionAmplitudes(...)` | `list[dict]`，2N 项 | [物理振幅字段](#物理振幅字段) |
| `Simulation.diffractionJones(...)` | `list[dict]`，2N 项（FromBottom=None 时为 4N） | [衍射 Jones 字段](#衍射-jones-字段) |
| `Simulation.powerFlux(Layer,zOffset=0)` | `float64[2]` | Layer 必填；始终为有符号 forward,backward，和为净通量 |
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

## 真空间隙热场

完整说明见 [热辐射 API](thermal_api.md#真空间隙热场)。

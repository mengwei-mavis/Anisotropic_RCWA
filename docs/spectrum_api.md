# sRCWA 光谱、散射与共振 API

本文记录 Python 接口；C++ 类型、签名与示例统一见 [C++ API](cpp_api.md)。

[前端调用返回值逐项表](#前端调用返回值逐项表)：每个公开调用的返回类型、所有字段和嵌套结构。

反射、透射、吸收、衍射、散射参数、峰值与复频共振分析。

[API 总索引](rcwa_api_reference.md) · [使用指南](../README.md) · [材料 API](materials_api.md)

除参数另有说明外，长度和波长使用微米（um），角度使用度（deg），时间约定为 `exp(-i omega t)`。片段中的 `sim` 为已配置的 `Simulation`，`np` 为 NumPy；省略建模的片段需接在相应示例之后。

## 目录

- [Python Spectrum API](#python-spectrum-api)
- [Python peak-search API](#python-peak-search-api)
- [Python S-Parameter API](#python-s-parameter-api)
- [`sRCWA.spectrum`](#srcwaspectrum)
- [通用收敛扫描](#通用收敛扫描)
- [复根、零极点与 Q](#复根零极点与-q)
- [复频率谐振](#复频率谐振)

## Python Spectrum API

```python
rows = sim.spectrum(
    np.linspace(16.4, 17.6, 500),
    ["TE", "TM"],
    Workers=20,
)
```

`spectrum(Wavelengths, Polarizations=None, Workers=1)` returns a NumPy
structured array. `Wavelengths` must be one-dimensional. `Polarizations` may be
`None`, a string, or a sequence containing `"TE"`, `"TM"`, `"Both"`, `"LCP"`,
or `"RCP"`. Names are case-sensitive. `None` uses the polarization label inferred from
`setExcitationPlanewave`; the initial default is `["TE"]`. This API and the
named polarization/angle scans evaluate top, zero-order illumination. They
do not preserve an arbitrary complex s/p vector, `Order`, or `FromBottom`.
Use `incidentSpectrum` for the configured physical excitation.

Rows are wavelength-major and preserve the requested polarization order.

`incidentSpectrum(Wavelengths, Workers=1)` returns a dictionary containing
one-dimensional arrays `lambda_um`, `R0`, `T0`, `R`, `T`, `A`, and an
`excitation` dictionary. Every wavelength uses the stored complex amplitudes,
port and incident order. `R`/`T` sum all outgoing diffraction orders relative
to that incident side; `R0`/`T0` always refer to outgoing `(0,0)`, even for a
nonzero incident order. `A=1-R-T` is the finite-stack power deficit; power
entering an absorbing substrate is counted in T. Zero input power is rejected
because normalized efficiencies are undefined. `Workers=0` chooses available
CPU concurrency; wavelength results preserve input order.

```python
incident = sRCWA.new(Lattice=1.5, Orders=(1, 0))
incident.setExcitationPlanewave((17, 0), .7+.2j, .3-.1j,
                          Order=(-1, 0), FromBottom=True)
spectrum = incident.incidentSpectrum([.81, .83, .85], Workers=2)
```

For high-throughput forward/reverse angle sweeps, prefer the multi-angle batch
API:

```python
rows = sim.spectrumForAngles(
    np.linspace(16.4, 17.6, 500),
    [+5.0, -5.0],
    ["TE", "TM"],
    Phi=0.0,
    Workers=20,
)
```

`spectrumForAngles(Wavelengths, Angles, Polarizations=None, Phi=0.0,
Workers=1)` returns the same structured dtype as `spectrum`. Rows are
angle-major, then wavelength-major, then polarization-major. The method keeps
one C++ work queue for all angle/wavelength jobs and lets one `Simulation`
share cached patterned-layer Fourier blocks across the requested angles.

When both spectra and exact directional thermal channels are required, use
the fused backend call:

```python
spectrum, thermal = sim.spectrumAndThermalForAngles(
    wavelengths,
    [+5.0, -5.0],
    ["TE", "TM"],
    Phi=0.0,
    Workers=20,
)
```

输入波长可以重复。相同波长仅计算一次，返回时恢复输入顺序及重复项。
光谱按角度、波长、偏振排列。热通道的布局见下方字段说明。`solveFr` 另有波长唯一性要求。

This returns the same spectrum and thermal dtypes as the standalone APIs, but
prepares each wavelength/angle stack once and performs one exact scattering
cascade. The backend retains every internal diffraction/Maxwell mode and
solves only the exterior radiative incident columns and observable outgoing
rows required by the requested spectrum and complete two-port thermal
row/column deficits. This is an exact projection of the finite-order RCWA
system; it does not discard an internal mode or replace emissivity by a
reverse-angle approximation. The high-level `solveFr` helper uses this fused
path exclusively.

For per-angle polarization requests, use:

```python
angles = np.r_[np.linspace(-10.0, 0.0, 21), np.linspace(0.0, 10.0, 21)]
pols = ["LCP"] * 21 + ["RCP"] * 21

rows = sim.spectrumForPairs(
    np.linspace(5.15, 5.50, 151),
    angles,
    pols,
    Phi=90.0,
    Workers=20,
)
```

`spectrumForPairs(Wavelengths, Angles, Polarizations,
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

### 光谱/衍射输入与输出类型

| 参数 | 类型与数值约束 |
| --- | --- |
| `Wavelengths` | 一维 `Sequence[float]` 或 `numpy.ndarray[float64]`，单位 `um`；可为空（返回长度为 0 的结构化数组），每项必须有限且为正。 |
| `Polarizations` | `None`、单个字符串或字符串序列；允许 `TE/TM/Both/LCP/RCP`。`None` 使用当前命名偏振，复数 s/p 配置请用 `incidentSpectrum`。 |
| `Angles` | 一维实数角度序列，单位 `deg`；与波长扫描组合时每个角度都会产生完整的波长/偏振行。 |
| `Workers` | Python `int`；`0` 自动选择并发数，正数为上限，负数报错。 |

设 `W=len(Wavelengths)`、`P=len(Polarizations)`、`N=harmonics`：

| 调用 | 返回类型与行顺序 |
| --- | --- |
| `spectrum` | `numpy.ndarray`，shape `(W*P,)`；波长主序、偏振次序。 |
| `spectrumForAngles` | 同一结构化 dtype，shape `(len(Angles)*W*P,)`；角度主序、波长次序、偏振次序。 |
| `spectrumForPairs` | shape `(len(Angles)*W,)`；请求主序、波长次序。 |
| `diffractionOrders` | shape `(W*P*N,)`；每条光谱行按 `order_index` 展开。完整字段见[衍射功率字段](#衍射功率字段)，不含 R0/T0/A/conservation。 |
| `diffractionOrdersForAngles` | shape `(len(Angles)*W*P*N,)`；保留角度/波长/偏振/级次顺序。 |
| `incidentSpectrum` | `dict`；`lambda_um,R0,T0,R,T,A` 均为 shape `(W,)` 的 `float64` 数组，另有 `excitation` 元数据字典。 |

例如 `sim.spectrum([0.8, 0.9], ["TE", "TM"])` 返回 `(4,)`，而不是 `(2,2)`；
可用 `rows["R"].reshape(2, 2)` 恢复“波长 × 偏振”视图。返回表中的 `R0/T0`
始终只表示 `(m,n)=(0,0)` 出射级次，`R/T` 才是所有传播出射级次之和；倏逝级次
在 `diffractionOrders` 中保留一行，但其效率为零。

例如空气/有损薄膜（`epsilon=(2+0.03j)**2`、厚度 `0.18 um`、正入射）在
`lambda_um=0.70` 的一行可打印为：

```text
(lambda_um=0.70, pol='TE', theta_deg=0.0, phi_deg=0.0,
 harmonics=1, R0=0.00515638, T0=0.88190134,
 R=0.00515638, T=0.88190134, A=0.11294228,
 conservation=0.88705772)
```

这是归一化功率效率，不是电场振幅；改变层厚度、材料或 Fourier 阶数后数值应重新
计算，文档中的小数只用于确认字段和数量级。

`spectrum` calls the C++ batch wavelength API. The Python bridge caches
precomputed patterned-layer Fourier matrices by material dependency: changing
a wavelength-dependent uniform layer such as `WSM`, `InAs`, or `Ag` does not
force unrelated patterned geometry layers such as `Si/Air` pores to rebuild
their sampled Fourier blocks.

Spectrum and diffraction power queries select the required exterior channels
while retaining all internal Fourier modes. A single patterned layer between
uniform stacks uses loaded boundary elimination; general multilayers use
rectangular exterior-port cascades. Thermal queries retain all radiative
incident channels on both sides, including TE/TM coherence. Zero-order complex
amplitude queries share this selection, while `S` continues to
return the complete complex S matrix. Ill-conditioned cases retain the full
solve and continuity fallback.

For circular-dichroism spectra, request both handednesses explicitly:

```python
rows = sim.spectrum(
    np.linspace(16.4, 17.6, 500),
    ["LCP", "RCP"],
    Workers=20,
)
cd = rows[rows["pol"] == "LCP"]["A"] - rows[rows["pol"] == "RCP"]["A"]
```

For angle-resolved circular dichroism where LCP and RCP are sampled at
different angle sets, prefer `spectrumForPairs` so shared
angles reuse one S-matrix solve.

For diffraction-order-resolved output, use the matching order APIs:

```python
polarizations = ["TE"] * len(angles)
orders = sim.diffractionOrders(wavelengths, ["TE", "TM"], Workers=20)
orders_by_angle = sim.diffractionOrdersForAngles(
    wavelengths,
    angles,
    ["TE"],
    Phi=0.0,
    Workers=20,
)
orders_by_pair = sim.diffractionOrdersForPairs(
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
scripts in `../nonreciprocal_case/examples/` and `../isotropic_case/exmaples/` show complete structure construction and result
post-processing.

## Python peak-search API

For an independent RCWA peak in a narrow bracket, use:

```python
peak = sim.findAbsorptivityPeak(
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

## Python S-Parameter API

```python
s = sim.S(16.9, Theta=5.0, Phi=0.0)
```

`S(Wavelength, Theta=None, Phi=None)` returns one structured row
per complex matrix entry in `S11`, `S12`, `S21`, and `S22`. If `Theta` or `Phi`
is omitted, the current `setExcitationPlanewave` angles are used.

`sParametersAnalyticContinuation(Wavelength, BlochWavevector=(0,0))` provides the same full
amplitude matrix at the Gamma point while intentionally bypassing real-power
normalization of the exterior channels. Here the zero Bloch vector selects Gamma. Other values specify reduced
coordinates (kx*Px/(2*pi), ky*Py/(2*pi)) for complex-frequency pole maps. For a
nondispersive system, choose a real reference frequency and multiply every
region's relative epsilon and mu, including both exterior half spaces, by the
complex frequency ratio before calling this method. Ordinary spectra must keep
using `S` or `spectrum`.

Structured-array fields:

| Field | Meaning |
| --- | --- |
| `lambda_um`, `theta_deg`, `phi_deg` | solve state. |
| `harmonics` | Number of retained harmonics. |
| `block` | `S11`, `S12`, `S21`, or `S22`. |
| `out_port`, `in_port` | Port numbers, with `1` as the superstrate/top side and `2` as the substrate/bottom side. |
| `out_m`, `out_n`, `out_pol` | Output diffraction order and TE/TM channel. |
| `in_m`, `in_n`, `in_pol` | Input diffraction order and TE/TM channel. |
| `value_re`, `value_im` | Complex amplitude coefficient. |
| `magnitude`, `phase_rad` | Magnitude and phase of the coefficient. |

These values are amplitudes. To compare with `spectrum`, convert amplitudes
to power with the appropriate incident/reflected/transmitted flux weights; do
not treat `|S|^2` as a transmission efficiency when the two ports have
different media.

`Wavelength` 是有限正实数标量；`Theta/Phi` 为可选实数角度（度），省略时沿用
当前激励。返回值是一维结构化数组，不是四个二维 NumPy 矩阵：若保留 `N` 个级次，
每个 `S11/S12/S21/S22` 块含 `(N×2)×(N×2)` 个复元素，完整返回长度为
`16*N*N`。`out_port/in_port` 使用 1（顶部）和 2（底部），`out_m/out_n` 与
`in_m/in_n` 是整数级次，`out_pol/in_pol` 为 `"TE"` 或 `"TM"`；复数值必须由
`value_re + 1j*value_im` 重建。

### Bottom perfect boundary

`spectrumWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`,
`diffractionOrdersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`
and `sParametersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`
terminate the bottom interface with `sRCWA.PerfectBoundary.PEC` or `.PMC`.
PEC enforces zero tangential electric field; PMC enforces zero tangential
magnetic field. These are ideal conductor terminations, not perfectly matched
layers (PML). Use `setPMLMaterial` for coordinate-stretched absorbing material.
`Boundary` is an enum, not the string used by `addConductorLayer`.
The methods return the ordinary spectrum, diffraction or S-parameter dtype;
the spectrum has one row, uses the current named polarization, and has zero T.
For S parameters only S11 is nonzero; the bottom port is removed physically,
although all four square blocks remain in the returned array. To insert a
plate inside the stack, use `addConductorLayer` as described under [Layer Types](cpp_api.md#layer-types).

For wavelength sweeps that only need the zero diffraction order, use the lighter
batch helper:

```python
a = sim.zeroOrderAmplitudes(
    np.linspace(1.0, 3.5, 251),
    Theta=0.0,
    Phi=0.0,
    Workers=20,
)
```

`zeroOrderAmplitudes(Wavelengths, Theta=None, Phi=None, Workers=1)` returns
one structured row per zero-order complex amplitude in the `R` and `T` 2x2
TE/TM blocks. Rows are wavelength-major, then block-major, then output/input
polarization. The block convention is row=`out_pol`, column=`in_pol`, with
polarization order `TE`, `TM`.

Structured-array fields:

| Field | Meaning |
| --- | --- |
| `lambda_um`, `theta_deg`, `phi_deg` | solve state. |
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

For near-field exchange between multiple thermal reservoirs, including evanescent
waves, use [ThermalSystem](thermal_api.md#近场热交换). It shares the existing Maxwell/S-matrix
solver; the directional far-field APIs below retain their original scope.

```python
channels = sim.directionalThermalChannels(
    np.linspace(10.0, 12.0, 401),
    Theta=-1.0,
    Phi=60.0,
    Workers=20,
    Polarizations=["TE", "TM", "LCP", "RCP"],
)
```

`directionalThermalChannels(Wavelengths, Theta=None, Phi=None, Workers=1,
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
原生预计算层的来源材料要求见 [C++ 厚度复用](cpp_api.md#c-厚度复用)。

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

The high-level `sRCWA.spectrum.solveFr` helper performs these forward and
reverse calls automatically. Its `A` and `emissivity_same_channel` fields are
therefore thermal channel deficits, not the generally invalid shortcut
`A(-theta)`. The paired `A_reverse` and `emissivity_reverse_channel` fields
expose the exact opposite physical channel without reconstructing it from
reflectance. For a semi-infinite absorbing substrate, `solveFr` reports only
radiative far-field transmission; power entering that substrate contributes to
`A`.

## `sRCWA.spectrum`

| 签名 | 说明 |
| --- | --- |
| `peak(wavelengths_um, values, *, window_um=None)` | 二次插值峰位并线性插值半高宽；返回 `PeakMetrics`。 |
| `solveFr(*, rcwa, build_simulation, wavelengths_um, polarizations, angles_deg, phi_deg, workers_per_angle=0)` | 一次构建结构并联合求解正反角光谱与精确热通道；`0` 表示按硬件自动并发。 |
| `combineFr(raw, forward_channels, reverse_channels, *, forward_angle_deg, reverse_angle_deg)` | 校验并合并已有结构化数组。 |
| `summarizeFr(spectrum, polarizations, *, include_peak_values=False)` | 打印每种偏振最大 `\|A-e\|`。 |
| `plotFr(axes, spectrum, polarizations, *, markers=None)` | 在已有 Matplotlib axes 上绘制 A、e 和 eta。 |

### `solveFr` 调用约定

`solveFr` 是 Python 层的高层封装，完整签名为：

```text
solveFr(
    *,
    rcwa,
    build_simulation,
    wavelengths_um,
    polarizations,
    angles_deg,
    phi_deg,
    workers_per_angle=0,
) -> numpy.ndarray
```

| 参数 | 类型与约束 |
| --- | --- |
| `rcwa` | 传给 `build_simulation` 的对象；通常直接传入 `sRCWA` 模块。该参数本身不会被求解器修改。 |
| `build_simulation` | `Callable[[object], Simulation]`。函数只调用一次，必须返回已经完成材料、晶格、层和纹理配置的 `Simulation`；回调参数就是 `rcwa`。波长、角度和偏振由 `solveFr` 后续批量求解。 |
| `wavelengths_um` | 非空的一维 `Sequence[float]`/NumPy 数组，单位 µm；每项必须有限、严格为正且互不重复。输出行按数值波长升序匹配，不依赖输入排列。 |
| `polarizations` | 非空字符串序列；每项只能是唯一的 `"TE"`、`"TM"`、`"LCP"` 或 `"RCP"`，不能使用 `"Both"`、重复偏振或空序列。 |
| `angles_deg` | **恰好两个**有限、非零、互为相反数且不相等的角度，例如 `(+5.0,-5.0)`；第一个是正向/前向角，第二个是反向角。 |
| `phi_deg` | 有限 `float`，单位度；同一方位角用于正反向求解。 |
| `workers_per_angle` | 非负 Python `int`；`0` 使用后端自动并发，正数指定每个角度的 worker 上限，负数抛出 `ValueError`。 |

典型调用如下：

```python
from sRCWA.spectrum import solveFr

rows = solveFr(
    rcwa=sRCWA,
    build_simulation=lambda module: build_simulation(module, phase="IST"),
    wavelengths_um=np.linspace(.60, .90, 301),
    polarizations=("TE", "TM"),
    angles_deg=(+5.0, -5.0),
    phi_deg=0.0,
    workers_per_angle=4,
)
```

`build_simulation` 返回的仿真配置决定谐波数、材料和结构；它不应在回调中依赖
当前循环波长来修改同一对象。`solveFr` 通过一次融合批处理同时计算两个角度的散射和
方向热通道：`A` 是前向角总热吸收率，`R/T` 是前向反射及进入辐射外部通道的透射率；
对于有损半空间，进入该半空间的功率归入 `A`，不会计入辐射 `T`。

返回值是 `numpy.ndarray` 的一维结构化数组，长度严格为
`len(wavelengths_um) * len(polarizations)`。底层 dtype 的字段及 NumPy dtype 为：

| 字段 | dtype | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长（µm）。 |
| `pol` | `U4` | 偏振标签字符串。 |
| `theta_deg`、`phi_deg` | `float64` | 前向角和方位角（度）；`theta_deg` 对应 `angles_deg[0]`。 |
| `harmonics` | `int32` | 实际保留的谐波总数 `N`。 |
| `R`、`T`、`A` | `float64` | 前向反射、辐射透射和总吸收率，满足 `A=1-R-T`（允许浮点误差）。 |
| `R_reverse`、`T_reverse`、`A_reverse` | `float64` | 反向角 `angles_deg[1]` 的对应三项。 |
| `emissivity_same_channel` | `float64` | 与前向入射通道时间反演对应的精确发射率；不能替换为 `1-R_reverse`。 |
| `emissivity_reverse_channel` | `float64` | 反向物理通道的精确发射率。 |
| `eta` | `float64` | `abs(A-emissivity_same_channel)`。 |
| `conservation` | `float64` | 前向 `R+T+A`。 |
| `reverse_conservation` | `float64` | 反向 `R_reverse+T_reverse+A_reverse`。 |

行顺序是按 `(lambda_um, pol)` 的字典序排列，即先按波长、再按偏振标签字符串排序；它不
保证沿用 `polarizations` 输入序列的排列。输出中不单独保留反向角列，因此用
`R_reverse/T_reverse/A_reverse` 读取第二个角度。
例如 `W=301`、两个偏振时 `rows.shape == (602,)`，`rows['A'].reshape(301, 2)` 可恢复
波长 × 偏振视图。`rows['R']`、`rows['A']` 等列是原结构化数组的 `float64` 视图，修改输出不会
改变仿真状态。

`PeakMetrics` 是原生绑定的只读结果对象，字段为 `wavelength_um`、`value`、`fwhm_um`、
`left_half_max_um`、`right_half_max_um`。峰位位于窗口边界、样本少于 3、波长非严格
递增或两侧没有半高交点时，`peak` 会拒绝返回误导性线宽。

`PeakMetrics` 的 5 个属性均为 Python `float`（单位均为 `um` 的字段除 `value` 外，
`value` 与输入 `values` 使用相同的无量纲/物理单位）：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `wavelength_um` | `float` | 二次插值得到的峰值横坐标。 |
| `value` | `float` | 峰值纵坐标。 |
| `fwhm_um` | `float` | 两侧半峰交点间距；无法可靠求得时函数直接报错。 |
| `left_half_max_um` / `right_half_max_um` | `float` | 左/右半峰交点横坐标。 |

正反向表的每个字段和 dtype 见[正反向配对字段](#正反向配对字段)。每对波长/偏振只返回一行，按波长和偏振名称排序；两个 conservation 均为 R+T+A。

## 通用收敛扫描

`sRCWA.spectrum.converge(evaluate, levels, *, atol=1e-4, rtol=1e-3, stable_steps=2, stop_on_convergence=True)`
按输入顺序加密设置；`evaluate(level)` 返回非空的命名数值字典，各项可以是实/复标量或数组。
不同级别必须保持名称、形状及物理采样点一致。例如在同一波长/位置上比较 R/T/A、六分量场、
峰位、Q 或耗散残差，不能把随谐波阶数改变长度的模态系数直接作为固定观测量。

```python
from sRCWA import new
from sRCWA.spectrum import converge

def evaluate(order):
    sim = new(Lattice=1., Orders=(order, 0))
    sim.setMaterial('film', 4+.1j)
    sim.addLayer('film', .2, 'film')
    rows = sim.spectrum([.71, .83], ['TE', 'TM'], Workers=1)
    return {name: rows[name] for name in ('R', 'T', 'A')}

report = converge(evaluate, [1, 2, 3, 4, 6], atol=1e-6, rtol=1e-4)
print(report['converged'], report['level'], report['values'])
for step in report['history']:
    print(step['level'], step['absolute_change'], step['scaled_change'], step['elapsed_s'])
```

当前值逐元素与前 `stable_steps` 个级别**分别比较**，全部满足
`abs(new-old) <= atol + rtol*max(abs(new),abs(old))` 才接受；输入级别数必须大于 `stable_steps>=1`。
`absolute_change` 是窗口内最大绝对变化，`scaled_change` 是变化/容差的最大比值（通过阈值为 1）；
第一项无前值，两个变化字段为无穷。尚未填满窗口时 `accepted=False`。
默认首次通过即停止；`stop_on_convergence=False` 扫完全部，`converged` 取最后级别的判定。
返回 `history` 保存每次设置副本、观测量副本、两种变化、`accepted` 和计算耗时；
顶层 `level/values` 为最后结果，并保留容差与窗口设置。历史存储随级别和采样数增长。

`converge` 返回普通 Python `dict`，完整顶层键为：

| 键 | 类型 | 内容 |
| --- | --- | --- |
| `converged` | `bool` | 是否达到稳定窗口判据。 |
| `history` | `list[dict]` | 每个级别一项，字段完整为 `absolute_change: float`、`scaled_change: float`、`accepted: bool`、`level: object`、`values: dict[str,numpy.ndarray]`、`elapsed_s: float`。 |
| `level` | `object` | 最后一次实际评估的级别副本。 |
| `values` | `dict[str,numpy.ndarray]` | 最后级别的观测量副本；键为 callback 返回的字符串，数组形状在各级别必须一致。 |
| `atol` / `rtol` | `float` | 使用的绝对/相对容差。 |
| `stable_steps` | `int` | 连续比较窗口长度。 |

此准则衡量观测稳定性，不是对精确 Maxwell 解的误差上界。混合不同单位的观测量时，
先按物理尺度归一化或分别扫描；积分残差的稳定非零值仍可能通过，须独立检查守恒。
`levels` 可为订单数、网格/积分设置字典等；由回调显式设置几何、谐波、z 切片、角谱/BZ 采样。
回调异常直接传播；空观测量、非有限数值或变化的名称/形状报错。
原生接口见 [C++ 收敛扫描](cpp_api.md#收敛扫描)。

## 复根、零极点与 Q

以下函数从 `sRCWA.analysis` 导入：

| 签名 | 返回值 |
| --- | --- |
| `root(function, initial, *, tolerance=1e-11, residual_tolerance=1e-10, max_iterations=60, bounds=None, analytic=True)` | `RootResult`；`initial` 为单个复数或初始点序列。 |
| `zerosPoles(function, bounds, *, zero_attempts=12, pole_attempts=12, seed=0, tolerance=1e-11, residual_tolerance=1e-10, max_iterations=60, analytic=True)` | 字典 `zeros/poles/attempts`；每次尝试含 `kind/accepted/result`，`result` 为 `RootResult`。有限次搜索不保证找全。 |
| `winding(function, contour, *, max_phase_step=pi/2)` | 闭合轮廓内零点数减极点数；相邻采样相位变化过大时报错。 |
| `qFactor(pole, *, variable="frequency")` | 正实部衰减极点的 Q；`variable` 为 `frequency` 或 `wavelength`。 |
| `qThickness(wavelengths, thickness_poles, height=None)` | 字典 `Q/wavelength_pole/height`；缺省目标高度是输入极点实部的均值。 |

`RootResult.history` 是 `(z, function(z))` 对的列表；`residual` 是函数值绝对值。
`PeakMetrics` 和 `peak` 统一归属 [sRCWA.spectrum](#srcwaspectrum)。
计数轮廓至少含 4 个点且首尾相同，逆时针为正方向；函数不能在采样点上为零或非有限值。
`0 < max_phase_step < pi`。Q 的定义为频率极点 `Re(pole)/(-2*Im(pole))`，
波长极点 `Re(pole)/(2*Im(pole))`。

```python
from sRCWA.analysis import root, qFactor

result = root(
    lambda z: (z - (2 - .01j)) / (z + 1),
    initial=[1.8 - .02j, 2.1 - .02j, 2.05 - .03j],
)
if not result.converged:
    raise RuntimeError((result.status, result.residual))
q = qFactor(result.root, variable='frequency')
```

`RootResult` 是只读原生对象，完整属性为：

| 属性 | 类型 | 含义 |
| --- | --- | --- |
| `root` | `complex` | 求得的复根位置。 |
| `value` | `complex` | 该位置的函数值 `function(root)`。 |
| `residual` / `error` | `float` | 函数残差绝对值/最近一步长估计。 |
| `iterations` | `int` | 实际迭代次数。 |
| `converged` | `bool` | 是否同时满足根和残差判据。 |
| `status` | `str` | 后端终止状态，例如收敛、越界、奇异或迭代耗尽。 |
| `history` | `list[tuple[complex,complex]]` | 每次迭代的 `(z, function(z))`，按求解顺序保存。 |

`analytic=False` 用实部/虚部的局部 Jacobian；`bounds=(xmin,xmax,ymin,ymax)` 限定搜索区域。
回调自身的异常会传递，不会被当作成功或零点。

`prepared.sParametersComplexThickness(Thicknesses)` 接受每层复厚度，保持已准备的
材料和本征分支。以某个耦合到极点的透射元素的倒数为目标，可以搜索厚度极点。
`qThickness(wavelengths, thickness_poles, height=None)` 按固定频率厚度极点关系
从 2 或 3 个不同实波长对应的复厚度极点插值得到目标实厚度的波长极点和 Q。

轮廓计数须加密轮廓检查稳定性，有限相位步长检查不能排除采样间漏掉绕转。
衰减频率极点应有 Im<0，波长极点 Im>0；`qFactor` 会检查符号。
固定材料的复厚度延拓不等于任意色散材料的复频率延拓。

## 复频率谐振

`uniformFourier(epsilon, mu=1, *, orders=((0,0),))` 从标量/3×3 完整张量建立均匀 Li 块。
返回一个固定字段的 `dict`（设保留谐波数为 `N=len(orders)`）：

| 字段 | Python 类型与 shape | 含义 |
| --- | --- | --- |
| `li_eps_q`、`li_mu_q` | `dict[str, numpy.ndarray]`；每个字典恰有 `xx,xy,xz,yx,yy,yz,zx,zy,zz` 九键，每个值为 `complex128[N,N]` | 均匀材料的 Li Q 卷积块，键名是张量分量。 |
| `li_eps_q_zz_inverse`、`li_mu_q_zz_inverse` | `numpy.ndarray`, `complex128[N,N]` | z-z 分量的 Li 逆卷积块。 |
| `orders` | 与输入 `orders` 相同的谐波序列（通常为 `list[tuple[int,int]]` 或 `(N,2)` 整数数组） | 输出保留原顺序，便于与矩阵行列对应。 |
| `field_grid` | `dict`，固定键 `x,y,origin,epsilon,mu` | 均匀材料的几何快照：`x=(-0.5,0.5)`、`y=(-0.5,0.5)`、`origin=(0,0)` 均为 `tuple[float,float]`/`tuple[int,int]`；`epsilon` 与 `mu` 为 `complex128[1,3,3]`。 |

输入 `epsilon`/`mu` 可为复标量或 `3×3` 复张量；标量会扩展为各向同性对角张量，默认 `mu=1`。
所有九个分量以及两个 zz 逆块都会返回，即使张量为标量或对角形式也不会省略字段。
`ResonanceProblem(layers, thicknesses, *, orders=((0,0),), period=(1,1), reference_k0,
top=(1,1), bottom=(1,1), bloch=(0,0), subdivisions=1)` 定义复频出射匹配问题。
频率为 `k0=omega/c`（rad/µm），时间因子 exp(-iωt)；横向 Bloch 波矢固定。
每个 layer 是 `complex k0 -> Fourier 字典` 回调，必须重新计算该复频处材料算子，保留相同有序基。
已有实波长 NK 插值、PreparedStack 冻结数据不会被自动当作解析材料。
上下端口为各向同性 `(epsilon,mu)` 常数或解析回调；正实 reference_k0 处需正、无损材料。
出射平方根在该参考点锚定，拒绝支路割线及 Rayleigh 阈值，不按复频下衰减号重新选支。

`problem.solve(initial, *, tolerance=1e-10, residual_tolerance=1e-8, max_iterations=80, bounds=None)`
用固定增广边界向量建立标量复根，并独立检查出射矩阵最小/最大奇异值比。
返回 ResonanceMode 的 k0、residual、quality_factor、derivative_pairing、singular_values；
`mode.fields(points)` 返回有限层内六分量规则 Fourier 场，幅度按边界未知量二范数为 1 定标，
该定标与 QNM 归一化独立。derivative_pairing 是左右奇异向量与矩阵频率导数的配对。
`mode.normalization(quadrature=24, derivative_step=None, tolerance=2e-6)` 返回含材料频率导数的
体积分、外端口解析尾项和误差估计；`qnm_normalization` 为范数，`qnm_normalization_factor`
为其平方根的倒数，`qnmFields(points)` 返回对应归一化场。
当前归一化要求零 Bloch、反演对称谐波集、互易 Li 本构算子及非简并极点；不支持一般非互易
左右伙伴归一化。`mode.residue(rhs)` 提供出射匹配逆算子的简单极点留数。
`problem.solveModes(initial, **options)` 使用与 solve 相同的参数，返回同一极点的独立
模态列表；半单简并时 `mode.multiplicity>1`，使用投影频率导数检查零空间配对是否可逆。

`ResonanceMode` 的公开属性完整为：`k0: complex`、`residual: float`、
`quality_factor: float`、`quality_status: str`、`k0_error: float`、`derivative_pairing: complex`、`singular_values: list[float]`、
`multiplicity: int`、`matching_size: int`、`derivative_error: float`、
`qnm_normalization: complex`、`qnm_normalization_factor: complex`；方法返回值分别列在[逐调用表](#前端调用返回值逐项表)。
其中 `fields`/`qnmFields` 输入 `(P,3)` 点并返回 `complex128[P,6]`（列为
`Ex,Ey,Ez,Hx,Hy,Hz`）；`normalization(...)` 返回字典的完整键为 `norm: complex`、`volume: complex`、
`exterior: complex`、`quadrature_error: float`、`derivative_error: float`；
`qnm_normalization` 等属性分别对应 `norm` 及其平方根倒数。
`solve` 仍要求简单极点；简并模态不能调用简单极点 residue 或 QNM normalization。
`problem.matrix(k0)` 暴露出射矩阵；单点极点使用 `solve` / `solveModes`。
沿面内 Bloch 路径的复频扫描使用
[`sRCWA.metasurfaceBands(simulation, FrequencyRangeTHz, Path=...)`](modes_api.md#开放超表面复频能带)。首参也可传入 `ResonanceProblem`，可选 `SeedsTHz` 用于指定分支。
初值指定的分支扫描不保证自动找齐所有极点。
双精度求解使用短步 13 阶 Padé、散射矩阵倍增和双端切向场匹配。改变 subdivisions
可交叉检查分段稳定性。不同分段的匹配矩阵维数和边界向量定标不同。
Q 的判据和局部误差估计见[开放超表面复频能带](modes_api.md#开放超表面复频能带)。

```python
import numpy as np
from sRCWA.modes import ResonanceProblem, uniformFourier

problem = ResonanceProblem(
    [lambda k0: uniformFourier(np.diag([4., 4.41, 4.]))], [.5], reference_k0=6.)
mode = problem.solve(6.3-1.1j)
np.testing.assert_allclose(mode.k0, 2*np.pi-1j*np.log(3), atol=1e-9)
fields = mode.fields([(0, 0, .1), (0, 0, .3)])
```

材料目录的名称、参数、数据来源、安装和复频适用范围见[材料 API：材料目录](materials_api.md#材料目录)。

## 前端调用返回值逐项表

本节按公开调用列出返回值。下文 `float64[...]`、`complex128[...]` 均表示 `numpy.ndarray` 的 dtype 和 shape；`float`、`int`、`list` 表示实际 Python 类型。W 是波长数，P 是展开后的偏振数，N 是谐波数，J 是角度请求数。相同返回结构共用一张完整字段表，每个调用均在下表指定对应表。

| 调用 | 返回类型 | 形状 / 字段数 | 完整字段表 / 含义 |
| --- | --- | --- | --- |
| `Simulation.spectrum(...)` | `ndarray`（结构化） | (W*P,) | [总光谱字段](#总光谱字段) |
| `Simulation.spectrumForAngles(...)` | `ndarray`（结构化） | (J*W*P,) | [总光谱字段](#总光谱字段) |
| `Simulation.spectrumForPairs(...)` | `ndarray`（结构化） | (J*W,) | [总光谱字段](#总光谱字段) |
| `Simulation.spectrumWithPerfectBoundary(...)` | `ndarray`（结构化） | (P,)，使用配置偏振 | [总光谱字段](#总光谱字段) |
| `Simulation.diffractionOrders(...)` | `ndarray`（结构化） | (W*P*N,) | [衍射功率字段](#衍射功率字段) |
| `Simulation.diffractionOrdersForAngles(...)` | `ndarray`（结构化） | (J*W*P*N,) | [衍射功率字段](#衍射功率字段) |
| `Simulation.diffractionOrdersForPairs(...)` | `ndarray`（结构化） | (J*W*N,) | [衍射功率字段](#衍射功率字段) |
| `Simulation.diffractionOrdersWithPerfectBoundary(...)` | `ndarray`（结构化） | (P*N,) | [衍射功率字段](#衍射功率字段) |
| `Simulation.S(...)` | `ndarray`（结构化） | (16*N*N,) | [S 参数字段](#s-参数字段) |
| `Simulation.repeatedSParameters(...)` | `ndarray`（结构化） | (16*N*N,) | [S 参数字段](#s-参数字段) |
| `Simulation.sParametersAnalyticContinuation(...)` | `ndarray`（结构化） | (16*N*N,) | [S 参数字段](#s-参数字段) |
| `Simulation.sParametersWithPerfectBoundary(...)` | `ndarray`（结构化） | (16*N*N,) | [S 参数字段](#s-参数字段) |
| `Simulation.zeroOrderAmplitudes(...)` | `ndarray`（结构化） | (8*W,) | [零级振幅字段](#零级振幅字段) |
| `Simulation.directionalThermalChannels(...)` | `ndarray`（结构化） | (W*P,) | [热通道字段](#热通道字段) |
| `Simulation.spectrumAndThermalForAngles(...)` | `tuple[ndarray,ndarray]` | 两项均 (J*W*P,) | 第 0 项为总光谱表，第 1 项为热通道表 |
| `Simulation.incidentSpectrum(...)` | `dict` | 每个数值数组 (W,) | [配置激励光谱字段](#配置激励光谱字段) |
| `Simulation.findAbsorptivityPeak(...)` | `dict` | 标量字段 | [吸收峰字段](#吸收峰字段) |
| `solveFr(...)` | `ndarray`（结构化） | (W*P,) | [正反向配对字段](#正反向配对字段) |
| `combineFr(...)` | `ndarray`（结构化） | 每个唯一波长/偏振配对一行 | [正反向配对字段](#正反向配对字段) |
| `summarizeFr(...)` | `None` | 无字段 | 打印摘要；不返回字典或字符串 |
| `plotFr(...)` | `None` | 无字段 | 原地修改传入 Axes；不返回 Figure/Axes |
| `peak(...)` | `PeakMetrics` | 5 个属性 | [峰值对象字段](#峰值对象字段) |
| `converge(...)` | `dict` | 包含 history 列表 | [收敛扫描字段](#收敛扫描字段) |
| `root(...)` | `RootResult` | 8 个属性 | [复根对象字段](#复根对象字段) |
| `zerosPoles(...)` | `dict` | 含尝试列表 | [零极点搜索字段](#零极点搜索字段) |
| `winding(...)` | `int` | 无字段 | 轮廓内零点数减极点数 |
| `qFactor(...)` | `float` | 无字段 | 无量纲 Q |
| `qThickness(...)` | `dict` | 3 个字段 | [厚度极点字段](#厚度极点字段) |
| `ResonanceProblem(...)` | `ResonanceProblem` | 无公开数据属性 | 调用 matrix/solve/solveModes |
| `ResonanceProblem.matrix(k0)` | `complex128[M,M]` | M 为出射匹配系统大小 | 出射匹配矩阵 |
| `ResonanceProblem.solve(...)` | `ResonanceMode` | 12 个属性 | [共振模态对象字段](#共振模态对象字段) |
| `ResonanceProblem.solveModes(...)` | `list[ResonanceMode]` | 每个独立模态一项 | [共振模态对象字段](#共振模态对象字段) |
| `ResonanceMode.fields(points)` | `complex128[K,6]` | K=len(points) | Ex,Ey,Ez,Hx,Hy,Hz |
| `ResonanceMode.radiationChannels()` | `list[dict]` | 每个开放级一行 | [上下包层辐射通道](modes_api.md#开放超表面复频能带) |
| `ResonanceMode.qnmFields(points)` | `complex128[K,6]` | K=len(points) | QNM 归一化的 Ex,Ey,Ez,Hx,Hy,Hz |
| `ResonanceMode.normalization(...)` | `dict` | 5 个字段 | [QNM 归一化字段](#qnm-归一化字段) |
| `ResonanceMode.residue(rhs)` | `complex128[M]` 或 `complex128[M,K]` | 与 rhs 维数一致 | 简单极点留数作用于右端项 |
| `uniformFourier(...)` | `dict` | 6 个顶层字段 | [均匀 Fourier 字段](modes_api.md#均匀-fourier-字段) |

### 总光谱字段

表中类型是结构化数组的字段 dtype；每行只有这些字段。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长 µm |
| `pol` | `U4` | 偏振标签 |
| `theta_deg` | `float64` | 入射极角 deg |
| `phi_deg` | `float64` | 方位角 deg |
| `harmonics` | `int32` | 保留谐波数 |
| `R0` | `float64` | 零级反射效率 |
| `T0` | `float64` | 零级透射效率 |
| `R` | `float64` | 总反射效率 |
| `T` | `float64` | 总透射效率 |
| `A` | `float64` | 1-R-T |
| `conservation` | `float64` | R+T |

### 衍射功率字段

表中类型是结构化数组的字段 dtype；每行只有这些字段。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长 µm |
| `pol` | `U4` | 偏振标签 |
| `theta_deg` | `float64` | 入射极角 deg |
| `phi_deg` | `float64` | 方位角 deg |
| `harmonics` | `int32` | 保留谐波数 |
| `order_index` | `int32` | 谐波基中的零基索引 |
| `m` | `int32` | x 方向衍射阶次 |
| `n` | `int32` | y 方向衍射阶次 |
| `R` | `float64` | 本级次反射/透射效率 |
| `T` | `float64` | 本级次反射/透射效率 |

### S 参数字段

表中类型是结构化数组的字段 dtype；每行只有这些字段。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长 µm |
| `theta_deg` | `float64` | 入射极角 deg |
| `phi_deg` | `float64` | 方位角 deg |
| `harmonics` | `int32` | 保留谐波数 |
| `block` | `U3` | S11/S12/S21/S22 |
| `out_port` | `int32` | 端口索引或输出谐波阶次 |
| `in_port` | `int32` | 端口索引或输出谐波阶次 |
| `out_m` | `int32` | 端口索引或输出谐波阶次 |
| `out_n` | `int32` | 端口索引或输出谐波阶次 |
| `out_pol` | `U2` | 输出 TE/TM |
| `in_m` | `int32` | 输入谐波阶次 |
| `in_n` | `int32` | 输入谐波阶次 |
| `in_pol` | `U2` | 输入 TE/TM |
| `value_re` | `float64` | 复振幅实部 |
| `value_im` | `float64` | 复振幅虚部 |
| `magnitude` | `float64` | 复振幅的模 |
| `phase_rad` | `float64` | 复振幅相位，rad |

### 热通道字段

表中类型是结构化数组的字段 dtype；每行只有这些字段。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长 µm |
| `pol` | `U4` | 偏振标签 |
| `theta_deg` | `float64` | 入射极角 deg |
| `phi_deg` | `float64` | 方位角 deg |
| `harmonics` | `int32` | 保留谐波数 |
| `absorptivity` | `float64` | 入射通道吸收率 |
| `emissivity` | `float64` | 出射通道发射率 |
| `incident_scattering` | `float64` | 该入射通道散射矩阵列的功率和 |
| `outgoing_scattering` | `float64` | 该出射通道散射矩阵行的功率和 |

### 正反向配对字段

表中类型是结构化数组的字段 dtype；每行只有这些字段。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长 µm |
| `pol` | `U4` | 偏振标签 |
| `theta_deg` | `float64` | 入射极角 deg |
| `phi_deg` | `float64` | 方位角 deg |
| `harmonics` | `int32` | 保留谐波数 |
| `R` | `float64` | 前向角总反射率 |
| `T` | `float64` | 前向角向可辐射外部通道的总透射率 |
| `A` | `float64` | 前向角热力学吸收率，含进入有损外部半空间的功率 |
| `R_reverse` | `float64` | 反向角总反射率 |
| `T_reverse` | `float64` | 反向角向可辐射外部通道的总透射率 |
| `A_reverse` | `float64` | 反向角热力学吸收率 |
| `emissivity_same_channel` | `float64` | 前向入射通道的时间反演出射通道发射率，由反向求解的散射行亏损得到 |
| `emissivity_reverse_channel` | `float64` | 反向入射通道的时间反演出射通道发射率，由前向求解的散射行亏损得到 |
| `eta` | `float64` | abs(A-emissivity_same_channel) |
| `conservation` | `float64` | R+T+A |
| `reverse_conservation` | `float64` | R_reverse+T_reverse+A_reverse |

### 零级振幅字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64` | 波长 µm |
| `theta_deg` | `float64` | 入射极角 deg |
| `phi_deg` | `float64` | 方位角 deg |
| `harmonics` | `int32` | 保留谐波数 |
| `block` | `U1` | R 或 T |
| `out_pol` | `U2` | 输出偏振 TE/TM |
| `in_pol` | `U2` | 输入偏振 TE/TM |
| `value_re` | `float64` | 复振幅实部 |
| `value_im` | `float64` | 复振幅虚部 |
| `magnitude` | `float64` | 复振幅的模 |
| `phase_rad` | `float64` | 复振幅相位，rad |

### 配置激励光谱字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `lambda_um` | `float64[W]` | 输入波长顺序 |
| `R0` | `float64[W]` | 零级反射效率 |
| `T0` | `float64[W]` | 零级透射效率 |
| `R` | `float64[W]` | 总反射效率 |
| `T` | `float64[W]` | 总透射效率 |
| `A` | `float64[W]` | 输入波长顺序 |
| `excitation` | `dict` | 本次平面波激励 |
| `excitation.sAmplitude` | `complex` | s 振幅 |
| `excitation.pAmplitude` | `complex` | p 振幅 |
| `excitation.FromBottom` | `bool` | 是否底部入射 |
| `excitation.Order` | `tuple[int,int]` | 入射 (m,n) |

### 吸收峰字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `wavelength_um` | `float` | 峰值波长 |
| `polarization` | `str` | 偏振 |
| `theta_deg` | `float` | 角度 deg |
| `phi_deg` | `float` | 角度 deg |
| `harmonics` | `int` | 谐波数 |
| `R` | `float` | 峰值处效率 |
| `T` | `float` | 峰值处效率 |
| `A` | `float` | 峰值处效率 |
| `conservation` | `float` | R+T；不是 R+T+A |

### 峰值对象字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `wavelength_um` | `float` | 插值峰位 µm |
| `value` | `float` | 峰值 |
| `fwhm_um` | `float` | 半高全宽，µm |
| `left_half_max_um` | `float` | 左半高交点波长，µm |
| `right_half_max_um` | `float` | 右半高交点波长，µm |

### 收敛扫描字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `converged` | `bool` | 是否达到稳定要求 |
| `history` | `list[dict]` | 各级结果 |
| `level` | `object` | 最终 level 的副本 |
| `values` | `dict[str,ndarray]` | evaluate 返回的所有命名观测量，shape/dtype 随输入；键集合固定 |
| `atol` | `float` | 绝对容差 |
| `rtol` | `float` | 相对容差 |
| `stable_steps` | `int` | 要求的连续稳定步数 |
| `history[].absolute_change` | `float` | 最大绝对变化 |
| `history[].scaled_change` | `float` | 按容差缩放的最大变化 |
| `history[].accepted` | `bool` | 是否满足稳定条件 |
| `history[].level` | `object` | 该级配置副本 |
| `history[].values` | `dict[str,ndarray]` | 该级所有观测量副本 |
| `history[].elapsed_s` | `float` | 该级 evaluate 用时 s |

### 复根对象字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `root` | `complex` | 复根位置 |
| `value` | `complex` | 根位置的函数值 |
| `residual` | `float` | 函数残差 |
| `error` | `float` | 迭代步长误差 |
| `iterations` | `int` | 迭代次数 |
| `converged` | `bool` | 收敛标志 |
| `status` | `str` | 状态 |
| `history` | `list[tuple[complex,complex]]` | 迭代 (位置,函数值) 历史 |

### 零极点搜索字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `zeros` | `list[complex]` | 接受的零点 |
| `poles` | `list[complex]` | 接受的极点 |
| `attempts` | `list[dict]` | 全部搜索尝试 |
| `attempts[].kind` | `str` | zero/pole |
| `attempts[].accepted` | `bool` | 该尝试是否被接受 |
| `attempts[].result` | `RootResult` | 完整字段见复根对象字段 |

### 厚度极点字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `Q` | `float` | Q 因子 |
| `wavelength_pole` | `complex` | 插值得到的复波长极点 |
| `height` | `float` | 目标实厚度 |

### 共振模态对象字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `k0` | `complex` | omega/c |
| `multiplicity` | `int` | 模态重数 |
| `residual` | `float` | 匹配残差 |
| `quality_factor` | `float` | Q |
| `quality_status` | `str` | 衰减判定 |
| `k0_error` | `float` | 局部复频误差估计，rad/µm |
| `derivative_pairing` | `complex` | 左右模态的频率导数配对 |
| `derivative_error` | `float` | 导数误差 |
| `singular_values` | `list[float]` | 出射匹配矩阵奇异值 |
| `matching_size` | `int` | 匹配矩阵大小 M |
| `qnm_normalization` | `complex` | QNM 范数；不适用时抛出异常 |
| `qnm_normalization_factor` | `complex` | 范数平方根的倒数；不适用时抛出异常 |

### QNM 归一化字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `norm` | `complex` | 总 QNM 范数 |
| `volume` | `complex` | 体积分贡献 |
| `exterior` | `complex` | 外端口尾项贡献 |
| `quadrature_error` | `float` | 积分误差估计 |
| `derivative_error` | `float` | 导数误差估计 |

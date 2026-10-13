# sRCWA 光谱、散射与共振 API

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
or `"RCP"`. `None` uses the legacy polarization label inferred from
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
sim.setExcitationPlanewave((17, 0), .7+.2j, .3-.1j,
                          Order=(-1, 0), FromBottom=True)
spectrum = sim.incidentSpectrum([.81, .83, .85], Workers=2)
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
spectrum, thermal = sim.spectrumAndDirectionalThermalChannelsForAngles(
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
reverse-angle approximation. The high-level `solveFr` helper uses this fused
path exclusively.

For per-angle polarization requests, use:

```python
angles = np.r_[np.linspace(-10.0, 0.0, 21), np.linspace(0.0, 10.0, 21)]
pols = ["LCP"] * 21 + ["RCP"] * 21

rows = sim.spectrumForAnglePolarizationPairs(
    np.linspace(5.15, 5.50, 151),
    angles,
    pols,
    Phi=90.0,
    Workers=20,
)
```

`spectrumForAnglePolarizationPairs(Wavelengths, Angles, Polarizations,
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
amplitude queries share this selection, while `sParameters` continues to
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
different angle sets, prefer `spectrumForAnglePolarizationPairs` so shared
angles reuse one S-matrix solve.

For diffraction-order-resolved output, use the matching order APIs:

```python
orders = sim.diffractionOrders(wavelengths, ["TE", "TM"], Workers=20)
orders_by_angle = sim.diffractionOrdersForAngles(
    wavelengths,
    angles,
    ["TE"],
    Phi=0.0,
    Workers=20,
)
orders_by_pair = sim.diffractionOrdersForAnglePolarizationPairs(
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
s = sim.sParameters(16.9, Theta=5.0, Phi=0.0)
```

`sParameters(Wavelength, Theta=None, Phi=None)` returns one structured row
per complex matrix entry in `S11`, `S12`, `S21`, and `S22`. If `Theta` or `Phi`
is omitted, the current `setExcitationPlanewave` angles are used.

`sParametersAnalyticContinuationAtGamma(Wavelength)` provides the same full
amplitude matrix at the Gamma point while intentionally bypassing real-power
normalization of the exterior channels. It is restricted to zero tangential
wavevector and is intended for complex-frequency pole maps. For a
nondispersive system, choose a real reference frequency and multiply every
region's relative epsilon and mu, including both exterior half spaces, by the
complex frequency ratio before calling this method. Ordinary spectra must keep
using `sParameters` or `spectrum`.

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

### Bottom perfect boundary

`spectrumWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`,
`diffractionOrdersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`
and `sParametersWithPerfectBoundary(Wavelength, Boundary, Theta=None, Phi=None)`
terminate the bottom interface with `sRCWA.PerfectBoundary.PEC` or `.PMC`.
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

`PeakMetrics` 是原生绑定的只读结果对象，字段为 `wavelength_um`、`value`、`fwhm_um`、
`left_half_max_um`、`right_half_max_um`。峰位位于窗口边界、样本少于 3、波长非严格
递增或两侧没有半高交点时，`peak` 会拒绝返回误导性线宽。

正反向合并数组字段为 `lambda_um, pol, theta_deg, phi_deg, harmonics, R, T, A,
R_reverse, T_reverse, A_reverse, emissivity_same_channel,
emissivity_reverse_channel, eta, conservation, reverse_conservation`，其中
`eta = abs(A - emissivity_same_channel)`。此合并表的 `conservation` 为
`R+T+A`，`reverse_conservation` 为反向对应值；与普通光谱表的 `R+T` 定义不同。
`angles_deg` 必须是非零、等幅异号的两个角度；波长和偏振均须非空且不重复。

## 通用收敛扫描

`sRCWA.converge(evaluate, levels, *, atol=1e-4, rtol=1e-3, stable_steps=2, stop_on_convergence=True)`
按输入顺序加密设置；`evaluate(level)` 返回非空的命名数值字典，各项可以是实/复标量或数组。
不同级别必须保持名称、形状及物理采样点一致。例如在同一波长/位置上比较 R/T/A、六分量场、
峰位、Q 或耗散残差，不能把随谐波阶数改变长度的模态系数直接作为固定观测量。

```python
from sRCWA import new, converge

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

此准则衡量观测稳定性，不是对精确 Maxwell 解的误差上界。混合不同单位的观测量时，
先按物理尺度归一化或分别扫描；积分残差的稳定非零值仍可能通过，须独立检查守恒。
`levels` 可为订单数、网格/积分设置字典等；由回调显式设置几何、谐波、z 切片、角谱/BZ 采样。
回调异常直接传播；空观测量、非有限数值或变化的名称/形状报错。
C++ 对应 `convergenceScan(evaluate, levels, absoluteTolerance, relativeTolerance, stableSteps, stopOnConvergence)`，
回调接收级别索引并返回固定长度 `std::vector<Complex>`；`ConvergenceResult.history` 保留数值和误差。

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
`PeakMetrics` 和 `peak` 同时在此模块导出，定义见 [sRCWA.spectrum](#srcwaspectrum)。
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

`RootResult` 提供 `root/value/residual/error/iterations/converged/status/history`，error 是最近步长估计。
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
`solve` 仍要求简单极点；简并模态不能调用简单极点 residue 或 QNM normalization。
`problem.matrix(k0)` 暴露出射矩阵；单点极点使用 `solve` / `solveModes`。
沿面内 Bloch 路径的复频扫描使用
[`sim.resonanceBands`](modes_api.md#开放超表面复频能带)，复用这里的出射求根并进行模式匹配；
已有 `problem` 时调用 `sRCWA.resonanceBands(problem, Seeds, Path=...)`，走同一实现。
初值指定的分支扫描不保证自动找齐所有极点。
内部使用 13 阶 Padé 分段传播及驻留稠密匹配；subdivisions 必须固定，厚强衰减层需加密分段
并检查条件性，不宣称整个复频平面无支路/溢出或已提供一般曲线 QNM 归一化。

```python
import numpy as np
from sRCWA import ResonanceProblem, uniformFourier

problem = ResonanceProblem(
    [lambda k0: uniformFourier(np.diag([4., 4.41, 4.]))], [.5], reference_k0=6.)
mode = problem.solve(6.3-1.1j)
np.testing.assert_allclose(mode.k0, 2*np.pi-1j*np.log(3), atol=1e-9)
fields = mode.fields([(0, 0, .1), (0, 0, .3)])
```

材料目录的名称、参数、数据来源、安装和复频适用范围见[材料 API：材料目录](materials_api.md#材料目录)。

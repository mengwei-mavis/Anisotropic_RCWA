# sRCWA 模态与坐标映射 API

[前端调用返回值逐项表](#前端调用返回值逐项表)：每个公开调用的返回类型、所有字段和嵌套结构。

Bloch 本征模、能带跟踪、坐标映射、倾斜传播及广义散射约束。

[API 总索引](rcwa_api_reference.md) · [使用指南](../README.md) · [材料 API](materials_api.md)

除参数另有说明外，长度和波长使用微米（um），角度使用度（deg），时间约定为 `exp(-i omega t)`。片段中的 `sim` 为已配置的 `Simulation`，`np` 为 NumPy；省略建模的片段需接在相应示例之后。

## 目录

- [坐标映射与专用倾斜传播](#坐标映射与专用倾斜传播)
- [开放超表面复频能带](#开放超表面复频能带)
- [Asymmetric Fourier ranges and Bloch eigenmodes](#asymmetric-fourier-ranges-and-bloch-eigenmodes)

## 开放超表面复频能带

按求解目标选择入口：

| 调用 | 边界条件与结果 |
| --- | --- |
| `cell.pwem(...).bands(vertices, ...)` | 无损无色散周期晶体，给定实波矢求实频率 `k0=omega/c`。 |
| `sim.bandStructure(Wavelengths, BlochVectors, ...)` | 将有限层栈沿 z 周期重复，给定频率和面内波矢求 `kz/k0`，支持复传播常数。 |
| `sim.resonanceBands(Seeds, Path=..., ...)` | z 向开放的有限厚度结构，给定面内波矢求满足出射条件的复频率。 |

`sim.blochModes(...)` 计算周期层栈的单点模态，`bandStructure(...)` 调用同一求解器并跟踪路径。
`sim.groupVelocity(...)` 在该 Bloch 问题上计算导数。`UnitCell2D/3D` 只负责几何采样，
`PWEM.solve(...)` 和 `PWEM.bands(...)` 共享同一个 C++ 本征求解器。
PWEM 与开放共振路径共用 C++ `reciprocalPath`；各自的边界条件、未知量和模态匹配规则不同。

`sim.resonanceBands(Seeds, **options)` 求有限厚度、x/y 周期、z 向开放结构的
复频色散 `omega(kx,ky)`。它复用现有复频出射匹配、Li Fourier 本构块和全局一对一
模态匹配，不需要重新描述 `Simulation` 中的层、图案和谐波基。
沿 z 周期重复单胞的 `blochModes/bandStructure` 仍见下文；两者使用不同的边界条件。

```python
import numpy as np
import matplotlib.pyplot as plt
import sRCWA

sim = sRCWA.new(Lattice=(.6, .7), Orders=(1, 1))
sim.setMaterial('film', np.diag([4., 4.41, 4.]))
sim.setMaterial('hole', 1.)
sim.addLayer('slab', .5, 'film')
sim.setRegionRectangle('slab', 'hole', Center=(.04, -.03),
                       Angle=0, Halfwidths=(.04, .06))

# Seeds 是 k0=omega/c 的复初值，单位 rad/um；每个初值对应一条候选能带。
bands = sim.resonanceBands([6.3-1.1j, 6.-1.j],
                              PointsPerSegment=20, StoreModes=True,
                              Subdivisions=2)
bands.plot(quantity='frequency_thz')
plt.show()
mode = bands.mode(Point=1, Band=0)
fields = mode.fields([(0., 0., .1), (0., 0., .3)])  # (2,6): Ex,Ey,Ez,Hx,Hy,Hz
```

入口也可使用 `sRCWA.resonanceBands(sim, Seeds, **options)`，两种调用走同一实现。
前端无需选择入射角或偏振，共振满足无入射的出射边界条件。

| 参数 | 默认值与含义 |
| --- | --- |
| `Seeds` | 必填；一个复数或一维复数组，实部须正且所有值有限；数量确定返回列数。 |
| `Path` | 默认 `[(0,0),(.5,0),(.5,.5),(0,0)]`，矩形倒空间的 Γ–X–M–Γ；坐标是 `kx*Px/(2*pi), ky*Py/(2*pi)`，不是入射角。至少两个顶点，相邻顶点不能重合。 |
| `PointsPerSegment` | `20`；每段的等分区间数，共 `(顶点数-1)*PointsPerSegment+1` 个点，共享端点只存一次。 |
| `Labels` | 默认路径为 Γ/X/M/Γ，自定义路径默认顶点编号；标签数须匹配顶点数。 |
| `ReferenceWavelength` | `2*pi/median(real(Seeds))` µm；固定出射平方根的正实频锚点。 |
| `MaterialModels` | `None`；材料名到解析复 `k0` 回调的映射，见下文。 |
| `Subdivisions` | `1`；每个有限层的传播分段数，可以是整数或逐层整数列表。 |
| `MinimumOverlap` | `.5`；相邻模态加权 Fourier 切向场的归一化内积模平方阈值，范围 `[0,1]`。 |
| `DuplicateTolerance` | `1e-6`；按 `abs(delta k0) <= tolerance*max(1,abs(k0))` 合并重复根。 |
| `StoreModes` | `False`；为 `True` 时保留场快照，供 `mode` 使用，增加内存占用。 |
| `Tolerance`, `ResidualTolerance`, `MaxIterations` | `1e-10`, `1e-8`, `80`；求根步长、独立出射矩阵奇异值比检查及最大迭代数。 |
| `Bounds` | `None` 或 `(real_min,real_max,imag_min,imag_max)`；求根的有限矩形边界，初值须在边界内。 |
| `SeedPoint` | `0`；初值所在的采样点下标，从 0 开始。底层从该点沿路径向两侧跟踪，返回顺序仍与 `Path` 一致。 |
| `AdaptiveReference` | `False`；启用后，每次尝试使用初值实部重设出射锚点，并在预测根附近自动重试，适用于跨较宽频段的被动结构。未设置 `Bounds` 时，初值会略移到复频下半平面。 |
| `SearchRange` | `None` 或 `(k0_min,k0_max)`，单位 rad/µm，须满足 `0 < k0_min < k0_max`；每条分支在预测或求得的实部越界后停止该方向的跟踪。初值必须在范围内；这不是绘图范围，也不是区间内全部极点搜索。 |

`ResonanceBands` 的数值结果按 `(路径点,能带)` 排列：

| 属性/方法 | 含义 |
| --- | --- |
| `k0` | 复 `omega/c`，rad/µm；失败点为复 NaN。 |
| `frequency_thz`, `wavelength_um` | `real(k0)*c/(2*pi)` THz 和 `2*pi/real(k0)` µm。 |
| `quality_factor` | 衰减极点 `-real(k0)/(2*imag(k0))`；包含辐射及材料损耗，非衰减根为 NaN。 |
| `residual` | 出射匹配矩阵最小/最大奇异值比；不代表 Fourier 截断误差。 |
| `overlap`, `resolved`, `status` | 本点的模态匹配置信信息；首个成功模态的 overlap 为 1。 |
| `bloch_vectors`, `distance`, `vertex_indices`, `labels`, `period_um` | 约化 Bloch 路径、按实际倒空间度量的累计距离 rad/µm、顶点位置、标签和周期。 |
| `mode(Point,Band)` | 取保留的 `ResonanceMode`；要求 `StoreModes=True`，失败点抛出异常。 |
| `plot(ax=None, quantity="frequency_thz", length_um=None, show_unresolved=True, **kwargs)` | 返回 Matplotlib Axes；也支持 `normalized_frequency` 和 `quality_factor`。归一化频率为 `real(k0)*length_um/(2*pi)`，默认长度为 Px。 |

`ResonanceBands` 对象的数组字段完整为 `k0`、`frequency_thz`、`wavelength_um`、
`quality_factor`、`residual`、`overlap`、`resolved`、`status`、`bloch_vectors`、
`distance`、`vertex_indices`、`labels`、`period_um`；前八项 shape 为
`(Nk,Nb)`（`resolved` 为 bool、`status` 为字符串），`bloch_vectors.shape==(Nk,2)`，
`distance.shape==(Nk,)`，`vertex_indices.shape==(P,)`，`labels` 为 `tuple[str,...]`，
`period_um` 为长度 2 的 tuple。`StoreModes=True` 时另有 `modes: list`，长度
`Nk*Nb`，元素为 `ResonanceMode` 或失败点的 `None`；否则 `modes` 为空列表。

`status="ok"` 表示本点求根和局部匹配通过；`low_overlap`、`ambiguous_assignment`
和 `degenerate_subspace` 对应有限根但分支身份未确认，`resolved=False`。
`missing_or_duplicate_root` 表示未找到独立候选根；其他状态保存该点的异常原因。
`outside_search_range` 表示分支已离开 `SearchRange`，该方向的后续点保留 NaN。
`root_left_search_neighborhood` 表示自动重试未找到预测根附近的候选；可增加路径采样密度。
扫描在失败点后继续。`resolved` 是局部标志，不保证跨过失败点或简并点后仍保持全局分支身份。
绘图仅连接 resolved 点，未确认的有限根使用叉号；NaN 和未确认点会断开曲线。
半单简并根返回独立零空间基及 `mode.multiplicity`，但单个向量的带号没有唯一意义；
当前不提供简并子空间的全路径平行输运，也不对缺陷极点作简单极点归一化。

**材料与快照。** 常数标量、各向异性 epsilon/mu 张量直接复用。
凡实际使用的色散材料，必须通过 `MaterialModels` 提供解析复频模型，回调输入为复
`k0`（rad/µm），输出 epsilon 标量/NumPy 3×3 张量，或 `(epsilon,mu)` 二元组。
只返回 epsilon 时 mu 默认 1。实波长 NK 表及原有实频材料模型不会被静默冻结后用于复频求根。

```python
# 示意 Drude 模型；wp/gamma 与 k0 同单位，参数应来自所用材料的拟合。
wp, gamma, eps_inf = 9., .08, 2.
analytic_models = {'film': lambda k0: eps_inf-wp**2/(k0*(k0+1j*gamma))}
problem = sim.prepareResonance(ReferenceWavelength=1.,
                               MaterialModels=analytic_models, Subdivisions=2)
bands = sRCWA.resonanceBands(problem, [6.3-1.1j],
                            Path=[(0,0),(.1,0)], Labels=['Γ','X'])
```

`prepareResonance` 复制几何、材料、谐波基和 Fourier 设置；之后修改原 Simulation
或传入的材料映射字典不会改变已准备的配置。回调自身捕获的可变数据仍由调用方管理。
传入准备好的 `ResonanceProblem` 时，材料、参考波长和分段配置应在准备阶段设定。
上下端口须各向同性，且参考频率处具有正实无损 epsilon/mu；有限层厚度须正。
理想导体边界不支持该复频本构路径。

**收敛与范围。** 这是由初值指定的共振分支扫描，不能保证找齐频率区间中的所有极点，
也不能据此认证完整带隙。增加初值、Fourier 阶数、路径密度和传播分段数分别检查结果稳定性。
厚层及强衰减材料使用分段驻留稠密匹配，高 Fourier 阶数可能昂贵。
出射支路割线和 Rayleigh 锚点会被拒绝并记录；可以调整参考波长或路径后复算。
自动导数检查会在靠近截止时缩小差分步长，避免初始差分模板跨过支路边界；
精确截止点仍不支持，非解析材料回调仍需通过实、虚方向导数一致性检查。
场快照支持非零 Bloch，现有 QNM 归一化仍要求零 Bloch、互易本构及简单极点，
见[复频率谐振](spectrum_api.md#复频率谐振)。

## 坐标映射与专用倾斜传播

从 `sRCWA.modes` 导入。下表的 `/` 表示按位置调用；`N` 为二维保留谐波数。

| 签名 | 返回值与约束 |
| --- | --- |
| `conv1D(Boundaries, Values, Order, Period)` | 基 `-Order..Order` 上的复卷积矩阵；边界严格递增、覆盖一个周期，`len(Boundaries)=len(Values)+1`。关键字首字母保持大写。 |
| `CoordinateMap(period, center, width, strength=0)` | 一维映射对象，四个构造参数均为只读属性；`period>0`，`0<=width<=period`。 |
| `map.coefficients(values, /)` | 按输入形状返回复 Fourier 系数，输入为无量纲 Fourier 阶次差。 |
| `map.derivative(wavevectors, *, apodize=True)` | 返回映射导数矩阵；输入为按相邻间隔 `2*pi/period` 排列的一维复波矢（rad/um）。 |
| `map.physical(values, /)`、`map.numerical(values, /)` | 实数数组输入；返回同形状复物理坐标/实数数值坐标。逆变换只支持 `strength=0`。 |
| `invOp(boundaries, epsilon, mu_x, mu_z, *, order, period, wavelength, bloch=0, angle_deg=0, coordinate_map=None)` | 返回 `(operator,beta)`；令 `L=2*order+1`，形状为 `(2L,2L)` 和 `(L,)`。 |
| `invS(boundaries, epsilon, mu_x, mu_z, *, thickness, order, period, wavelength, bloch=0, angle_deg=0, coordinate_map=None, top=(1,1), bottom=(1,1))` | 字典 `S11/S12/S21/S22/top_modes/bottom_modes/eigenvalues/beta/eigen_residual`。S 块为 `(L,L)`。 |
| `cascade(upper, lower, /)` | 对含四个复 S 块的字典作 Redheffer 级联；相接模式、参考面和归一化须一致。 |
| `sToG(s, /)` | 四个 S 块转为广义约束字典 `G1/G2/n1/n2/n3/n4`，支持矩形端口。 |
| `cascadeG(upper, lower, /)` | 用内部约束的左零空间直接级联 G，不要求中间结构存在唯一 S；相接模式基须一致。 |
| `gToS(g, /)` | 将 G 转为 S；允许冗余约束，外部响应不唯一或入射振幅受额外约束时抛出异常。 |
| `translateS(s, orders, shift, period)` | 将整个物体横向平移 `(dx,dy)`，返回新的 S 字典；shift、period 单位均为 µm，period 的两个分量须正且有限。 |
| `translateG(g, orders, shift, period)` | 对 G 约束施加同一物体平移，无需求逆或转为 S，保留冗余及退化约束。 |
| `mapK(orders, *, period, wavelength, bloch=(0,0), maps=(None,None))` | 返回两个 `(N,N)` 的 `Kx/Ky`；`orders` 可为 `(N,2)` 整数数组或 `harmonicBasis()` 结果。 |
| `maxwell(tensors, kx, ky, /)` | 从 Li 张量块与 `(N,N)` 波矢矩阵建立 `(4N,4N)` Maxwell 算子。 |
| `mapModes(tensors, *, period, wavelength, bloch=(0,0), maps=(None,None))` | 返回 `MappedModes`，只读 `gamma` 为 `(4N,)`、`vectors` 为 `(4N,4N)`、`residual` 为标量。 |
| `MappedStack(tensors, *, period, wavelength, bloch=(0,0), maps=(None,None), reconstruction="Fourier", tilt=(0,0))` | `tensors` 包含两个半空间和中间有限层，`modes` 为各层模态列表；Continuous 需要材料几何，共同倾斜需要实 Bloch 且无 compactification。 |
| `mapped.scattering(thicknesses, /)` | 传入全部有限层的非负厚度，返回四个 `(2N,2N)` S 块字典。 |

这些低层 Python 返回值的字段和类型固定为：`conv1D` 返回
`complex128[L,L]`；`invOp` 返回 `(operator: complex128[2L,2L], beta: complex128[L])`；
`invS` 返回字典 `S11/S12/S21/S22: complex128[L,L]`、`top_modes/bottom_modes:
complex128[2L,2L]`、`eigenvalues: complex128[2L]`、`beta: complex128[L]`、`eigen_residual: float`。
`sToG`/`cascadeG`/`gToS` 的 G 字典完整键为 `G1: complex128[C,n1+n4]`、
`G2: complex128[C,n3+n2]`、`n1/n2/n3/n4: int`；`gToS` 返回 `S11/S12/S21/S22`
四个复矩阵，没有附加端口元数据。`mapK` 返回 `(Kx,Ky)` 两个 `complex128[N,N]`，
`maxwell` 返回 `complex128[4N,4N]`。

`mapModes` 返回 `MappedModes` 对象，完整属性为 `gamma: complex128[4N]`、
`vectors: complex128[4N,4N]`、`residual: float`。`mapped.scattering` 返回
恰好四键 `S11/S12/S21/S22` 的字典，每块 shape `(2N,2N)`；输入 thicknesses
长度必须等于有限层数。`CoordinateMap` 的公开只读属性为 `period/center/width/strength`
四个 `float`；`coefficients` 按输入 shape 返回 `complex128`，`derivative` 返回
`complex128[M,M]`，`physical/numerical` 分别返回与输入 shape 相同的 complex/real 数组。

`uniformFourier(epsilon, mu=1, *, orders=((0,0),))` 返回固定六个顶层字段：
`li_eps_q`、`li_mu_q`（各为恰含 `xx,xy,xz,yx,yy,yz,zx,zy,zz` 九键的字典，
每键 `complex128[N,N]`）、`li_eps_q_zz_inverse`、`li_mu_q_zz_inverse`
（`complex128[N,N]`）、`orders`（原输入谐波序列）和 `field_grid`。`field_grid`
是固定键 `x,y,origin,epsilon,mu` 的字典，其中 `x/y` 为 `(-.5,.5)` 坐标元组、
`origin=(0,0)`，`epsilon/mu` 为 `complex128[1,3,3]`；`epsilon`/`mu` 输入可为复标量
或 `3×3` 复张量，标量按各向同性张量扩展。

G 的本地约定为
`G1 @ [top_in; bottom_out] = G2 @ [top_out; bottom_in]`；
`n1/n2` 是顶部/底部入射通道数，`n3/n4` 是顶部/底部出射通道数。
因此 `G1.shape=(constraints,n1+n4)`，`G2.shape=(constraints,n3+n2)`。
端口排列按传输方向定义，不能直接把内部数组当成本地字典。
算法使用 G 矩阵路径消去内部约束，并使用复 SVD 判秩及行均衡；
内部封闭共振的振幅不唯一时，外部 S 仍可能唯一。该低层接口不自动更换常规整栈求解器。

```python
from sRCWA import sToG, cascadeG, gToS

combined = gToS(cascadeG(sToG(upper_s), sToG(lower_s)))
```

`translateS/translateG` 使用平移矩阵更新 S 与 G，沿本地 x/y 正方向移动物体，
不移动参考面或改变 z 约定。`orders` 接受 `(N,2)` 整数数组或 `harmonicBasis()`
的结构化数组，保留原顺序且不允许重复。四个端口须使用同一完整 Fourier 谐波列表，
通道数可为标量的 `N` 或双偏振的 `2N`；后者排列为 `[偏振1全部谐波; 偏振2全部谐波]`。
适用于常规均匀外部介质的 S 端口；对称约化基、任意混合模态基及不同端口选择不能直接使用。
尺寸不符会报错，调用方须确保端口的物理基满足上述约定。

令 `D[j]=exp(i*2*pi*(m[j]*dx/Px+n[j]*dy/Py))`，平移后的每个 S 块为
`D⁻¹ Sij D`，G 的两个矩阵则右乘按端口重复的 `D`。共同 Bloch 相位在 S 中抵消，
在 G 中只是可约去的整体约束因子，因此无需传入入射角。算法不求本征模、不作矩阵求逆，
位移先按周期化简；整周期位移返回等价矩阵。返回字典保留其他元数据，输入矩阵不被修改。
仅变换散射/约束矩阵，不生成新的几何或近场采样对象。

```python
from sRCWA import translateS, cascade

orders = sim.harmonicBasis()  # 与准备时的基相同
base = prepared.scattering()  # 默认返回完整端口的 S 矩阵字典
shifted = translateS(base, orders, shift=(.13, -.17), period=(1., 1.2))
# 相接端口的材料、模态基与归一化必须一致。
combined = cascade(upper_s, shifted)
```

C++ 对应 `translateSMatrix/translateGMatrix(matrix, orders, shiftUm, periodUm)`。
平移不改变单个入射衍射通道的 R/T 总效率，但会改变衍射相位及多个错位模块的级联响应。

`tensors` 使用 `layerFourierMatrices` 的 `li_eps_q/li_mu_q` 与两个 zz 逆块；
求模态/建栈时还需 `orders`。这里 `bloch` 是 `k_phys*period/(2*pi)`，
`beta` 为 rad/um；`Kx/Ky` 与 `MappedModes.gamma` 为除以 `k0` 后的无量纲量。

```python
from sRCWA.modes import CoordinateMap, invS

tilted = invS(
    [-.5, -.16, .30, .5], [1, 4+.04j, 1], [1, 1.2+.01j, 1], [1, 1.2+.01j, 1],
    thickness=.19, order=3, period=1, wavelength=.83, bloch=.13, angle_deg=31,
)
mapping = CoordinateMap(period=1, center=.5, width=.2, strength=.6)
```

`invOp(boundaries, epsilon, mu_x, mu_z, *, order, period, wavelength,
bloch=0, angle_deg=0, coordinate_map=None)` 及 `invS` 的 TE 物理参数依次为
εy、μx、μz；状态为 `[F,q]`，`F=Ey`，`q=(1/(k0 μx))*dF/dz`。
TM 通过 ε/μ 对偶，F=Hy。`top/bottom=(epsilon,mu)` 为外部标量介质参数。
无映射时外部 F 归一化为 1；与 C++ S 比较需按其 W 归一化转换。

倾斜使用旋转后的各向异性算子和底面 Fourier 平移，没有将层离散成 staircase。
倾斜与坐标映射联用会拒绝；截止或增益导致方向无法可靠划分时也会报错。
`CoordinateMap` 的 center 是物理无穷远的数值像，width 是实映射区间长度，strength 对应
复映射强度。`physical/numerical` 提供坐标正反变换；材料几何应在数值坐标中指定。

二维矢量映射复用现有 Li Fourier 块：

```python
from sRCWA.modes import MappedStack

mapped_sim = sRCWA.new(Lattice=(1, 1), Orders=(1, 1))
mapped_sim.setMaterial('air', 1)
mapped_sim.setMaterial('fill', 4+.02j)
mapped_sim.addLayer('top_reference', 0, 'air')
mapped_sim.addLayer('pattern', .2, 'air')
mapped_sim.setRegionRectangle('pattern', 'fill', Center=(.03, -.04), Angle=0,
                              Halfwidths=(.22, .26))
mapped_sim.addLayer('bottom_reference', 0, 'air')
tensors = [mapped_sim.layerFourierMatrices(name, .83)
           for name in ('top_reference', 'pattern', 'bottom_reference')]
mapped = MappedStack(tensors, period=(1, 1), wavelength=.83,
                     maps=(mapping, CoordinateMap(1, .5, .3, .7)))
mapped_s = mapped.scattering([.2])
```

`tensors` 按顶部外介质、有限层、底部外介质排列；所有层使用相同有序 Fourier 基。
`MappedStack.modes` 提供 gamma、vectors 和归一化特征方程 residual；S 的外端口是这些映射
本征基。映射须延伸到外部介质，不能直接套用普通平面波衍射效率归一化。
除一维不变量倾斜传播外，`MappedStack(..., tilt=(sx,sy))` 现支持共同恒定剪切
`epsilon(x-sx*z,y-sy*z)` / `mu(x-sx*z,y-sy*z)` 的二维倾斜纹理。
sx/sy 为 dx/dz、dy/dz（不是角度）；输入纹理均以全局 z=0 为参考。
Maxwell 传播算子增加 `(sx*Kx+sy*Ky)` 的四个对角块，物理场采样使用剪切后的坐标。
所有层包括端口共用剪切基，返回 S/模态振幅也在该基中；均匀外介质物理场不因剪切改变。
倾斜要求 Fourier 场恢复、实横向 Bloch 且不可与非零宽度 compactification 组合。
现有 Continuous 恢复假设竖直材料界面，未加入倾斜法向的纵横场耦合，因此非零 tilt 与
Continuous 组合会明确报错。不同层独立倾角、曲面倾斜
及任意旋转晶格不是这一接口的范围。切片对照需把每片纹理平移到其中心 z。

`MappedStack(..., reconstruction="Fourier")` 可选择 `"Continuous"`，后者复用普通 RCWA
的 Li 局部恢复，要求每层携带 `field_grid`。`layerFourierMatrices` 现在提供该几何快照
及 Li 元数据；不透明矩阵仍可求 Fourier 场，但不能据其推断局部材料损耗。

`MappedStack.solve(thicknesses, *, top=(), bottom=(), sheets=(), memory_budget=0, directory="", block_size=128)` 冻结厚度、双侧模态激励及面电流源，
返回 `MappedFieldSolution`。每侧输入为长度 `2N` 的复振幅；空序列表示该侧无入射。
`top` 对应顶部 `modes[0].vectors` 的前 `2N` 列，`bottom` 对应底部
`modes[-1].vectors` 的后 `2N` 列。它们不是 TE/TM 排序的电场振幅。
复杂 Bloch 或复材料下沿用映射模态的衰减方向分组；不要自行按 gamma 的实部正负重排输入。
快照共享只读模态及纵向恢复算子，只求一次层间振幅；原 `MappedStack` 销毁后仍可使用。

`sheets` 是字典序列，每项含 `z`、`currents`，可选 `host=(epsilon,mu)`；不接受其他键。
`z` 为从顶部界面起算的微米深度，
允许 `0 <= z <= sum(thicknesses)`，包括材料界面和零总厚度栈的 z=0。
`currents` 为 `(N,4)` 复数组，列顺序 `Jx,Jy,Mx,My`；也可传 `(N,6)`，顺序
`Jx,Jy,Jz,Mx,My,Mz`。行序与构建栈的 `orders` 完全一致。
存在非零 Jz/Mz 时须给出显式 host（标量或完整 3×3 张量），其 zz 分量必须非零。
法向源通过完整映射 Kx/Ky 产生跳跃，并保留 host 的 xz/yz 本构耦合。
这些是数值 x/y 坐标下、与场相同 Bloch 相位约定的面电流 Fourier 系数，
不是模态振幅；不自动做物理空间源投影或 Jacobian 加权。
H 为 `Z0*H_SI` 时，电面电流 J 为 `Z0*J_SI`，磁面电流 M 保持电场单位。
下侧减上侧的切向跳跃为 `(-My, Mx, Jy, -Jx)`，依次对应 `Ex,Ey,Hx,Hy`。
同深度多源先相干求和；内部源面只分段传播，复用已有本征模。零厚度层合并为单个界面。
未提供源和入射时返回零场；多源与双侧照明可同时输入。

| 快照接口 | 返回值及约定 |
|---|---|
| `reflected`、`transmitted` | 顶部向上、底部向下的复模态振幅，形状 `(2N,1)`，包含双侧照明及面电流源的相干叠加。 |
| `fields(points, *, physical_coordinates=False, upper_trace=False)` | `(P,6)` 复数组，顺序 `Ex,Ey,Ez,Hx,Hy,Hz`。H 为阻抗归一化；z 向下，有限层起点 z=0；界面/源面点默认返回下侧迹，`upper_trace=True` 返回上侧迹；非界面点不受该选项影响。 |
| `poynting(points, *, physical_coordinates=False, upper_trace=False)` | `(P,3)` 实数组，局部 `0.5*Re(E×H*)`；包括照明与源的干涉项，迹选择与 `fields` 相同。 |
| `flux(points, weights, *, normal=(0,0,1), physical_coordinates=False, upper_trace=False)` | `sum(weights * Poynting·normal/abs(normal))`。权重须非负并包含物理面积；法向量须非零，迹选择与 `fields` 相同。不会自动添加映射 Jacobian，也不默认归一化为 R/T。 |
| `powerDensity(points, *, physical_coordinates=False, upper_trace=False)` | 字典 `loss: (P,2)`（电、磁损耗），`poynting: (P,3)`；完整张量公式 `k0/2 Im(E†εE)`、`k0/2 Im(H†μH)`，每微米。需材料网格及实映射。 |
| `boundaries`、`source_depths` | 分段界面与非零净源跳跃所在深度的只读副本。 |

`mapped.projectIncident(points, fields, *, bottom=False, physical_coordinates=False, weights=(), reference_z=0)`
将 `(P,4)` 的 `Ex,Ey,Hx,Hy` 样本拟合到指定侧的入射模态空间。返回
`coefficients: (2N,1)`、`rank`、`condition`、`relative_residual`、`singular_values`；
用 `coefficients[:,0]` 作为 solve 的 top/bottom。权重为正拟合权重，秩不足报错；
非零残差表示样本含未解析成分或不满足所选端口的单向 Maxwell 关系。

`mapped.projectCurrents(points, currents, *, physical_coordinates=False, weights=(), reference_z=0)`
拟合 `(P,4/6)` 电流样本，返回同样诊断及 `(N,4/6)` 系数。实物理点先变换为数值点；
这是样本值拟合，权重不是自动进行无限平面积分的 Jacobian。倾斜纹理的两种投影需通过
reference_z 指定样本参考面；底部入射使用总厚度，内部电流使用对应源面深度。

`mapped.pointSheet(position, current, *, physical_coordinates=False, apodization=0, host=None)`
返回可直接传入 sheets 的有限谱点源字典。`current` 为六分量积分源强；未映射时系数为
`current*exp(-i*kxy·position)/(period_x*period_y)`。物理点源额外乘实映射的
`du/dx*dv/dy`，以保持 delta 的积分源强；非负 `apodization` 对整数级次施加 Gaussian 窗。
它是截断 Fourier 点源，不包含无限阶奇异自场或唯一的 LDOS/Purcell 正则化。

`pointSheet` 返回字典的完整键为 `z: float`、`currents: complex128[N,6]`、
`host: (epsilon,mu)`（仅调用者传入非 None 的 host 时存在）；每个电流列顺序为
`Jx,Jy,Jz,Mx,My,Mz`。`projectIncident` 返回
`coefficients: complex128[2N,1]`、`rank: int`、`condition: float`、
`relative_residual: float`、`singular_values: list[float]`；`projectCurrents`
返回同样四个诊断字段及 `coefficients: complex128[N,4]` 或 `[N,6]`，取决于输入列数。

默认 `points` 的 x/y 是数值 Fourier 坐标；`physical_coordinates=True` 通过实映射的
`numerical()` 逆变换采样物理 x/y。未映射轴及零宽映射保持原坐标，不取模丢失 Bloch 相位。
实 compactification 的主物理分支与 `CoordinateMap.numerical` 相同，数值像位于 `[0,period)`。
z 始终使用物理微米坐标。复映射仅允许默认数值坐标 `fields`；物理坐标查询、Poynting 与
通量会拒绝有效宽度非零的复映射。实映射下通量仅表示调用者给定的有限物理积分面，
不是数值单元平均，也不是整个无限平面的总功率。

```python
# 接上面的复映射示例：检查一个顶部映射本征模式的受激数值场。
import numpy as np
top = np.zeros(len(mapped.modes[0].gamma)//2, dtype=complex)
top[0] = 1
excited = mapped.solve([.2], top=top)
six_fields = excited.fields([(0, 0, .05), (.1, .2, .15)])

# 实映射允许物理坐标与明确的物理面积积分。
real_mapped = MappedStack(tensors, period=(1, 1), wavelength=.83,
                         maps=(CoordinateMap(1, .5, .2), None))
real_excited = real_mapped.solve([.2], top=top)
x = np.linspace(-.4, .4, 81, endpoint=False) + .8/162
points = [(float(a), float(b), .1) for a in x for b in x]
flux_z = real_excited.flux(points, np.full(len(points), (.8/81)**2),
                           physical_coordinates=True)
```

以下为独立可运行的真空电面源例子；单位面积总辐射通量为 0.25（阻抗归一化）：

```python
import numpy as np
from sRCWA import new, MappedStack

sim = new(Lattice=(1, 1), Orders=(0, 0))
sim.addLayer('air', 0, 'Air')
vacuum = sim.layerFourierMatrices('air', .8)
stack = MappedStack([vacuum, vacuum, vacuum], period=(1, 1), wavelength=.8)
source = stack.solve([.2], sheets=[dict(z=.1, currents=[[1, 0, 0, 0]])])
plane = [(0, 0, .1)]
above = source.fields(plane, upper_trace=True)
below = source.fields(plane)
np.testing.assert_allclose(below - above, [[0, 0, 0, 0, -1, 0]], atol=1e-12)
supplied = -.5 * ((above[0, 0] + below[0, 0]) / 2).real
outgoing = source.flux([(0, 0, -.1)], [1], normal=(0, 0, -1)) + source.flux([(0, 0, .3)], [1])
np.testing.assert_allclose([supplied, outgoing], [.25, .25], atol=1e-12)
```

一般切向源的局部供能密度为 `-0.5*Re(E_avg·conj(J) + H_avg·conj(M))`，
平均场取源面的上下迹之均值；只使用切向分量。它等于源面下侧减上侧的 z 向
Poynting 通量，包含与外部照明的干涉。需积分时在相同物理采样点使用同一面积权重；
归一化场/电流的功率除以真空阻抗 Z0 后对应 SI 功率密度（面积积分还须换算微米平方）。
复杂映射仍只提供数值场和跳跃条件，不开放源功率解释。

`mappedBalance(solution, bounds, *, order=(10,10,16), splits=((),(),()))` 在明确的三维物理
长方体内积分电/磁损耗、六个外法向面的通量和内部源面下减上的净通量。
`bounds=((xmin,xmax),(ymin,ymax),(zmin,zmax))`；自动在所有层/源面分割 z 积分，
x/y 材料边界需由 splits 指定。返回 electric/magnetic/absorbed/outward/supplied/residual、
face_flux（x-/x+/y-/y+/z-/z+）、intervals 与 sources。

`mappedBalance` 返回普通字典的完整键为：`electric`、`magnetic`、`absorbed`、
`outward`、`supplied`、`residual`（均为 `float`）、`face_flux: float64[6]`、
`intervals: list[dict]` 和 `sources: list[dict]`。每个 `intervals` 元素完整含
`z: tuple[float,float]`、`electric: float`、`magnetic: float`；每个 `sources` 元素
完整含 `z: float`、`supplied: float`。`face_flux` 顺序固定为
`x-,x+,y-,y+,z-,z+`，没有省略或重排字段。
残差为 supplied-outward-absorbed，保留独立积分误差；边界面采用体积内侧迹，恰位于
积分体积边界的源不计入内部供能。法向源的 supplied 是离散正则场跳跃的通量定义，
不是未正则化 delta 自场做功。结果包含 µm² 面积；SI 功率需除 Z0 并乘 1e-12。

六分量恢复使用同源 Li 块；Continuous 的材料网格在数值坐标中定义，物理点查表前先逆映射。
均匀材料的 Fourier 导出现在也携带单网格。复映射区域不能用上述功率接口解释物理吸收。
有限阶映射、空间积分与无限域截取范围均需各自收敛检查，有限积分盒不自动成为全空间功率。
`memory_budget` 控制层间方程矩阵工作区，0 表示关闭；非零至少 4096 字节。
超过预算时使用磁盘分块 LU；最小 LU 面板仍放不下时明确报错。模式、源 RHS/返回场和
材料恢复算子常驻，不是进程总内存上限。普通仿真用 `setFieldMemory(BudgetBytes=0,
Directory="", BlockSize=128)` 配置同一求解器，computationInfo 增加 disk_field_solves/
disk_field_bypasses。秩亏理想导体约束仍使用驻留秩揭示求解并计入 bypass。
Prepared 归档含场预算时写 v3，否则保留 v2；读取兼容 v1/v2/v3，临时目录不跨进程保存。
原生 `MappedStack::solve(heights, top={}, bottom={}, sheets={})` 返回同名快照类型；
`sheets` 为 `std::vector<MappedCurrentSheet>`，包含 z、currents 和可选 `pair<Tensor3,Tensor3> host`。
`fields`、`poynting`、`flux`、`powerDensity` 的最后两个参数为 physicalCoordinates、upperTrace。
原生内存策略通过 `ComputationOptions.fieldMemory` 与 `ComputationScope` 设置。

## Asymmetric Fourier ranges and Bloch eigenmodes

```python
S.setHarmonicRanges(X=(-10, 20), Y=(-1, 2))  # inclusive bounds
texture = S.layerEigenmodes(Layer="grating", BlochVector=(0.1, 0.0))
cell = S.blochModes(BlochVector=(0.1, 0.0), Wavelength=1.2, Branch=0)
neff = cell.effective_indices
fields = cell.fields(Mode=0, Points=[(0, 0, 0), (0, 0, .1)])
periodic = cell.fields(Mode=0, Points=[(0, 0, .1)], PeriodicPart=True)
bands = S.bandStructure(Wavelengths=[1.0, 1.1, 1.2],
                           BlochVectors=[(0, 0), (.1, 0)])
```

Ranges contain all integer pairs in the specified rectangle and must include
zero in each direction. They may have even or odd counts. `setHarmonicOrders`
restores the symmetric convention and defaults to a rectangular basis.
Use `sim.setHarmonicOrders(4, 4, Truncation="Circular")` for a circular cutoff;
`sim.setHarmonicOrders(4, 4)` switches back to the default rectangle.
`setHarmonicRanges` always selects its explicit full rectangle.
All convolution matrices, wavevectors,
source/field reconstruction and zero-order indexing use the actual basis.
Ordered Li factorization uses the actual rectangular extent before inversion;
it does not invert a larger symmetric matrix and crop the result. Explicit
mirrors incompatible with this basis raise an error. The C++ equivalents are
`HarmonicRanges`, `makeHarmonicBasisRanges`, and `RcwaSolver::setHarmonicRanges`.

`BlochVector` is the real or complex pair `(kx*period_x/(2*pi),
ky*period_y/(2*pi))`, independent of the incident planewave angles. The current
wavelength is used when `Wavelength` is omitted. `layerEigenmodes` returns
the **unfolded** `kz/k0` values of a layer extended uniformly along z. Its field
origin is that layer's top and its z coordinate may extend beyond the original
finite thickness. It supports dielectric epsilon/mu tensors; conductor
waveguide eigenvalues remain available as `layerModes()['aperture_gamma']`.
Reference-port vectors are never presented as conductor aperture eigenmodes.

`blochModes` repeats the complete finite stack along z, whose total positive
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
invertible transmission `S12`. Its blocks are not an internal port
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

`ModeSolution` 的 Python 属性完整如下：

| 属性 | 类型/形状 | 含义 |
| --- | --- | --- |
| `effective_indices` | `list[complex]` | 展开后的 `kz/k0` 或单元 Bloch 有效折射率。 |
| `tangential_modes` | `complex128[4N,M]`（后端保留布局） | z=0 切向 Fourier 模态列，按求解器端口基排列。 |
| `fluxes` | `list[float]` | 各模态中心截面平均 z 向通量。 |
| `directions` | `list[int]` | `+1/-1/0` 的衰减或传播方向诊断。 |
| `finite` | `list[bool]` | 根是否有限且可用于场恢复。 |
| `multipliers` | `list[complex]` | `blochModes` 的单元传播因子；`layerEigenmodes` 为空列表。 |
| `residuals` | `list[float]` | QZ/周期匹配残差；层模态为空列表。 |
| `period_z_um` | `float` | 周期栈总厚度；层模态为 `0.0`。 |
| `wavelength_um` | `float` | 求解波长。 |

`ModeSolution.fields(Mode, Points, PeriodicPart=False)` 返回 `complex128[P,6]`，列
固定为 `Ex,Ey,Ez,Hx,Hy,Hz`；`Mode` 是 0 起始模态索引，`Points` 为 `(P,3)`。
非有限模态的 `fields` 会报错，`PeriodicPart` 只移除 Bloch 相位，不改变数组形状。

Columns are normalized to unit Euclidean norm of the tangential Fourier field
at z=0, with the largest component real and positive. These are eigenmodes,
not unit-incident or unit-power scattering responses. Eigenvectors within
degenerate subspaces need not have reproducible individual polarizations.
`fluxes` gives centered-cell mean `0.5*Re(Ex*conj(Hy)-Ey*conj(Hx))` at z=0;
complex transverse Bloch vectors use analytical mixed-harmonic overlap
integrals. `directions` is +1/-1 for decay toward positive/negative z, otherwise
the flux sign, and 0 when unresolved. This is a local sorting diagnostic,
not a causal continuation prescription for active media.

`fields` returns an `(Npoints,6)` complex array ordered Ex,Ey,Ez,Hx,Hy,Hz.
Longitudinal components use the same factorized material operators as Maxwell's
eigensystem. A repeated-cell solution propagates within the cell using stable
scattering amplitudes and applies its Bloch factor outside that cell, including
negative z. Exact interfaces use the lower material side. `PeriodicPart=True`
removes `exp(i*(kx*x+ky*y+kz*z))`; it returns a function periodic in all repeated
directions and avoids multiplying separately overflowing cell factors.
Snapshots retain solved modes/operators, so multiple field samples do not
repeat an eigensolve, and simulation reconfiguration does not alter old results.

`bandStructure` computes the complex dispersion **kz(omega,kx,ky)**. Its
`effective_indices` and `residuals` arrays have shape
`(len(Wavelengths), len(BlochVectors), mode_count)` and include all sectors:

```python
bands = S.bandStructure(
    Wavelengths=np.linspace(.7, 1.6, 101), BlochVectors=[(0, 0), (.1, 0)],
    Track=True, Unwrap=True, Branch=0, TrackingAxis="Wavelength",
    DegeneracyTolerance=1e-7, MinimumOverlap=.5)
velocity = S.groupVelocity(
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
`blochModes` result), `overlaps`, `cluster_sizes`, `cluster_ids` (local cluster
labels), and `resolved`. Rank loss, insufficient overlap, or competing clusters
mark a label unresolved; that uncertainty persists downstream. The first
sample chooses a deterministic gauge within each degenerate space, not a unique
physical polarization. Finite samples cannot certify a crossing hidden between
points; refine the path and check label convergence. Unwrapping also assumes
adjacent physical kz changes are smaller than half a reciprocal period.
Unresolved roots retain NaN values. Returned wavelengths, transverse vectors,
branch, tracking axis and ordering record the scan convention.

`groupVelocity` evaluates the local vector gradient `grad_k(omega)/c` without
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
All perturbed assemblies retain the simulation's cascade memory budget and
statistics. `setScatteringMemory` therefore also applies to the derivative
cascades, and `computationInfo()["disk_cascades"]` includes them. The budget
still excludes resident modes, pencil matrices and the QZ eigensolve.

Regression checks compare homogeneous electric/magnetic dispersion and the
built-in Drude model with analytic derivatives. Absorbing media or complex
transverse Bloch vectors retain complex dispersion velocities rather than
reporting real group velocities; a nonsmooth material-table knot is rejected
when its one-sided slopes fail the derivative tolerance.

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

## 前端调用返回值逐项表

N 为二维谐波数，M 为模态数（通常 4N），L=2*order+1 为一维基数，P 为采样点数，W/B 为波长/Bloch 点数，Nk/Nb 为共振路径点/分支数。数组记为 dtype[shape]，列表为实际 Python list。

| 调用 | 返回类型 | 完整字段表 / 元素 |
| --- | --- | --- |
| `Simulation.layerEigenmodes(...)` | `ModeSolution` | [模态对象完整字段](#模态对象完整字段) |
| `Simulation.blochModes(...)` | `ModeSolution` | 模态对象完整字段 |
| `ModeSolution.fields(...)` | `complex128[P,6]` | Ex,Ey,Ez,Hx,Hy,Hz |
| `Simulation.bandStructure(...)` | `dict` | [能带跟踪完整字段](#能带跟踪完整字段) |
| `Simulation.groupVelocity(...)` | `dict` | [群速度完整字段](#群速度完整字段) |
| `resonanceBands(...)` | `ResonanceBands` | [共振能带完整字段](#共振能带完整字段) |
| `Simulation.resonanceBands(...)` | `ResonanceBands` | 共振能带完整字段 |
| `ResonanceBands(...)` | `ResonanceBands` | 从 data/labels 包装；算法输出字段见下表 |
| `ResonanceBands.mode(...)` | `ResonanceMode` | [共振模态对象字段](spectrum_api.md#共振模态对象字段) |
| `ResonanceBands.plot(...)` | `matplotlib.axes.Axes` | 绘图坐标轴；第三方对象无本库数值字段 |
| `conv1D(...)` | `complex128[L,L]` | 卷积矩阵 |
| `invOp(...)` | `tuple[ndarray,ndarray]` | [0]:complex128[2L,2L] 算子；[1]:complex128[L] beta |
| `invS(...)` | `dict` | [一维散射完整字段](#一维散射完整字段) |
| `cascade(...)` | `dict` | [四块散射字段](#四块散射字段) |
| `gToS(...)` | `dict` | 四块散射字段；不附带 n1/n2/n3/n4 |
| `sToG(...)` | `dict` | [广义约束字段](#广义约束字段) |
| `cascadeG(...)` | `dict` | 广义约束字段 |
| `translateS(...)` | `dict` | 四块散射字段，额外输入元数据键原样保留 |
| `translateG(...)` | `dict` | 广义约束字段，额外输入元数据键原样保留 |
| `uniformFourier(...)` | `dict` | [均匀 Fourier 字段](#均匀-fourier-字段) |
| `mapK(...)` | `tuple[ndarray,ndarray]` | [0]:Kx、[1]:Ky，各 complex128[N,N] |
| `maxwell(...)` | `complex128[4N,4N]` | Maxwell 算子 |
| `CoordinateMap(...)` | `CoordinateMap` | [坐标映射对象字段](#坐标映射对象字段) |
| `CoordinateMap.coefficients(...)` | `complex128[input.shape]` | Fourier 系数 |
| `CoordinateMap.derivative(...)` | `complex128[M,M]` | M=len(wavevectors) |
| `CoordinateMap.physical(...)` | `complex128[input.shape]` | 物理坐标 |
| `CoordinateMap.numerical(...)` | `float64[input.shape]` | 数值坐标 |
| `mapModes(...)` | `MappedModes` | [映射模态字段](#映射模态字段) |
| `MappedStack(...)` | `MappedStack` | 公开数据属性 modes:list[MappedModes]，含上下半空间 |
| `MappedStack.scattering(...)` | `dict` | 四块散射字段，各块 (2N,2N) |
| `MappedStack.solve(...)` | `MappedFieldSolution` | [映射场快照字段](#映射场快照字段) |
| `MappedStack.pointSheet(...)` | `dict` | [点源面字段](#点源面字段) |
| `MappedStack.projectIncident(...)` | `dict` | [映射投影字段](#映射投影字段) |
| `MappedStack.projectCurrents(...)` | `dict` | 映射投影字段，系数形状随输入列数 |
| `MappedFieldSolution.fields(...)` | `complex128[P,6]` | Ex,Ey,Ez,Hx,Hy,Hz |
| `MappedFieldSolution.poynting(...)` | `float64[P,3]` | Px,Py,Pz |
| `MappedFieldSolution.flux(...)` | `float` | 加权净通量 |
| `MappedFieldSolution.powerDensity(...)` | `dict` | [映射功率字段](#映射功率字段) |
| `mappedBalance(...)` | `dict` | [映射积分平衡字段](#映射积分平衡字段) |

### 模态对象完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `effective_indices` | `list[complex]` | M 项 kz/k0 |
| `multipliers` | `list[complex]` | blochModes 为 M 项；单层模态为空列表 |
| `residuals` | `list[float]` | 周期模态残差；单层路径可为空 |
| `fluxes` | `list[float]` | M 项有符号 z 通量 |
| `directions` | `list[int]` | M 项方向标志 |
| `finite` | `list[bool]` | M 项有限性标志 |
| `tangential_modes` | `complex128[4N,M]` | 切向模态列 |
| `period_z_um` | `float` | z 周期；单层模式为 0 |
| `wavelength_um` | `float` | 波长 µm |

### 能带跟踪完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `effective_indices` | `complex128[W,B,4N]` | kz/k0 |
| `overlaps` | `float64[W,B,4N]` | 匹配重叠 / 残差 |
| `residuals` | `float64[W,B,4N]` | 匹配重叠 / 残差 |
| `resolved` | `bool[W,B,4N]` | 是否已解析 |
| `mode_indices` | `int64[W,B,4N]` | 原模态索引 |
| `cluster_ids` | `int32[W,B,4N]` | 局部簇编号 / 大小 |
| `cluster_sizes` | `int32[W,B,4N]` | 局部簇编号 / 大小 |
| `wavelengths_um` | `list[float]` | 长度 W |
| `bloch_vectors` | `list[list[complex]]` | B×2 约化波矢 |
| `tracking` | `bool` | 跟踪 / 实际启用解缠 |
| `unwrap` | `bool` | 跟踪 / 实际启用解缠 |
| `branch` | `int` | 对数分支 |
| `tracking_axis` | `str` | Wavelength/BlochVector |
| `ordering` | `str` | 排序约定说明 |

### 群速度完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `dispersion_velocity_over_c` | `complex128[M,3]` | 色散速度 / 群速度 / kz 导数，列按 x/y/z 或导数约定见群速度正文 |
| `group_velocity_over_c` | `complex128[M,3]` | 色散速度 / 群速度 / kz 导数，列按 x/y/z 或导数约定见群速度正文 |
| `kz_derivatives` | `complex128[M,3]` | 色散速度 / 群速度 / kz 导数，列按 x/y/z 或导数约定见群速度正文 |
| `estimated_error` | `list[float]` | M 项误差 |
| `derivative_valid` | `list[bool]` | M 项导数有效性 / 传播性 |
| `propagating` | `list[bool]` | M 项导数有效性 / 传播性 |
| `status` | `list[str]` | M 项状态 |
| `effective_indices` | `list[complex]` | M 项有效折射率 |
| `mode_vectors` | `complex128[4N,M]` | 导数使用的模态列 |
| `wavelength_um` | `float` | 波长 |
| `bloch_vector` | `list[complex]` | 两分量约化波矢 |

### 共振能带完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `k0` | `complex128[Nk,Nb]` | 复频率 |
| `frequency_thz` | `float64[Nk,Nb]` | 实频率 / 波长 / Q / 残差 / 重叠 |
| `wavelength_um` | `float64[Nk,Nb]` | 实频率 / 波长 / Q / 残差 / 重叠 |
| `quality_factor` | `float64[Nk,Nb]` | 实频率 / 波长 / Q / 残差 / 重叠 |
| `residual` | `float64[Nk,Nb]` | 实频率 / 波长 / Q / 残差 / 重叠 |
| `overlap` | `float64[Nk,Nb]` | 实频率 / 波长 / Q / 残差 / 重叠 |
| `resolved` | `bool[Nk,Nb]` | 分支匹配是否确认 |
| `status` | `ndarray[str][Nk,Nb]` | 状态字符串，字符宽度取决于状态文本 |
| `bloch_vectors` | `float64[Nk,2]` | 约化路径 |
| `distance` | `float64[Nk]` | 累计倒空间距离 |
| `vertex_indices` | `ndarray[int][顶点数]` | 顶点索引 |
| `labels` | `tuple[str,...]` | 顶点标签 |
| `period_um` | `tuple[float,float]` | 晶格周期 |
| `modes` | `list[ResonanceMode 或 None]` | StoreModes=True 时 Nk*Nb 项，否则空列表 |

### 四块散射字段

n1/n2 为顶部/底部入射通道数，n3/n4 为顶部/底部出射通道数。返回值只有四个键；translateS 还保留输入中的任意额外元数据字段及其原类型。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `S11` | `complex128[n3,n1]` | 顶部入射到顶部出射 |
| `S12` | `complex128[n3,n2]` | 底部入射到顶部出射 |
| `S21` | `complex128[n4,n1]` | 顶部入射到底部出射 |
| `S22` | `complex128[n4,n2]` | 底部入射到底部出射 |

### 广义约束字段

translateG 保留输入的任意额外键及原类型；其余两个 G 生成函数只返回此六键。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `G1` | `complex128[C,n1+n4]` | C 个约束 |
| `G2` | `complex128[C,n3+n2]` | C 个约束 |
| `n1` | `int` | 顶入 / 底入 / 顶出 / 底出端口数 |
| `n2` | `int` | 顶入 / 底入 / 顶出 / 底出端口数 |
| `n3` | `int` | 顶入 / 底入 / 顶出 / 底出端口数 |
| `n4` | `int` | 顶入 / 底入 / 顶出 / 底出端口数 |

### 一维散射完整字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `S11` | `complex128[L,L]` | 一维端口块 |
| `S12` | `complex128[L,L]` | 一维端口块 |
| `S21` | `complex128[L,L]` | 一维端口块 |
| `S22` | `complex128[L,L]` | 一维端口块 |
| `top_modes` | `complex128[2L,2L]` | 外端口模态 |
| `bottom_modes` | `complex128[2L,2L]` | 外端口模态 |
| `eigenvalues` | `complex128[2L]` | 内部一阶算子的本征值 |
| `beta` | `complex128[L]` | 横向波矢 |
| `eigen_residual` | `float` | 本征残差 |

### 均匀 Fourier 字段

与 layerFourierMatrices 的导出不同，本函数不返回 metadata、eps、mu 顶层键，也不返回 field_grid.midpoint_quadrature。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `li_eps_q` | `dict` | 九个分量 |
| `li_eps_q.xx` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.xy` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.xz` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.yx` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.yy` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.yz` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.zx` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.zy` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q.zz` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q` | `dict` | 九个分量 |
| `li_mu_q.xx` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.xy` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.xz` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.yx` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.yy` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.yz` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.zx` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.zy` | `complex128[N,N]` | Li Q 矩阵 |
| `li_mu_q.zz` | `complex128[N,N]` | Li Q 矩阵 |
| `li_eps_q_zz_inverse` | `complex128[N,N]` | zz 逆块 |
| `li_mu_q_zz_inverse` | `complex128[N,N]` | zz 逆块 |
| `orders` | `输入 orders 的原类型` | 原对象，保留谐波顺序 |
| `field_grid` | `dict` | 均匀几何快照 |
| `field_grid.x` | `tuple[float,float]` | (-0.5,0.5) |
| `field_grid.y` | `tuple[float,float]` | (-0.5,0.5) |
| `field_grid.origin` | `tuple[int,int]` | (0,0) |
| `field_grid.epsilon` | `complex128[1,3,3]` | 均匀材料张量 |
| `field_grid.mu` | `complex128[1,3,3]` | 均匀材料张量 |

### 坐标映射对象字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `period` | `float` | 周期、中心、映射区宽度、复映射强度 |
| `center` | `float` | 周期、中心、映射区宽度、复映射强度 |
| `width` | `float` | 周期、中心、映射区宽度、复映射强度 |
| `strength` | `float` | 周期、中心、映射区宽度、复映射强度 |

### 映射模态字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `gamma` | `complex128[4N]` | 传播常数 |
| `vectors` | `complex128[4N,4N]` | 模态列 |
| `residual` | `float` | 本征残差 |

### 映射场快照字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `reflected` | `complex128[2N,1]` | 顶部/底部出射振幅 |
| `transmitted` | `complex128[2N,1]` | 顶部/底部出射振幅 |
| `boundaries` | `list[float]` | 层界面 / 源面深度 |
| `source_depths` | `list[float]` | 层界面 / 源面深度 |

### 点源面字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `z` | `float` | 源面深度 |
| `currents` | `complex128[N,6]` | Jx,Jy,Jz,Mx,My,Mz |
| `host` | `输入 host 的原类型` | 仅输入 host 非 None 时返回；(epsilon,mu) 标量或张量对 |

### 映射投影字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `coefficients` | `complex128[2N,1] 或 complex128[N,C]` | projectIncident 为前者；projectCurrents 的 C=4/6 |
| `rank` | `int` | 数值秩 |
| `relative_residual` | `float` | 相对残差 |
| `condition` | `float` | 条件数 |
| `singular_values` | `list[float]` | 拟合设计矩阵奇异值，长度取决于设计矩阵 |

### 映射功率字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `loss` | `float64[P,2]` | 电 / 磁损耗 |
| `poynting` | `float64[P,3]` | Px/Py/Pz，键名小写 |

### 映射积分平衡字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `electric` | `float` | 电损耗 / 磁损耗 / 吸收 / 外向通量 / 供能 / 残差 |
| `magnetic` | `float` | 电损耗 / 磁损耗 / 吸收 / 外向通量 / 供能 / 残差 |
| `absorbed` | `float` | 电损耗 / 磁损耗 / 吸收 / 外向通量 / 供能 / 残差 |
| `outward` | `float` | 电损耗 / 磁损耗 / 吸收 / 外向通量 / 供能 / 残差 |
| `supplied` | `float` | 电损耗 / 磁损耗 / 吸收 / 外向通量 / 供能 / 残差 |
| `residual` | `float` | 电损耗 / 磁损耗 / 吸收 / 外向通量 / 供能 / 残差 |
| `face_flux` | `float64[6]` | 按 x-,x+,y-,y+,z-,z+ 排列 |
| `intervals` | `list[dict]` | 逐 z 区间 |
| `intervals[].z` | `tuple[float,float]` | 区间端点 |
| `intervals[].electric` | `float` | 区间电/磁损耗 |
| `intervals[].magnetic` | `float` | 区间电/磁损耗 |
| `sources` | `list[dict]` | 内部源面 |
| `sources[].z` | `float` | 深度 / 供能 |
| `sources[].supplied` | `float` | 深度 / 供能 |

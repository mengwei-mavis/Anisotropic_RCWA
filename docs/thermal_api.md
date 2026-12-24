# sRCWA · 热辐射 API

[API 总索引](rcwa_api_reference.md) · [C++ 热辐射接口](cpp_api.md#热辐射接口) ·
[使用指南](../README.md)

本文说明 Python 热辐射接口，覆盖多体近场交换、真空间隙热场、介质内部热沉积、
稳态温度反馈和瞬态传热。每个计算都沿用 RCWA 的全局坐标和 `exp(-iωt)` 约定。

数值验证可从[热交换计算工作流](#热交换计算工作流)开始。积分域截断、频率采样和波矢采样需要分别检查。

- [热储库与多体建模](#热储库与多体建模)
- [近场热交换](#近场热交换)
- [真空间隙热场](#真空间隙热场)
- [介质内部净热沉积](#介质内部净热沉积)
- [温度反馈与瞬态传热](#温度反馈与瞬态传热)
- [热交换计算工作流](#热交换计算工作流)

## 热储库与多体建模

`sRCWA.ThermalSystem` 在现有 Maxwell / RCWA / Berreman / S 矩阵求解器上计算热源关联与能量交换。支持静态、局域、线性、被动的平面张量及共格周期结构，包括偏振转换、多衍射通道、多个等温物体、透明薄膜与外部环境。采用项目的 `exp(-iωt)` 和全局 `+z` 自上而下约定。

物体散射复用 `StackEngine`、`StackBuilder`、`computeStackSmatrix`、`translateSMatrix`；并行复用 `runIndexedJobs`；误差扫描复用 `sRCWA.spectrum.converge`。已有远场 `directionalThermalChannels` 保持原接口，近场模块不另建材料或 Maxwell 求解器。

所有物体按全局 `+z` 顺序排列。相邻物体之间的端口必须是真空；各物体的晶轴、磁场和非对角张量都按同一全局坐标定义。程序不会隐式镜像上侧物体，也不会自动反转张量。

```python
import numpy as np
import sRCWA

upper = sRCWA.new()
upper.setMaterial("M", -2.0 + 0.3j)
upper.setSuperstrate("M")       # 上方半空间属于上物体
upper.setSubstrate("Vacuum")   # 向下接触间隙

lower = sRCWA.new()
lower.setMaterial("M", -3.0 + 0.5j)
lower.setSuperstrate("Vacuum") # 向上接触间隙
lower.setSubstrate("M")        # 下方半空间属于下物体

system = sRCWA.ThermalSystem(Bodies=(upper, lower), Gaps=(0.1,))
result = system.transmission(
    Wavelengths=[8.0, 10.0, 12.0],
    KParallel=[[0.1, 0.0], [1.0, 0.2], [5.0, 0.0]],
    Workers=4,
)
tau_01 = result.total[0, :, :, 0, 1]
```

`KParallel` 为真实的横向波矢 `(kx,ky)`，单位 um^-1，不是入射角，也不是 `kx/k0`。无需虚构一个晶格来输入归一化波矢。`Wavelengths` 为正实数 um。真空 Rayleigh 截止处当前明确报错；积分应在截止处切分，使用不含端点的节点。

所有物体必须具有相同的有序 Fourier 基底和相同的物理衍射波矢；不同周期应先构造公共超胞。当前检查不会替用户生成超胞或自动判断几何对称性。对于均匀膜，采用一致的 `Orders=(0,0)` 即可。

`Simulation.thermalBody(Shift=(dx,dy))` 创建独立材料/几何快照并指定横向平移（um）；`ThermalSystem` 也接受原 `Simulation`，会自动调用此方法。后续修改原 simulation 不会改变已有热系统。

非真空外侧半空间并入相邻端部物体的等温热储库。无损非真空半空间按无限热储库的极限吸收约定处理；如需研究有限透明衬底和外部环境，应显式建有限层并以真空端口终止。两外侧端口若为真空，分别增加 `environment_top` / `environment_bottom`，温度独立。顺序总是物体从上到下，再上环境、下环境；以 `result.reservoirs` 为准。

### 独立层组温度与局部热沉积

```python
# film_sim 有三个有限层，外侧为真空。
groups = film_sim.thermalBody().layerGroups(Boundaries=[0, 1, 2, 3])
layer_system = sRCWA.ThermalSystem(Bodies=groups, Gaps=[0.0, 0.0])
# result.reservoirs: 三个层组，之后是两个外环境。
```

边界索引必须从 0 严格递增到有限层数。每组使用原有的层求解器；零真空间隙精确重接原来的界面，不引入有限真空层。上下半空间分别归入首末层组。等温分组后的总发射与未分组结构一致；不同组温度时，每组具有独立热源关联。

各组 `net_W_m2` 给出该组净热沉积，可联立热容或热传导。将均匀层进一步切成薄片可得到 z 分辨的体平均沉积，但必须做切片收敛；不要把一个层组平均值冒充任意 `(x,y,z)` 的体耗散密度。当前不提供横向空间变化温度或按任意材料子域自动划分源统计。

### 支持范围

已实现：多端定向热交换、偏振与衍射耦合、透明体环境、独立层组温度、热流/热导/光子谱、真空间隙两点关联、介质内部超额关联与净热沉积、间隙复用、横向位移、温度相关光学反馈、导热与热容耦合、稳态及瞬态温度，以及平面结构的自适应频率/径向积分。

平面波下的零厚度导电界面可用 [sheetResponse](field_api.md#零厚度导电片)。热辐射求解尚未接入导电片及其涨落面源，GrapheneKubo 在热辐射体层中仍使用有效薄层模型。热模块仍需独立扩展非局域/磁电耦合材料、Floquet 时变系统、任意有限三维物体、非共格周期算法、横向非均匀温度、介质内部绝对自涨落场、相变滞回动力学和热光伏电池模型。

## 近场热交换

通过 [热储库与多体建模](#热储库与多体建模) 创建 `system`；以下积分示例沿用其中的标量两体模型。

### 传输数据与间隙复用

| 接口或字段 | 含义 |
| --- | --- |
| `transmission(Wavelengths, KParallel, GapProfiles=(), Workers=1)` | C++ 批量计算。默认使用构造时的间隙，`GapProfiles` 可传多组间隙 |
| `total` | 无量纲定向传输核，形状 `(gap_profile, wavelength, k, source, receiver)` |
| `te`, `tm` | 接收侧偏振投影，二者之和为 `total`；耦合时不是独立输运本征通道，也不保证各自非负 |
| `balance_residual` | 每点等温交换的最大行/列和不平衡；形状 `(gap_profile,wavelength,k)` |
| `wavelengths_um`, `k_parallel_um_inv`, `gaps_um`, `reservoirs` | 坐标、间隙与热储库标签 |
| `integrateWavevectors(Weights)` | 对 k 积分，返回 `(gap_profile,wavelength,source,receiver)`，单位 m^-2 |
| `system.prepare(Wavelength, KParallel)` | 保留一个 `(ω,k)` 的单体散射和源关联快照 |
| `point.transmission(GapProfiles)` | 不重解 Maxwell 的间隙扫描 |

`source==receiver` 的定向交换置零，不表示内部自发射不存在；自场对可观测交换的反馈已经包含在多次散射中。`total` 是所有偏振/衍射通道的和，可以大于 1；只有正确归一化的单个输运本征通道才适用单通道上界。

在一个频点下共享材料与 Fourier 数据，在同一个 `(ω,k)` 下共享所有间隙配置的单体 S。几何平移使用现有相位变换。不同物体的矩阵操作复用各自计算资源策略，组合热网络使用第一个物体的矩阵内存账户；密集多体网络仍需随物体数及衍射截断增长的存储，不能把该预算理解为进程 RSS 上限。

### 波矢与频率积分

权重约定：`ThermalQuadrature.weights` 积分 `dkx*dky`，单位 um^-2，**不包含 `(2π)^-2`**；`OmegaWeights` 积分 `dω`，单位 rad/s，**不包含 `(2π)^-1`**。原生积分统一加入这些因子和 um→m 的面积单位转换。

```python
omega, omega_weights = sRCWA.thermal.thermalFrequencyGrid(
    OmegaEdges=[1e12, 5e13, 1e14, 3e14, 1e15], Order=24,
)
wavelengths = 2*np.pi*299_792_458.0e6/omega

def quadrature(wavelength):
    return sRCWA.thermal.ThermalQuadrature.radial(
        Wavelength=wavelength,
        KMax=100.0,
        RadialOrder=40,
        AzimuthPoints=1,  # 这里只因为这两个标量平面结构具有旋转对称性
    )

spectrum = system.spectrum(wavelengths, Quadrature=quadrature, Workers=4)
heat = spectrum.integrate(Temperatures=(310.0, 290.0), OmegaWeights=omega_weights)
```

`radial` 使用完整极坐标测度，自动把径向区间在真空光线 `k=2π/λ` 切开；`Breaks` 可给额外共振分区。`AzimuthPoints` 默认 32；只有经物理确认的旋转对称结构才能用 1。

`ThermalQuadrature.cartesian(KxEdges, KyEdges, Order=16)` 构造分区乘积 Gauss 网格。一维光栅只在周期方向使用第一 BZ，另一方向必须增大有限截断以检查无限积分尾部；二维周期结构在两个方向使用 BZ。用 `ThermalQuadrature(points, weights)` 可输入其他可信求积规则。一般周期结构的各阶光线需要用户分区或选择避开精确截止的节点；当前没有自动曲线切分器。

`spectrum(Wavelengths, Quadrature, Workers)` 接受固定 `ThermalQuadrature` 或 `Quadrature(wavelength)` 回调。后者用于每频点不同的光线分区；它只负责生成节点，所有热散射和积分求和仍由 C++ 执行。

`thermalFrequencyGrid` 返回分区 Gauss 节点和 dω 权重。频率范围及高 k 上限由调用者明确提供；程序不会把有限积分当作已覆盖所有尾部。

对于只有零阶谐波的均匀平面结构，可同时自适应加密频率和径向波矢：

```python
heat = system.adaptiveHeatFlux(
    Temperatures=[310., 290.], OmegaEdges=[1e13, 5e13, 1e14, 3e14],
    KMax=100., AzimuthPoints=1,  # 仅旋转对称结构可用单方位角
    AbsoluteTolerance=1e-3, RelativeTolerance=1e-3, MaxIntervals=128,
)
print(heat["net_W_m2"], heat["net_error_W_m2"], heat["converged"])
```

`KMax` 和可选 `KBreaks` 使用 um^-1；`OmegaEdges` 使用 rad/s。求积在真空光线处分段，
使用 Gauss–Kronrod 7/15 节点。`AbsoluteTolerance` 使用 W/m²，控制每个单向和净热流；
`MaxIntervals` 分别限制每次内层径向与外层频率求积。张量平面结构默认采用 32 个方位角。

返回 `directed_W_m2[N,N]`、`net_W_m2[N]`、对应的 `directed_error_W_m2` 和
`net_error_W_m2`，以及 `reservoirs`、`converged`、`evaluations`、`frequency_range_rad_s`、
`k_max_um_inv`、`azimuth_points`。外层误差包含内层求积误差的积分估计；达到区间上限时
`converged=False`。它只评价给定范围内的频率/径向求积，频带尾部、高 k 尾部、方位角
分辨率及未解析窄峰仍需单独检查。周期图案结构继续使用显式 BZ 求积。

### 热流、光谱、光子谱和微分热导

设 F 为波长数、N 为热储库数。光谱对象按输入波长顺序保存数据。

| `ThermalSpectrum` 属性 | 含义 |
| --- | --- |
| `wavelengths_um`、`omega_rad_s` | 长度 F 的波长和角频率数组，后者按 2πc/λ 计算，λ 换算为米。 |
| `reservoirs` | 长度 N 的名称元组，决定源、接收方和温度向量的顺序。 |
| `balance_residual_per_m2` | 每个波长的等温平衡残差，单位 m⁻²。 |
| `kernel_per_m2` | 形状 `(F,N,N)`，依次对应频率、源、接收方，单位 m⁻²。 |

`spectralFlux(Temperatures)` 返回字典。定向热流谱 `directed_per_rad_s` 的形状为 `(F,N,N)`。
净热流谱 `net_per_rad_s`、`net_per_um` 和光子数通量谱 `net_photons_per_rad_s` 的形状均为 `(F,N)`。

定向热流密度按下式积分。

\[
q_{i\to j}=\int \frac{d\omega}{2\pi}\Theta(\omega,T_i)K_{i\to j}(\omega),
\quad q_i^{net}=\sum_{j\ne i}(q_{j\to i}-q_{i\to j}).
\]

`spectrum.integrate(Temperatures, OmegaWeights=None)` 返回：

| 字段 | 形状和单位 |
| --- | --- |
| `directed_W_m2` | `(source,receiver)`，单向交换 W/m² |
| `net_W_m2` | `(reservoir,)`，净吸热为正，W/m² |
| `conductance_W_m2_K` | `(receiver,temperature_source)`，固定光学状态下的净功率 Jacobian，W/(m² K) |
| `net_photons_m2_s` | `(reservoir,)`，净光子数通量 m^-2 s^-1 |
| `reservoirs`, `frequency_range_rad_s`, `optical_state_frozen` | 标签、采样范围及状态说明 |

不传 `OmegaWeights` 时按排序后的频率使用梯形求积。显式 Gauss 权重必须与输入样本顺序一致。所有结果只代表指定的频带和 k 域。

`spectrum.spectralFlux(Temperatures)` 返回单向和净光谱，分别给出每 rad/s、每 um 的热流谱及每 rad/s 的光子数谱。波长谱包含 `|dω/dλ_um|` Jacobian。

`system.heatFlux(Wavelengths, Quadrature, Temperatures, OmegaWeights=None, Workers=1)` 是 `spectrum(...).integrate(...)` 的便捷组合。重复温度扫描且材料不随温度变化时，优先复用 spectrum。

`ThermalSpectrum.integrate` 的温度仅设置热源占据数；它的热导固定光学参数。
材料随温度变化时使用下文的 `ThermalModel` 建模函数，每次温度求值都会重建光学响应，
稳态返回的 Jacobian 包含这部分导数。普通热光子化学势为零，光子谱不等于热光伏电流或电功率。

稳态温度及收敛使用方法见 [热交换计算工作流](#热交换计算工作流)。

理论依据：[两体散射与环境源关联](https://doi.org/10.1103/PhysRevA.84.042102)、[多体近场热输运综述](https://doi.org/10.1103/RevModPhys.93.025009)、[周期光栅热交换与波矢积分](https://doi.org/10.1103/PhysRevB.86.085432)。

## 真空间隙热场

由 [ThermalSystem](#热储库与多体建模) 创建热系统，调用 `system.prepare` 获取一个频率/波矢的快照。以下示例沿用建模文档的两个半空间和 0.1 um 间隙。

```python
point = system.prepare(Wavelength=10.0, KParallel=(1.0, 0.2))
stats = point.gapStatistics(
    Gaps=[0.1], Gap=0,
    Points=[(0.0, 0.0, 0.02), (0.0, 0.0, 0.08)],
    Temperatures=[300.0, 300.0],
)
```

`Gap` 从 0 开始；`Points` 中 z 相对该真空间隙上边界，单位 um。`gapCorrelation` 返回 `(point,6,6)` 的物理 `[Ex,Ey,Ez,Hx,Hy,Hz]` 关联，H 是 SI A/m，不是 Z0 归一化值。它是每 `dω/(2π) d²k/(2π)²` 的关联核，尚未做频率/k 积分。

`gapStatistics` 由相同关联矩阵提取 `poynting_integrand`、电/磁 `energy_integrand`。只有所有热储库温度严格相同且为正时才返回 `ldos_integrand`；对它按物理 k 的 m^-1 积分并除以 `(2π)^3`，得到单位体积、每 rad/s 的总 LDOS。此关联不包含零点涨落。

`gapCrossCorrelation(Gaps, Gap, Points, OtherGap, OtherPoints, Temperatures)`
返回配对点的 `C(r,r')=<F(r)F(r')†>`，形状 `(point,6,6)`。两个点列表必须等长，
各自的 z 相对对应间隙上表面；允许跨间隙关联。交换点对后取共轭转置应得到同一结果。
点对矩阵通常不 Hermitian，不能用只保留实部或对称化的方式处理。

```python
cross = point.gapCrossCorrelation(
    Gaps=[0.1], Gap=0, Points=[(0., 0., .02)],
    OtherGap=0, OtherPoints=[(.2, 0., .08)], Temperatures=[310., 290.],
)
```

## 介质内部净热沉积

`point.bodyExcess(Gaps, Body, Points, Temperatures)` 返回接收物体内部相对于全系统等温
`T_body` 的超额场关联。参考平衡保持当前光学材料不变。自身源项在相减中消去，
外部热源通过原有层模态和场重建器传播；支持材料张量、周期图案和横向位移。

场响应按多个入射通道合并为矩阵运算；相同精确 z 坐标的点共享模态传播与谐波重建，
因此采样平面和重复深度的截面可以避免逐点重复求解。输入点可乱序，输出仍按输入顺序排列。
随机点云也使用多通道矩阵计算。每次只保留一个深度组的中间响应，横向相位缓存最多 8 MiB；
材料界面处仍逐点进行局部场恢复。此优化适用于 Fourier 和 Continuous 重建，不需要修改调用参数。

`Body` 只索引物体，不包括外环境；点的 z 相对该物体有限层堆上表面，x/y 使用全局坐标。
可采样属于物体的非真空外侧半空间，不能采样其真空外端口。
理想导体孔道和没有局部材料几何的 Fourier 块不支持此接口。

```python
local = point.bodyExcess(
    Gaps=[.1], Body=1, Points=[(0., 0., .02), (0., 0., .08)],
    Temperatures=[310., 290.],
)
```

返回 `correlation[point,6,6]`、`poynting_integrand[point,3]`、`net_loss_integrand_W_m3[point]` 和
`reference_temperature_K`。E/H 使用 SI 单位。净损耗用完整的耗散张量计算，正值为加热，
负值为冷却；所有储库等温时二者为零。超额关联可以不正定，不能据此判断非物理。

这些量仍须对 `dω/(2π) d²k/(2π)²` 积分，才得到局部净热沉积 W/m³。
若 k 权重按 um^-2 给出，面积转换因子为 `1e12`。层内体积分应与该层组的储库净功率一致。
接口不提供绝对自涨落场，也不使用真空能量密度公式计算有色散介质的储能。

## 温度反馈与瞬态传热

`ThermalModel(Spectrum, *, OmegaWeights=None, Conductance=None, HeatCapacity=None, ExternalPower=None)`
将辐射、导热和热容放在同一储库顺序上。`Spectrum` 可以是固定 `ThermalSpectrum`，
也可以是 `Spectrum(temperatures_K)` 函数；后者必须根据温度重新构造材料并返回光谱，
各次调用的储库数量、名称及顺序必须一致。

| 参数 | 格式与单位 |
| --- | --- |
| `Conductance` | 额外非辐射导热，对称非负 `float[N,N]`，对角为零，W/(m² K)；`None` 表示无导热 |
| `HeatCapacity` | 严格正的 `float[N]`，J/(m² K)，瞬态必须提供；固定节点的值不影响演化 |
| `ExternalPower` | `float[N]`，W/m²，正值为外部输入；`None` 表示零 |
| 上述三个参数的函数形式 | `value(time_s, temperatures_K)`，返回相同形状；可描述温度相关导热、有效热容和时变功率 |

```python
def build_spectrum(temperatures):
    hot = sRCWA.new()
    hot.setMaterial("M", 2.5 + .025*(temperatures[0]-300.) + .2j)
    hot.setSuperstrate("M")
    cold = sRCWA.new()
    cold.setMaterial("M", 3. + .5j)
    cold.setSubstrate("M")
    thermal = sRCWA.ThermalSystem([hot, cold], [.1])
    return thermal.spectrum(wavelengths, quadrature, Workers=1)

model = sRCWA.ThermalModel(
    build_spectrum, OmegaWeights=omega_weights,
    Conductance=[[0., 1.], [1., 0.]], HeatCapacity=[2., 1.],
    ExternalPower=[10., 0.],
)
steady = model.equilibrium([310., 300.], Fixed=[1], Tolerance=1e-6)
history = model.evolve([310., 300.], Times=np.linspace(0., .1, 6), Fixed=[1])
```

`wavelengths`、`omega_weights` 和 `quadrature` 使用前面的积分配置。此材料是演示模型，
实际温度函数应来自测量或可靠物理模型。建模函数必须是确定性的，求值时不得修改传入温度。

- `power(Temperatures, Time=0)` 返回 `net_W_m2`、`radiative_W_m2`、`conductive_W_m2`、
  `external_W_m2` 和 `reservoirs`；各功率向量长度为 N。
- `equilibrium(Temperatures, Fixed=(), *, Time=0, Tolerance=1e-6, MaxIterations=40)`
  对自由节点求净功率为零。返回温度、残差、完整 `jacobian_W_m2_K[N,N]`、迭代/求值次数、
  功率分项及 `thermostat_W_m2[N]`；`Tolerance` 使用 W/m²。恒温器补偿固定节点的净输入。
- `evolve(Temperatures, Times, Fixed=(), *, AbsoluteTolerance=1e-3, RelativeTolerance=1e-5,
  MaxStep=0, MaxSteps=10000)` 返回 `times_s[M]`、`temperatures_K[M,N]`、各功率分项及
  恒温器补偿 `[M,N]`、接受/拒绝步数与求值次数。时间须有限且严格递增，初始温度对应首个时间。
  `AbsoluteTolerance` 使用 K，控制步长加倍的局部误差；`MaxStep=0` 不额外限制步长。

稳态和瞬态迭代均在 C++ 完成，Python 函数负责构造材料和传热参数。完整净功率的有限差分
包含光学、导热和外部功率的温度导数。瞬态使用隐式 Euler，固定节点保持初值，失败会报错。
有效热容可随温度变化，但相变滞回和潜热的独立相态动力学没有自动加入。

可用 `thermalBody().layerGroups(...)` 划分 z 方向等温组，再用相邻组的导热系数和热容
组成有限体积模型。它要求每组横向等温；网格、材料响应和辐射积分分别需要收敛。

可运行示例：[温度反馈、瞬态与局部热沉积](../nonreciprocal_case/examples/run_thermal_feedback.py)。
脚本保存温度曲线、单频局部热沉积图及 NPZ 数据；演示材料和粗积分网格不代表论文复现。

## 热交换计算工作流

以下 `spectrum` 指一个自由悬空等温膜和上下真空环境的三热储库光谱；先用 [光谱积分接口](#近场热交换) 计算它。

```python
equilibrium = spectrum.equilibrium(
    Temperatures=[280.0, 300.0, 300.0],
    Fixed=[1, 2],                 # 已恒温的热储库
    ExternalPower=[0., 0., 0.],  # 正数表示外部输入 W/m²
    Tolerance=1e-6,
)
```

这是固定光学核的稳态入口，与 `ThermalModel` 共用 C++ Newton 实现。
需要温度相关材料或瞬态时使用上面的 `ThermalModel`；热容和导热参数由应用提供。

收敛直接使用已有 `sRCWA.spectrum.converge(Evaluate, Levels, ...)`：`Evaluate(level)` 返回具名热流/谱等数组。分别增加频率节点、k 截断和分辨率、方位角/BZ、Fourier 阶数与几何切片。改变 Fourier 阶数须重建系统。热模块不新增重复的收敛入口。报告的变化是观测收敛，不是严格误差界。

固定网格积分不保证高 k 尾部或窄共振已收敛；`adaptiveHeatFlux.converged` 只表示指定积分域内的误差估计满足要求。`balance_residual` 检查等温功率平衡，不能替代截断和积分收敛。

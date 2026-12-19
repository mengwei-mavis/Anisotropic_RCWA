# sRCWA 材料 API

本文记录 Python 接口；C++ 类型、签名与示例统一见 [C++ API](cpp_api.md)。

[前端调用返回值逐项表](#前端调用返回值逐项表)：每个公开调用的返回类型、所有字段和嵌套结构。

本文档集中说明材料注册、NK 数据、内置色散模型、张量查询、材料目录、PML 和材料来源记录。模型求值、数据读取和插值由 C++ 后端完成。长度和波长默认使用微米，时间约定为 `exp(-i omega t)`；模型参数中显式标出的 SI、nm、eV 等单位按参数表填写。

[返回使用指南](../README.md) · [API 总索引](rcwa_api_reference.md)

## 索引

| 分类 | 入口 |
| --- | --- |
| [Python 材料注册](#python-材料注册) | `sim.setMaterial(Name, Epsilon, Mu=None)` |
| [NK 数据与文件格式](#nk-数据与文件格式) | `sim.setMaterialNK(Name, Path, WavelengthUnit="um", Extrapolation="error")` |
| [内置色散模型](#内置色散模型) | `sim.setMaterialModel(Name, Model, Parameters=None)` 与模型参数表 |
| [张量查询](#张量查询) | `tensors`、`tensorsBatch`、`epsRatio`、`bigEps` |
| [材料目录](#材料目录) | `materialCatalog`、`catalogMaterial`、`CatalogMaterial`、`TabulatedCatalogMaterial` |
| [PML 材料](#pml-材料) | `sim.setPMLMaterial` |
| [材料来源记录](#材料来源记录) | `MaterialProvenance.capture/validate/install/metadata` |
| [C++ 材料接口](cpp_api.md#materials) | 原生材料构造、模型工厂和被动性检查 |

下文的 `sim` 为 `sRCWA.new()` 返回的仿真对象。独立使用片段时先执行：

```python
import numpy as np
import sRCWA

sim = sRCWA.new()
```

## Python 材料注册

`setMaterial(Name, Epsilon, Mu=None)` accepts:

| Input | Meaning |
| --- | --- |
| complex scalar | Constant isotropic permittivity. |
| complex scalar plus `Mu` | Constant isotropic permittivity and permeability. |
| `3 x 3` NumPy array | Constant anisotropic permittivity tensor. |
| `3 x 3` epsilon plus `3 x 3` `Mu` | Constant anisotropic epsilon and mu tensors. |
| dict | Sampled refractive-index arrays with explicit `kind="tabulated_index"`. |

数值输入按**相对**本构参数解释，不是 SI 绝对介电率/磁导率。标量 `epsilon`/`mu`
是复数 `complex`；张量必须是可转换为 `numpy.ndarray` 的 `(3,3)` 数组，行列顺序
固定为 `(x,y,z)`。该 setter 没有返回值；成功后材料以 `Name: str` 注册，后续层和
区域只保存这个名称。重复注册会替换材料并使依赖的 Fourier/模态缓存失效。

| 输入形式 | 接受的 Python 类型 | 求解时得到的数值 |
| --- | --- | --- |
| 常数介电率 | `complex`/`float` 标量 | `epsilon(λ)` 为同一标量，`mu(λ)=1`（除非显式给出 `Mu`）。 |
| `kind="tabulated_index"` | `wavelength_um,n,k: 1-D float arrays`，长度相同且至少 2 | 先线性插值 `n+i*k`，再逐点平方为复 epsilon；输出不保存原数组引用。 |

常数和张量直接传入数值，内置模型通过模型注册入口配置：

```python
sim.setMaterial("vacuum", 1.0)
sim.setMaterial("constant", 12.0 + 0.0j, Mu=1.0)
sim.setMaterial("index", (3.48 + 0.0j)**2)
eps_3x3 = np.diag([2.25, 2.25, 2.56])
mu_3x3 = np.eye(3)
sim.setMaterial("tensor", eps_3x3, Mu=mu_3x3)
sim.setMaterialModel("Ag", "Drude", {
    "eps_inf": 3.4, "wp_rad_s": 1.39e16, "gamma_rad_s": 2.7e13,
})
wavelength, n, k = [.5, .8], [1.55, 1.51], [.01, .02]
sim.setMaterial("measured", {
    "kind": "tabulated_index", "wavelength_um": wavelength,
    "n": n, "k": k, "extrapolation": "error",
})
```

字典输入仅接受显式的 `kind="tabulated_index"`；允许的键为 kind、wavelength_um、n、k、extrapolation。
材料名称统一由 Name 指定，不接受字典内的名称覆盖。模型参数字典仅接受该模型的物理参数。

## NK 数据与文件格式

`tabulated_index` accepts equal-length, strictly increasing one-dimensional
arrays and linearly interpolates the complex refractive index `n + i*k` before
forming epsilon. Wavelengths are in microns. `n` and `k` must be finite and
non-negative. The default `extrapolation="error"` rejects wavelengths outside
the supplied table; `"clamp"` explicitly holds the nearest endpoint value.

For an nk text file, register the material directly without loading or parsing
it in Python:

```python
sim.setMaterialNK("Au", "materials/Au_Johnson-Christy.txt")
sim.setMaterialNK("sample", "path/to/material_nk_nm.txt", WavelengthUnit="nm")
```

Every data line contains exactly three numeric columns, `wavelength n k`.
Blank lines and lines beginning with `#`, `%`, or `;` are ignored, and the
same characters may introduce a trailing comment; commas are accepted as
column separators. Headers and other non-numeric rows are rejected. Wavelengths
must be strictly increasing and contain at least two samples. `WavelengthUnit`
is `"um"` by default and also accepts `"nm"` and `"m"`;
`Extrapolation` is `"error"` by default and also accepts `"clamp"`. File
parsing, validation, interpolation of `n + i*k`, and conversion to epsilon are
all performed by the C++ backend.

`setMaterialNK` 的 `Path` 类型为 `str` 或 `pathlib.Path`，返回 `None`。文件读取失败、
列数错误、非有限值、重复/递减波长以及 `n<0` 或 `k<0` 均抛出异常；不会注册半个
材料。查询表外波长时，`"error"` 抛出 `ValueError`，`"clamp"` 返回最近端点值。

## 内置色散模型

`setMaterialModel(Name, Model, Parameters=None)` is the built-in material
entry point. Supply parameter overrides as a dictionary. `None` uses the
model's defaults; it fails if required parameters have no defaults (for
example, `Drude`). `MagnetoDrude` has defaults for all five parameters,
so `None` and `{}` both use the values listed below.

The scalar Drude model accepts `gamma_rad_s=0` for the lossless limit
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
| Magnetized carrier Drude | `MagnetoDrude` | InAs parameter defaults; signed magnetic field along y |
| Carrier Lorentz-Drude | `LorentzDrude` | shared tensor formula for InP, CdTe, InSb; supply material parameters explicitly |
| Graphene Kubo | `GrapheneKubo` | full local Kubo conductivity model |

The carrier magneto-optical models use the same signed field convention.
For positive `B_T` (`+B_y`) and positive carrier density, their
xz Hall block is oriented as `epsilon_xz = -i*g` and
`epsilon_zx = +i*g` (with complex dispersive `g` as defined by the selected
model). Reversing `B_T` reverses both off-diagonal entries. This
statement is part of the public coordinate convention; examples must not
reinterpret the sign differently for InAs, CdTe, or InSb.

The YIG model uses
`epsilon = eps_inf*I - i*g*[m_hat]_x`, where
`[m_hat]_x` is the cross-product matrix of the normalized solver-coordinate
magnetization direction. For `direction=(0, +1, 0)`, this gives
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

sim.setMaterialModel("Ag", "Drude", AG_DRUDE_PARAMETERS)
sim.setMaterialModel("Al", "Drude", AL_DRUDE_PARAMETERS)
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

sim.setMaterialModel("MoO3", "PhononPolariton", MOO3_PARAMETERS)
```

The short parameter names are the only accepted names.

```python
sim.setMaterialModel("YIG", "YIG", {
    "eps_inf": 4.0, "g": 0.1, "direction": (0.0, 1.0, 0.0),
})
sim.setMaterialModel("WSM", "WSM", {
    "b_m_inv": 2.0e9, "direction": (0.0, 0.0, 1.0), "vf_m_s": 0.83e5,
    "xi": 3.0, "eps_b": 6.2, "T_K": 300.0,
    "g": 2.0, "tau_fs": 1000.0, "ef_ev": 0.15,
})
sim.setMaterialModel("BP", "BP", {
    "n_cm2": 5.0e13, "eta_ev": 0.01, "thickness_nm": 1.0,
    "gap_ev": 2.0, "a_nm": 0.223, "twist_deg": 0.0,
})
sim.setMaterialModel("InAs", "MagnetoDrude", {
    "B_T": 4.0, "eps_inf": 12.37, "n_cm3": 7.8e17,
    "m_eff": 0.033, "gamma_rad_s": 1.55e11,
})
sim.setMaterialModel("CdTe", "LorentzDrude", {
    "B_T": 3.0, "eps_inf": 7.1, "n_cm3": 3.0e17, "m_eff": 0.09,
    "wt_rad_s": 2.652e13, "gamma_rad_s": 1.24e12,
})
sim.setMaterialModel("InSb", "LorentzDrude", {
    "B_T": 3.0, "eps_inf": 15.68, "n_cm3": 5.8e17, "m_eff": 0.014,
    "wt_rad_s": 3.376e13, "gamma_rad_s": 2.017e12,
})
sim.setMaterialModel("InP", "LorentzDrude", {
    "B_T": 0.0, "eps_inf": 9.61, "n_cm3": 1.0e18, "m_eff": 0.0681,
    "wt_rad_s": 5.7246e13, "gamma_rad_s": 2.3185e12,
})
sim.setMaterialModel("Graphene", "GrapheneKubo", {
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
| `YIG` | `eps_inf`, `g`, `direction` | tensor values and normalized x/y/z direction |
| `WSM` | `b_m_inv`, `direction`, `vf_m_s`, `xi`, `eps_b`, `T_K`, `g`, `tau_fs`, `ef_ev` | SI values as named |
| `BP` | `n_cm2`, `eta_ev`, `thickness_nm`, `gap_ev`, `a_nm`, `twist_deg` | cm^-2, eV, nm, eV, nm, deg |
| `MagnetoDrude` | `B_T`, `eps_inf`, `n_cm3`, `m_eff`, `gamma_rad_s` | T, dimensionless, cm^-3, m*/me, rad/s |
| `LorentzDrude` | `B_T`, `eps_inf`, `n_cm3`, `m_eff`, `wt_rad_s`, `gamma_rad_s` | T, dimensionless, cm^-3, m*/me, rad/s, rad/s |

`Drude` requires `wp_rad_s` and `gamma_rad_s`; `GrapheneKubo` requires `ef_ev`;
`PhononPolariton` requires all four three-axis arrays. `LorentzDrude` requires
`eps_inf`, `n_cm3`, `m_eff`, `wt_rad_s`, and `gamma_rad_s`; only `B_T`
defaults to zero. It evaluates the same formula regardless of the material name,
and standalone `tensors("LorentzDrude", ...)` uses the same parameters.
Other listed parameters use the model defaults.
Model selection depends only on `Model`; `Name` is a material label and never
selects or changes the formula. Use `MagnetoDrude` for magnetized InAs and
`Drude` for scalar metals such as Ag. There is no material-name dispatch.

### Drude 与 MagnetoDrude

这两个模型分别对应标量 Drude 和磁化载流子 Drude 张量。`InAs`、`Ag`
都是用户注册的材料标签；改变标签不会改变模型。模型名不区分大小写。
旧名 `InAsMagneto` 已删除，调用会抛出 `ValueError`，没有兼容别名。
旧写法 `setMaterialModel("InAs", "Drude", inas_parameters)` 中的
`B_T`、`n_cm3`、`m_eff` 不属于 `Drude` 参数，会被拒绝。

```python
inas_parameters = {
    "B_T": 3.0, "eps_inf": 12.37, "n_cm3": 7.8e17,
    "m_eff": 0.033, "gamma_rad_s": 1.55e11,
}
ag_parameters = {"eps_inf": 3.4, "wp_rad_s": 1.39e16, "gamma_rad_s": 2.7e13}
sim.setMaterialModel("InAs", "MagnetoDrude", inas_parameters)
sim.setMaterialModel("Ag", "Drude", ag_parameters)
inas_tensors = sRCWA.catalog.tensors("MagnetoDrude", 10.0, inas_parameters)
```

`setMaterialModel`、`tensors`、
`tensorsBatch` 和 `epsRatio` 使用相同的模型名及参数规则。

| 参数 | `Drude` 默认值 / 约束 | `MagnetoDrude` 默认值 / 约束 |
| --- | --- | --- |
| `eps_inf` | 1.0；有限实数 | 12.37；有限实数 |
| `wp_rad_s` | 必填；正有限值 | 不接受；由载流子浓度和有效质量计算 |
| `B_T` | 不接受 | 0.0 T；有限实数，正号表示 +y |
| `n_cm3` | 不接受 | 7.8e17 cm^-3；正有限值 |
| `m_eff` | 不接受 | 0.033；相对电子质量，正有限值 |
| `gamma_rad_s` | 必填；非负有限值 | 1.55e11 rad/s；正有限值 |

两者均取相对磁导率 `mu=I`，时间约定为 `exp(-i omega t)`。
令 `q=omega+i*gamma`，标量模型为
`epsilon=eps_inf-wp^2/(omega*q)`。
`MagnetoDrude` 使用 `wp^2=n*e^2/(epsilon_0*m)`、`wc=e*B_T/m`，
其中 `n=n_cm3*1e6`、`m=m_eff*m_e`、`e` 为正的元电荷：

```text
D = omega * (q^2 - wc^2)
epsilon_xx = epsilon_zz = eps_inf - wp^2*q/D
epsilon_yy = eps_inf - wp^2/(omega*q)
epsilon_xz = -i*wp^2*wc/D
epsilon_zx = +i*wp^2*wc/D
```

其余非对角项为零。反转 `B_T` 会反转 Hall 项；`B_T=0` 时退化为
相同 `eps_inf`、`wp`、`gamma` 下的标量 Drude 响应。本次模型改名不改变公式。

## 张量查询

用 `from sRCWA.catalog import tensors, tensorsBatch, epsRatio, bigEps` 导入张量查询函数。

| 签名 | 说明 |
| --- | --- |
| `tensors(Model, Wavelength_um, Parameters=None)`、`tensorsBatch(Model, Wavelengths_um, Parameters=None)` | 返回单波长或批量 epsilon、mu 张量。 |
| `epsRatio(Model, Wavelengths_um, Parameters=None, Numerator=(0,2), Denominator=(0,0))` | 逐波长返回 `abs(epsilon[Numerator]) / abs(epsilon[Denominator])`；无需传入后端模块。波长校验和运算均由 C++ 完成。 |
| `bigEps(wavelength_um, *, refractive_index_a=2.36, refractive_index_b_nm=413.0, extinction_a_nm=1660.0, extinction_b=15.2, gyration_prefactor=100.0, gyration_decay_per_nm=0.011, gyration_floor=0.0, magnetization_sign=1.0)` | 返回 Yan 等人 (2023) 使用的 BIG `complex128[3,3]` 经验张量。 |

### 张量查询的返回形状

| 函数 | 输入 | 返回类型与 shape |
| --- | --- | --- |
| `tensors` | `Model: str`、`Wavelength_um: float`、可选参数字典 | `dict`；`epsilon` 和 `mu` 各为 `numpy.complex128[3,3]`。 |
| `tensorsBatch` | 一维 `Wavelengths_um`，长度 `L` | `dict`；`epsilon/mu` 各为 `complex128[L,3,3]`，第一轴与输入波长一一对应。 |
| `epsRatio` | 波长一维数组；`Numerator/Denominator` 为两个 `[0,2]` 整数下标 | `float64[L]`，元素为 `abs(epsilon[i,j])` 的比值；分母为零或波长无效时抛错。 |
| `bigEps` | 一个正波长和有限的经验参数 | `complex128[3,3]`；`magnetization_sign` 只允许有限实数，反号会改变陀螺项符号。 |

输入数组按值复制，修改调用者的数组不会影响已返回的张量。`tensorsBatch` 保留输入
顺序，即使波长未排序；材料模型参数在整批调用中只构造一次。

## 材料目录

`materialCatalog()` 列出 39 种材料条目，其中九种解析模型为 SiO2-Malitson、N-BK7、N-SF10、N-SF11、
Si-Frey、Ge-Frey、AlGaAs、GaAsP、InGaP。
`catalogMaterial(name, *, temperature_k=None, composition=None)` 返回不可变 CatalogMaterial。
Frey Si/Ge 支持 20–300 K，默认 293 K；合金 composition=x 为 AlxGa1-xAs、GaAs1-xPx、
In1-xGaxP 中相应组分，范围 0–1，按 Afromowitz 透明带隙下公式求值，不推断吸收谱。
`epsilon(wavelength_um)` / `index(wavelength_um)` 检查实波长范围；`epsilonK0(k0)` 明确执行
模型方程的复频延拓；`metadata()` 返回出处、版本、范围、温度/成分及系数。
`install(simulation, name=None, *, wavelengths=...)` 将显式波长网格采样后安装为原生 NK 表，
节点间线性插值、禁止外插；采样精度需检查。
另有 30 张本地 NK 表，统一由根目录 `config.json` 的 `paths.rcwa_materials`
定位，默认保存在 `materials/`，运行时不下载数据。
命名规则为 `材料名_来源.txt`，各向异性主轴附加 `_o` 或 `_e`；不同来源分别保存。
文件采用无表头三列 `wavelength n k`，波长单位 µm，按波长严格递增排列。

### Python 材料目录返回字段

| 接口/属性 | 返回类型与完整内容 |
| --- | --- |
| `materialCatalog()` | `tuple[str, ...]`，按目录固定顺序返回全部可用材料名；修改结果不会影响目录。 |
| `catalogMaterial(name, ...)` | `CatalogMaterial` 或 `TabulatedCatalogMaterial` 对象；对象公开方法为 `index`、`epsilon`、`epsilonK0`、`metadata`、`install`。 |
| `index(wavelength_um)` | `complex` 标量（输入为标量）或与输入 NumPy 数组相同 shape 的 `complex128` 数组；实波长范围外抛错。 |
| `epsilon(wavelength_um)` | `complex` 标量或同 shape 的 `complex128` 数组，等于 `index**2`。 |
| `epsilonK0(k0)` | 复频 `complex` 标量或同 shape 复数组；使用模型允许的解析 `k0` 延拓。 |
| `metadata()` | `dict`；解析模型完整含 `name`、`citation`、`valid_range_um`、`strengths`、`poles_squared`、`alloy_parameters`、`temperature_k`、`composition`、`version`；表格材料完整含 `name`、`citation`、`valid_range_um`、`source_file`、`source_sha256`、`table_file`、`version`、`interpolation`、`samples`。 |
| `install(simulation, name=None, *, wavelengths=...)` | 返回 `None`；按显式波长网格采样后用 `setMaterial` 安装；表格材料省略 wavelengths 时用 `setMaterialNK`。 |

`CatalogMaterial` 查询的数组输入按 NumPy 广播规则处理，返回独立数组；标量输入
保持 Python 标量。`metadata()` 返回的 tuple/list 会被复制，不能用来修改材料模型。

| 目录名称 | 本地文件 | 数据说明 |
| --- | --- | --- |
| `Ag/Au/Cu/Cr/Fe/Co/Ni/Pd/Ti/V/Mn-Johnson` | 对应 `材料名_Johnson.txt` | 每种 49 个原始节点，约 0.188–1.937 µm |
| `Ag-HOC`、`Au-Palik-HOC` | `Ag_HOC.txt`、`Au_Palik_HOC.txt` | 42/45 个节点；Ag 的 10 µm 端点为原表的外推值 |
| `Al-Freesnell`、`W-Palik` | `Al_Freesnell.txt`、`W_Palik.txt` | 已有本地表 |
| `Sapphire-o-Palik`、`Sapphire-e-Palik` | `Sapphire_o_Palik.txt`、`Sapphire_e_Palik.txt` | 普通光/非普通光各 6 点，1.01398–1.69320 µm；分别为主轴标量，安装时不会自动组合成张量 |
| `MgO-Palik` | `MgO_Palik.txt` | 58 个原始节点，12.2–43.47 µm |
| `SiC-Drude` | `SiC_Drude.txt` | 振子模型采样，0.1–100 µm；共振附近加密，非实测表 |
| `water-OSLO` | `water_OSLO.txt` | OSLO Laurent 公式采样，0.4–0.7 µm，k=0；原公式未指定实验有效范围，不包含吸收谱 |
| `resin-constant` | `resin_constant.txt` | 理想化 n=1.5、k=0；文件区间 0.2–100 µm 不代表实际树脂的实验有效范围 |

已有 SiO2、BaF2、a-Si、GST 和 IST 文件也通过目录访问；`SiO2-Malitson-NK`
对应本地表，`SiO2-Malitson` 仍为解析模型。模型采样表的端点仅限定可插值区间。
SiC 使用 ε∞=6.7、ωL=969 cm⁻¹、ωT=793 cm⁻¹、γ=4.76 cm⁻¹ 的单振子公式。
水使用 `n²=1.76755-0.015075λ²+0.0035λ⁻²+0.0006185λ⁻⁴-0.0000282λ⁻⁶`，λ 单位 µm。

例如 `Ag_Johnson.txt` 与 `Au_Johnson.txt`；后者与已有
`Au_Johnson-Christy.txt` 分开保存，不覆盖其不同的波长节点。
wheel 将同一批文本安装到 `sRCWA/materials/`，无需依赖仓库或当前工作目录。
公式、NK 解析和插值均在 `src/rcwa/material.cpp`；Python 非核心适配位于
`sRCWA/catalog.py`。
`catalogMaterial` 对这些条目返回 TabulatedCatalogMaterial，提供 index/epsilon/metadata/install；
metadata 包含原始参考说明、来源文件/版本、单个三列表的 SHA256、table_file 及范围。
`install` 默认保留全部节点，也可显式重采样；当前使用线性 n/k 插值，
节点值一致不代表节点间曲线与其他插值方法一致。这些表拒绝复波长，也不提供 epsilonK0。
保留的 Johnson 引文和导出来源信息可在 `metadata()` 中查看；它们不代表对实验条件重新审定。

```python
material = sRCWA.catalog.catalogMaterial("Ag-Johnson")
print(material.index(0.6))
print(material.metadata())
material.install(sim, name="Ag")  # 表格材料默认保留全部原始节点。

silica = sRCWA.catalog.catalogMaterial("SiO2-Malitson")
silica.install(sim, name="SiO2", wavelengths=np.linspace(0.4, 1.0, 101))
```

解析材料的 `epsilonK0` 接口用于复频模型；QNM 求解与归一化的定义和限制见[复频率谐振](spectrum_api.md#复频率谐振)。

## PML 材料

PML（完美匹配层）通过复坐标拉伸吸收波；`PerfectBoundary` 的 PEC/PMC 则施加
理想导体边界条件。两者是不同物理模型，PML 不使用 `PerfectBoundary` 枚举。

`setPMLMaterial(Name, BaseMaterial, StretchX=1+0j, StretchY=1+0j, StretchZ=1+0j)`
registers a coordinate-stretched copy of an existing material. For
`s=(StretchX,StretchY,StretchZ)` and `d=sx*sy*sz`, both tensors transform as
`tensor_new[i,j] = d * tensor_base[i,j] / (s[i]*s[j])`. Stretch factors must be
finite and nonzero. Dispersion is retained; replacing the base registration
later does not update the already-created copy.

```python
sim.setMaterial("host", 2.25)
sim.setPMLMaterial("absorber", "host", StretchZ=1+0.5j)
sim.addLayer("absorber_layer", 0.5, "absorber")
```

This creates a constitutive material, not an automatic mesh boundary, thickness
or spatial grading. Add its layers/regions explicitly and check truncation
and thickness convergence. Complex stretching need not satisfy thermodynamic
passivity checks, and anisotropic PML material is not a lossless incident port.
原生接口见 [C++ PML 材料](cpp_api.md#pml-材料)。

## 材料来源记录

使用 `from sRCWA.workflow import MaterialProvenance` 导入材料来源记录类。

| 签名 | 返回值与用途 |
| --- | --- |
| `MaterialProvenance.capture(name, path, *, citation, valid_range_um, wavelength_unit="um", extrapolation="error")` | 不可变材料来源记录，含绝对路径、hash、引用、单位、有效范围和外插策略。 |
| `material.validate(wavelengths=None)`、`material.install(simulation, *, wavelengths=None)` | 校验内容/波长；后者再调用 `setMaterialNK`，均无返回值。 |
| `material.metadata()` | 返回元数据字典。 |

`capture` 可记录 `um/nm/m`，`install` 会把相应单位传给 `setMaterialNK`；
有效范围始终以微米填写。

```python
from sRCWA.workflow import MaterialProvenance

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

文件散列、求解器指纹及扫描断点续算见[插值与断点恢复](workflow_api.md#插值与断点恢复)。

## 前端调用返回值逐项表

数组记为 dtype[shape]，均为 NumPy ndarray；单值为实际 Python 标量。下表覆盖`sRCWA.catalog` 材料函数、Simulation 材料配置和目录对象方法。

| 调用 | 返回类型 | 完整字段 / 含义 |
| --- | --- | --- |
| `Simulation.setMaterial(...)` | `None` | 注册/修改材料，不返回材料对象 |
| `Simulation.setMaterialModel(...)` | `None` | 注册/修改材料，不返回材料对象 |
| `Simulation.setMaterialNK(...)` | `None` | 注册/修改材料，不返回材料对象 |
| `Simulation.setPMLMaterial(...)` | `None` | 注册/修改材料，不返回材料对象 |
| `tensors(...)` | `dict` | [模型张量字段](#模型张量字段) |
| `tensorsBatch(...)` | `dict` | 模型张量字段；批量维长度 W |
| `epsRatio(...)` | `float64[W]` | 每个波长的指定张量分量模比，无字段 |
| `bigEps(...)` | `complex128[3,3]` | BIG 相对介电张量，无字典字段 |
| `materialCatalog()` | `tuple[str,...]` | 材料名称列表，无元数据字典 |
| `catalogMaterial(...)` | `CatalogMaterial` 或 `TabulatedCatalogMaterial` | [目录对象属性](#目录对象属性) |
| `CatalogMaterial(native)` | `CatalogMaterial` | 封装原生对象；常规使用 catalogMaterial 创建 |
| `TabulatedCatalogMaterial(native,path)` | `TabulatedCatalogMaterial` | 封装原生表格材料；常规使用 catalogMaterial 创建 |
| `CatalogMaterial.index(...)` | `complex` 或 `complex128[input.shape]` | 折射率，标量输入返回 complex |
| `CatalogMaterial.epsilon(...)` | `complex` 或 `complex128[input.shape]` | 相对标量介电常数 |
| `CatalogMaterial.epsilonK0(...)` | `complex` 或 `complex128[input.shape]` | 复 k0 的解析延拓；表格材料不支持，会抛异常 |
| `CatalogMaterial.metadata()` | `dict` | [解析目录元数据字段](#解析目录元数据字段) |
| `CatalogMaterial.install(...)` | `None` | 注册到 Simulation，无字段 |
| `TabulatedCatalogMaterial.index(...)` | `complex` 或 `complex128[input.shape]` | 折射率，标量输入返回 complex |
| `TabulatedCatalogMaterial.epsilon(...)` | `complex` 或 `complex128[input.shape]` | 相对标量介电常数 |
| `TabulatedCatalogMaterial.epsilonK0(...)` | `complex` 或 `complex128[input.shape]` | 复 k0 的解析延拓；表格材料不支持，会抛异常 |
| `TabulatedCatalogMaterial.metadata()` | `dict` | [表格目录元数据字段](#表格目录元数据字段) |
| `TabulatedCatalogMaterial.install(...)` | `None` | 注册到 Simulation，无字段 |

批量计算直接向 `index`、`epsilon` 或 `epsilonK0` 传入数组，返回值保留输入形状。
目录对象仅转发原生数据属性，不额外导出原生批量方法。

### 模型张量字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `epsilon` | `complex128[3,3] 或 complex128[W,3,3]` | 相对介电张量，tensorsBatch 增加波长轴 |
| `mu` | `complex128[3,3] 或 complex128[W,3,3]` | 相对磁导张量 |

### 目录对象属性

这些属性由 Python 包装器转发原生对象；metadata() 输出字段是下面各自的固定集合。

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `name` | `str` | 目录名称、引用、版本、原始来源及哈希；解析模型的表格来源字段可为空 |
| `citation` | `str` | 目录名称、引用、版本、原始来源及哈希；解析模型的表格来源字段可为空 |
| `version` | `str` | 目录名称、引用、版本、原始来源及哈希；解析模型的表格来源字段可为空 |
| `source_file` | `str` | 目录名称、引用、版本、原始来源及哈希；解析模型的表格来源字段可为空 |
| `source_sha256` | `str` | 目录名称、引用、版本、原始来源及哈希；解析模型的表格来源字段可为空 |
| `valid_range_um` | `tuple[float,float]` | 有效波长范围 |
| `strengths` | `list[float]` | 解析模型系数 |
| `poles_squared` | `list[float]` | 解析模型系数 |
| `wavelength_um` | `list[float]` | 表格波长、折射率实部、消光系数；解析模型可为空 |
| `n` | `list[float]` | 表格波长、折射率实部、消光系数；解析模型可为空 |
| `k` | `list[float]` | 表格波长、折射率实部、消光系数；解析模型可为空 |
| `alloy_parameters` | `list[float] 或 None` | 合金模型参数 |
| `temperature_k` | `float 或 None` | 温度 / 组分参数 |
| `composition` | `float 或 None` | 温度 / 组分参数 |

### 解析目录元数据字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `name` | `str` | 名称 / 引用 |
| `citation` | `str` | 名称 / 引用 |
| `valid_range_um` | `tuple[float,float]` | 有效范围 |
| `strengths` | `tuple[float,...]` | 解析模型系数；无合金参数时空 tuple |
| `poles_squared` | `tuple[float,...]` | 解析模型系数；无合金参数时空 tuple |
| `alloy_parameters` | `tuple[float,...]` | 解析模型系数；无合金参数时空 tuple |
| `temperature_k` | `float 或 None` | 温度 / 组分 |
| `composition` | `float 或 None` | 温度 / 组分 |
| `version` | `str` | 目录版本 |

### 表格目录元数据字段

| 字段 / 元素 | Python 类型 / NumPy dtype 与 shape | 含义 |
| --- | --- | --- |
| `name` | `str` | 名称 / 引用 |
| `citation` | `str` | 名称 / 引用 |
| `valid_range_um` | `tuple[float,float]` | 有效范围 |
| `source_file` | `str` | 来源文件 / 来源哈希 / 表格路径 / 版本 / linear_nk |
| `source_sha256` | `str` | 来源文件 / 来源哈希 / 表格路径 / 版本 / linear_nk |
| `table_file` | `str` | 来源文件 / 来源哈希 / 表格路径 / 版本 / linear_nk |
| `version` | `str` | 来源文件 / 来源哈希 / 表格路径 / 版本 / linear_nk |
| `interpolation` | `str` | 来源文件 / 来源哈希 / 表格路径 / 版本 / linear_nk |
| `samples` | `int` | 表格样本数 |

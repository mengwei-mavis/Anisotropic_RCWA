# sRCWA 材料 API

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
| [C++ 材料接口](#c-材料接口) | `rcwa::Material`、内置模型工厂和被动性检查 |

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
{"kind": "builtin", "model": "YIG", "parameters": {"eps_inf": 4.0, "g": 0.1, "direction": [0.0, 1.0, 0.0]}}
{"kind": "builtin", "model": "WSM", "parameters": {"ef_ev": 0.15}}
{"kind": "builtin", "model": "BP", "parameters": {"n_cm2": 5.0e13, "eta_ev": 0.01}}
{"kind": "builtin", "model": "GrapheneKubo", "parameters": {"ef_ev": 0.3}}
{"kind": "builtin", "model": "InAsMagneto", "parameters": {"B_T": 3.0}}
{"kind": "builtin", "model": "CdTeLorentzDrude", "parameters": {"B_T": 3.0}}
{"kind": "builtin", "model": "InSbLorentzDrude", "parameters": {"B_T": 3.0}}
```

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

## 内置色散模型

`setMaterialModel(Name, Model, Parameters=None)` is the built-in material
entry point. `Parameters` must be a dictionary whenever the selected built-in
model has variable physical parameters.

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
sim.setMaterialModel("InAs", "InAsMagneto", {
    "B_T": 4.0, "eps_inf": 12.37, "n_cm3": 7.8e17,
    "m_eff": 0.033, "gamma_rad_s": 1.55e11,
})
sim.setMaterialModel("CdTe", "CdTeLorentzDrude", {
    "B_T": 3.0, "eps_inf": 7.1, "n_cm3": 3.0e17, "m_eff": 0.09,
    "wt_rad_s": 2.652e13, "gamma_rad_s": 1.24e12,
})
sim.setMaterialModel("InSb", "InSbLorentzDrude", {
    "B_T": 3.0, "eps_inf": 15.68, "n_cm3": 5.8e17, "m_eff": 0.014,
    "wt_rad_s": 3.376e13, "gamma_rad_s": 2.017e12,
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

## 张量查询

`tensors`、`tensorsBatch`、`epsRatio` 和 `bigEps` 可直接从 `sRCWA` 导入：

| 签名 | 说明 |
| --- | --- |
| `tensors(Model, Wavelength_um, Parameters=None)`、`tensorsBatch(Model, Wavelengths_um, Parameters=None)` | 单波长/批量 epsilon、mu 张量；与顶层导出为同一原生函数。 |
| `epsRatio(Model, Wavelengths_um, Parameters=None, Numerator=(0,2), Denominator=(0,0))` | 逐波长返回 `abs(epsilon[Numerator]) / abs(epsilon[Denominator])`；无需传入后端模块。波长校验和运算均由 C++ 完成。 |
| `bigEps(wavelength_um, *, refractive_index_a=2.36, refractive_index_b_nm=413.0, extinction_a_nm=1660.0, extinction_b=15.2, gyration_prefactor=100.0, gyration_decay_per_nm=0.011, gyration_floor=0.0, magnetization_sign=1.0)` | 返回 Yan 等人 (2023) 使用的 BIG `complex128[3,3]` 经验张量。 |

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
另有 30 张本地 NK 表，统一由根目录 `config.json` 的 `paths.RCWA_MATERIALS_DIR`
定位，默认保存在 `materials/`，运行时不下载数据。
命名规则为 `材料名_来源.txt`，各向异性主轴附加 `_o` 或 `_e`；不同来源分别保存。
文件采用无表头三列 `wavelength n k`，波长单位 µm，按波长严格递增排列。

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
material = sRCWA.catalogMaterial("Ag-Johnson")
print(material.index(0.6))
print(material.metadata())
material.install(sim, name="Ag")  # 表格材料默认保留全部原始节点。

silica = sRCWA.catalogMaterial("SiO2-Malitson")
silica.install(sim, name="SiO2", wavelengths=np.linspace(0.4, 1.0, 101))
```

解析材料的 `epsilonK0` 接口用于复频模型；QNM 求解与归一化的定义和限制见[复频率谐振](spectrum_api.md#复频率谐振)。

## PML 材料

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
C++ equivalents: `coordinateStretchMaterial(base, sx, sy, sz, name="")` and
`pmlMaterial(base, sx, sy, sz, name="")` in `rcwa/material.hpp`.

## 材料来源记录

`MaterialProvenance` 可从 `sRCWA` 或 `sRCWA.workflow` 导入。

| 签名 | 返回值与用途 |
| --- | --- |
| `MaterialProvenance.capture(name, path, *, citation, valid_range_um, wavelength_unit="um", extrapolation="error")` | 不可变材料来源记录，含绝对路径、hash、引用、单位、有效范围和外插策略。 |
| `material.validate(wavelengths=None)`、`material.install(simulation, *, wavelengths=None)` | 校验内容/波长；后者再调用 `setMaterialNK`，均无返回值。 |
| `material.metadata()` | 返回元数据字典。 |

`capture` 可记录 `um/nm/m`，`install` 会把相应单位传给 `setMaterialNK`；
有效范围始终以微米填写。

```python
from sRCWA import MaterialProvenance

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

## C++ 材料接口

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
`PhononPolariton`、`YIG`、`WSM`、`BP`、`InAsMagneto`、
`CdTeLorentzDrude`、`InSbLorentzDrude`；无参数内置材料还包括 `Air`、`Si`、
`Ge` 和 `MoS2`。Python 参数键以前文 [内置色散模型](#内置色散模型) 表为准。

`materialPassivity(epsilon, mu)` 和 `Material::passivity(wavelengthUm)` 返回
`MaterialPassivityResult`，包含 epsilon/mu 损耗算子的最小本征值、数值容差和
`passive` 标志。

# RCWA 后端物理与数值审计

本文限定项目可以声称的正确性范围。这里的“严格”指从频域 Maxwell 方程、材料本构关系和切向场边界条件得到的标准 RCWA/Fourier-modal 离散；它不表示任意有限谐波数、任意几何采样密度都等于连续问题的精确解。

## 审计结论

| 对象 | 后端路线 | 可以成立的结论 |
| --- | --- | --- |
| 均匀各向同性/各向异性多层膜 | 每个横向谐波独立的 4×4 Berreman 状态，本地界面连续，再做稳定 S 级联 | 对局域线性材料以及可逆的纵向本构块，这是标准严格路线；数值误差来自浮点线性代数和模态条件数。 |
| 1D lamellar 标量或张量光栅 | 解析 Fourier 系数和界面法向 Li inverse rule | 界面与 Cartesian 坐标面平行时，因子分解适用；仍须检查谐波收敛。 |
| 坐标轴对齐的二维张量图案 | 解析普通材料卷积；有序 `L2*L1` 张量因子分解 | Li 2003 的坐标面条件满足。若 `L2*L1` 的复合函数来自几何采样，还必须同时提高谐波阶数和采样网格。 |
| 圆、曲线、旋转矩形或斜边张量界面 | 解析普通卷积加采样复合函数，或完整采样回退 | 是受控收敛路线，不能宣称有限阶下与连续曲边问题严格对等；必须做谐波/采样联合收敛。 |
| 界面与层堆栈 | `[Ex,Ey,Hx,Hy]^T` 连续性和 Redheffer star product | 保留全部已截断传播模与倏逝模；不通过全局 transfer-matrix 连乘放大指数病态。 |
| `Kx/Ky` 与传播相位 | O(N) 结构化对角存储和逐行/逐列缩放 | 与对应稠密对角矩阵严格代数等价，不改变 Maxwell 算子。 |
| Fourier 卷积、本征系统、界面矩阵、S 矩阵 | 稠密 BLAS/LAPACK | 这些对象通常是全耦合稠密矩阵；不能用“只求少数本征对”的稀疏算法代替完整 RCWA 模态集合。 |
| 定向热通道 | 功率归一化完整两端口的 `I-S†S` 与 `I-SS†` | 只对局域、线性、被动且作为同温发射体处理的堆栈具有热力学意义；多温结构需分别计算各区域涨落源。 |

因此，`RCWA–Berreman–S-matrix` 可以在相同状态定义、谐波基、模态方向和通量归一化下严格连接。均匀张量层与其均匀周期张量表示的回归同时比较四端口 S、TE/TM/LCP/RCP 的 R/T，以及层顶、层内和层底的物理场系数。曲线或斜边张量图案不在无条件严格声明之内。

## 张量图案适用性诊断

`TensorFourierMatrices::Metadata` 和 Python `GetLayerFourierMatrices(...)["metadata"]` 暴露：

- `tensor_factorization_applicability`：`NotApplicable`、`CoordinateAligned`、`CurvedOrOblique` 或 `Unknown`；
- `factorization_uses_sampled_geometry`：Li 复合函数或所选 formulation 是否依赖几何采样；
- `requires_joint_convergence`：是否必须联合提高谐波截断和几何/formulation 采样。

`CoordinateAligned` 只说明 Li Cartesian 因子分解的几何适用条件成立。如果 `factorization_uses_sampled_geometry=true`，它仍不是“一个有限网格就已精确”。`CurvedOrOblique` 明确禁止这种表述。原始 `PeriodicLayer2D` cell grid 已丢失连续边界来源，因此张量适用性报告为 `Unknown` 并要求联合收敛。

Kottke–Farjadpour–Johnson 子像素张量平均是改善离散界面收敛的有效方法，但不是任意张量曲边的精确 Fourier factorization。S4 的 PolBasis VL/NV/Jones 路线针对标量材料；本项目不会把它们冒充为一般张量边界公式。

## 稀疏与稠密线性代数

后端没有引入通用 CSR/CSC 本征求解器，因为标准 RCWA 层求解需要完整模态基，且 Fourier 卷积、模态矩阵和 S 矩阵一般没有可利用的稀疏结构。现在采用的结构化路线为：

- `DiagonalOperator` 只保存 N 个复数；
- `PreparedStack::Kx/Ky` 不再分配 N×N 稠密矩阵；
- 左/右对角乘法直接缩放稠密矩阵的行或列；
- `LayerModes::phase` 保持一维传播因子；
- 旧 `Matrix` 重载只作为兼容边界，并严格拒绝任何非零非对角元。

这与审计的 S4 revision `7fd00a231610bff51f5c7de5f723e3956eab7453` 的结构一致：S4 `S4.cpp` 中 `kx/ky` 为一维数组，`rcwa.cpp::SolveLayerEigensystem_uniform` 和 `rcwa.cpp::SolveLayerEigensystem` 使用完整稠密模态矩阵，`GetSMatrix`/`SolveAll` 通过对角传播缩放和稠密线性代数组合层。此处只做算法与数据约定对照，没有复制 GPL 源码。

## 符号与约定映射

- 时间因子：`exp(-i*omega*t)`；
- 层沿 `+z` 排列，超层在 `z<0`；
- 状态：按谐波分块的 `[Ex,Ey,Hx,Hy]^T`；
- 横向波矢：`Kx=kx/k0`、`Ky=ky/k0`；
- 前 `2N` 模态向 `+z` 传能或衰减，后 `2N` 模态向 `-z` 传能或衰减；
- 界面连续量：`Ex,Ey,Hx,Hy`；
- 远场 R/T：只计入有非零法向实功率通量的开放通道，倏逝模仍保留在界面匹配中。

这些约定必须整体映射到论文或其他求解器；不能只比较单个折射率、角度或零阶结果。

## 主要论文依据

1. M. G. Moharam and T. K. Gaylord, “Rigorous coupled-wave analysis of planar-grating diffraction,” *JOSA* 71, 811–818 (1981), DOI: `10.1364/JOSA.71.000811`.
2. D. W. Berreman, “Optics in Stratified and Anisotropic Media: 4×4-Matrix Formulation,” *JOSA* 62, 502–510 (1972), DOI: `10.1364/JOSA.62.000502`.
3. L. Li, “Use of Fourier series in the analysis of discontinuous periodic structures,” *JOSA A* 13, 1870–1876 (1996), DOI: `10.1364/JOSAA.13.001870`.
4. L. Li, “Fourier modal method for crossed anisotropic gratings with arbitrary permittivity and permeability tensors,” *J. Opt. A* 5, 345–355 (2003), DOI: `10.1088/1464-4258/5/4/307`. 该推导允许一般 ε/μ 张量，但 Cartesian 实现要求光栅 facet 与所选坐标面平行。
5. D. M. Whittaker and I. S. Culshaw, “Scattering-matrix treatment of patterned multilayer photonic structures,” *Phys. Rev. B* 60, 2610–2618 (1999), DOI: `10.1103/PhysRevB.60.2610`.
6. M. G. Moharam, T. K. Gaylord, D. A. Pommet, and E. B. Grann, “Stable implementation of the rigorous coupled-wave analysis for surface-relief gratings: enhanced transmittance matrix approach,” *JOSA A* 12, 1077–1086 (1995), DOI: `10.1364/JOSAA.12.001077`.
7. D. Kottke, A. Farjadpour, and S. G. Johnson, “Perturbation theory for anisotropic dielectric interfaces, and application to subpixel smoothing of discretized numerical methods,” *Phys. Rev. E* 77, 036611 (2008), DOI: `10.1103/PhysRevE.77.036611`.
8. R. M. Redheffer, “On the relation of transmission-line theory to scattering and transfer,” *J. Math. Phys.* 41, 1–41 (1962).
9. C. W. J. Beenakker, “Thermal Radiation and Amplified Spontaneous Emission from a Random Medium,” *Phys. Rev. Lett.* 81, 1829–1832 (1998), DOI: `10.1103/PhysRevLett.81.1829`. 直接给出吸收散射体的发射相关算子 `I-SS†`，并说明增益介质符号反转。
10. M. Krüger, G. Bimonte, T. Emig, and M. Kardar, “Trace formulas for nonequilibrium Casimir interactions, heat radiation, and heat transfer for arbitrary objects,” *Phys. Rev. B* 86, 115423 (2012), DOI: `10.1103/PhysRevB.86.115423`.
11. C. Guo, B. Zhao, and S. Fan, “Adjoint Kirchhoff's Law and General Symmetry Implications for All Thermal Emitters,” *Phys. Rev. X* 12, 021023 (2022), DOI: `10.1103/PhysRevX.12.021023`.

## 热通道被动性边界

在 `exp(-iωt)` 约定且没有磁电耦合时，材料被动性要求
`(ε-ε†)/(2i)` 和 `(μ-μ†)/(2i)` 为半正定。热 API 对完整 3×3 Hermitian
损耗算子求最小本征值；因此会识别“对角虚部为正、但非对角耗散耦合使算子不定”的
张量。增益材料仍可使用普通光谱和 S 参数 API，但其散射行/列亏损不再命名为
emissivity/absorptivity。

## 本地交叉验证与独立性边界

- `tests/rcwaTests.cpp` 内的测试专用直接 Berreman 路径逐层构造
  `exp(i k0 Delta d)`，再一次联立四个外部反射/透射未知量。它重算有损倾斜张量
  单层以及 Wu WSM/SiO2 五周期/Ag 多层的正反向功率，并与生产用局部界面
  S-matrix 级联比较；不再依赖任何仓库外绝对路径。
- 直接传播与稳定 S-matrix 使用不同的层级联代数，但共享本项目的材料模型、
  Berreman 状态构造和线性代数后端，因此这是可重建的本地交叉核验，不冒充第二个
  独立求解器。
- 标量 1D lamellar 和 2D square-pillar 的历史参考值固定到 S4 revision
  `7fd00a231610bff51f5c7de5f723e3956eab7453`；本项目不复制、链接或内嵌 GPL S4
  源码。若需重新生成这些外部值，必须在项目之外单独安装该固定版本，并按测试中
  明列的晶格、材料、几何、入射和谐波参数运行。
- 一般二维磁光张量图案、完整非互易热两端口以及全部近场分量尚无第二求解器闭环。
  在这些基准加入前，项目不能宣称与商业求解器在该范围内等价。

## 仍需由具体算例证明的事项

任何论文图或新几何仍需分别验证：谐波收敛、采样收敛、能量平衡、互易/非互易对称关系、场的 Maxwell curl 残差和材料界面条件。单点匹配、单一截断或只看 `R+T+A=1` 都不足以证明曲线张量超表面的连续极限正确。

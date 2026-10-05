# RCWA C++ 后端接口与算法

本文档描述 `include/rcwa` 中的底层 C++ 接口。Python 用户入口见
`rcwa_api_reference.md`。

## 核心接口

`rcwa::RcwaSolver` 负责设置波长、入射角、谐波基、材料半空间、有限层和级联算法。
调用 `solveSpectrumOnly()` 返回 `SpectrumResult`，其中包含逐级次反射/透射、零级功率、
总反射 `rTotal`、总透射 `tTotal` 与守恒误差。`solveSParameters()` 返回两端口复振幅矩阵。

场求解使用 `FieldPlaneRequest`：先用 `makeFieldPlaneRequest` 将采样选项解析为平面、
坐标范围和点数，再调用 `solveFieldGrid` 或 `solveFieldPlane`。

`Material` 提供标量、张量、表格插值和色散回调。`Tensor3` 采用行主序 3x3 复张量。
`PatternedLayer2D`、`PeriodicLayer2D` 与 `PrecomputedPeriodicLayer2D` 分别表示几何图案、
采样单胞和已经完成 Fourier 组装的层。

## Fourier 分解流程

1. 根据晶格周期和截断规则建立谐波索引 `(m,n)`，并构造归一化切向波矢对角矩阵 `Kx, Ky`。
2. 对均匀层直接使用材料张量；对一维光栅使用各材料区域的解析卷积系数。
3. 对二维图案建立矩形单元分区。每个单元的材料张量乘以矩形 Fourier 积分，累加得到
   `eps` 与 `mu` 的卷积块。
4. 对界面法向相关的乘积应用 Li inverse rule：先形成材料函数的 Fourier 矩阵，再求逆得到
   `Q` 块，而不是直接对倒数材料函数做逐元素卷积。
5. 对张量介质分别组装 `Qxx ... Qzz` 与 `mu` 对应块，求 `Qzz` 的逆并消去纵向场分量。
6. 将横向 Maxwell 方程写成 Berreman 一阶本征问题，求得每层模态矩阵和传播常数。
7. 使用 Redheffer S 矩阵级联各层接口与传播相位，按端口功率权重计算每个衍射级次效率。

二维曲线边界通过矩形逼近收敛；应同时提高几何采样数和谐波阶数。预计算层必须提供完整
的 Li `Q` 块及 `Qzz` 逆块，后端不会用普通卷积块静默替代缺失的因子分解数据。


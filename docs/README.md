# 文档导航

本目录包含 ASYRCWA 的数学约定、公开接口和实现边界。所有文档都以源码当前行为为准，
示例脚本则提供可直接运行的配置参考。

| 文档 | 内容 |
| --- | --- |
| [`rcwa_api_reference.md`](rcwa_api_reference.md) | Python `asyrcwa.Simulation`、C++ `rcwa::RcwaSolver`、材料、图案、光谱、S 参数、热通道、场分布、缓存和错误约定。 |
| [`li_fourier_factorization.md`](li_fourier_factorization.md) | Li 直接规则/逆规则、1D TE/TM、各向异性张量、二维有序 `L_y L_x` 分解和纵向分量消元。 |
| [`../README.md`](../README.md) | 安装、CMake 构建、最小 Python/C++ 示例、性能设置、验证和贡献检查。 |

## 阅读顺序

第一次使用时，先阅读根目录 README 并运行最小一维光栅；需要调用具体接口时查 API
参考；需要判断某种材料界面、谐波顺序或收敛方式是否符合实现时查 Li 分解说明。

## 数值与复现约定

- 时间因子为 `exp(-i omega t)`，有限层沿求解器 `+z` 堆叠。
- 长度默认使用 um，角度使用 deg，频率接口使用归一化频率 `1 / wavelength_um`。
- 生产构建使用双精度 MKL LAPACKE/CBLAS 和 FFTW；`Workers=0` 使用硬件并发度。
- Fourier 阶数、图案采样分辨率和几何近似应联合做收敛检查。
- 与 RETICOLO V9 对照时，保持相同谐波范围、`li=1` y-first/x-second 顺序、出射平方根
  分支和功率归一化约定。

## 验证

```powershell
cmake --build --preset release --parallel
ctest --preset release --output-on-failure
```

回归测试覆盖标量多层、Li 因子化、二维周期结构、各向异性/磁光材料、能量守恒、
S 矩阵和 Python 运行时接口。修改底层算法后，应额外运行相关论文示例并记录与
RETICOLO 或独立基准的最大数值误差。

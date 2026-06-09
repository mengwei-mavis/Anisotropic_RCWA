# 内置图案结构说明与示例

本文档说明 Python 接口中已经内置的图案结构。所有长度单位都是微米，角度单位都是度。
本文档只维护图案几何和建模写法；完整 Python API 签名见 `rcwa_api_reference.md`，底层
解析/采样傅里叶算法路线见 `anisotropic_rcwa_route.md`。

可以运行下面的脚本生成所有图案的示意图：

```powershell
python examples\run_builtin_pattern_gallery.py
```

输出图片：

```text
images/builtin_pattern_gallery.png
```

图案文档只说明几何建模。远场谱、圆偏振和角度批量扫描的完整签名见
`rcwa_api_reference.md`。常用入口包括 `GetSpectrum`、`GetSpectrumForAngles`
和 `GetSpectrumForAnglePolarizationPairs`；其中 pair 入口适合 LCP/RCP
分别扫描不同角度范围的手性热发射或圆二色谱图。

## 快速索引

| 类别 | 接口 |
| --- | --- |
| 1D 光栅层 | `AddGratingLayer` |
| 基础 2D 区域 | `SetRegionCircle`, `SetRegionRectangle`, `SetRegionPolygon` |
| 多边形快捷区域 | `SetRegionEllipse`, `SetRegionRegularPolygon`, `SetRegionTriangle`, `SetRegionCross`, `SetRegionRoundedRectangle`, `SetRegionCapsule`, `SetRegionStripe` |
| 覆盖式组合区域 | `SetRegionRing`, 手动多次调用 `SetRegionCircle` / `SetRegionRectangle` |
| z 方向堆栈生成器 | `AddConicalFrustum`, `AddCone` |

## 基本规则

### 图案层与背景材料

二维图案都先建立在一个有限厚度层上：

```python
sim.AddLayer("pattern", 0.5, "Air")
```

这里 `"Air"` 是该层的背景材料。之后用 `SetRegion...` 添加的区域会把区域内部替换成指定材料。

```python
sim.SetRegionCircle("pattern", "Si", Center=(0.0, 0.0), Radius=1.0)
```

上面表示在 `"pattern"` 层中放入一个 Si 圆形区域，圆外仍然是 Air。

### 坐标与周期

图案位于 `x-y` 平面，层沿 `z` 方向堆叠。一个周期单元的中心是 `(0, 0)`，通常可把 `x` 和 `y` 的范围理解为：

```text
[-period_x / 2, period_x / 2] x [-period_y / 2, period_y / 2]
```

例如：

```python
sim = rcwa_cpp.New(Lattice=(8.3, 8.3), Orders=(6, 6))
```

表示二维周期分别为 `8.3 um` 和 `8.3 um`。

### 覆盖顺序

后添加的区域优先级更高。如果两个区域重叠，后添加的区域会覆盖先添加的区域。

例如环形结构就是这样实现的：

```python
sim.SetRegionCircle("ring", "Si", Center=(0.0, 0.0), Radius=1.5)
sim.SetRegionCircle("ring", "Air", Center=(0.0, 0.0), Radius=0.7)
```

先放外圆 Si，再放内圆 Air，最终得到 Si 环。

### 解析傅里叶与采样傅里叶

底层 C++ 只有三类基础区域：圆、矩形、多边形。Python 中的椭圆、正多边形、三角形、十字、圆角矩形、胶囊等都是自动转换成多边形。

当前解析傅里叶路径主要支持：

- 单个圆形区域
- 单个矩形区域
- 单个简单多边形区域
- 圆、矩形、简单多边形之间互不重叠或完全嵌套的标量材料组合，并严格保留“后添加区域覆盖先添加区域”的语义
- 同材料、轴对齐两个矩形的部分重叠并集
- 满高度 1D 矩形光栅路径

部分相交但不能证明为包含关系的组合、自交多边形、跨单元边界的复杂形状或 tensor-epsilon 图案会走采样傅里叶路径。采样网格必须覆盖保留谐波的阶差范围；
对这些不适用解析路径的尖锐边界或强曲率结构，可以提高采样网格：

```python
sim.SetLayerSampleGrid("pattern", SampleCountX=161, SampleCountY=161)
```

如果图案是手性或非镜像对称结构，可以直接在谱计算中请求圆偏振：

```python
rows = sim.GetSpectrum(wavelengths_um, ["LCP", "RCP"], Workers=20)
```

当不同 handedness 对应不同出射角范围时，用
`GetSpectrumForAnglePolarizationPairs` 描述每个角度需要的偏振，避免为共享角度重复求解。

## 1D 光栅层

### `AddGratingLayer`

用途：创建沿 `x` 方向变化、沿 `y` 方向无限延展的 1D 二元光栅。它不是 `SetRegion...` 区域，而是一个专门的内置光栅层。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Name` | 层名 |
| `Thickness` | 层厚 |
| `RidgeMaterial` | 条带材料 |
| `GrooveMaterial` | 背景或槽材料 |
| `FillFactor` | 条带占一个周期的比例，范围 `[0, 1]` |
| `Period` | `x` 方向光栅周期，默认用仿真晶格周期 |
| `PeriodY` | `y` 方向周期，默认用仿真晶格周期 |

示例：

```python
sim.AddGratingLayer(
    "si_grating",
    Thickness=0.7,
    RidgeMaterial="Si",
    GrooveMaterial="Air",
    FillFactor=0.45,
    Period=5.0,
)
```

说明：

- `FillFactor=0` 会退化为全 GrooveMaterial 层。
- `FillFactor=1` 会退化为全 RidgeMaterial 层。
- 适合普通 1D 条纹、金属线栅、介质线栅等。

## 2D 区域图案

### `SetRegionCircle`

用途：添加圆形区域。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 圆内材料 |
| `Center` | 圆心 `(x, y)` |
| `Radius` | 半径 |

示例：

```python
sim.AddLayer("circle_layer", 0.5, "Air")
sim.SetRegionCircle(
    "circle_layer",
    "Si",
    Center=(0.0, 0.0),
    Radius=1.0,
)
```

适用场景：

- 圆柱孔
- 圆柱纳米柱
- 圆盘阵列

注意：

- 单个圆形区域有解析傅里叶路径，通常比采样多边形更稳。
- `Radius` 可以为 0，但实际建模中通常应为正数。

### `SetRegionRectangle`

用途：添加可旋转矩形区域。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 矩形内材料 |
| `Center` | 矩形中心 `(x, y)` |
| `Angle` | 绕中心逆时针旋转角度 |
| `Halfwidths` | 半宽 `(half_x, half_y)` |

示例：

```python
sim.AddLayer("rect_layer", 0.5, "Air")
sim.SetRegionRectangle(
    "rect_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=30.0,
    Halfwidths=(1.4, 0.55),
)
```

适用场景：

- 方孔
- 长方形纳米条
- 倾斜矩形谐振器

注意：

- `Halfwidths` 是半宽，不是全宽。全尺寸为 `(2 * half_x, 2 * half_y)`。
- 单个矩形区域有解析傅里叶路径。

### `SetRegionPolygon`

用途：添加任意多边形区域。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 多边形内材料 |
| `Center` | 多边形局部坐标原点平移到的位置 |
| `Angle` | 多边形绕局部原点旋转角度 |
| `Vertices` | 多边形顶点列表，使用局部坐标 |

示例：

```python
sim.AddLayer("poly_layer", 0.5, "Air")
sim.SetRegionPolygon(
    "poly_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=15.0,
    Vertices=[
        (-1.2, -0.8),
        (0.9, -0.6),
        (1.2, 0.4),
        (0.0, 1.1),
        (-1.0, 0.5),
    ],
)
```

适用场景：

- 非规则纳米结构
- 自定义切角结构
- 从外部 CAD 或脚本导入的轮廓

注意：

- 顶点至少 3 个。
- 顶点按顺时针或逆时针给出均可，但不要自交。
- 简单多边形且顶点位于一个周期单元内时走解析边界积分傅里叶路径；复杂部分重叠或自交轮廓会回退采样。

### `SetRegionEllipse`

用途：添加椭圆区域。内部会把椭圆近似为多边形。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 椭圆内材料 |
| `Center` | 椭圆中心 `(x, y)` |
| `Angle` | 椭圆长短轴整体旋转角度 |
| `Radii` | 半轴长度 `(radius_x, radius_y)` |
| `Vertices` | 多边形近似顶点数，默认 96 |

示例：

```python
sim.AddLayer("ellipse_layer", 0.5, "Air")
sim.SetRegionEllipse(
    "ellipse_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=25.0,
    Radii=(1.35, 0.65),
    Vertices=128,
)
```

适用场景：

- 椭圆柱
- 椭圆孔
- 偏振敏感谐振器

注意：

- `Vertices` 越大，边界越平滑，但多边形顶点积分和矩阵构建会更重。
- 因为转换为多边形，单个椭圆近似通常走解析边界积分路径；精度由多边形近似顶点数决定。

### `SetRegionRegularPolygon`

用途：添加正多边形区域。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 正多边形内材料 |
| `Center` | 中心 `(x, y)` |
| `Angle` | 整体旋转角度 |
| `Sides` | 边数，至少 3 |
| `Radius` | 外接圆半径 |

示例：

```python
sim.AddLayer("hex_layer", 0.5, "Air")
sim.SetRegionRegularPolygon(
    "hex_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=30.0,
    Sides=6,
    Radius=1.2,
)
```

适用场景：

- 正六边形柱
- 正方形、五边形、六边形孔
- 近似圆但希望保留多边形边界的结构

注意：

- `Radius` 是中心到顶点的距离，不是边心距。
- `Sides=4` 可以创建正方形，但如果只是矩形或方形，优先使用 `SetRegionRectangle`。

### `SetRegionTriangle`

用途：添加等边三角形区域，是 `SetRegionRegularPolygon(..., Sides=3)` 的便捷接口。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 三角形内材料 |
| `Center` | 中心 `(x, y)` |
| `Angle` | 整体旋转角度 |
| `Radius` | 外接圆半径 |

示例：

```python
sim.AddLayer("tri_layer", 0.5, "Air")
sim.SetRegionTriangle(
    "tri_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=90.0,
    Radius=1.2,
)
```

适用场景：

- 三角孔
- 三角柱
- 破坏镜像对称性的手性或非互易结构

注意：

- 这是正三角形，不是任意三角形。
- 任意三角形请使用 `SetRegionPolygon`。

### `SetRegionCross`

用途：添加十字形区域。内部会创建一个 12 顶点多边形。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 十字内材料 |
| `Center` | 十字中心 `(x, y)` |
| `Angle` | 整体旋转角度 |
| `ArmLength` | 十字总臂长 |
| `ArmWidth` | 臂宽 |

示例：

```python
sim.AddLayer("cross_layer", 0.5, "Air")
sim.SetRegionCross(
    "cross_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=0.0,
    ArmLength=2.6,
    ArmWidth=0.75,
)
```

适用场景：

- 十字谐振器
- 偏振选择结构
- 由两个矩形条组成的交叉结构

注意：

- `ArmWidth <= ArmLength`。
- `SetRegionCross` 会转换成一个简单多边形，位于周期单元内时走解析边界积分路径。
- 也可以手动用两个 `SetRegionRectangle` 添加同材料横竖条；对于轴对齐、同材料的两个矩形并集，底层仍有专门解析处理。

### `SetRegionRing`

用途：添加圆环区域。它会自动添加两个圆：外圆为 `Material`，内圆为 `HoleMaterial`。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 外环材料 |
| `HoleMaterial` | 内孔材料 |
| `Center` | 圆心 `(x, y)` |
| `OuterRadius` | 外半径 |
| `InnerRadius` | 内半径 |

示例：

```python
sim.AddLayer("ring_layer", 0.5, "Air")
sim.SetRegionRing(
    "ring_layer",
    "Si",
    "Air",
    Center=(0.0, 0.0),
    OuterRadius=1.45,
    InnerRadius=0.65,
)
```

适用场景：

- 圆环谐振器
- 空心圆柱
- 同心环阵列

注意：

- 必须满足 `OuterRadius > InnerRadius >= 0`。
- 本质上是外圆加内圆覆盖。圆内嵌圆组合有解析路径。

### `SetRegionRoundedRectangle`

用途：添加圆角矩形区域。内部会把圆角矩形近似为多边形。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 圆角矩形内材料 |
| `Center` | 中心 `(x, y)` |
| `Angle` | 整体旋转角度 |
| `Halfwidths` | 半宽 `(half_x, half_y)` |
| `CornerRadius` | 圆角半径 |
| `VerticesPerCorner` | 每个圆角的顶点数，默认 16 |

示例：

```python
sim.AddLayer("round_rect_layer", 0.5, "Air")
sim.SetRegionRoundedRectangle(
    "round_rect_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=20.0,
    Halfwidths=(1.4, 0.75),
    CornerRadius=0.28,
    VerticesPerCorner=20,
)
```

适用场景：

- 圆角矩形孔
- 圆角纳米条
- 需要减少尖角数值误差的矩形结构

注意：

- `CornerRadius` 不能大于较小半宽。
- `CornerRadius=0` 时退化为矩形轮廓，但如果不需要圆角，优先使用 `SetRegionRectangle`。

### `SetRegionCapsule`

用途：添加胶囊形区域，也可以理解为长方形加两个半圆端帽。内部近似为多边形。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 胶囊内材料 |
| `Center` | 中心 `(x, y)` |
| `Angle` | 整体旋转角度 |
| `Length` | 胶囊总长度 |
| `Radius` | 半圆端帽半径 |
| `VerticesPerCap` | 每个端帽顶点数，默认 32 |

示例：

```python
sim.AddLayer("capsule_layer", 0.5, "Air")
sim.SetRegionCapsule(
    "capsule_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=-25.0,
    Length=3.0,
    Radius=0.45,
    VerticesPerCap=40,
)
```

适用场景：

- 椭圆长孔的替代结构
- 圆端纳米棒
- 避免矩形端部尖角的条形谐振器

注意：

- 必须满足 `Length >= 2 * Radius`。
- 胶囊默认沿局部 `x` 方向延伸，再由 `Angle` 旋转。

### `SetRegionStripe`

用途：添加穿过整个周期单元的长条带。底层用一个足够长的矩形实现。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Layer` | 目标层名 |
| `Material` | 条带材料 |
| `Center` | 条带中心线经过的位置 |
| `Angle` | 条带方向角 |
| `Width` | 条带宽度 |

示例：

```python
sim.AddLayer("stripe_layer", 0.5, "Air")
sim.SetRegionStripe(
    "stripe_layer",
    "Si",
    Center=(0.0, 0.0),
    Angle=35.0,
    Width=0.75,
)
```

适用场景：

- 斜条纹
- 倾斜线栅
- 需要跨越整个周期的无限长条带

注意：

- 如果是标准 1D 直条光栅，优先使用 `AddGratingLayer`。
- `SetRegionStripe` 适合和其他 2D 区域组合，或用于倾斜穿胞条带。

## z 方向堆栈生成器

### `AddConicalFrustum`

用途：用多层薄圆片近似圆台。它会自动创建 `name_0`, `name_1`, ... 这些层。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Name` | 层名前缀 |
| `Thickness` | 总厚度 |
| `Background` | 每个薄层背景材料 |
| `Material` | 圆台材料 |
| `Center` | 圆台轴线在 `x-y` 平面的位置 |
| `BottomRadius` | 底部半径，即靠近衬底侧半径 |
| `TopRadius` | 顶部半径，即入射侧半径 |
| `Slices` | 切片数，默认 32 |

示例：

```python
sim.AddConicalFrustum(
    "si_frustum",
    Thickness=1.5,
    Background="Air",
    Material="Si",
    Center=(0.0, 0.0),
    BottomRadius=0.9,
    TopRadius=0.35,
    Slices=48,
)
```

适用场景：

- 圆台柱
- 锥台孔
- 近似连续侧壁倾斜结构

注意：

- `TopRadius` 是入射侧半径，`BottomRadius` 是衬底侧半径。
- 每个切片半径按该切片中面位置采样。
- `Slices` 越大，z 方向越平滑，但层数和计算量也越大。

### `AddCone`

用途：用多层薄圆片近似圆锥。它是 `AddConicalFrustum` 的便捷接口。

主要参数：

| 参数 | 含义 |
| --- | --- |
| `Name` | 层名前缀 |
| `Thickness` | 总厚度 |
| `Background` | 背景材料 |
| `Material` | 圆锥材料 |
| `Center` | 圆锥轴线在 `x-y` 平面的位置 |
| `BaseRadius` | 底面半径 |
| `Slices` | 切片数，默认 32 |
| `ApexOnTop` | 顶点是否在入射侧，默认 `True` |

示例：

```python
sim.AddCone(
    "si_cone",
    Thickness=1.5,
    Background="Air",
    Material="Si",
    Center=(0.0, 0.0),
    BaseRadius=0.9,
    Slices=48,
    ApexOnTop=True,
)
```

适用场景：

- 圆锥柱
- 圆锥孔的近似
- 渐变半径结构

注意：

- `ApexOnTop=True` 时，圆锥尖端在入射侧，底面在衬底侧。
- `ApexOnTop=False` 时方向相反。
- 如果需要上下两个半径都非零，使用 `AddConicalFrustum`。

## 组合图案示例

### 方孔结构

```python
sim.AddLayer("Si_nanopore", 2.3, "Si")
sim.SetRegionRectangle(
    "Si_nanopore",
    "Air",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(1.2, 1.2),
)
```

含义：Si 层中挖一个边长 `2.4 um` 的 Air 方孔。

### 方环结构

```python
sim.AddLayer("square_ring", 0.8, "Air")
sim.SetRegionRectangle(
    "square_ring",
    "Si",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(1.6, 1.6),
)
sim.SetRegionRectangle(
    "square_ring",
    "Air",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(0.85, 0.85),
)
```

含义：先加 Si 外方块，再用 Air 内方块覆盖，得到方环。

### 十字结构的解析写法

```python
sim.AddLayer("cross", 0.5, "Air")
sim.SetRegionRectangle(
    "cross",
    "Si",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(1.4, 0.3),
)
sim.SetRegionRectangle(
    "cross",
    "Si",
    Center=(0.0, 0.0),
    Angle=0.0,
    Halfwidths=(0.3, 1.4),
)
```

含义：两个同材料轴对齐矩形叠加为十字。这个写法会触发专门的矩形并集解析路径；`SetRegionCross` 则会触发单多边形解析边界积分路径。

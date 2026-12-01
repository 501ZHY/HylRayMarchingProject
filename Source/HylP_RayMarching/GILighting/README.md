# GI 光照状态管理工具

## 放入关卡

编译项目的 Development Editor 配置后重启编辑器。在 Place Actors 中搜索 **GI Lighting State Manager**，或从 C++ Classes / HylP_RayMarching 中拖入该类。

这是编辑器专用管理 Actor：不 Tick，不在构造脚本中自动应用状态，烹饪时移除。一个测试关卡建议只放一个。

## 第一次保存当前光照

1. 加载测试关卡及要管理的 World Partition 区域。
2. 选中管理 Actor，点击 **Add All Loaded Lights**。也可以锁定管理 Actor 的 Details 面板，选中若干灯，再点击 **Add Selected Lights**。
3. 检查 **Bindings**：每一项的 Light ID、Actor、Component Name。可以在首次采集前把 ID 改成 Sun、Sky、RoomLamp 等易读名字。
4. 在 **Working State** 填 State ID，例如 Day_1200；Description 和 Time Of Day Hours 是元数据，不会自动驱动太阳或天空蓝图。
5. 点击 **Capture Scene To Working State**。当前场景灯光参数会出现在 Working State / Lights 中。
6. 点击 **Create New Data Asset**，选择位置和名称，例如 /Game/Lighting/GIStates/DA_Day_1200。
7. 保存新资产和关卡。写入操作会标记资产为待保存；正常 Save / Save All 才持久化到磁盘。

## 保存下一组光照

修改场景灯光，修改 Working State / State ID，重新 **Capture Scene To Working State**，再 **Create New Data Asset**。

若希望覆盖已选中的资产，使用 **Capture Scene To Data Asset**。此按钮会采集当前场景并覆盖 State Asset 指向的资产内容，不会新建另一份。

## 加载和调整

- **Load Data Asset**：State Asset → Working State，不改场景。
- **Apply Working State**：Working State → 场景。
- **Load And Apply Data Asset**：读取 State Asset 并应用到场景。
- **Write Working State To Data Asset**：将手工编辑过的 Working State 写回当前资产，不重新采集场景。

例如：Load Data Asset → 修改 Working State 中某灯的 Intensity → Apply Working State → 满意后 Write Working State To Data Asset → Save。

每次操作的结果显示在 **Last Operation** 和 Output Log 的 LogGILightingState 分类中。采集、参数应用和覆盖写入使用 UE 编辑器事务，可 Ctrl+Z；磁盘保存仍按 UE 的正常保存流程处理。

## 支持的数据

| 类型 | 记录内容 |
|---|---|
| 通用 | 组件世界变换、Mobility、Visible、Hidden In Game、Affects World、Intensity、原始 LightColor、静态/动态阴影开关、间接光倍率、体积散射倍率 |
| 普通灯光 | 色温及开关、Diffuse/Specular Scale、IES 资源及亮度参数、Light Function 材质/缩放/淡出参数 |
| 局部光 | 光强单位、衰减范围、Inverse Exposure Blend、Lightmass 参数 |
| 点光/聚光 | 反平方衰减开关、Falloff Exponent、Source/Soft Source Radius、Source Length；聚光另含内外锥角 |
| 矩形光 | 宽高、Barn Door 参数、Source Texture |
| 方向光 | 方向由变换保存、Source Angle、Soft Angle、Atmosphere Sun Light 及索引、Lightmass 参数 |
| 天空光 | Source Type、Cubemap、旋转、分辨率、距离阈值、实时捕获、仅捕获自发光、下半球设置、主要 DFAO 参数 |

只有上述字段属于第一版状态契约，不是任意组件所有属性的完整快照。SkyAtmosphere、VolumetricCloud、雾、后处理、曝光、World Settings、发光材质和天空蓝图自己的时间变量暂不采集。请在实验中固定它们。

这里记录的是 UE 光源的作者参数，包含光强单位和原始 FColor；不是训练标签 E 或 E/π，也不是截图颜色。

## 绑定规则

- DataAsset 不引用场景 Actor，只有稳定 Light ID 和参数。可以在另一关卡中用相同 ID 重新绑定。
- Actor 中的 Bindings 使用软引用，不会为发现/应用操作自动加载整个 World Partition 世界。
- 首次发现时按 Actor 标签和组件名生成 ID，之后扫描保留已有 ID；Actor 重命名不重新生成已有 ID。不要在采集多个状态之后随意更改 ID。
- 扫描只追加当前已加载灯光，不会删除已失效绑定，也不会自动囊括未加载区域。删除灯光后显式移除对应绑定并更新状态。
- 同一 Actor 多个灯光组件分别绑定；Component Name 为空仅允许该 Actor 只有一个受支持灯光组件。
- 应用前校验唯一 ID、已加载目标、类型和完整 ID 集合；绑定数量或类型不一致时拒绝应用，不默默漏灯。
- 未加入 Bindings 的灯光不会被工具管理；用于训练采集前请检查场景是否存在未管理灯光。
- 蓝图构造脚本、Sequencer 或其他工具若持续修改灯光，会覆盖应用结果。采集实验应先停用这些驱动。

## 应用后的注意事项

应用状态会刷新渲染状态并使相关预计算光照失效，但不执行 Lightmass 烘焙。已有 Lightmap 不会自动变成新状态的间接光。

天空光属性修改会请求更新捕获，更新是异步的。完成更新后再截图或烘焙；Captured Scene 的结果还依赖天空和环境设置。

## 自动验证

在 Session Frontend / Automation 中运行 **Hyl.GILighting**：

- StateRoundTrip：五类灯光、静态灯参数、组件变换、DataAsset 属性序列化、加载应用后再次采集。
- ValidationAndBindings：重复扫描、缺失绑定、类型不符、重复 ID、未加载 Actor，以及预校验失败时不修改灯光。

测试创建临时关卡，建议使用独立的无人值守编辑器进程运行。

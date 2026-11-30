# 三维导航研究参考

固定版本的外部源码用于核查机制，不充当本项目动作已验证的证明。以下结论限于已检查的调用链，不声称社区不存在其他实现。

## 地面导航与动作连接

| 来源 | 可复用的机制 | 适用边界 |
| --- | --- | --- |
| [Recast / Detour](https://github.com/recastnavigation/recastnavigation/blob/9f4ce64458dfae86e1239c525ddc219c4e9e06f1/README.md) | 从几何构建地面导航面、查询路径与流式导航底座 | 不提供原神攀爬规律 |
| [DotRecast JumpLinkBuilder](https://github.com/ikpil/DotRecast/blob/6fce4ac0d59f4d4efdf9de0a9e5beae5784bca12/src/DotRecast.Detour.Extras/Jumplink/DtJumpLinkBuilder.cs#L29) | 边界采样、轨迹净空、有效区段分组、动作连接生成 | 实际类型为 EDGE_JUMP / EDGE_CLIMB_DOWN，不是向上攀爬；项目只接入 Recast/Detour，没有接入 Extras |
| [UE 自动连接](https://dev.epicgames.com/documentation/en-us/unreal-engine/automatic-navigation-link-generation) | 按 tile 自动检查边界、生成跳跃/下落连接 | 文档标为 Experimental；连接行为另行实现 |
| [Unity NavMeshLink](https://docs.unity3d.com/Packages/com.unity.ai.navigation@2.0/manual/NavMeshLink.html) | 有向、有宽度和代价的动作连接 | 连接表示不证明动作可达 |
| [OMPL 约束规划](https://ompl.kavrakilab.org/constrainedPlanning.html)、[规划器分类](https://ompl.kavrakilab.org/planners.html) | 接触约束、状态传播、多查询复用和惰性有效性检查 | 需提供自己的运动与接触模型，无需为此引入机器人框架 |

DotRecast 细节：[动作分派](https://github.com/ikpil/DotRecast/blob/6fce4ac0d59f4d4efdf9de0a9e5beae5784bca12/src/DotRecast.Detour.Extras/Jumplink/DtEdgeSamplerFactory.cs#L8)、[轨迹检查](https://github.com/ikpil/DotRecast/blob/6fce4ac0d59f4d4efdf9de0a9e5beae5784bca12/src/DotRecast.Detour.Extras/Jumplink/DtTrajectorySampler.cs#L40)、[分组](https://github.com/ikpil/DotRecast/blob/6fce4ac0d59f4d4efdf9de0a9e5beae5784bca12/src/DotRecast.Detour.Extras/Jumplink/DtJumpSegmentBuilder.cs#L10)、[工具配置](https://github.com/ikpil/DotRecast/blob/6fce4ac0d59f4d4efdf9de0a9e5beae5784bca12/src/DotRecast.Recast.Toolset/Tools/RcJumpLinkBuilderTool.cs#L48)。[recast4j 同类实现](https://github.com/recast4j/recast4j/tree/f4543183c70097c8a3a79a21513434d456508907/detour-extras/src/main/java/org/recast4j/detour/extras/jumplink)为同一实现脉络，不是独立验证。

## 第三层搜索与时间成本依据

- [Theta*: Any-Angle Path Planning on Grids](https://arxiv.org/abs/1401.3843)：A* 扩展中检查直连，摆脱固定栅格方向；原论文明确 Basic Theta* 不保证真实最短路径，包含非均匀通行成本扩展。可借鉴直连检查；所有动作仍始终参与决策，不能把直连变成动作优先级，也不能把二维几何结论移作多层攀爬/滑翔最优性证明。
- [CMU 状态格与运动基元](https://publications.ri.cmu.edu/differentially-constrained-motion-planning-with-state-lattice-motion-primitives)：把运动约束封装在可拼接基元中，由搜索选择轨迹；支持多方向搜索。适合参考“动作验证归运动模型、组合优化归搜索”的分工，不需为本项目引入完整机器人框架或全世界均匀状态格。
- [Path Planning Using Lazy PRM](https://www.kavrakilab.org/publications/bohlin-kavraki2000path-planning-using.html)：先搜索候选连接，再验证候选路线的碰撞，无效则移除并重新搜索，减少昂贵检查。这里只借鉴惰性验证；原始随机路网不保证有限采样下连续世界的全局最优。

预处理可复用连接与查询组合的职责划分仍保留；对应实验已失败归档，详见 [参考包](../artifacts/research/third-layer-2026-11-27/README.md)。A* 的最优性以所表示连接、正确成本及充分展开为前提；文献没有替本项目解决连续停留状态如何构造成有限、可续接且不漏关键转换的动作图。不能因理论成立便把本项目的连接构造视为已完成。

所有启用动作始终参与组合，同类动作不限次数，不以地面受阻为前提。唯一目标为 `基准地面速度×全程预计秒数`，没有额外偏好惩罚。匀速段按距离/速度，短暂切换按用户要求忽略；未知下降主体不能用已知小计冒充完整排名。下落和滑翔连接有方向。启发值必须是当前成本的下界，没有可信下界时可取零。

2026-11-27 最终静态核查已补齐女主实际 prefab → Animator → Avatar/控制器绑定，以及普通地面、游泳和攀爬的条件速度基线。下表单位为m/s，均不含起步、转向和状态切换：

| 动作 | 条件静态速度 | 使用边界 |
| --- | --- | --- |
| 默认持续W跑动 | 约5.25 | 等效地面路程的候选基准；导航能力名 `walk` 不等于慢走切换。 |
| 慢走切换 / 持续冲刺 | 约1.154 / 6.689 | 独立状态，不能混入默认W基准。 |
| 攀爬上 / 下 / 横移 | 约0.7833 / 0.7778 / 0.5229 | 斜向混合的完整计时律尚未闭合，不能把较慢轴资源近似当作已证实斜向速度。 |
| 普通游泳 | 约1.8 | 只接普通泳及体力约束；消费频率仍未实机标定。 |
| 已展开稳定直滑 | 水平6、下降约1.9 | 下降角约17.57°；时间按水平距离/6，开翼和落地另计。 |

根运动各轴原始值、角色比例和原生消费者分别保留。地面、游泳和攀爬的条件世界速度采用官方根动画值×`humanScale=0.92720217`；实际角色绑定与祖先单位缩放已核实，标准Unity Humanoid平移缩放公式仍属明确的引擎语义假设，未独立逆向证明。默认无增益、正常时间尺度、稳态周期，不是实机标定。旧规划的未缩放动画周期位移也不能直接等同于这些世界速度。

普通跳跃使用官方动画根运动，Jump → Drop主链与额外重力开关已找到；准确切换时刻、有效下落加速度、终端速度、下落攻击及附墙/翻顶/开翼/落地计时仍有缺口。已解码的跳跃根轨迹不是完整可达包络，用户选定1m跳高保持独立策略。不得用猜测的初速度、9.81或零切换时间冒充完整计时。

旧正式入口仍为攀爬×2.5、其他×1，滑翔后下落攻击的 `duration` 仍只计滑翔；独立演示已按来源速度换算已知阶段，未知阶段保留缺口，两者未合并。本机精简报告已在[运动计时审计](../data/reference/motion-audit/brief.md)，条件数值见[系数原始记录](../data/reference/motion-audit/cost-coefficients.json)；本次核对本地报告与 `E:/MyGI-artifacts/read-only-investigations/motion-cost-audit/brief.md` 字节一致。完整研究原件继续独立保留。`data/reference/planning-motion-evidence.json` 是当前离线运动配置引用的证据；迁移证据路径未更改既有数值。第三层接入顺序见[场景与导航设计](navigation-scene-plan.md#三层规划与第三层攻坚入口)。

## 水体运动核查（2026-11-28）

水域是连续动作的介质约束，不能只在站立点采样或新增游泳层中检查。13_-7用户所选路线的动作实际为walk/glide，滑翔末段及随后walk最低到水面下1.45m；全图54,007个stand端点却没有超过当前离泳近似深度1.092m的点。旧图错误首先出在连接内部：GROUND只查实体支撑，AIR只查净空，均未约束水域。第二层端点合格不代表整条连接可执行。

本机CN7.2静态核查（exe SHA256 `8b014f64b5dc12fbc476e0c362b053abfdd7a1378cd282e4ad81057621dbd6b5`）确认：

| 运动/状态 | 已核对事实 | 当前缺口及采用边界 |
| --- | --- | --- |
| 浅水有支撑移动 | 与游泳状态分开；地面子状态Walk=1、Run=2、Sprint=5 | 没有证据给浅水统一乘减速系数；普通W跑与耗体力冲刺分开 |
| 浅水冲刺 | `0xeb46eb0`在水深小于`0.4×modelHeight+shoesHeight`且其他输入/能力条件满足时可选Sprint；枚举28869证实5为Sprint | 不是所有浅水都禁跑；未证明所有其他分支与特殊角色规则 |
| 陆地入泳 / 离泳 | 默认比例分别0.8 / 0.7；`0xeb3c540`和`0x12855730`消费身高、鞋高、水位和支撑高度，并有其他条件 | 按双向阈值生成独立浅滩交接；当前身体尺寸仍是规划近似 |
| 浮水 / 普通泳 | `0x1284dc70`的平衡参考点为`waterHeight−0.76×modelHeight`；普通泳条件速度约1.8m/s | 该参考点不是水底、脚或头；应明确规划轨迹坐标含义，不能靠抬显示线掩盖错误 |
| 加速泳的原生线索 | 所查原件存在独立状态 | 不属于本项目能力，不接生成、计价或搜索；外部存在不代表产品应实现 |
| 空中/攀附接水 | 默认airToSwimHeightRatio=0.5；进入Swim为独立状态交接 | 默认字段不等于完整可达律；滑翔/下落/下落攻击接水、攀附交接均需表达；入水后不能继续按空气或水底跑动 |
| 真正潜水 | 原生Dive与Swim为不同状态族 | 蒙德普通水域不能借潜水状态解释错误水底路线；本次不扩展潜水系统 |

这里的比例是原生默认值；运行配置可覆盖，modelHeight及鞋高也不能直接用当前HoldingBody近似冒充实测。允许忽略短暂切换动画时间，不等于可以省去状态交接和体力连续性。

**普通泳体力频率尚未核实。** 公开ConstValue原件只有`SWIM_COST_STAMINA=4`，没有每秒单位；社区资料写每次划水。女主泳动画events为空，周期不能证明消费触发。当前配置采用规划假设：4点/名义SwimF周期1.6666667秒，约2.4点/秒，不是实机标定。浮水不恢复、陆水连续累计，不使用未核实的入水奖励补满预算。快泳不属于本项目，启用参数中没有其持续或初始消耗。

水体修复采用独立实体碰撞与介质证书：按原生水格连续检查GROUND/AIR/CONTACT/HANDOFF，水面、双向浅滩与空中入水分别约束。补规则只重验缺失性质，不能靠新增泳边保留便宜的水底走路。撤回的加速泳实验及其耗时不作为当前验收；有效基线与真实增减成本统一见[世界预处理](mondstadt-preprocessing.md)。

详细原件见[调查报告](D:/MyProject/MyGI-dev/records/preprocessing-swim-13_-7-20261128/maintenance-audit/brief.md)。当前逐层报告与查询在 `D:/MyProject/MyGI-dev/records/preprocessing-capability-repair-20261128/`，不以旧实验状态推断活动包。

## 原神社区项目

- BetterGI：[路线输入](https://github.com/babalae/better-genshin-impact/blob/5a88c99ba16cd9808c447cda128adb8fe488c288/BetterGenshinImpact/GameTask/AutoPathing/PathExecutor.cs#L196)、[执行分支](https://github.com/babalae/better-genshin-impact/blob/5a88c99ba16cd9808c447cda128adb8fe488c288/BetterGenshinImpact/GameTask/AutoPathing/PathExecutor.cs#L802)、[录制](https://github.com/babalae/better-genshin-impact/blob/5a88c99ba16cd9808c447cda128adb8fe488c288/BetterGenshinImpact/GameTask/AutoPathing/PathRecorder.cs#L58)。可参考持续输入和动作处理，所查链路没有提供原始 3D 场景自主攀爬规划器。
- GIA：[导航图与 A*](https://github.com/infstellar/genshin_impact_assistant/blob/9d3357bbe6c50b5aff410d5695da4bd52e0dc26e/source/map/tianli_navigator.py#L21)、[图连接/录制导入](https://github.com/infstellar/genshin_impact_assistant/blob/9d3357bbe6c50b5aff410d5695da4bd52e0dc26e/source/map/tianli_navigator.py#L137)、[移动调用](https://github.com/infstellar/genshin_impact_assistant/blob/9d3357bbe6c50b5aff410d5695da4bd52e0dc26e/source/teyvat_move/teyvat_move_flow_upgrade.py#L285)。在已有二维导航图上搜索，不能简化为纯回放，也不能当任意 3D 动作规划。
- minimap：[点位路线执行](https://github.com/tignioj/minimap/blob/dea82f9387fb7b3196d5b83dbcd1b5814ed78387/myexecutor/BasePathExecutor2.py#L85)、[脱困](https://github.com/tignioj/minimap/blob/dea82f9387fb7b3196d5b83dbcd1b5814ed78387/myexecutor/BasePathExecutor2.py#L341)。可参考带标签路径和恢复流程。
- [Genshin-Navigator](https://github.com/MaxWay12/Genshin-Navigator/blob/99e1e133c25a7c196182f879e952b472e418edce/README.md)：被动导航辅助，不等同于游戏控制与三维通行规划。

## 攀爬控制参考

- Dynamic Parkour System：[检测](https://github.com/knela96/Dynamic-Parkour-System/blob/f1ca2c4c0bab9aba9596b4c45e28c2e8cfee9bf1/Dynamic%20Parkour%20System/Assets/Dynamic%20Parkour%20System/Scripts/System%20Controllers/DetectionCharacterController.cs#L95)、[翻越](https://github.com/knela96/Dynamic-Parkour-System/blob/f1ca2c4c0bab9aba9596b4c45e28c2e8cfee9bf1/Dynamic%20Parkour%20System/Assets/Dynamic%20Parkour%20System/Scripts/System%20Controllers/ClimbController.cs#L427)、[抓点连接](https://github.com/knela96/Dynamic-Parkour-System/blob/f1ca2c4c0bab9aba9596b4c45e28c2e8cfee9bf1/Dynamic%20Parkour%20System/Assets/Dynamic%20Parkour%20System/Scripts/Helpers/Climbing/HandlePointConnection.cs#L81)。其接触、岩沿、动画控制建立在自有角色机制上。
- Traverser：[接触](https://github.com/AitorSimona/Traverser/blob/e988710f73406bf5cd5416e945c1c2a674abec5d/TraverserPackageProject/Assets/Traverser/Runtime/Scripts/Abilities/TraverserClimbingAbility.cs#L373)、[翻越](https://github.com/AitorSimona/Traverser/blob/e988710f73406bf5cd5416e945c1c2a674abec5d/TraverserPackageProject/Assets/Traverser/Runtime/Scripts/Abilities/TraverserClimbingAbility.cs#L624)、[岩沿形状](https://github.com/AitorSimona/Traverser/blob/e988710f73406bf5cd5416e945c1c2a674abec5d/TraverserPackageProject/Assets/Traverser/Runtime/Scripts/Environment/TraverserLedgeObject.cs#L38)。依赖 BoxCollider 等环境假设和能力组件。
- [A* Spherical Worlds](https://arongranberg.com/astar/documentation/stable/spherical.html)：展示非平面导航与表面对齐，不提供原神附墙和翻越规则。
- [Catlike Coding Climbing](https://catlikecoding.com/unity/tutorials/movement/climbing/)：接触法线、墙面基向量和转角控制有参考价值；自定义抓附加速度、重力与攀爬角不能移作原神常数。

## 角色数据证据

核对 [AnimeGameData 固定版本](https://github.com/DimbreathBot/AnimeGameData/tree/a311cd77d7dafbd2bedc7d3cac4e986c6125b586) 的主角男女及全局战斗配置。common.height 约 1.569 / 1.631，modelHeight 为 1.56 / 1.62；这些不是已验证的碰撞胶囊尺寸。所查字段没有提供可验证的攀爬触发角、角色半径或翻越运动，部分字段混淆，版本与本机一致性也无证明。

快照、提交与 SHA256 为 `artifacts/research/avatar-geometry/source.json`。本机选取的动作提取物未命中胶囊尺寸字段，仅说明此次选取物未提供证据，不能推断游戏没有相应碰撞体。项目没有据此替换实验身体包络。

补充的 [ConstValue 原件](https://github.com/DimbreathBot/AnimeGameData/blob/a311cd77d7dafbd2bedc7d3cac4e986c6125b586/ExcelBinOutput/ConstValueExcelConfigData.json) 已离线保存，同目录 `movement-constants-evidence.json` 保留 SHA256、原始数组及解释边界。包含 `CLIMB_COST_STAMINA_FORMULA=[0.8,0.002,0.00016,0.8,2]`、`CLIMB_COST_STAMINA=[59,1,91,2,105,3]`、`FLY_COST_STAMINA=[3]`、`STAMINA_RECOVER_WAIT_TIME=[1.5]`、`STAMINA_LIMIT=[100]`、`EXTRA_STAMINA_LIMIT=[140,100]`。数组字段顺序及客户端消费单位需核对，不能直接把 3 当成每秒或把公式项当每米成本；这些命名常量不是滑翔速度、下降角或攀爬动画位移。公开快照与本机版本一致性也需独立确认。

本机 `client-motion-01` 已导出的 MonoScript 名称可定位 `VCHumanoidMoveScriptAssetData`，但所选原始 payload 中没有命中其序列化实例；类型名不是字段值。原生目录可查其方法 RVA，`0xac3b7f0` 从所选动作配置对象的 `+0x10c` 读取坡度。后续应追这个配置对象及动画运动源，不能重复把类型索引或 UI setter 当成完整运动参数。

## 体力视觉读取

BetterGI 固定版本 `5a88c99` 的 `AutoPathing/SkillBoostHelper.cs:1338` 有私有 `DetectStamina`：在 1080p 固定区域内精确匹配 BGR(0,199,255)，累加面积至少 21 的连通域，直接将像素面积当返回值；没有满弧归一化。缺失时按历史强制返回 0/240，战斗或传送后也假定 240。调用用于技能赶路与落地分支，不是攀爬资源预算接口；检索该快照未找到对应专用测试。只参考可见条定位，不移植缺失值决策，也不让状态源依赖路线节点。

本项目采用固定 HUD 弧带取样；填充、透明空槽、无条依次判定。观测与执行契约见工程架构，参数见 `config/stamina-visual.toml`；无条按用户约定估计满体力 200，不代表取得原生遥测。

离线样本复查记录：`20261124T102448-21e8d67225`。四张已有 JPEG 派生 HUD 裁剪的精确颜色面积均为 0；该结果说明对压缩样本不适用，不能外推为原始实机截图的识别准确率。源码为 GPLv3，复制或移植代码需保留来源并遵守许可。

## 使用边界

采用的项目设计统一见[导航设计](navigation-scene-plan.md)。碰撞存在、连续接触、无碰撞路径与游戏可执行分别核查。

本机国服 7.2 的混淆类型 `AKCCLHMGNDJ`，RVA `0x1059ab40`：将世界向上投影到接触面，以 `LookRotation(-normal, projectedUp)` 旋转局部运动量；先做运动方向探测，再沿完整三维法线重探墙面。`movement/climbing/model.py` 移植坐标变换，`geometry.py` 采用该探测顺序与方向，规划与反馈共享规则。旧基向量数学上与原生变换等价；接触检查去掉水平法线近似，并在重接触前检查运动阻挡。

这不等同于完整原生控制器：动画运动量来源、附墙/翻越判定和碰撞分支没有完整移植；单位 WASD 方向不证明原生斜向速度。输入渐变函数 `0x10582710` 与坡度配置读取 `0xac3b7f0` 已标注，配置语义及数值未核实，不套用猜测常数。

离线类型、方法、字符串和选取的伪 C 汇总为 `artifacts/records/20261124T081021-532f984606/outputs/native-catalog.sqlite`，父记录保留客户端指纹与原始提取。查询及重建入口见 [客户端资料说明](../tools/client-probe/README.md)，精简证据见 `tools/client-probe/native_annotations.json`。

DotRecast / Recast 为 zlib 风格许可，Dynamic Parkour System / Traverser 核心为 MIT，动画另有声明；BetterGI / minimap 为 GPLv3，GIA 为 AGPLv3。实际复用时按所引入文件保留许可证与来源。

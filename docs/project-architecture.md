# MyGI 工程架构

目标是精确定位问题，让下一次修改集中于一个能力及其明确契约。本地网页控制台统一模型、规划、执行与回放；[DEVELOPER_README.md](../DEVELOPER_README.md) 为人工维护的需求依据，AI 只读。

资源的使用者交付边界以[资源索引](resources.md)为准：运行清单追踪注册场景及其传递依赖，地图制作、研究、环境和个人证据不整体进入运行包；未列入运行包不等于可删除。

原始解包事实、运动曲线、观测与标定表独立保存来源版本、单位、适用条件和证据身份；消费者通过所属资源读取边界取用，不能仅在源码中保留节选数字。配置表达当前启用值、用户覆盖与近似策略，代码负责选择后的推导和计算；覆盖值不改写原始事实。运行必需的精简数据纳入资源清单，完整研究原件继续独立保留，不要求运行端重新解包。此原则也适用于表面标签与视觉标定，而非仅运动数据；协议结构与纯数学常量仍归代码。

## 职责与依赖

| 位置 | 所有权 | 边界 |
| --- | --- | --- |
| `world/` | 来源、变换、表面、身体扫掠与净空 | 不解释按键，不操作窗口 |
| `movement/types.py` | 动作、阶段、轨迹与按键契约 | 不依赖搜索、运行时或窗口 |
| `movement/climbing/` | 攀爬接触几何、墙面输入、预算、阶段进展 | model/geometry 可离线调用；execution 消费观测 |
| `movement/ledges.py` | 矮台的实墙与净空检查、跳跃预算、落地进展 | 与墙面攀爬分开；规划与执行共用 jump / land 契约 |
| `movement/gliding.py`、`dropping.py` | 各自动作提案、资源与有效性规则 | 不选择全局路线 |
| `movement/walking.py`、`traversal.py` | 当前动作执行 | 使用共享规则、观测和输入原子，不编排整条任务 |
| `movement/recovery.py` | 地面局部续接 | 仅重接当前位置到下一拐点，保留后续路线 |
| `movement/planning.py`、`flight.py` | 固定离线能力、连续动作资源核验与正向飞行 | 不读取 ActorState；统一配置与来源身份，规划与预处理共用 |
| `navigation/cost.py` | 统一选路成本 | 当前仍为墙面攀爬×2.5、其余×1；旧入口冻结参考；第三层目标只按分阶段总时间换算等效地面路程，无偏好惩罚 |
| `movement/resources.py` | 参数、体力检查点与路线预算组合 | 每种动作成本委托对应能力，现场体力不缓存为地图事实 |
| `navigation/` | 地面拓扑、连接发现、缓存、剪枝与搜索 | 调用动作纯规则，不导入实机执行器 |
| `control/`、Windows 适配器 | 持续按键、鼠标、窗口、传送与交互原子 | 不决定全局路线或业务成功 |
| `perception/` | 定位、朝向、HUD、体力及运动证据 | 不把模型高度当实测高度 |
| `tasks/` | 传送、导航、采集等用例 | 调度动作，不复制运动规律 |
| `runtime/` | 会话、输入占用、取消、观测上下文 | 网页与 CLI 共用一个服务端 RunManager |
| `records.py`、`files.py` | 记录、历史读取、文件写入 | 可用于离线任务，不依赖游戏会话 |
| `app.py`、`frontend/` | 协议与展示 | 不复制规划或控制算法 |

```text
网页 / route-run CLI → app → Planner → navigation → movement 纯规则 / world
                         → RunManager → TravelTask → NavigateTask
                                      → movement 执行 → control → Windows
                         → GameSession → ObservationStream → 感知 / 执行 / 展示
所有生产者 → records → 输入快照 / 事件 / 产物 / 画面
```

旧攀爬原型归 `tools/experiments/climbing_reference.py`，生产链不导入。旧 `modules-base/`、`terrain-lab/` 冻结参照。不要用兼容转发模块维持两套正式入口。

世界基底、四色停留处理、运动路线搜索的三层职责统一见[第三层入口](navigation-scene-plan.md#三层规划与第三层攻坚入口)。当前新版演示调用 `navigation/surface/query.py` / `graph.py`，复用源世界、HoldingModel 和运动来源；活动版本由 `config/surface-demo.json` 选择。`world_api.py` 仅提供共享的只读世界 HTTP 接口；演示直接装配这些接口和静态网页，不挂载主控制台，不加载旧 Planner、感知或执行模块。主控制台仍使用旧 Planner，旧链整体退役另行处理，不能为清理新版而删除主控制台和执行器仍在使用的模块。此前失败实验保存在 artifacts/research，不由新版导入。

## 当前三层业务代码结构

当前模型规划业务独立于旧控制台与执行层。第一层世界和第二层四色规则继续放在world；第三层分为离线预处理和在线两点查询。动作生成、候选离散、时间公式和体力搜索与演示区块选择分别归属构建、查询及资源目录职责。

```text
src/mygi/
├─ surface_app.py                  # create_app(settings)：独立HTTP装配
├─ world_api.py                    # 与旧控制台共用的只读世界接口
├─ world/                         # 世界、身体净空、停留面及来源规则
│  ├─ regions.py / build_runtime.py # 制作侧来源读取与运行数据编译
│  ├─ runtime_data.py / holding_data.py # 只读运行世界与四色共享点表
│  ├─ surface_world.py            # 实际物理世界快照
│  ├─ holding.py / holding_surfaces.py
│  ├─ water_support.py            # 原生水格连续性、浮姿及岸边支撑谓词
│  ├─ path_checks.py              # 离线和端点接入共用的纯路径净空检查
│  └─ geometry.py / support.py / sweep.py / …
├─ movement/
│  ├─ timing.py                   # 已知移动时间与审计速度读取
│  ├─ planning.py / flight.py     # 已有纯运动与离线体力规则
│  ├─ swimming.py                # 普通泳参数来源；不导入执行器
│  └─ …                          # 原有基元、执行文件保持原位
├─ preprocessing/                 # 独立离线预处理，正式实现，不是转发包
│  ├─ __init__.py / pipeline.py   # 公共入口、依赖装配、单块构建/发布
│  ├─ batch/                     # 控制器、工作进程、阶段准入及资源回收
│  ├─ baseline.py / reclamation.py # 自包含维护基线；提交后回收制作缓存
│  ├─ states.py / partitions.py  # 现有采样；按状态域持久化、域内稳定编号
│  ├─ capabilities.py           # 显式目标、基元依赖与候选提供器契约
│  ├─ actions/
│  │  ├─ surfaces.py / ground.py # 表面动作、附墙翻顶、支撑补连接
│  │  ├─ air.py / glide_attack.py # 离缘、自然滑翔、滑翔转攻击
│  │  ├─ swimming.py             # 独立水面采样、普通泳、双向浅滩
│  │  ├─ water_flight.py         # 空中/攀附落水提案
│  │  └─ proposals.py            # 候选数值打包
│  ├─ primitives.py / providers.py # 离线动作绑定及生成依赖
│  ├─ layers.py / pricing.py     # 按动作/源域/目标域维护；仅实际参数参与计价身份
│  ├─ water_provider.py / water_pricing.py # 水域状态提供器；几何格式转共用计价
│  ├─ assemble.py               # 选择清单、最后映射全局编号及组装索引
│  ├─ validation.py / certify.py # 阶段连续性、实体认证与续算
│  ├─ media.py / summaries.py   # 连续水介质证明、封存几何摘要
│  ├─ store.py / storage.py      # 产物身份、完成记录、厘米编码
│  ├─ source.py / legacy.py      # 制作读取、历史候选解释
│  ├─ index.py / skeleton.py / compile.py # 索引、取舍、紧凑编译
│  └─ package.py                 # 全部来源审核、整包校验、最后激活
├─ navigation/
│  ├─ surface/
│  │  ├─ catalog.py              # 完整图目录、默认版本、单个图与世界查询上下文
│  │  ├─ graph.py / runtime.py   # 共用图操作、单一运行格式读取与结果描述
│  │  ├─ array_codec.py          # 最终运行数组的无损编码/解码，无制作依赖
│  │  ├─ contracts.py            # 稳定编码、动作数据契约，不导入构建器
│  │  ├─ query.py                # 两点局部接入、只读时间/体力搜索
│  │  ├─ policy.py / costs.py    # 固定网络的全局/局部偏好及不可变成本视图
│  │  └─ search_index.py         # 共用数值索引
│  ├─ ground_surface.py          # 原surface.py；旧地面拓扑查询
│  └─ planner.py / ground.py / combined.py / … # 旧调用者继续使用
├─ app.py                        # 旧控制台，与surface_app独立
└─ runtime/ tasks/ control/ perception/ adapters/ # 本轮未改

tools/
├─ preprocess_mondstadt.py        # build首次构建 / update增减维护
├─ compile_runtime_data.py        # 薄CLI：调用preprocessing整包编译/激活
├─ audit_surface_graph.py         # 源表面随机验收与诊断
├─ build_holding_surfaces.py      # 第二层既有构建入口
└─ resource_index.py              # surface / preview / game三种资源范围
frontend/                        # 保留现有布局、点选和操作
config/
├─ surface-demo.json              # 活动图选择，完整构建成功后原子切换
├─ surface-build.json             # 制作来源登记、运行近似尺度
├─ preprocessing.toml / holding-surfaces.toml
├─ planning-resources.toml        # 既有体力/滑翔参数，引用data中的证据
├─ swimming.toml                  # 普通泳参数，引用data/reference/swimming-model.json
└─ resource-index.toml            # 资源交付范围

data/reference/                  # 身体、运动来源与计时审计原件
data/navigation/surface-graphs/  # 逻辑制作路径；实际在MyGI-dev/preparation
data/navigation/runtime-cache/   # 不可变编译图，与装配包硬链接共享
data/runtime/mondstadt/          # 开发演示与用户安装共同消费
resources/                       # 世界基底、外观和来源资料
state/holding-surfaces/           # 四色业务产物
state/world-display/              # 显示派生几何
artifacts/                       # 证据、恢复点及隔离研究，不进入业务导入链
```

### 所有权与不变量

- 查询不导入构建器、旧Planner或执行器；正式src不反向导入tools。旧入口文件移除，不保留转发模块。旧navigation/surface.py与新包同名，因此仅将旧文件改名ground_surface.py并更新neighborhood的引用，旧算法不变。
- 图内连接的认证与否决归离线构建，运行图只读，不验证或写回连接。graph共用结果描述与并行边索引；并行边按时间竞争，不能被CSR重复项相加。滑翔与攻击下降输出为独立动作，连续体力不因折点恢复。旧六点来源兼容仅在构建读取器。
- storage统一读写三个预处理阶段。生成坐标采用1厘米网格、区块原点及共享点索引；精确残差恢复接触位置，避免舍入把胶囊推入地面或墙面。查询拿到的坐标与原计算结果一致；原几何、法线、计时和体力不量化。已有全精度图仍可读取。不能将厘米编码误解为允许碰撞判定穿透1厘米。
- query保留任意点接入、Dijkstra和非支配时间/体力标签；只验证端点局部接入，不现场补图。所有动作随时竞争、可以重复；默认以时间换算等效地面路程，不增加动作配额。人工 `DEVELOPER_README.md` 新增的可调系数及局部偏好按 mondstadt-preprocessing 的成本视图方案实施，几何认证与真实耗时独立保留。运行近似仅在离线编译实施，尺度与验收见navigation-scene-plan。
- timing从data/reference/motion-audit/cost-coefficients.json读取已审计速度，统一已有攀爬及交接的已知移动时间。未知切换和下降攻击时间继续显式未知，不填造总时长。
- planning-resources.toml的数值布局保持原契约，evidence统一引用data/reference/planning-motion-evidence.json；tools中的逐字节重复副本已移除。selection-notes.json是历史选择记录，不作为配置启用。

### 构建、数据身份与发布

`preprocessing.pipeline`装配世界、HoldingModel、PlanningResources和MotionTiming，先核对显式Target需要的提供器和计价器。build从世界首次构建；`baseline`将完整状态、合格动作几何及计价基础量、小世界/水事实和参数/规则摘要封成自包含基线。maintain直接消费该基线，新增或失效动作局部生成和认证，不回到主水源重采，不依赖首建候选大图。成本和索引在内存派生；停用域和动作退出活动图，其维护基础保留以供恢复。普通泳、双向浅滩和空中/攀附落水使用独立提供器；完整跳跃未实现。实体证明与水介质证明分开，缺失性质单独补验。每次操作独立审核封存内容。时间和体力公式唯一归pricing，water_pricing仅转换几何列格式。

水域事实来自主水表原生1米格，缺源报错。水面与陆地状态分别存储，增加水域不改变旧状态域或无关动作身份；水域事实随认证和运行图交付。在线水面端点只接水面域，不借附近陆地支撑绕过岸边证书。浮水不恢复体力，端点游泳也累计消耗。项目只使用普通泳，约1.8m/s；体力规划假设、原始值和单位缺口在data/reference/swimming-model.json，不声称实机标定。查询只消费每条连接的时间和体力，没有上一动作或加速初耗状态。

正式入口只有build和update两条线，默认准备，加--publish才激活。旧surface/build和build_surface_graph入口已移除。新来源为schema=4的certified-actions-v1；显式迁移仍可读取原schema=3的phase-layers-v1。发行均要求geometry_ready=true、pending=0，历史未认证读取不授予发行权限。编译拒绝废弃动作，激活前核对全包文件哈希和各图状态。surface-demo是消费者提交点，surface-build随后更新制作来源，两份配置不是跨文件事务。`reclamation`在完整块审核、来源引用提交后回收候选、逐候选证明、成本和落盘索引；基线以压缩来源记录及实际生成/认证契约支持后续维护，不需要旧载荷。真实维护成本和剩余边界见[世界预处理](mondstadt-preprocessing.md)。

新构建身份记录实际几何、表面标签、水域、身体/攀附许可、运动参数/证据、采样间距和相关构建规则的指纹。各阶段独立目录，最终manifest保存完整build_inputs。旧成功图保留原路径、数组/schema及原manifest，不伪写新生成依据；当前选择仍由config/surface-demo.json说明，parent不要求运行时加载旧图。

已有图可经--repack生成新的存储版本，不重新运行连接发现；新身份包含原图哈希、编码规则及格式，只有全部运行数组恢复一致才沿用几何验证缓存。原世界快照不修改，旧图作为恢复依据保留。

### 交付与验收边界

resource_index的surface范围只展开活动运行包、Python导入闭包和静态前端；不携带旧Planner、NavProbe、.NET或游戏感知资源。编译包使用相对路径并共享资产，无需制作来源目录映射。开发F5与用户Start-Surface.ps1使用同一navigation依赖组和运行包；开发仅附加dev组并构建前端。该范围服务于浏览和查询，重建原始资料另存，preview/game继续服务旧控制台。

验收保留三组真实上下行输入及完整响应，对比节点、分阶段轨迹、时间、未知标记和体力；验证原区块完整重建、失败不发布、独立资源目录加载/显示/查询，以及8788实际页面点选、交换、搜索、视角和图层操作。当前成功仍限于有限模型图，不代表任意点覆盖、实机通过或真实总耗时最优。证据见工程日志对应记录。

## 动作与运行契约

- 规划与执行共用动作类型和各能力的资源规则。攀爬共享已恢复的原生墙面变换及探测方向、顺序；身体包络、附墙和翻越仍含实验几何假设，试跑参数不冒称校准值。
- 执行前通过 movement 的统一入口校验动作与阶段，传送前拒绝不支持的契约。墙面攀爬消费 attach / ascend / mantle 的轨迹和按键；附墙前朝向接触面负法线，不用含定位误差的短锚点向量定朝向；附墙后不再要求相机朝向才能解释墙面 WASD。矮台使用 climb 能力类别中的 jump / land 阶段，不要求墙面法线、不套用攀爬体力公式；几何净空不能替代跳高能力证据。阶段变化由 HUD 与位置证据驱动，不能按预算耗时认定完成；落地同时核对目标地面的连通性。
- climbing/model 提供统一墙面基向量及输入正反变换，geometry 负责真实三角面重接触，feedback 解释当前动作的观测响应。阶段保留逐点碰撞面法线；反馈按捕获时刻从 KeyMotion 查询实际下发按键，不拿当前请求代替过去输入。方向基向量按按键组合复用，逐帧不重复查询世界几何或全局规划。
- 一次正式导航以明确传送点起算，传送与导航共享会话和记录。传送完成切换观测上下文，丢弃旧区域及迟到定位；执行消费同次采样状态；视觉状态关联其源帧，不混用最新画面和旧定位。
- 实机输入由操作系统文件锁跨进程独占。CLI 仅提交服务任务、续心跳和停止，不自行创建控制会话。取消、异常与重载先结束任务并释放输入，不重放动作。
- 体力检查点、动作时限、输入租约与任务总期限各司其职。正式导航默认不设统一总秒数上限，调用方可指定期限；按段预算和现场进度继续执行。
- 偏离地面路线时，局部重接下一拐点，不把剩余路线整体丢掉。攀爬顶头与空中异常当前会停止并保存证据，不能当成通用脱障已经完成。

## 角色状态接口

- `state/types.py` 定义不可变的 `ActorState`、当前/最大 `Stamina`、`Progress` 与读取协议。相机朝向和角色朝向分开；所有字段属于同一次采样，适配器禁止拼入缓存旧字段。`require()` 统一校验时效、游戏状态和所需字段，未知体力不填满值。
- `perception/state.py` 将视觉定位、朝向、HUD、体力与光流转换为统一状态。`GameSession` 装配状态工厂；执行器只依赖状态契约。画面帧号可空，状态序号与记录事件序号各自独立。光流像素不是米，模型支撑高度不是实测 Y。
- `ObservationStream` 负责采样、上下文失效和记录，不拥有视觉算法。传送后由采样线程重置适配器并拒绝迟到结果；数值源不依赖抓帧成功，传送等需要画面的用例单独检查画面。关闭会话释放状态源资源。
- 规划与执行验证通过 `StateCapabilities` 查询观测能力，由组合根提供，不在动作规则中查询 HUD 文件。传送 UI 独立装配图像适配器，不读取状态源内部对象；取帧与取消检查由会话提供。通用方位换算归 `world/heading.py`，取消异常归无平台依赖的 `errors.py`。
- 体力成本与预算归 movement，现场数值经 ActorState 输入执行器。`config/stamina-visual.toml` 定义 2560×1440 固定弧带，按分辨率缩放坐标；只用弧内填充长度计量，弧外两点仅估计环境色。依次判断：有亮色填充→计量；有透明空槽混合色→0；无条→按用户约定估计满体力 200。不同账号按同一弧长比例读可见上限；200 是约定近似值，不是原生遥测。非游玩界面返回未知。执行成本与观测统一单位；攀爬前当前量的 75% 足够即开始，否则恢复至观测满条；步行不等待恢复。
- `adapters/windows/memory.py` 只使用正常 Windows 只读接口；`native_state.py` 是当前构建的字段调查探针，不是可用的客户端状态源。管理员服务申请 0x410，实际句柄权限为 0x1400，缺少 VM_READ；普通进程同套读取成功，游戏模块枚举及内存读取均返回 WinError 5；坐标工具函数全局缓存也没有实时性证明，因此生产继续显式使用视觉源。静态解包不能代替当前体力、坐标和朝向，原生数据源投入使用前必须取得可信读数、核对单位/坐标约定、对象生命周期与采样一致性。

## 记录与资源

| 内容 | 位置与生命周期 |
| --- | --- |
| 权威坐标、解包原件 | `data/`、`resources/client-data/`；只读保留出处 |
| 场景与派生导航 | `resources/scenes/`、`resources/navigation/`；按版本保留身份 |
| 规划、构建、校准、实机及迁移记录 | `artifacts/records/<id>/`；保留输入、结果与关联 |
| 内容寻址源码快照 | `artifacts/records/_inputs/<sha256>`；由记录的 inputs/source.json 引用 |
| 查询缓存 | `state/cache/navigation/`；可重建，旧缓存保留原件 |
| 真实采摘账本 | `state/pickups.json`；不能随缓存清理 |
| 编译及临时产物 | `artifacts/tools/`、`artifacts/tmp/`；可重建 |

记录含 manifest.json、events.jsonl、inputs/、outputs/；有画面才增加 frames/。清单保存类型、父记录、代码修订、实际源码快照、配置、产物索引和证据完整性。大资源按身份引用，不重复复制。规划记录的 ID 作为执行记录的 parent_id。

事件按单一写入者追加。JPEG 编码和事件落盘进入有界异步队列；队列满或写盘失败显式失败，正常结束等待排空。程序完成与验收分开，acceptance 默认 unreviewed，不能据 succeeded 推断角色到达。

`/api/runs` 为兼容运行回放的过滤视图，`/api/records` 查询全部记录。旧 `artifacts/runs` 从配置记录目录的同级 runs 读取；verification、research、legacy 由 `tools/records/index_legacy.py` 只读索引，不伪造缺失结论。缓存迁移工具仅合并同身份事实，实质冲突拒绝覆盖。

## 修改范围与验证

改攀爬规则首先看 climbing 的 model/geometry；改阶段反馈看 execution；改公共执行循环才看 traversal。改离线能力包络看 planning/flight，改现场资源调度看 resources；改搜索看 navigation；改观测看 perception 与 ObservationStream；改落盘看 records。跨模块修改应由契约变化解释，不新增通用插件框架或微服务。

F5 已启用 Python reload，首次启动仍执行完整构建；前端、原生工具与资源变化各自需要构建。reload 不证明当前管理员进程已加载新代码。

当前限制影响后续实机工作：地面和接近墙面的偏差判断仍使用固定 XZ 门限；阶段交接依赖粗粒度 HUD/XZ；落地结合动作状态转换与目标地面拓扑延续模型层；有效实测 Y 会参与支撑层核对，视觉源模型 Y 不冒充实测；空中动作共用执行循环；运动参数缺少实机校准。后续应在动作和观测所属模块解决，不能靠放宽门限伪装完成。实例/能力版本的客户端拒旧机制也需单独落实。

离线检查验证纯规则、契约、生产装配和故障收口；完整到达正确支撑层必须由游戏画面及同步输入、观测证明。本轮证据见[工程日志](logs/engineering.md)，导航规则见[场景设计](navigation-scene-plan.md)，启动和工具见[开发入口](development.md)。

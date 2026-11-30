# 资源索引与使用边界

源码使用者以本页为资源入口；规则在 `config/resource-index.toml`，逐文件清单由 `tools/resource_index.py` 生成。清单包含来源、安装目标、用途、大小及 SHA256；缺文件或哈希不符不能标为齐备。索引齐备不代表路线或实机验收通过。

## 使用者需要哪些部分

| 部分 | 必需内容与取得方式 |
| --- | --- |
| 源码与配置 | Git 中的 `src/`、`config/`、`data/` 中的坐标与参数来源、`scenarios/`、前端及工具源码、依赖锁文件。`data/navigation/` 是制作侧预处理资源，`data/runtime/` 是编译后的发行资源，均不入 Git。人工维护的 `DEVELOPER_README.md` 与既有 data 原件只读；新增 `data/reference/` 保留独立来源资料。不要带开发者的 `config/local.toml`。 |
| Python 环境 | 按根 `pyproject.toml`、`uv.lock` 安装；不复制 `.venv`。完整实机依赖含 CUDA 库；独立导航使用navigation依赖组与.venv-navigation，不安装GPU/识别环境。不能把开发环境大小当作地图大小。 |
| 网页 | 从 `frontend/` 的锁文件构建 `frontend/dist/`，运行只需要 dist，不需要 node_modules。 |
| 原始场景与导航 | 只取 `config/scenes.toml` 注册的包及其绑定导航；清单继续展开 mesh、chunk、物体表和实际引用的水域文件。已有包另行提供，不在源码 Git 中；无需整个 client-data。 |
| 导航工具 | `artifacts/tools/nav-builder/` 中清单列出的 DLL、deps 和 runtimeconfig；运行需 .NET 10 host/runtime，构建才需 SDK。 |
| 实机感知与传送 | HUD 模板、BetterGI 地图的四个 SIFT 文件、PaddleOCR 的两个 slim.onnx 与识别字典；精确文件见索引。设置 `paths.map_features`、`paths.ocr_assets`，不要求安装在原开发者的 E 盘。 |
| 动作参数证据 | 运动配置实际引用的 evidence 文件也必须保留；当前试跑配置引用 `docs/navigation-field-trial.md`。 |

当前三层演示使用 `surface` 范围：只接受data/runtime/mondstadt的紧凑包，仅展开活动包内登记的区块、共享模型和程序导入闭包，不读取制作表、全量地形图集或旧Planner；制作/比较读取器仅放在构建侧，发行缺失直接报错。`preview`和`game`仍对应原控制台和实机入口，不受导航包格式替代。

`tools/resource_index.py --profile surface --output <清单路径> --archive <ZIP路径>`生成清单和便携包，支持`--project`。编译入口为`tools/compile_runtime_data.py`，默认读取config/surface-build.json的来源登记，--source-directory可替换一个来源；--activate在成功后切换运行包。原有8788网页和F5演示入口继续使用当前配置。

清单的 `source` 是当前机器读取位置，`target` 是资源包内相对路径。组装时仅复制 `files`，再写入 `generated_files` 的便携配置与水域来源映射；不把当前机器的路径直接当成其他用户的安装要求。不附带游戏安装文件、开发者账号状态或运行记录。

下载包逐文件核对大小和SHA256，并写入便携配置与payload-manifest.json；缺文件、来源变化或哈希冲突时不能发布。早期四区块样本的程序/数据安装47.79MB，ZIP37.57MB；navigation环境实测约180MB，Python约65MB，独立安装含Python共293.06MB。开发F5与独立包Start-Surface.ps1使用同一navigation依赖组和同一运行数据；开发额外安装dev组。用户不需要携带制作资料或本机resources全目录。

## 发行体积重构目标

完整蒙德基础产品仍以2～3GB为目标，尚未由四区块证明。当前减量包括世界消费投影、共享网格、四色共享顶点、连续运动折线和离线飞行冗余取舍；全部站立采样与可行地面/攀爬通路保留，具体近似及127对路线误差见[导航存储重构计划](navigation-scene-plan.md#蒙德发行体积与稀疏导航)。全量已盘点384块可用ground输入，共享模型/地形显示网格与贴图约161.6MB；完整四色、导航尚无产物，不能以样本比例宣称全产品已达预算。导航演示不含实机识别执行，应另计这些依赖。

## 来源整理与第三层接入的边界

来源整理阶段先保存来源数据，只接通前两层：原始世界几何/碰撞及身体可停留表面。`data/reference/holding-model.json` 保存身体尺寸、角度/水面比例和攀附许可说明，`config/holding-surfaces.toml` 选择来源及身体近似，`HoldingModel.load(project)` 在构建工具与读取边界显式装配。当前身体半径为0.20m；来源整理保持原几何数值、筛选规则和表面判定算法，缺少旧原件身份的字段保留来源缺口说明。

停留面缓存身份包含实际来源、选中身体参数、攀附许可与算法；旧缓存按新身份需要重建。来源整理未触发全图重算，第三层先按样例需要重建并验收。运行资源清单纳入当前配置及其实际选择的 Holding 来源。

`data/reference/` 同时独立保留运动基线、原始跳高、角色绑定、精简审计、原始跳跃曲线和旧视觉标定，便于以后取用。上一轮来源整理只归档这些资料，并冻结第三层旧寻路、运动执行、1m跳跃接入和视觉感知代码；该冻结是前轮任务范围，不是后续开发禁令。第三层实验现已归档，当前边界见[第三层说明](navigation-scene-plan.md#三层规划与第三层攻坚入口)；运动来源消费者尚未整体迁移：体力/滑翔配置的 evidence 已统一引用data中的原件，数值与解析契约保持原样。接入时同步更新显式读取边界、身份和资源清单。`selection-notes.json` 仅记录用户选择，不是运行配置。完整研究原件继续独立保存，运行无需重新解包。

## 与普通运行隔离的部分

### 当前三层演示需要保留的内容

目录名不决定是否可删；被当前运行或重建直接引用的预处理结果属于业务数据。

| 职责 | 实际位置与消费者 |
| --- | --- |
| 世界基底与外观 | `config/preprocessing.toml` 选择 `resources/world-facts`；世界清单继续引用包、碰撞、`resources/world-heightfields`、水域与 `resources/world-display`。制作侧由`RegionalScenes`读取；发行演示由`RuntimeRegions`读取编译世界与共享资产。原始client-data是扩区与重建来源，已迁到外置制作根；具体位置见下节。 |
| 四色停留层 | `config/holding-surfaces.toml` 选择 `data/reference/holding-model.json`；制作产物和显示几何缓存分别在外置制作根的`state/holding-surfaces`与`state/world-display`；运行版在data/runtime包内，无需复制制作缓存。 |
| 运动参数与依据 | 表面构建读取 `data/reference/motion-audit/cost-coefficients.json`；离线体力和滑翔读取 `config/planning-resources.toml`，其 evidence 引用 `data/reference/planning-motion-evidence.json`。共享基元及原始运动来源继续保留。 |
| 当前预处理数据 | `config/surface-demo.json`选择`data/runtime/mondstadt/<版本>`，四块图统一为surface-runtime-v2，保留各自认证状态；四色用holding.npz保存。`config/surface-build.json`登记制作来源和近似尺度；外置制作根的`data/navigation/surface-graphs`保留认证分层与来源，主项目runtime-cache保存可复用编译图，装配时硬链接共享不可变字节；两者普通发行查询均不读取。 |
| 当前成功实现与复现 | 离线制作在 `preprocessing/`，在线查询及共享契约在 `navigation/surface/`；另含 `movement/timing.py`、`surface_app.py`、tools薄入口、共享世界接口、前端和测试。上行/下行的原始复核结果及最近恢复检查点保留。 |

当前演示与旧控制台共用只读世界接口，启动不再加载旧 Planner 或执行层。`state/cache` 属于旧查询链，可重建；执行模块、原始模型、依赖环境与真实运行记录不在本次删除范围。旧第三层参考包只需保留源码、报告和代表样本，不要求保存每轮生成图与几何查询缓存。

- **第三层失败实验参考包**：`artifacts/research/third-layer-2026-11-27/` 保存源码快照、退役文件、原 data/navigation 与 primitive-demo 证据及 SHA256 清单；详见 [归档说明](../artifacts/research/third-layer-2026-11-27/README.md)。原实验源码、构建入口和数据目录已移出，不纳入正式运行资源包。
- **地图制作**：客户端原始导出、全量索引、地形、高度场、`world-facts`、ClientProbe/AnimeStudio。用于扩区、还原和重建；少量被运行清单直接引用的文件例外。
- **研究与原型**：`artifacts/research`、逆向工具、外置冻结原型`modules-base`、`terrain-lab`。保留有价值成果，不进入普通运行资源包。
- **可选能力**：`resources/vision/models` 的采集模型及对应模板；当前导航入口未装配，保留给采集能力，不计入本轮运行清单。
- **记录与个人状态**：`artifacts/records`、旧 runs、迁移证据、`state`。新用户新建；真实账本与实机证据不是随手可删的缓存。
- **可重装环境**：Python/Node 环境、SDK、工具安装压缩包；与源码和不可再生成的数据分开管理。

旧控制台 F5 和 `Start-MyGI.ps1` 的完整预构建仍会同时构建 ClientProbe，因此旧入口需要 SDK 和 AnimeStudio；surface演示F5仅构建Python与前端；已有编译产物用 `python -m mygi serve` 运行不需要解包工具。索引先明确这一牵连，不把它误写成已完成的启动解耦。全区预处理产物包含本机路径，单独列为制作资料，不冒充可直接搬走的运行资源包。

## 开发资料归档与读取位置

本批归档已迁入 `D:\MyProject\MyGI-dev`，制作数据与主项目分开，业务与制作工具源码继续由同一个Git仓库维护。主项目约7.13GB，本批迁出17.00GB、1,071,323个文件；这些是未跟随目录联接的逻辑文件大小。同盘迁移缩小主目录，不减少整块D盘或全盘占用。精确清单和验收记录位于资料根的`records/workspace-migration-20261128/`。

### 当前目录

```text
D:\MyProject\MyGI\
├─ src/、tools/、tests/、frontend/    业务与制作工具源码
├─ config/                         通用配置；local.toml登记本机制作根
├─ data/reference/、正式坐标JSON    精简参数、来源与正式结果
├─ data/runtime/                   当前运行包及本轮未处理的旧版本
├─ data/navigation/runtime-cache/ 同卷编译缓存，与运行包共享硬链接
├─ resources/                      SDK及旧控制台、识别执行依赖，本轮保留
├─ state/、artifacts/               用户状态及本轮未处理的旧产物
└─ .venv-navigation/、.venv/        导航环境与独立实机环境

D:\MyProject\MyGI-dev\
├─ preparation/
│  ├─ resources/
│  │  ├─ client-data/
│  │  ├─ world-facts/bigworld-static-01/
│  │  ├─ world-facts/mondstadt-01/  沿用原联接，目标仍在E盘，未复制原件
│  │  ├─ world-heightfields/
│  │  ├─ geometry/
│  │  └─ world-display/
│  ├─ data/navigation/surface-graphs/ 认证来源、分层与增量成果
│  └─ state/{holding-surfaces,world-display}/
├─ tools/native-analysis/          研究工具二进制
├─ project-archives/20261128-workspace-separation/
│  ├─ legacy/                     历史证据
│  └─ prototypes/{terrain-lab,modules-base}/
├─ releases/                       既有发行包和独立安装验证副本
└─ records/workspace-migration-20261128/ 清单、核验和本轮验收
```

E盘已有的研究档案和记录维持原位置，未再搬迁或复制。`D:\MyProject\MyGI-coordinate-research`仍为独立坐标研究档案；其三处拒绝访问目录尚未完整核对，本批不搬、不删源根，不宣称该归档已整理完毕。

### 读取契约

- 本机`config/local.toml`的`[paths] preparation = "../MyGI-dev/preparation"`选择制作根；该文件不入Git。未配置时继续使用工程内的标准制作布局，源码使用者不依赖开发者盘符。
- `Settings.preparation_resources`、`surface_graphs`、`preparation_state`集中提供制作路径。`resources/data/state`、SDK、实机工具与当前运行包的位置保持不变；不整体重定向全局路径。
- 世界读取、四色读取/发布、来源图读写和编译装配使用对应制作路径。`config/surface-build.json`继续登记便携的逻辑来源位置；激活新图时也保留这种登记方式，不把本机外置绝对路径写入通用配置。
- 旧清单中的绝对来源通过`preparation_source`和既有`world/provenance.py`重定位；迁移不改写来源清单、认证文件或输入哈希。旧导出索引中的绝对目录仅在读入内存时重定位。
- 编译缓存仍在主项目`data/navigation/runtime-cache`，与运行包同卷保留NTFS硬链接。没有新增目录联接；原`mondstadt-01`联接随制作目录移出，继续使用同一E盘原件。
- 当前运行包仍包含任意端点接入需要的碰撞世界、网页显示、四色、动作语义和预处理图。8788运行不读取制作资料；不能为瘦身只留下路线折线。制作源码与认证来源继续保留，便于扩区和修改基元。

### 本批核验与边界

迁移采用同卷目录重命名，保留文件本体及硬链接。前后清单逐项比较相对路径、NTFS文件身份、大小、修改时间及原联接目标，并对NPZ和选定来源清单核对SHA256；没有把跨盘复制冒充同卷移动，也没有新增一份全量副本。

从外置四块来源重新装配出的运行包身份仍为`d449d82b1dc7755e414d5d0a1d8114df159c82961576bd41cec470dd681bf420`，包内文件哈希一致，无需重新搜索或认证。8_-4来源世界的顶点、面、表面标签和边界摘要与既有记录一致，水域来源正常读取。移除制作资源可用性后的隔离运行验证通过。

该迁移当时的四区块读取、模型/四色、点选及51项相关检查已通过，证据保存在 `D:/MyProject/MyGI-dev/records/workspace-migration-20261128/`。这是历史迁移证据，不是当前认证状态；现行七块演示、水规则和扩区限制统一见[预处理基线](mondstadt-preprocessing.md#固化基线)。早期四区块独立导航安装约293MB仅作体积样本，完整蒙德2～3GB仍需全量验证。

## 保留与清理

Git 保留生产源码、配置、文档、构建工具、回归测试及其必要夹具、坐标和精简参数来源。`resources/`、`state/`、`artifacts/`、`data/navigation/`、`data/runtime/`、依赖环境与编译输出由忽略规则排除；冻结的 `modules-base/`、`terrain-lab/` 也停止跟踪，实物现已外置为参考档案。停止跟踪不删除磁盘原件，也不清除已有提交中的历史；使用者运行所需的模型与预处理资源仍按资源索引另行提供。

使用白名单定义运行资源，不能用“未进运行清单”作为删除依据。原始解包资料、独有研究成果、实机记录及个人账本保留；迁移备份先逐文件核验当前副本，过期派生产物先核对当前引用。清理结果与摘要进入统一 records，不在本页堆积历史清单。后续能力接入时更新本索引及依赖展开逻辑，不另建平行资源说明。

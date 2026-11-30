# 开发与验收入口

## 启动

在 VS Code 选择 **MyGI: Local console**，按 F5；或运行根目录 `Start-MyGI.ps1`。两者准备 Python 环境、网页与两个 C# 工具，启动本地控制台 http://127.0.0.1:8767/ 。启动网页不会自动控制游戏。

F5 已启用 Python 源码 reload，首次启动仍有完整预构建。已有环境也可用 `.venv/Scripts/python.exe -m mygi serve --reload`；不要与占用同一端口的服务并行启动。重载不代替前端、原生工具或资源构建，服务关闭先释放输入，不重放任务。

游戏为管理员权限时，控制游戏的运行进程也需同权限。模型预览、离线规划和历史读取不需要游戏。鼠标操作前由控制能力唤醒游戏；实机输入始终需要可停止、可释放和可记录。

## 当前路线演示（8788）

在 VS Code 选择 **MyGI: Surface planning demo** 后按 F5，打开 http://127.0.0.1:8788/ 。当前已有后台演示服务时直接使用页面；重新启动调试前需先结束占用8788的实例。这个入口不发送游戏输入，原 **MyGI: Local console** 仍为8767主控制台。

演示默认版本由 `config/surface-demo.json` 指向data/runtime/mondstadt中的运行包，不依赖临时state指针。页面顶部的“已预处理区块”列出当前包内登记的区块，按区块号和邻近地名选择；当前活动包包含384个区块，具体规则版本以各图manifest为准，隔离验证现状见[世界预处理](mondstadt-preprocessing.md)。选择写入页面URL，刷新保留，不改其他页面或工程默认配置。网页沿用点击起点、点击终点自动搜索，所有动作继续参与决策。默认案例优先读取该图已有案例，否则随机取点，不按连通结果筛选。四色默认显示，缺失时明确提示。

演示只装配只读运行图、端点接入/搜索、RuntimeRegions、world_api与静态网页，不构造旧Planner、RunManager或游戏会话。图与世界快照按请求身份惰性加载，串行访问一个查询上下文；仅验证端点局部接入，不验证图内边或写图。F5的 **MyGI: Build surface demo** 和用户 **Start-Surface.ps1** 都准备.venv-navigation的navigation依赖组、读取同一运行包，开发仅附加dev测试依赖并构建前端；均不需要GPU、OCR或.NET工具。原控制台的构建与执行入口保持独立。

演示由 `uvicorn mygi.surface_app:create_app --factory --host 127.0.0.1 --port 8788` 启动；F5已配置同一工厂。

surface-build记录标准制作根中的自包含维护基线；活动包独立消费运行数据。完整块来源提交后，原始候选和逐候选证明属于可回收缓存。当前演示使用8788。

预处理统一入口为 `tools/preprocess_mondstadt.py build|update`，或F5选择 `MyGI: Mondstadt first construction` / `MyGI: Mondstadt capability update`。前者首次构建，后者引用前次完成记录增减维护；默认只准备，`--publish`才制作并切换演示包。`--blocks`选区块、`--actions`指定完整能力目标，`--baseline-record`引用未发布基线，`--record`保留续跑记录；不再提供历史候选迁移线。完整职责和数据目录见[世界预处理](mondstadt-preprocessing.md#两条执行线)。来源图由本机`config/local.toml`接入`D:/MyProject/MyGI-dev/preparation`，运行端不回读制作目录。

离线实现统一位于 `src/mygi/preprocessing/`：`pipeline.py` 是单块流程，`batch/controller.py` 是区域调度，`package.py` 是整包编译/激活；tools 只保留命令入口。批处理子进程通过 `-m mygi.preprocessing.batch` 启动，不反向调用tools。旧 `navigation/surface/build/` 源码入口已移除。新编译要求所有来源完成认证，旧历史未认证图不能混入新包；激活前核对整个包，失败不修改选择。

制作阶段通过 `preprocessing/storage.py` 使用厘米坐标存储，重复点共享，接触位置保留精确校正。运行查询通过 `navigation/surface/runtime.py` 解码紧凑包，不读取制作侧存储。首次构建与后续维护复用同一存储契约，不再把手动重编码混入正式入口。

## 网页与案例

场景注册以 `config/scenes.toml` 为准，当前包含风起地和清泉镇原始场景；清泉镇导航资源为 `resources/navigation/springvale-original-01`。旧 HLOD 诊断场景不进入正式验收。

选择场景与案例，查看原始白模、碰撞层和线框，再预览路线；「聚焦路线」用于检查局部几何。案例放在 `scenarios/`，起终点或任务输入变化不应修改控制器或测试脚本。正式任务以明确传送点的权威落地坐标起算；自由点选的无传送预览不能直接当作正式执行计划。

当前最高白星案例为 `scenarios/00-confirmed-star.json`。几何路线已有用户认可的预览，完整实机到达没有成功记录；模型播放不是游戏执行。试跑配置及适用范围见[试跑参数](navigation-field-trial.md)。

定位与朝向沿用 16:9 标定，完整客户区至少 960×540；1920×1080 为当前复核分辨率。采集到画面不代表定位有效，不以旧位置替代过期或失败观测。

## 体力观测与完整线路试跑

网页点击「开始观察」，游戏画面下方显示实时体力百分比、当前量/上限及关联观测帧；可自行在游戏里消耗体力对照。正常游玩画面无体力条时按约定估计满体力 200；可见空槽为 0，可见填充按固定弧长计量。菜单或不支持的画面比例返回未知。现场体力经统一 ActorState 接入执行器，攀爬检查使用当前量的 75%，足够立即开始，不足恢复后确认满条；步行不等待恢复。

已有控制台服务运行时，在项目根目录执行完整白星线路：

```powershell
.\.venv\Scripts\python.exe -m mygi run-route scenarios/00-confirmed-star.json --field-trial
```

该入口提交传送→规划路线执行，使用 1 号位主角及实验运动预算，保留完整记录；F12 停止。CLI 自己维护任务心跳，网页可同时查看画面和体力。只观察时不用运行此命令。

## 资源与状态

源码使用者所需资源、运行/地图制作/研究资料的隔离，以[资源索引](resources.md)及 `config/resource-index.toml` 为准；逐文件依赖、哈希与便携路径由 `tools/resource_index.py` 生成。不要整体复制本机 resources、artifacts、环境与账号状态。

当前区块可用 `python tools/resource_index.py --profile surface --output state/surface-planning/distribution-index.json --archive <ZIP路径>` 生成无损便携分发包；解压后依赖另装，资源恢复原始字节。包内清单可核对大小与SHA256；下载压缩不会减少解压后的资源占用。

| 内容 | 位置 |
| --- | --- |
| 权威业务坐标 | `data/materials.json`、`data/teleports.json`；来源见 [data 说明](../data/README.md) |
| 解包原件与动作线索 | `resources/client-data/`；`client-motion-01/` 不提供实时角色遥测 |
| 原始场景包 | `resources/scenes/` |
| 派生几何、导航、高度场 | `resources/geometry/`、`resources/navigation/`、`resources/world-heightfields/` |
| 第三方工具与视觉资源 | `resources/tools/`、`resources/vision/`、`resources/hud/` |
| 可重建导航缓存 | `state/cache/navigation/`；旧 `state/navigation/` 保留，可用迁移工具合并同身份事实 |
| 真实采摘账本 | `state/pickups.json`，不按临时输出清理 |
| 新记录与产物 | `artifacts/records/<id>/`；源码内容快照去重存放在同级 `_inputs/` |
| 历史证据 | `artifacts/runs/<id>/`、`artifacts/verification/`、`artifacts/legacy/`；原件保留 |
| 迁移身份与映射 | `artifacts/migration/resources.jsonl`、`docs/resource-migration.json`、`docs/source-migration.json`、`docs/resource-locations.json` |

`DEVELOPER_README.md` 人工维护，AI 只读；权威 data 与解包原件保留。场景包使用新版本目录，不覆盖出处。新机器需另行准备资源和 SDK，源码克隆不包含本机大资源或真实状态。`config/local.toml` 存放不入 Git 的本机配置；当前 SIFT 和 OCR 资源分别位于 `E:/BetterGI/Assets/Map/Teyvat`、`E:/BetterGI/Assets/Model/PaddleOCR`。

## 依赖与离线工具

Python 依赖由 `pyproject.toml`、`uv.lock` 管理；前端为 TypeScript / Vite / Three.js，使用 `frontend/package-lock.json`。C# 工具使用各自的 `packages.lock.json`，当前 .NET SDK 10.0.404、DotRecast 2026.3.1。导航桥接产物为 `artifacts/tools/nav-builder/`，资源解析产物为 `artifacts/tools/client-probe/`。

源码与配套成品的安装、Git 跟踪范围见[仓库交付说明](repository.md)。不另维护一份手写 requirements.txt；`uv.lock` 中的 CUDA 条目是可选依赖的版本记录，不是已打包的 CUDA 文件。

默认 `uv sync --locked` 安装 CPU 感知，导航入口 `Start-Surface.ps1` 只安装 navigation 组，不安装 ONNX Runtime 或 CUDA。离线 GPU 制作用 `uv sync --locked --only-group navigation --only-group preprocessing-cuda`，CPU 制作只需 navigation。确需 GPU 花朵检测时，运行 `Start-MyGI.ps1 -PerceptionCuda`，或同步 `--no-group perception-cpu --group perception-cuda`；两种 ONNX provider 共享模块名，禁止同时安装。安装依赖不包含地图原件、模型、运行包或 SDK，这些由各自资源清单提供。

NumPy / SciPy / Trimesh / rtree 负责几何；OpenCV 负责定位和图像感知；ONNX Runtime 负责 OCR 与识别，当前 OCR 使用 CPU provider。Matplotlib 用于离线出图，不是控制链算法。

解析工具依赖 `resources/tools/AnimeStudio-official` 的源码、native 库和配置；[上游](https://github.com/Escartem/AnimeStudio.git)保留版本为 `76234e9f6f5a839504f41f9612719529fe2309a5`。上游 MessagePack 3.1.4 的 NuGet 告警属于依赖维护事项。

解包命令在 `mygi.world.importers`，通过 `python -m mygi.world.importers.<名称> --help` 查看参数，例如 `restore_scene`、`scene_package`、`index_client_assets`、`inspect_client_lua`。资源依赖还原与场景打包分开；Unity 变换归 `world/transforms.py`，Lua 字面量验证需可选依赖 lupa。一次性迁移脚本保留于 `tools/migration/`，旧目录不作为新能力入口。

## 回放与验证

规划、地图准备与实机执行共用记录组件；`/api/records` 查询全部类型，`/api/runs` 仅列实机类型，继续读取同级旧 runs。`tools/records/index_legacy.py` 只读索引历史证据，`tools/migration/migrate_navigation_cache.py` 迁移同版本缓存并拒绝实质冲突。`tools/navigation/prepare_climbs.py --help` 查看离线连接准备参数。CLI route-run 向控制台提交任务，不自行创建输入会话。

`tools/records/replay_wall_response.py <运行ID>` 用记录中实际输入区间、附墙观测及同帧光流复核墙面响应，产物进入关联的 wall-replay 记录，不发送游戏输入。缺少同帧视觉时明确缺证，不用相邻帧的流代填。

单一抓帧源供感知、网页和记录使用。运行记录关联代码/配置摘要、场景和导航身份、计划、输入区间及观测，画面为 JPEG 序列。回放按捕获时刻对齐；XZ 来自观测，Y 若由模型投影则明确为假设，不宣称实测三维轨迹。模型或画面缺失时显示缺失，不套其他场景。回放没有输入能力。

按变化范围运行相关检查；离线测试验证几何、契约与失败收口，实机画面验证动作和完整到达。过去运行结论与证据集中在[工程日志](logs/engineering.md)，不把历轮测试数当作当前功能清单。

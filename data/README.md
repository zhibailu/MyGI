# 坐标数据

当前图的生成坐标通过厘米网格、共享点索引和精确接触残差保存；由 `navigation/surface/storage.py` 恢复原坐标，不能把NPZ中的网格整数直接当作米。该格式降低重复存储，不对原世界几何、法线或计时取整，也不放宽碰撞容差。

`navigation/surface-graphs/<区块>/<身份>/` 独立保存可重建的第三层预处理：`graph.npz` 为位置、表面、动作轨迹、已知秒数、未知阶段标记及体力需求；`manifest.json` 为范围、源几何身份、身体、离散与限制；`world.npz` 和 `world-index.json` 为验收使用的源碰撞快照；`audit.json` 保存源表面随机查询的全部输入、输出与失败，不能只凭构建完成认定覆盖通过。它们不修改原始地图或素材坐标。`config/surface-demo.json` 选择当前演示版本；`air-validation.npz` 保存按需验证的通过/否决状态，`air-demo.json` 保存可复查的点对与结果。活动目录保留当前版本，中间图归档到 `artifacts/research/third-layer-2026-11-27/surface-graph-iterations/`。

- `teleports.json`：936 个地标及传送落点，沿用原始结构；`position` 是地标 XYZ，`tranPosition` 是传送落点。
- `materials.json`：35,125 个采集实例、4,955 个调查点，统一放在 `points` 数组。每点保留唯一 ID、场景、类别、物品 ID、名称、XYZ 及初始化条件。

素材读取：`SceneCatalog().get(id)` 按 ID 取点；`materials("风车菊")` 返回提瓦特 82 个初始化候选。不同场景不混算，坐标为 Unity XYZ，Y 向上；物件 Y 不等于实时角色 Y。配置存在不保证账号当前已刷新。

传送点来自 [BetterGI 0.66.0](https://github.com/babalae/better-genshin-impact)，原始许可证保留于本机源码的 LICENSE（GPLv3）。素材来自 [Merprose2/LunaGCR-Resources](https://github.com/Merprose2/LunaGCR-Resources/tree/a64cf90adbcbb4fec3ad1c00d94bfb455511e080)；名称参考 [girluh/LunaGC-Resources](https://github.com/girluh/LunaGC-Resources/tree/28ab7edaf339c414eaeb0e7b492888a77f2a2472) 及 [Yatta](https://gi.yatta.moe/api/v2/chs/material)，具体来源版本写在素材 JSON 的 `source` 中。

scene 11/102/103 缺完整采集配置；165 个采集实例名称未知，保留原物品 ID。入口缺失时询问开发者，不自动换成在线地图标记。

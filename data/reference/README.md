# 可复用来源记录

这里独立保留来源事实、派生基线、旧标定与证据。每份记录注明版本、单位、适用条件和来源或证据缺口；用户选择与原始数据分别记录。

前两层接通 `holding-model.json` 和碰撞表面标签：原始身体尺寸及静态许可说明留在数据中，当前半径取整由 `config/holding-surfaces.toml` 选择，读取入口是 `HoldingModel.load(project)`。旧证据身份未保留的字段如实注明，不把迁移当成重新验证。

第三层表面构建及地面补连接已读取 `motion-audit/cost-coefficients.json` 中有来源的速度；固定滑翔与体力仍由 `config/planning-resources.toml` 及其证据提供。其余运动和视觉资料以归档为主：`planning-motion.json` 是保持既有数值的名义规划基线，不是完整实机物理；`jump-heights.json` 保存女主动画根位移峰值；`visual-calibration.json` 保留旧 BetterGI alpha 模型与相机先验。既有1m跳跃策略仍在冻结的原代码及调用中，`selection-notes.json` 只记录用户选择，不是生效配置。原运动配置保持兼容结构，仍读原先的 tools 证据。其余未接入的运动/视觉副本不作为当前生产数据权威。

`motion-audit/` 保留摘要、系数、索引、角色实际绑定、攀爬/滑翔证据，以及三种跳跃的原始压缩数据、解码曲线和绑定。它是精简归档；索引中未随目录保存的完整调查原件继续独立保留。普通运行不读取归档中的外部调查路径，也无需重新解包游戏。

当前接入及分发边界见 [资源使用边界](../../docs/resources.md)。

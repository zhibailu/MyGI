# 采集与控制约定

[DEVELOPER_README.md](../DEVELOPER_README.md) 为人工维护的需求依据；本文件只记录采集职责。运动规则统一见[导航设计](navigation-scene-plan.md)，运行与输入占用见[工程架构](project-architecture.md)。

1. 流程为规划、传送落地定位、宏观导航、近点识别、F/OCR 交互、结果确认、记录。相关素材 F 已亮起时立即交互，不继续视觉对准。
2. 远处按坐标导航，近处用目标识别接近；坐标 ID、视觉目标与采摘记录明确关联。已处理目标不重复追逐。
3. 真实采摘以交互和结果确认为准；仅靠近的演示不记作采集成功。素材有刷新周期，允许正当测试，采完换点，不能无节制重复消耗。
4. 权威输入只读 `data/teleports.json`、`data/materials.json`；来源见 [data 说明](../data/README.md)。真实账本为 `state/pickups.json`，不随运行记录清理。
5. 采集用例归 tasks，识别归 perception，交互动作归 control，账本保存真实业务状态。复用 `src/mygi/` 已迁入能力，不依赖旧 `modules-base/` 或 `terrain-lab/`。
6. YOLO 的现有配置为 CUDA、置信度 0.25、NMS 0.45；参数不是准确率证明，需按实际素材核验。采集依赖不应成为每次纯导航的必要条件。

采集模块存在不表示已经接入完整网页任务；采集成功与导航到达分别凭实机记录验收。

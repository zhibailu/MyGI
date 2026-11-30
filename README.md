# MyGI

**面向《原神》的 Agent 辅助实验 · 三维导航与任务执行探索**

[下载导航演示](https://github.com/zhibailu/MyGI/releases) · [开发指南](docs/development.md) · [项目架构](docs/project-architecture.md) · [开发者笔记](DEVELOPER_README.md)

MyGI 希望从用户的任务需求出发，结合地图、实时感知与运动能力，规划并执行采集等任务，并支持人工接管。项目仍在实验阶段，目前公开展示的重点是 **三维地图上的多种运动方式组合寻路**。

## 目前可以体验什么

| 能力 | 说明 |
| --- | --- |
| 三维地图浏览 | 切换已预处理区块，查看场景、碰撞参考与四色停留表面 |
| 交互式寻路 | 点选起终点或随机取点，预览行走、攀爬、滑翔、下落攻击、游泳等动作组合 |
| 路线检查 | 查看动作分段、已知耗时与未完整计时的部分，聚焦路线检查局部几何 |
| 离线地图处理 | 将世界几何、停留状态和运动规则处理成可复用的运行图 |

导航演示独立运行，不向游戏发送输入。路线预览与实际游戏执行分别验证；完整的对话式任务 Agent 仍是开发目标。

## 体验导航演示

当前推荐在 **Windows** 上使用，准备 [uv](https://docs.astral.sh/uv/getting-started/installation/) 与 Python 3.13。

1. 打开 [Releases](https://github.com/zhibailu/MyGI/releases)，下载同一版本的**全部分卷**、`download.json`、`Restore-Runtime.ps1` 和 `Restore.cmd`，放在同一个目录。
2. 双击 `Restore.cmd`，校验并恢复到旁边新建的 `MyGI` 目录；已有目录不会被覆盖。
3. 运行恢复目录中的 `Start-Surface.ps1`，按提示准备依赖，然后访问 **http://127.0.0.1:8788/**。

成品包含配套的预处理地图和网页，普通导航无需 Node.js、CUDA、.NET，也无需重新处理地图。具体资源与分发方式见[仓库与成品交付](docs/repository.md)；以实际 Release 附件及说明为准。

## 从源码开发

Git 仓库保存源码、配置、测试及必要的参数依据。体积较大的运行地图通过配套 Release 分发，**仅克隆源码尚不足以运行地图演示**。

- 从匹配的成品中接入 `data/runtime/` 与 `config/surface-demo.json`。
- 修改或构建网页需要 Node.js；Python 依赖由 uv 和锁文件管理。
- 在 VS Code 中选择 **MyGI: Surface planning demo** 并按 F5，会准备依赖并构建网页。也可先在 `frontend/` 中运行 `npm ci`、`npm run build`，再用根目录的 `Start-Surface.ps1` 启动。

游戏感知与执行使用独立入口及资源，详见开发指南。

## 文档

- [项目架构](docs/project-architecture.md)：模块职责与当前边界。
- [世界预处理](docs/mondstadt-preprocessing.md)：运行图制作、维护与发布。
- [资源索引](docs/resources.md)：源码、运行资源与研究资料的归属。
- [开发者 README](DEVELOPER_README.md)：作者人工维护的需求、设计取舍与笔记。

MyGI 是个人实验项目，与《原神》官方无关。

# 仓库与成品交付

Git 保存业务源码、测试、必要的测试夹具、配置、运动参数及其依据。GitHub 首页由根 `README.md` 提供，作者人工维护的需求与设计笔记保存在 [DEVELOPER_README.md](../DEVELOPER_README.md)。Python 依赖由 `pyproject.toml` 与 `uv.lock` 管理；前端和 C# 工具各自保留锁文件。

不提交本机 Python/Node/CUDA 环境、第三方 SDK、原始解包资源、制作候选和认证缓存、运行记录或个人配置。CUDA 后端源码和可选依赖声明属于源码，不能随环境文件一起排除。现有真实场景测试夹具用于回归验证，保留在测试目录。

## 已完成的预处理结果

`data/runtime/mondstadt/<identity>/` 是用户必需的最终成果，不是可丢弃缓存。它与对应源码一起交付，采用 GitHub Release 附件承载，不塞进 Git 历史。普通用户下载成品即可使用，不能把重新预处理地图作为安装步骤。

成品包括完整运行图、查询起终点接入几何、水体、现有演示需要的四色及显示数据；不包含首次制作来源和认证中间产物。包 manifest 关联图、文件摘要和默认选择；`config/surface-demo.json` 指向实际安装版本。下载压缩和安装后体积分别统计。

发布附件超过 GitHub 单附件大小限制时按传输分卷，并附每卷字节数、SHA256、完整 ZIP 摘要和恢复脚本。分卷只是传输格式，不改变图或精度。资源包与代码版本配套发布，不能拿资源缺失的源码仓库冒充可直接运行的成品。

## 依赖选择

推荐 Python 3.13、uv，以及构建网页时使用的 Node.js。Windows 为当前实机执行平台；导航与离线算法单独装配。

| 用途 | 安装方式 |
| --- | --- |
| 普通导航、CPU 预处理 | `uv sync --locked --only-group navigation` |
| CPU 主程序 | `uv sync --locked` |
| CUDA 离线预处理 | `uv sync --locked --only-group navigation --only-group preprocessing-cuda` |
| GPU 感知主程序 | `uv sync --locked --no-group perception-cpu --group perception-cuda` |

`Start-Surface.ps1` 自动使用独立 `.venv-navigation`。`Start-MyGI.ps1` 默认 CPU 感知；显式 `-PerceptionCuda` 才选择 GPU 感知。预处理 CUDA 与感知 CUDA 是不同能力，不因使用其中一个就安装另一个。`uv.lock` 包含所有可选方案的锁定元数据，实际仅安装所选组。

普通用户下载对应 Release 的全部分卷、`download.json`、`Restore-Runtime.ps1` 和 `Restore.cmd`，放在同一目录后双击 `Restore.cmd`，校验并恢复到旁边新的 `MyGI` 目录；已有目录不会被覆盖。然后运行该目录的 `Start-Surface.ps1`。普通导航需要 uv/Python，不需要 Node.js、CUDA 或 .NET，也不需要重新预处理。源码使用者可以把此成品的 `data/runtime` 和匹配的 `config/surface-demo.json` 接入克隆目录，再用 F5 的 Surface planning demo 启动；自行修改前端才需要 Node.js。游戏执行还需它自己的感知资源及原生工具，不能由导航成品的安装体积推断其依赖。

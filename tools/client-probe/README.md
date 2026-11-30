# 客户端离线资料

资产导出由 `ClientProbe.csproj` 负责；原生类型与方法恢复由 `native_names.py` 负责。两者只读取客户端文件，不连接游戏进程。

## 原生索引

`native_names.py` 校验本机国服 7.2 文件指纹后，向统一 RunRecord 导出类型、方法、代码地址与攀爬字符串引用。版本常数不能跨构建套用。名称混淆的类保留原名；资源中的 MonoScript 名称不等同于已恢复的原生类名。

`native_catalog.py` 将该记录与字符串原件整理为单个 SQLite 文件，包含：

| 表 | 用途 |
| --- | --- |
| `types`、`methods` | 全部类型、所属方法、原生 RVA、元数据文件偏移 |
| `literals` | 全部字符串原文 |
| `refs` | 本次提取的攀爬相关代码引用；不是全部字符串的完整交叉引用 |
| `annotations` | 有证据的用途注释与解释边界，来源为 `native_annotations.json` |
| `bodies` | 已选择反编译的方法体及 SHA256；伪 C，不是原始源码 |
| `provenance` | 客户端与字符串指纹、提取来源 |
| `search` | 类型、方法、字符串的全文索引 |

查询只需 Python 标准库和 SQLite 文件，不需要游戏、网络或 Ghidra。示例中的 `<catalog>` 替换为生成的数据库路径：

当前国服 7.2 快照：`artifacts/records/20261124T081021-532f984606/outputs/native-catalog.sqlite`（89,748 类型、741,021 方法、87,252 字符串、191 个选取的函数体）。这些资料可用于其他客户端机制调查；`refs` 和用途注释集中于本轮攀爬调查。混淆名不代表已经理解其语义。

```text
python tools/client-probe/native_catalog.py query <catalog> --search ClimbHor
python tools/client-probe/native_catalog.py query <catalog> --type 66476
python tools/client-probe/native_catalog.py query <catalog> --rva 0x12ed8650
```

从提取记录重建索引：

```text
python tools/client-probe/native_catalog.py build --record <record-directory> --literals <literals.json> --bodies <decompiled-directory>
```

默认创建子 RunRecord，保留来源与数据库指纹；指定 `--output <catalog.sqlite>` 可独立导出。`--bodies` 可省略，类型与方法索引覆盖全量，方法体只覆盖已选取的函数。数据库内包含文本，搬走后依然可按 RVA 读取，不依赖原始导出目录。

`DecompileNative.java` 在 Ghidra 中按恢复的符号表标记函数并导出指定 RVA 的伪 C。参数为 `symbols.tsv output-directory RVA...`；符号表每行是十六进制 RVA、制表符、符号名，可附第三列 `float` 或 `noreturn` 表示已核对的 ABI 事实。伪 C 需要核对指令、调用者及数据含义后才能移植。安装工具属于可重建产物，放在 `artifacts/tools/native-analysis/`；运行结果归入 `artifacts/records/`。

## 攀爬入口

- `0x105b2980`：混淆类型 `AKCCLHMGNDJ` 的构造函数，初始化 `ClimbMove0/1`、攀爬角和转角参数。
- `0x1059ab40`：墙面坐标变换、运动探测和接触修正；`model.wall_motion` 移植其变换，`geometry.contact_step` 采用先运动探测、后完整法线重探的顺序与方向。转角回退、动画位移、距离配置及翻越条件不属于已完成移植。
- `0x10582710`：二维输入向目标方向渐变，依赖角色配置与帧间隔；保留证据，不擅自填加速度。
- `0xac3b7f0`：攀爬坡度上限的配置读取；函数存在不代表数值已取得。

精简证据与移植范围见 `native_annotations.json`；实验结果进入统一记录，不在本说明累积过程。

## 实时状态调查

静态类型/函数恢复不等于实时遥测。`artifacts/records/20261124T094405-d9100324b4`、`20261124T094825-3638f86076`、`20261124T095107-dc0551ae6a` 保存角色、Transform 与体力 UI 方法的伪 C；GetAvatarPos 的全局值仅为工具函数缓存，体力 UI setter 也不是角色资源字段。

只读权限证据：`artifacts/records/20261124T095740-44c24b524c/outputs/`。管理员服务能打开 QUERY_INFORMATION / VM_READ 句柄，但 Toolhelp、EnumProcessModulesEx 与 ReadProcessMemory 返回 WinError 5；不能把句柄打开成功标作数据可读。对应诊断入口为 `/api/state/native/access` 与 `/api/state/native/fields`，均需会话 token，不创建控制会话、不唤醒窗口、不调用客户端函数、不写入进程。

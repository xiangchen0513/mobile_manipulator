# 2026-12-22 模块重构实施决议

**由已读完架构报告的 Gemini 原会话直接执行。采用方案 C 的目录目标，同一轮完成实现迁移、旧入口兼容、配置切换和离线验收。** 按依赖顺序逐组迁移，每组验证后继续，组间无需用户再次批准。范围以本文为准。[原任务书](../../handoffs/2026-12/20261222_gemini_modular_refactor.md)中的 12 类盘点、配置示例和配对验收继续有效。前期“只加入口、六文件字节不动”的限制已由用户最新要求和以下备份方案更新。

## 1. 我们已经备份了什么

评审窗口已在 `research/active-view-ppo` 本地提交 `76b410cadda3fea4e27796950312c9fc2e45e419`，涵盖截至第七批的项目源码、实验入口、文档和架构审阅。没有推送。提交后补充的本决议及索引属于工作区新内容，保留即可。Gemini 不再提交，不切换分支，不清理、不覆盖已有工作区。

[同机备份目录](../../../generated/archives/pre_modular_76b410c/)保留 `source.bundle`、`data.tar.zst`、`SHA256SUMS` 及 `manifests.sha256`。前者包含本分支完整 Git 历史，数据包覆盖归档时的 generated、assets、third_party 文件，排除备份目录自身、嵌套 .git 和 Python 字节码缓存。已对照磁盘内容及校验和。这是同盘备份，不能抵御硬盘故障。无需在项目内重新解压。

第 5–7 批 15 份历史清单已在重构前全部校验通过。**历史版本用于核验原始指纹，新版本通过配对行为验证。** 保留原清单、旧实验和运行记录原样，允许迁移涉及的项目源码。按原清单对新工作树直接运行校验时，已迁移源码预期会改变哈希。必须逐一披露变化并排查非预期项。禁止更新旧哈希、混入旧实现在新路径中冒充验收、从备份目录加载代码来通过新版本测试。

在仓库根目录执行以下 Bash 命令可独立复核历史版本。已试跑通过。命令把指定提交的源码导出到临时目录，只读校验当前原始数据，退出后临时目录自动清除。不得在临时目录运行实验。

```bash
set -euo pipefail
base=76b410cadda3fea4e27796950312c9fc2e45e419
backup=generated/archives/pre_modular_76b410c
sha256sum --quiet -c "$backup/manifests.sha256"
python3 -B - "$base" "$backup/manifests.sha256" <<'PY'
from pathlib import Path
import subprocess, sys, tempfile
base, pin = sys.argv[1:]
files = [line.split(None, 1)[1] for line in Path(pin).read_text().splitlines()]
assert len(files) == 15
with tempfile.TemporaryDirectory() as tmp:
    snapshot = subprocess.check_output(['git', 'archive', base, 'mobile_manipulator', 'launch', 'docs'])
    subprocess.run(['tar', '-xf', '-'], input=snapshot, cwd=tmp, check=True)
    (Path(tmp) / 'generated').symlink_to(Path('generated').resolve(), target_is_directory=True)
    subprocess.run(['sha256sum', '-c', '--quiet', *files], cwd=tmp, check=True)
print('历史源码与实验数据校验通过', len(files))
PY
```

## 2. 独立复核与六项决定

1. **重构深度。** 基线包实际包含 100 个 Python 文件、28,989 行，旧执行器被 86 个文件直接 from-import。存在包间双向引用，部分在函数内延迟导入，不能由此推断已发生运行时循环导入。主链这次实际拆分，关键算法体与控制执行顺序不变。先做旧入口基准，禁止重构后用两个都指向新实现的入口自证等价。
2. **方法目录。** 先按功能建包。解析、VGN、Edge、GraspGen-X 分文件，std 和 VN 共享 Edge 适配器。cuRobo 有模型、批量 IK 和规划三套协作代码，放在同一专属子包。以后出现独立配置、模型和多文件实现再单设方法目录。第三方原仓和权重留在原处。
3. **真值隔离。** `grasp_diagnostics.py` 顶层导入 `compound_geom_eval`，同时含在线和离线诊断。`observation_replay.py` 也同时持有在线及真值加载器。拆开职责，共用的纯几何下沉。只挪文件会保留原依赖。在线调用不得导入离线真值评测实现或读取动态真值。受控掩膜来源须保留说明。
4. **实验复用。** 提炼 `PhaseContactAuditor` 到公共评测包，旧实验源文件维持归档，明确版本来源。用保存的接触事件或最小模拟观察器重放，比较阶段分类、去重、计数和异常对。`exp08_batch5/hybrid.py` 与 `exp10_batch7/filter7.py` 继续作实验引用，暂不改默认选择策略。
5. **其他整理。** `rgbd.py` 延迟加载已有 `rgb_to_hsv`，不另写颜色算法。四份场景 JSON 统一收在 `tasks/data/`，旧路径用仓库内相对符号链接兼容，逐个验证 Git 可跟踪、内容哈希和直接读取。若实际工具链不支持链接则保留原位置及单一数据源。`mobile_baselines.py` 有读取源码的测试，冻结正式 B5 和历史控制流。历史 Stage-0/1 入口保留，在模块指南分组，不做无关搬迁。
6. **新增算法落位。** 每类负责自己的定义、适配和可用性说明。`modules/` 只聚合目录、检查配置和编排。新增一个方法时在所属包增加实现与登记，配最小输入及切换例，禁止强制改写全链。单实现和暂未接入项照实列明。

## 3. 目标结构与迁移顺序

本项目 `.gitignore` 的 `core` 规则会忽略任意深度的同名目录，已用 `git check-ignore` 验证。**基础契约使用 `contracts/`**。下列是实施边界，文件名可顺应仓库现状微调。

| 顺序 | 目标位置 | 要做的实际工作 |
|---|---|---|
| 0 | `launch/experiments/exp11_module_check/` | 先锁定旧实现输入、环境、种子、容差和输出；记录旧导入符号、签名、失败类型与关键返回字段。单独新建产物，旧文件保持原状 |
| 1 | `contracts/`、`kinematics/`、`scene/` | 将执行器的夹爪开合与抓姿、持物、轨迹、验证和执行报告类型提到轻量模块。FK、关节限位、DLS IK 归运动学。碰撞盒生成、SAT、独立 USD 校验归场景碰撞。按物理含义核对重复常量，保留不同标定值和精度 |
| 2 | `planning/`、`planning/curobo/`、`tasks/` | 自研规划器归 planning。cuRobo 保持模型、批量 IK、规划三个实现文件，独立 IK 入口按需加载。旧执行器文件保留原执行循环与兼容导出，特征白名单及记录构建单列。禁止修改控制、仿真 runtime、物理参数和接触规则 |
| 3 | `perception/`、`grasping/generators/`、`grasping/` | 分割、观测、局部融合、单视拟合归感知。抓姿协议、夹爪坐标适配、各生成器、候选存储、在线评价和选择归抓取。将 observed_grasp_candidates 中几何拟合与候选生成分开，高层串联放到编排处。保持坐标系、TCP、翻转、预算和排序语义 |
| 4 | `evaluation/`、`tasks/` | 离线真值几何、离线诊断、接触审计独立。分离在线回放输入与真值加载。保留历史 API，新主链直接使用新实现路径。梳理资产装配、场景规格及历史 demo 的依赖，必要时提取共享类型，避免为消除图中箭头去改控制或演示行为 |
| 5 | `modules/`、各能力包 | 统一轻量查询、按需构造和配置驱动切换。完整列出 12 类。实际跑通分割或受控回放、抓姿、独立 IK、完整规划的对照。明确内部 IK 绑定，非法覆盖必须报错。保留独立 OBB 审计 |

迁移中每个有效实现只有一份主源码。兼容模块可显式重导出，必要时延迟加载。必须覆盖内部实际使用的私有符号，包括 `_apply_optional_base_hold`、`_move_arm_tracked`、`_fast_box_separation`、`_rotmat_to_rotvec`。避免同一文件被不同包名重复载入，保持新旧类对象身份。检查旧序列化路径、相对导入、资源定位、脚本路径、方法名和补丁点。`exp10_batch7/profile7.py` 依靠 `inspect.getsourcelines(BatchIK.solve)` 匹配特定源码行，迁移时保留其可定位性，避免无关格式化。`sim/runtime.py` 无本次迁移需求，保持字节不变。

## 4. 通过条件

- **结构**　报告新旧目录映射、实际迁移与兼容文件。重点检查感知、抓取、运动学、规划的新实现是否仍借用旧执行器取常量或类型。分别列出模块级导入、函数内依赖及仍保留的历史例外。轻量列举不能强制加载 Isaac、Torch、cuRobo 和权重。确认新文件未被忽略。
- **行为**　沿用原任务书的小样本。至少覆盖 C02 正例、C10 具体失败候选、C08 或 F1 网络候选。比较每个后端自己的改前与改后结果。核对候选身份、数值、首解/未解、翻转、关节、各段轨迹、OBB 复核及原因。连续量给出最大误差。离线仅测缓存的后端明确标出。必须保存真实运行入口及模块来源路径。
- **隔离与兼容**　在线数据独立副本不带真值文件，禁止读原始真值目录，核查在线结果一致。新进程分别从旧入口和新入口导入，覆盖私有符号、缺依赖和非法组合。运行受影响的已有离线测试，不削弱断言。对执行循环和冻结路径做函数体 AST 对比及可行的离线命令轨迹回放，记录物理执行仍未复验。
- **收尾**　若某处迁移无法保真，仅撤回自己对该处的改动，保留其余已验证结果并注明原因。不要用 Git 恢复或清理用户工作区。交付中文目录、命令、变更映射、配对结果、历史与当前校验差异、新版独立清单、残余风险和未测项。同步总账。禁止启动 Isaac、前馈试验、训练、站位实验和新网络复现。完成后暂停供独立评审。

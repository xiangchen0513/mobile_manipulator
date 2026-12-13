# 强化学习前基础设施收尾与冻结

> 后续服务器运行验证见 [FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md](FOUNDATION_PRE_RL_RUNTIME_VALIDATION.md)。本报告保留冻结当时的 NOT RUN 和故障事实。

执行日期：2026-12-06 至 2026-12-07。状态：**静态验证通过，运行待验证快照**。本轮由用户授权本地提交和阶段标签；不 push、不改远程、不重写历史，不开始 PPO 实现。

## 1. 本轮修改与归档范围

- 默认夹爪从 legacy_g1 恢复为 `mobile_manipulator/config/values/gripper.yaml: selection.type: parallel`；legacy_g1 完整保留。修正选择入口注释和两个诊断提示，不改选择逻辑、物理参数或测试阈值。mimic 参数的 Hz 注释改为未实测的 PhysX 工程值，数值仍为 400。
- 归档上一阶段已经存在的平行夹爪独立 USDA/生成器、装饰视觉、麦轮 B1、YAML 迁移、动态蓝块、共享接口适配、定向测试和设计文档。它们是此次提交的一部分，但不是本轮重新开发。
- 更新 README、COMMAND、代办和配置文档当前状态；补上精炼状态机说明；旧蓝块动态化待办标为已实现，保留人工退离/IK 锁定体验待办。保留用户 AGENTS 原修改，不另改规则。
- 在 [工程审计与规划](../SIMULATION_AUDIT_AND_RESEARCH_ROADMAP.md) 追加用户确认的架构/SB3 决策，原审计的 legacy 默认、失败和宿主情况保留为当时事实。
- 不调整新旧夹爪机构、Drive/质量/惯量/摩擦、Common Action、底盘模型、场景尺寸/布局、Safety 语义或既有验收阈值；不重建 USD，不修改第三方源码。

当前六个场景为 empty、tabletop40、occlusion40、tabletop40_wide、occlusion40_wide、experiment1_table50。三个 occlusion 场景的蓝色 Object 已经动态化；parallel 默认下旧 C3 走廊诊断明确拒绝，不绕过保护。50 cm 指桌板上表面，厚 2 cm；不代表所有抓取/视点可行。

## 2. 宿主环境与跨主机恢复

| 时间/主机 | 实测 | 本轮处理 |
|---|---|---|
| 12 月 6 日，双 RTX 3070 Ti | PCI 1a/67，内核驱动 580.178.04、NVML 580.196 不匹配；显存无法读取；可用内存约 54 GiB，无 swap，无 Isaac | 不启动仿真，保存环境和静态结果；未改驱动/BIOS/系统 |
| 12 月 7 日，RTX 2060 笔记本 | PCI 01:00.0，显示活动；580.196.07，nvidia-smi 正常；6144 MiB 中约 5640 MiB 空闲；15 GiB RAM、约 10 GiB available、无 swap；root=/dev/sda2、home=/dev/sda3 均 rw | 按 AGENTS 显式 CPU Physics，GPU 渲染；确认无已有实例后，仅尝试一次有界回归 |

`CUDA_VISIBLE_DEVICES` 未设置。12 月 7 日检查到启动期 i2c/ucsi 相关错误，所查日志未见系统盘 I/O、EXT4 断连或 NVIDIA Xid；这不构成宿主长期稳定认证。前一服务器驱动故障不能因换机而标记已修复。

本次 Kit 警告 `IOMMU is enabled` 并继续进行 P2P 检测；后续停在 `Waiting for RtPso async group async compilation`。没有证据将等待归因于 IOMMU 模态窗口、OOM、夹爪或硬件损坏，不自动改 BIOS/GRUB。过程监测约剩余 5265 MiB 显存、3.6 GiB 可用 RAM，仍不足以排除其他初始化问题。

证据：[初始主机](foundation_pre_rl_20261206/host_check.json)、[换机预检](foundation_pre_rl_20261206/host_check_20261207.json)、[运行状态](foundation_pre_rl_20261206/runtime_status_20261207.json)、[宿主退出确认](foundation_pre_rl_20261206/postflight_20261207.json)。

## 3. 配置恢复与实际测试

| 检查 | 结果/边界 |
|---|---|
| 审计原 61 项离线测试 | **61 PASS**，约 0.538 s；configuration 10、dynamic_occluder 5、experiment1_scene 5、contact_policy 18、contact_safety 23。原两项失败随 parallel 默认恢复解决，快照/断言未改 |
| parallel + wheel 离线测试 | **11 PASS**，约 3.999 s；含 USD 类型/限位/驱动/视觉物理隔离、选择映射和 Reset 逻辑，不是 PhysX 抓取重验 |
| 新旧 USD 依赖解析 | parallel 与视觉 baseline 各 6 层，legacy 5 层；9/13 刚体结构符合各自模型。只有 Kit `OmniPBR.mdl` 未由独立 USD resolver 定位，实际安装文件和 SHA256 已记录 |
| 模型保护 | assets/description 23 文件中 21 个哈希不变；两个新 USDA 仅清理末尾多余空行，属性正文不变，见 protected_assets.json；新旧几何未重建 |
| 12 月 7 日 CPU Physics 启动 | **启动超时，物理回归 NOT RUN**。180 s 后 SIGINT，15 s 宽限后 timeout 强制终止，退出码 137；非正常 Demo cleanup |
| 机器人/场景、开合/Reset、基础 arm/base、RGB-D、40 cm 抓取、动态物体 Reset、50 cm 观察 | 均未在本轮完成运行判据；尚未进入 Demo 构造。没有新截图，不能将历史图冒充本轮结果 |
| 后续 40 cm 抓取实例 | NOT RUN；首次初始化超时后遵守 AGENTS 停止新增仿真，没有利用编译缓存反复尝试 |
| SB3 CPU 导入 | PASS，但依赖不满足，未创建 PPO 模型/训练/分配 CUDA，不是训练兼容性 PASS |

离线命令（开发验收，不写入 COMMAND）：

```bash
PYTHONDONTWRITEBYTECODE=1 /home/xiangchen/miniconda3/envs/env_isaaclab/bin/python -m unittest \
  tests.test_configuration tests.test_dynamic_occluder tests.test_experiment1_scene \
  tests.test_contact_policy tests.test_contact_safety -v
```

原始结果：[61 项](foundation_pre_rl_20261206/offline_61_tests.txt)、[11 项](foundation_pre_rl_20261206/offline_visual_gripper_tests.txt)、[USD 审计](foundation_pre_rl_20261206/asset_dependencies.json)。离线 USD 环境使用安装的 `isaacsim/extscache/omni.usd.libs-1.0.1+d02c707b.lx64.r.cp310` 作为 PYTHONPATH、其 bin 作为 LD_LIBRARY_PATH，不启动 App、不安装工具。

唯一启动的 harness、终端/Kit 日志和退出码保留于 `generated/evidence/foundation_pre_rl_20261207/scene_camera/`。harness 复用正式 Demo、capture_camera_frame 和 move_camera_arm，计划检查桌板/腿 bounds、两个动态物体、三个夹爪开度、观察姿态/新帧和 Reset；其运行停在 AppLauncher 内，不能把“脚本写了断言”当作断言已执行。宿主事后确认无 Isaac 进程。运行超时日志另归档，未覆盖首次归档或历史失败。

历史 physical PASS 继续保留在 PARALLEL_GRIPPER、WHEEL_VISUALS、SCENE_INFRASTRUCTURE 报告及对应 evidence 中。它们支持已有实现的限定能力，不替代本轮待补回归。

## 4. Conda、SB3 和第三方源码恢复记录

两个环境都保存了 `*_metadata.json`、`*_pip_freeze.txt`、`*_conda_explicit.txt`，目录为 [foundation_pre_rl_20261206](foundation_pre_rl_20261206/)。这是已装环境的精确清单，不是已验证干净重装的 lockfile；未打包全部二进制环境，重建仍依赖可取得的包和平台兼容性。

| 环境 | 关键版本 |
|---|---|
| env_isaaclab | Python 3.10.21；Isaac Sim 4.5.0.0；IsaacLab 仓库 v2.1.1 / Python 包 0.41.3；torch 2.7.0+cu128；numpy 1.26.4；SciPy 1.15.3；Warp 1.17.0；SB3 2.9.0；gymnasium 1.2.0 |
| env_curobo | Python 3.10.22；torch 2.7.0+cu128；numpy 2.2.6；SciPy 1.15.3；Warp 1.18.0；nvidia-curobo 0.8.0.post1.dev43；viser 1.1.1 |

IsaacLab HEAD `90b79bb2d44feb8d833f260f2bf37da3487180ba`，cuRobo HEAD `78fd485fa82d9b9a063fb4985e371814587e666a`；完整源地址/状态见 [source_versions.json](foundation_pre_rl_20261206/source_versions.json)。本地 IsaacLab 两个修改文件将云资产根指定到 `/media/xiangchen/Shared/isaacsim_assets/Assets/Isaac/4.5`，已保存 [补丁](foundation_pre_rl_20261206/isaaclab_local.patch) 和原文件副本；未跟踪 kit.bak、spawn_prims_no_deformable.py 也在归档中。未恢复/覆盖第三方工作区。

SB3 PPO 实际源码：

```text
/home/xiangchen/miniconda3/envs/env_isaaclab/lib/python3.10/site-packages/stable_baselines3/ppo/ppo.py
```

SB3 2.9.0 核心依赖：gymnasium≥0.29.1,<2、numpy≥1.20,<3、torch≥2.8,<3、cloudpickle。当前前三者中的 torch 2.7.0+cu128 **不满足要求**；其余核心项满足。IsaacLab RL 的 sb3 extra 为 stable-baselines3≥2.6，仅下限不能保证当前组合兼容。记录见 [sb3_audit.json](foundation_pre_rl_20261206/sb3_audit.json)，含源码路径和哈希；源包副本仅作恢复取证，不将 fork 接入项目。

本地官方接入参考为 `IsaacLab/source/isaaclab_rl/isaaclab_rl/sb3.py:Sb3VecEnvWrapper` 与 `scripts/reinforcement_learning/sb3/train.py`。wrapper 在 Isaac tensor 与 SB3 VecEnv NumPy 数据间转换，处理 terminated/truncated、terminal observation 和 episode 信息；本项目还没有可注册的 RL env，不能直接套在 GUI Demo。未来优先原版 PPO，先单独解决版本兼容，再做 action/obs/done 契约验证；不为了 SB3 擅自升级 Foundation 的 torch。

## 5. 模型资产、证据与恢复归档

旧归档 `~/isaac/project_archives/mobile_manipulator_pre_v1.0_generated_20261003.tar.zst` 的 SHA256 本轮重新计算，匹配历史记录 `352d156b6d46bba181c1c6207d1b5458a6d86ef8151f53b834e9bf29d4e7159c`。它只包含早期 generated，不能覆盖当前资产和后续成果；当前补充归档中有 363 个 project 文件路径不在其旧清单里。旧 2419 文件的逐项恢复验证是历史记录，本轮没有重新解开旧归档冒充新验收。

**主补充归档：**

```text
/home/xiangchen/isaac/projects/mobile_manipulator/generated/archives/foundation_pre_rl_20261206/assets_evidence_sources.tar.gz
SHA256 7873e57486da569b100a05532ec46a555539452a73ae1d0e6387b45af04dc5ff
```

大小 88,718,089 bytes；983 文件、解压内容 278,928,222 bytes。已实际解到隔离 `/tmp/foundation_restore_yurk3wm9` 并逐文件验证长度/SHA256（重启后临时目录可能已不存在，验证记录仍保留）。包含：

- `project/assets/` 全部 13 个 USD，`project/description/` 新旧模型源和 runtime 数据；网格嵌入 USD 层，不依赖独立的 CarNav 网格才能加载已有机器人。
- `project/generated/` 当时所有非缓存文件和重要日志/实验记录，含成功与失败；排除 archives 自身、Python 缓存，没有删除原文件。
- `external/model_sources/`：实际构建输入 `/home/xiangchen/ws_ros2/CarNavSim/src/robot/{mycar_description,xarm_description}` 的只读副本。此目录与缺失的 `~/isaac/projects/CarNav` 不同；generator 默认还需要 ROS Humble 和该工作空间 install setup。没有修改实车/外部工作区，也未重新生成模型。
- `external/IsaacLab/`：本地补丁对应文件、未跟踪备份/示例和 SB3 官方 adapter/入口副本；完整框架依赖指定 commit 与环境清单恢复。
- `external/isaacsim_mdl_core/`：安装的 Kit MDL core；`OmniPBR.mdl` 的路径和哈希见 asset_dependencies；需要正式 Isaac 材质搜索路径，归档存在不证明当前渲染可用。
- `external/stable_baselines3/` 源码快照、`recovery_records/` 初始环境和测试记录。最终代码/文档由 Git 提交保留，归档不是把后续新文档重复打包的循环快照。

逐文件路径、实际来源、大小、SHA256 见 [archive_manifest.json](foundation_pre_rl_20261206/archive_manifest.json)；归档完整性见 [archive_verification.json](foundation_pre_rl_20261206/archive_verification.json)。新旧正式 USD 依赖均为本地相对层，详情见 asset_dependencies.json。完整共享 Isaac 资源库和 Conda 二进制未全部复制；当前 ground/桌子为程序化几何，未发现它们需要额外桌面 USD。不能宣称已做离线全环境可启动恢复。

12 月 7 日超时启动日志另存 `generated/archives/foundation_pre_rl_20261206/runtime_attempt_20261207.tar.gz`，独立解包逐文件验证；大小、SHA256、清单见 [runtime_archive_verification.json](foundation_pre_rl_20261206/runtime_archive_verification.json)。两个归档及 `SHA256SUMS` 都保持 Git ignored，未强行将大型资产/日志加入仓库。

### 安全恢复方法

1. 先取得本次 Git 标签/提交与两个归档；将归档再复制到独立磁盘/备份机。本轮归档与工程同一文件系统，只解决历史覆盖和可恢复清单，不构成磁盘损坏的异机容灾。
2. 在归档目录执行 `sha256sum -c SHA256SUMS`；对比 Git 中的 archive_verification，而不是仅信任归档旁边的校验文件。
3. 用 `mktemp -d` 新建空恢复目录，将 tar 解到那里，不覆盖当前工程。用内置 `manifest.json` 对所有成员重新计算 SHA256 和长度。
4. 先保留 Git 中已记录的 description 正式源（归档版本仅可能多末尾空行），用恢复目录内的 project/assets 与 project/description 离线打开 parallel/legacy USD，检查相对依赖；对照 Git 版本准备新的工程副本，再经用户确认放入恢复资产。禁止用解包覆盖当前未提交文件。
5. 第三方源码先取记录 commit，在独立副本 `git apply --check isaaclab_local.patch` 后再应用；未跟踪文件按清单恢复。机器专属资产路径需核实。环境 explicit/pip 清单用于重建参考，已知 SB3 依赖冲突必须另外解决，不能照抄后宣称兼容。
6. 在宿主运行条件正常后，按本报告待补的小范围验收重新确认机器人、相机及物理行为。当前只完成字节级恢复，不宣称恢复出的仿真已运行。

## 6. Git 提交与标签规则

本阶段使用一次完整归档提交：模型选择、资产 factory、公共 gripper 适配、视觉接入、YAML 和动态物体相互关联，拆成中间不可导入/不可复现的提交没有必要。提交信息：

```text
chore: freeze pre-RL infrastructure snapshot with runtime validation pending
```

阶段标签为 **`foundation-pre-rl-runtime-pending`**，annotated message 明确 61+11 离线 PASS、物理回归未完成/启动超时及 SB3 依赖限制，不创建声称全面验收的 `foundation-pre-rl`。保留 v1.0.0 原指向，不修改已有标签。提交前逐文件暂存，核查 staged diff、敏感信息和大文件；不使用 git add . / -A。最终检查清理两个 USDA 和测试文件的末尾多余空行；`.gitattributes` 仅允许已保存 unified patch 的空白上下文行，保留恢复补丁原字节。

为避免提交内记录自身 hash 的循环，本文所在提交由 `git log -1 --format=fuller -- docs/version_log/FOUNDATION_PRE_RL_FREEZE.md` 或 `git rev-parse foundation-pre-rl-runtime-pending^{commit}` 精确定位；最终回复及 ignored Git receipt 记录实际 hash。提交文件清单见 [提交清单](foundation_pre_rl_20261206/submission_files.txt)。可创建同提交的 `research/active-view-ppo` 分支作为下一阶段起点，不开始写 RL 代码；本轮不自动切换用户工作分支。提交后另保存 `generated/archives/foundation_pre_rl_20261206/source.bundle` 并执行 `git bundle verify`；实际 commit/tag/branch、bundle 哈希及最终状态记录在同目录 `git_receipt.json`，不把提交自身 hash 写回该提交。

## 7. 尚未解决的限制

- 当前笔记本 RTX pipeline 编译等待/启动超时根因未确认；原双 3070 Ti 驱动/NVML 不匹配未在该宿主重新修复验收。本轮没有正常完成 App/机器人初始化，物理回归和截图缺失。
- SB3/PyTorch 核心依赖冲突；CPU import 不足以判断训练可用。
- 装饰连杆约 6.7–21 mm 外伸漏碰、凸包近似、旧 G1 平行性限制仍在。新夹爪未继承旧 C3 corridor 证据。
- ContactSafety 是接触后监督，不是全轨迹规划；自动/受限人工退离、一般自碰撞与 Hold 漂移机制仍有限制，IK REJECT 的手动体验待优化。
- 传感器真实内参存在 pinhole 近似、真实外参候选/硬件型号未定；抓取仍用仿真真值，不能称感知驱动抓取。50 cm 全视点/抓取可行性未验证。
- 归档在同一系统盘，需用户另行复制独立备份；源模型构建和本地资源路径仍有机器依赖。

## 8. 后续架构约定与下一步

默认 parallel，保留 legacy；复用当前仓库和 Foundation，curobo_mapping_demo 独立。仿真核心与 GUI 分离，通用 sim/control/sensors 不依赖具体研究任务。`tasks` 定义任务 observation/action/reward/termination；`envs` 作 RL 适配；`learning` 适配 SB3 原版 PPO/策略；`baselines` 提供非学习对照；`experiments` 放实验配置/说明/复现组织；`generated/experiments` 放日志、权重、图像/视频。用户入口继续在 launch。未建立空目录、未迁移架构。

下一阶段先修复并小规模验证运行环境和依赖组合，再完成上述待补物理回归；之后提取单环境运行核心、构建非学习主动观察闭环和 task/env 契约，最后才做短 PPO 烟测。候选视点/COMMIT 可作为初步实验，最终动作空间仍待研究；独立场景采样不污染旧 preset。B2、PPO 内部改造、cuRobo 规划接入、真实 G2 机构、自动退离不在本轮范围。

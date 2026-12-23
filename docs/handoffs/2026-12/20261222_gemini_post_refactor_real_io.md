# 2026-12-22 Gemini 压缩后续接 · 重构验收补充与实机只读接入

同一窗口继续。研究课题为《受限操作环境下移动机械臂自主抓取方法研究》。Gemini 负责开发与离线验证，Codex 独立评审。**方案 C、场景整理、历史归档和 exp11 首轮配对已经做完。不要重新重构、搬迁、采旧基准或复跑四环境全套。** 本轮回答两个问题。已有等价性验证能否识别明显错误？真实输入能否在无仿真真值、无机械臂控制的条件下独立读取并复用现有点云处理？

## 恢复入口

- 仓库 `/home/xiangchen/isaac/projects/mobile_manipulator`。先核对 Git，`76b410c` 是重构前本地备份。新架构、归档、实机接口和评审文档仍在工作区，包括未跟踪文件。保留全部现状。
- 读 [AGENTS.md](../../../AGENTS.md)、[总账顶部](../../research/PLATFORM_PROGRESS.md)、[问题当前焦点](../../research/RESEARCH_QUESTIONS.md#当前焦点)、[实机方案](../../guides/20261222_real_hardware_plan.md)和 [real_io 说明](../../../mobile_manipulator/real_io/README.md)。按需查[模块指南](../../research/20261222_module_guide.md)、[首轮验收报告](../../experiments/platform/exp11_module_check/20261222_modular_equivalence_report.md)和[命令](../../../launch/experiments/exp11_module_check/COMMAND.md)。以前的任务书为历史上下文。
- 两类正式场景 `open_table_50` 和 `constrained_shelf_35` 保持不变。CarNav 仅为本机只读参考，NUC 负责现场驱动与控制，服务器负责算法计算。早期验证先固定底盘，腕部相机停稳采样。

## A. 优先完成只读实机输入接入

1. 评审窗口已新增 `mobile_manipulator/real_io/` 与独立包 `generated/real_io/20261222_readonly/real_io_nuc.tar.gz`。保留其可独立解压运行的特性。不要重新实现订阅、增加第二个驱动或把整个建图 demo 搬进来。
2. 在既有 `scene_io` 类和指南中区分仿真采集、仿真回放、NUC 实机采集、实机回放。离线真值加载器仍单列隔离。NUC 入口标注 `standalone_only`、真机未测；回放标注 `readonly_replay` 和实际验证范围。基础环境查目录不能导入 ROS、Isaac、Torch 或 CUDA。不要把现场订阅注册成默认运行项。
3. 做一个服务器端离线示例，输入指定目录，先校验整组，再复用 `real_io.records` 与 `perception.rgbd.backproject` 生成相机光学系点云，输出统计和一份可查看的点云。保留原始时间戳、单位、标定与帧身份、机械臂反馈有无。旧 demo 两组各 50 帧只有相机数据。新 `nuc_static_v1` 有可选停稳反馈。无真机采集时用显式标记的合成夹具测新格式。样例输入目录为 `../curobo_mapping_demo/outputs/abc_20261203_{175952,181103}/capture/frames`，仅在离线验证命令显式传入，项目包不依赖兄弟目录。
4. 真实数据保留相机系。`perception/online_replay.py` 当前默认受控掩膜并使用 IdealSimBasePoseProvider。禁止给实机套该默认值、用单位矩阵冒充外参或填零关节角。缺合格手眼、时序、底盘位姿或真实掩膜时明确说明不能进入哪些阶段，保留可做的相机系分析。停稳快照不能声称曝光时刻关节同步。
5. 用两个旧目录、合成新格式及缺帧、缺完成标记、混会话等反例验证。已有 `check_offline` 仅用合成消息，可离线复核。检查在线路径不读动态真值。新增代码应位于服务器侧，采集包若确需修复须保留旧包、另出版本并单独验证。

## B. 补强 exp11 离线验证

1. Codex 核对了首轮 22 项校验，均通过，范围仅为基准和产物。`87/87` 指选定集合。另在 `76b410c` 和当前工作区分别复跑发现，`test_contact_policy` 对 16 个预设子用例假设存在 occluder，`test_dynamic_occluder` 同样使用旧属性，`test_configuration` 与旧相机快照差异集中在 extra_data_types 及构造签名。区分原有问题、新回归、未测和跳过。不要仅缩小 SCENE_NAMES、删除断言、重写旧快照或改生产代码来消除失败。可增加按场景类型检查角色和显式验证新增配置字段的独立补测。
2. `verify_modular_equivalence.py` 的 GraspGen-X 目前只强制比较数量。原 JSON 显示 64 条顺序一致、位置最大差 0.000133 mm，但自动判据过宽。对候选比较增加 ID、顺序、位置、双轴方向、夹宽、分数、可选字段存在性及非有限值检查。提前说明容差依据，优先用等数量但错位、换序或数值异常的合成反例证明检查有效。核查 Edge/VGN 同类问题。
3. cuRobo 三例已比较关键离散结果和 TCP 误差差值。核查已有分段端点、关节、净空与 OBB 结果能否配对，区分未保存、未比对和已验证。无完整轨迹证据不得宣称逐点等价。优先复用原始记录，确需新计算仅做小样本。当前不启动 Isaac，USD 及物理验证单列后续。
4. 新增记录用独立目录和新清单，涵盖本轮相关源码、配置、测试及结果。不得覆盖 exp11 旧基准、首轮报告、原清单或历史数据。更新模块指南、总账和问题清单，交付离线命令、实测结果及未验证边界。

**边界**　不连接实机、不启动 ROS 节点或驱动、不发送动作、不改 CarNav、第三方、冻结控制与物理基线。无网络执行服务、前馈重试、站位优化、训练或新场景。保留 demo 全部文件。不做 Git 暂存、提交、切换、清理、恢复或推送。先简报当前状态后直接执行，完成后暂停评审。

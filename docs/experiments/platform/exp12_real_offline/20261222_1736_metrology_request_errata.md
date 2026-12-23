# exp12 相机量测请求校验反例修正与第三轮离线复验

2026-12-22 · platform · exp12_real_offline · Q12 · 待独立复核

## 结论与边界

本勘误对应[独立评审报告](../../../reviews/2026-12/20261222_1652_exp12_exp13_independent.md)与[离线证据修正任务书](../../../handoffs/2026-12/20261222_1653_gemini_offline_evidence_fixes.md)，在[exp12 一、二轮主报告](20261222_1311_real_offline_audit_metrology_fk.md)基础上修复了 6 类（实测 9 组）相机量测请求非法输入反例：

1. **严格拒绝非法量测请求（退出码 `3`、结构化 JSON 与中文摘要一致、零未捕获异常）**：新增 `camera_metrology.validate_metrology_specs()` 并接入 `evaluate_camera_metrology_on_frames()` 与 `real_offline_intake.run_real_offline_intake()`。拒绝 JSON 内部同名 ROI、CLI `--roi` 同名 ROI、JSON 与 CLI 混用同名 ROI、重复参照线段名、同像素双端（`p1_uv == p2_uv`）、显式空量测配置（`{}` 与 `{"rois": []}`）、无效 `roi_name` 引用，以及仅传线段缺少 ROI；均返回退出码 `3`、`camera_metrology.status='invalid_metrology_request'`、`overall_verdict.status='fail_requested_checks'`，并列出具体出错字段与原因码。
2. **完整保留既有验收优先级与反例防护**：未传入任何量测/机械臂选项时仍退出 `0`（`not_requested`）；任务 A 数据格式/来源/61 ms 异步/跨帧换姿异常仍优先硬阻断并返回退出码 `2`（即便同时传入仅含线段的非法量测配置亦不抛未捕获 `ValueError`）；共线 ROI、前背景混合深度边缘（且独立于真值诱饵 `known_length_m`，绝不反修测量值）及机械臂 JSON 字符串 `"false"` 均保持退出码 `3`。
3. **历史真实 D435 录像复验通过且未自定硬件精度阈值**：`abc_20261203_175952` 与 `abc_20261203_181103`（各 50 帧）在 `--data-origin historical_real_demo` 下均返回退出码 `0`、`camera_metrology.status='ok'`；误声明 `--data-origin field_new_capture` 时返回退出码 `2` 拒收。

**边界与未测项**：纯 CPU 离线验证，未连接真实相机/机械臂/ROS，未启动 Isaac Sim，未制定未经实测标定支持的硬件绝对精度阈值。

## 问题、对照与判据

| 反例类别 | 修正前行为（`pre_fix_repro/exp12_probes_before.txt`） | 修正后行为（本轮实测） |
|---|---|---|
| JSON / CLI / 混用同名 ROI（先退化单行后有效平面） | 后一条覆盖 `roi_results['line']`，CLI 返回 `rc=0 pass`、`unreliable_rois=[]` | 返回 `rc=3`，`invalid_metrology_request`，`duplicate_roi_name`，出错字段 `rois[1].name` |
| 同名参照线段 | 后一条静默覆盖 `length_results[name]` | 返回 `rc=3`，`invalid_metrology_request`，`duplicate_length_name`，出错字段 `length_references[1].name` |
| 同像素双端 `p1_uv == p2_uv` | 产出 `0.0 mm` 长度并可返回 `rc=0 pass` | 返回 `rc=3`，`invalid_metrology_request`，`identical_endpoints`，出错字段 `length_references[0].p1_uv/p2_uv` |
| 显式空配置 `{}` 或 `{"rois": []}` | 误判为 `not_requested`，返回 `rc=0 pass` | `require_metrology_check=True` 捕获空请求，返回 `rc=3`，`empty_metrology_request`，出错字段 `rois` |
| 线段引用未知 `roi_name` | 抛出未捕获 `ValueError` | 返回 `rc=3`，`invalid_metrology_request`，`unknown_roi_reference`，出错字段 `length_references[0].roi_name` |
| 仅传线段无 ROI | 在任务 A 之前抛出未捕获 `ValueError` | 若任务 A 失败先阻断返回 `rc=2`；若任务 A 通过返回 `rc=3`，`missing_required_roi`，出错字段 `rois` |

## 配置、版本、数据划分与预算

- **基线提交与快照保护**：本地仓库 `HEAD = 76b410c`（无 Git 写操作）。修改前已保存第二轮受哈希保护源码快照 `generated/experiments/exp12_real_offline/20261222_145835_real_offline_verify_src_snapshot/`（相对第二轮清单 `27/27 OK`）；第一轮快照亦核验 `27/27 OK`。
- **本轮修改的文件**：
  - `mobile_manipulator/perception/camera_metrology.py`（新增 `validate_metrology_specs` 并在 `evaluate_camera_metrology_on_frames` 内强制调用）
  - `mobile_manipulator/perception/real_offline_intake.py`（`load_metrology_config`/`parse_inline_roi` 严格字段检查、`require_metrology_check` 区分显式空配置与未请求、任务 A 后结构化返回 `invalid_metrology_request` 退出 3、更新中文摘要与 `--json-stdout` 解析错误输出）
  - `launch/experiments/exp12_real_offline/run_exp12_round3_metrology_fixes.py`（新增第三轮独立验证脚本，默认新建时间戳目录且拒绝覆写）
  - `tests/perception/test_exp12_real_audit_and_metrology.py`（补充 9 组量测请求非法反例及任务 A 优先阻断单测）
- **数据来源**：合成 `nuc_static_v1` 阶跃场景（`20x16`，含 61 ms 异步、跨帧 `q` 跳变与混深边缘变体），以及 `../curobo_mapping_demo/outputs/abc_20261203_{175952,181103}/capture/frames` 两组历史 50 帧真实 D435 录像。

## 样本、分母、结果与异常

### 1. 新增量测请求反例实测结果（9/9 全部精准拦截退出 3）

| 用例 | 退出码 | `overall_verdict` | `camera_metrology.status` | 检出错误码 | 出错字段 | 摘要与 JSON 一致 |
|---|---:|---|---|---|---|---|
| `CE1_dup_roi_in_json` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `duplicate_roi_name` | `rois[1].name` | `True` |
| `CE2_dup_roi_in_cli` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `duplicate_roi_name` | `rois[1].name` | `True` |
| `CE3_dup_roi_json_plus_cli_mixed` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `duplicate_roi_name` | `rois[1].name` | `True` |
| `CE4_dup_length_name` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `duplicate_length_name` | `length_references[1].name` | `True` |
| `CE5_same_pixel_endpoints` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `identical_endpoints` | `length_references[0].p1_uv/p2_uv` | `True` |
| `CE6a_explicit_empty_config_dict` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `empty_metrology_request` | `rois` | `True` |
| `CE6b_explicit_empty_rois_list` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `empty_metrology_request` | `rois` | `True` |
| `CE7_unknown_roi_name_ref` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `unknown_roi_reference` | `length_references[0].roi_name` | `True` |
| `CE8_length_without_roi` | `3` | `fail_requested_checks` | `invalid_metrology_request` | `missing_required_roi` | `rois` | `True` |

### 2. 既有约束回归与两组真实 D435 录像复验（7/7 全部通过）

- `R1_truly_unrequested_exit0`：未传量测/机械臂选项 -> `rc=0`，`pass`，`camera_metrology=not_requested`。
- `R2_61ms_skew_blocks_before_metrology_exit2`：61 ms 异步 + 仅含线段的 `ce8.json` -> 任务 A 先阻断，`rc=2`，`fail_audit_rejected`，`camera_metrology=blocked_by_audit`（零未捕获异常）。
- `R3_mid_session_q_jump_exit2`：跨帧换姿 -> `rc=2`，`fail_audit_rejected`。
- `R4_collinear_and_mixed_depth_truth_decoy_exit3`：共线 ROI 判 `degenerate_roi_geometry`，混深边缘（`patch_radius_px=2`）在真值诱饵 `9.8361 mm` 与 `400.0 mm` 下产出完全一致的原始测量 `400.1889 mm` 且均拒收为 `ambiguous_endpoint_depth_discontinuity`（`rc=3`），证明绝不依已知参照尺长反向修正结果。
- `R5_arm_json_string_false_exit3`：JSON `"false"` 字符串 -> `rc=3`，`invalid_convention_specification`。
- `real_175952` 与 `real_181103`：`historical_real_demo` 均 `rc=0`、`camera_metrology.status='ok'`（分别 2 ROI / 1 线段 与 3 ROI / 2 线段）；误传 `field_new_capture` 均 `rc=2` 拒收。

## 复现命令与原始证据

- 命令入口：[exp12 复现命令](../../../../launch/experiments/exp12_real_offline/COMMAND.md)
- 本轮新运行目录：`generated/experiments/exp12_real_offline/20261222_1715_metrology_errata_verify/`
  - `exp12_round3_metrology_errata_report.json`（9 组新增反例 + 5 项既有回归 + 2 组真实 D435 复验完整记录）
  - `real_175952/` 与 `real_181103/`（本次真实录像验收 JSON、中文摘要与叠加图）
  - `pre_fix_repro/` 与 `post_fix_repro/`（Codex 只读探针修正前后对照）
  - `manifest.sha256`（本轮第三轮校验清单）
- 历史快照：`20261222_1300_real_offline_verify_round1_src_snapshot/`（第一轮清单 `27/27 OK`）与 `20261222_145835_real_offline_verify_src_snapshot/`（第二轮清单 `27/27 OK`）。

## 复核状态与遗留问题

- **复核状态**：待 Codex 独立技术评审复核；配套单元测试纳入本轮 42/42 全量离线单测通过集。
- **待真实现场采集后确认的事项**：仍需实车现场采集含标定参照尺长的完整 `nuc_static_v1` 数据，再确定相机绝对尺度误差、控制器 `world_offset`/欧拉角约定与静止细粒度关节抖动阈值；本轮未做任何无实测依据的阈值假设。

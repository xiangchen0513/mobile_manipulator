# `exp12_real_offline` 实机采集前离线验收、相机量测与机械臂坐标核对命令

> 所有命令均在仓库根目录 `/home/xiangchen/isaac/projects/mobile_manipulator` 下以纯 CPU（基础 Python 3.10 + NumPy/SciPy）运行；不启动 Isaac Sim、不启动 ROS 节点、不连接实机。

---

## 1. 面向首次现场采集后的服务器端一键离线验收入口

**2026-12-22 第二轮补强更新（待 Codex 复核）**：
- `--data-origin` 现为**必填参数**（不再默认 `field_new_capture`）；声明 `field_new_capture` 时强制要求含完整 `complete.json` 的 `nuc_static_v1` 会话，拒绝 `legacy_demo_camera_only`；`data_origin` 仅代表调用方声明，无法离线证明物理采集真实性。
- 退出码与 `overall_verdict` / 中文摘要首行严格对齐：`0` = 数据格式通过且全部已请求检查项有效/一致（未请求的可选项不计失败，未测参照项在摘要中显式标出）；`2` = 任务 A 数据格式/时间/跨帧静止验收拒收（硬阻断 B/C）；`3` = 数据格式通过，但已请求的 B/C 项存在退化/深度跳变歧义、坐标超容差、配置非法（如 JSON 字符串 `"false"`、互斥字段、非正/非有限容差）或配置缺项。
- 完整一、二轮设计与反例记录见 [exp12 平台报告](../../../docs/experiments/platform/exp12_real_offline/20261222_1311_real_offline_audit_metrology_fk.md)。

使用新采集记录时核实 `record_format=nuc_static_v1`、`complete_json_verified=true` 与 `overall_verdict.status=pass`。配置中布尔值必须使用 JSON 的 `true` 或 `false`，不要加引号。以下示例的尖括号内容需替换为实际路径，每次使用新输出目录。

```bash
# 仅做严格验收 + 光学系点云导出（纯相机或带机械臂通用）
python3 -B -m mobile_manipulator.perception.real_offline_intake <capture_dir> \
  --data-origin field_new_capture \
  --out-dir generated/experiments/exp12_real_offline/<run_tag>

# 完整现场验收（严格验收 A + 手工平面/参照尺长量测 B + 显式机械臂坐标核对 C）
python3 -B -m mobile_manipulator.perception.real_offline_intake <capture_dir> \
  --data-origin field_new_capture \
  --metrology-config <your_roi_and_caliper_length.json> \
  --arm-config launch/experiments/exp12_real_offline/configs/arm_convention_carnav_flange_plus_tcp.json \
  --out-dir generated/experiments/exp12_real_offline/<run_tag>
```

> 使用 `arm_convention_carnav_flange_plus_tcp.json` 前须在现场确认控制器 `world_offset == [0]*6` 且实测欧拉角顺序；若现场配置不同，请复制该 JSON 并显式修改，切勿依赖猜测。

---

## 2. 两组历史 50 帧真实 D435 录像单独回放演示命令

```bash
demo_dir="$(mktemp -d generated/experiments/exp12_real_offline/$(date +%Y%m%d_%H%M%S)_demo_XXXXXX)" || exit 1
python3 -B -m mobile_manipulator.perception.real_offline_intake \
  ../curobo_mapping_demo/outputs/abc_20261203_175952/capture/frames \
  --data-origin historical_real_demo \
  --metrology-config launch/experiments/exp12_real_offline/configs/metrology_175952.json \
  --out-dir "$demo_dir" \
  --stem abc_20261203_175952_f0000

python3 -B -m mobile_manipulator.perception.real_offline_intake \
  ../curobo_mapping_demo/outputs/abc_20261203_181103/capture/frames \
  --data-origin historical_real_demo \
  --metrology-config launch/experiments/exp12_real_offline/configs/metrology_181103.json \
  --out-dir "$demo_dir" \
  --stem abc_20261203_181103_f0000
```

---

## 3. 本轮全量离线验证、针对性单测与清单/文档检查

验证脚本默认按北京时间自动新建 `generated/experiments/exp12_real_offline/<YYYYMMDD_HHMMSS>_real_offline_verify/` 目录，并拒绝覆写任何已有非空目录。第一轮受哈希保护源码快照保存在 `generated/experiments/exp12_real_offline/20261222_1300_real_offline_verify_round1_src_snapshot/`，可供按原版本独立复核首轮清单。

```bash
# 1) 运行 exp12 A+B+C 全量离线验证（默认自动新建时间戳输出目录，拒绝覆盖已有非空目录）
python3 -B launch/experiments/exp12_real_offline/run_exp12_real_offline_verify.py \
  --real-capture-175952 ../curobo_mapping_demo/outputs/abc_20261203_175952/capture/frames \
  --real-capture-181103 ../curobo_mapping_demo/outputs/abc_20261203_181103/capture/frames

# 1b) 运行 exp12 第三轮量测请求反例（重名 ROI/线段、同像素双端、显式空配置、无效引用、仅线段无 ROI）与历史录像复验
python3 -B launch/experiments/exp12_real_offline/run_exp12_round3_metrology_fixes.py \
  --out-dir generated/experiments/exp12_real_offline/<new_round3_tag>

# 2) 运行本轮新增及关联实机回放单元测试（共 16 项）
python3 -B -m unittest \
  tests.perception.test_exp12_real_audit_and_metrology \
  tests.integration.test_exp12_arm_feedback_check \
  tests.perception.test_real_io_replay -v

# 3) 核验第三轮新清单、历史各轮快照复核清单、Codex 复核清单与 exp11 两份原清单
sha256sum --quiet -c generated/experiments/exp12_real_offline/20261222_1715_metrology_errata_verify/manifest.sha256
(cd generated/experiments/exp12_real_offline/20261222_145835_real_offline_verify_src_snapshot && \
  sha256sum --quiet -c ../20261222_145835_real_offline_verify/manifest.sha256)
(cd generated/experiments/exp12_real_offline/20261222_1300_real_offline_verify_round1_src_snapshot && \
  sha256sum --quiet -c ../20261222_1300_real_offline_verify/manifest.sha256)
sha256sum --quiet -c generated/experiments/exp12_real_offline/20261222_134315_codex_review_1TMIaB/review.sha256
sha256sum --quiet -c generated/experiments/exp12_real_offline/20261222_164830_codex_review_hF5uof/review.sha256
sha256sum --quiet -c generated/experiments/exp11_module_check/20261222_post_refactor_verify/manifest.sha256
(cd generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify_src_snapshot && \
  sha256sum --quiet -c ../20261222_post_refactor_round2_verify/manifest.sha256)

# 4) 统一文档导航与链接检查
python3 -B tools/manage_docs.py check
```

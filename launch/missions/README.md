# 可视化任务示例

每个 mission 独立启动 Isaac Sim。严格单实例；关闭上一窗口后确认进程完全退出，再运行下一个。运行证据位于 `generated/evidence/`。

- `01_ground_truth_grasp.py`：基础真值物理抓取。
- `02_ground_truth_grasp_rgbd.py --camera-preview`：同一套真值抓取，加 `real_intrinsics` wrist RGB-D、实时 preview 和抓取前后证据。
- `03_occlusion_scene.py`：确定性部分遮挡与原抓取走廊受阻的问题场景，不自动解决。

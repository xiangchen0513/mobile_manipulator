# 历史可视化演示任务入口（Category D：归档保留，兼容原有路径）

> **状态说明**：本目录中的 3 个入口均属于早期 M0 阶段（`tabletop40` / `occlusion40` + 仿真真值抓取演示），底层任务实现已归档至 `mobile_manipulator/tasks/legacy/`。为保持 `tests/foundation/test_launch_device.py` 与历史复现命令兼容，本目录脚本保留原物理路径不删除。
>
> 当前正式研究模块查询与离线切换入口请使用：`python3 -m mobile_manipulator.modules categories` 及 `launch/experiments/exp11_module_check/COMMAND.md`。

每个 mission 独立启动 Isaac Sim。严格单实例；关闭上一窗口后确认进程完全退出，再运行下一个。运行证据位于 `generated/evidence/`。

- `01_ground_truth_grasp.py`：[历史 M0] 基础真值物理抓取演示（`tabletop40`）。
- `02_ground_truth_grasp_rgbd.py --camera-preview`：[历史 M0] 同一套真值抓取，加 `real_intrinsics` wrist RGB-D、实时 preview 和抓取前后证据。
- `03_occlusion_scene.py`：[历史 M0] 确定性部分遮挡与原抓取走廊受阻的问题演示场景（`occlusion40`）。

# 历史 M0 演示任务目录（已于 `infra02` 退役）

本目录曾存放早期 M0 阶段（`tabletop40` / `occlusion40` + 仿真真值抓取演示）的三份启动包装脚本：
- `01_ground_truth_grasp.py`（已退役移除）
- `02_ground_truth_grasp_rgbd.py`（已退役移除）
- `03_occlusion_scene.py`（已退役移除）

对应历史实现仅归档于 `mobile_manipulator/tasks/legacy/` 供查阅历史报告与证据，不再作为正式公开入口或 GUI 默认选项暴露。

当前正式入口：
- 正式 GUI（仅暴露 `empty`、`open_table_50`、`constrained_shelf_35`）：`launch/mobile_manipulator_gui.py --scene {empty,open_table_50,constrained_shelf_35}`
- 模块与基础设施配置查询/体检：`python3 -B -m mobile_manipulator.modules doctor --summary`
- 离线 CPU 使用示例：`tools/diagnostics/example_01..04_*.py`

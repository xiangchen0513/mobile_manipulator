# 可视化任务示例

本目录存放数字排序、独立启动 Isaac Sim 并展示单项能力的 tutorial-style GUI 示例。按编号顺序运行；编号表示建议的教程顺序，不是软件版本号。自动 PASS/FAIL 与回归检查放在 `tools/diagnostics/`；运行证据放在 `generated/evidence/`；只有出现真实复用时才把任务逻辑抽到 `mobile_manipulator/tasks/`。

- `01_ground_truth_grasp.py` — 使用仿真真值完成 top-down 方块物理抓取。
- `02_wrist_camera_rgbd.py` — 在 tabletop40 中人工观察腕部 RGB 与米制 Z-depth，并保存运行数据。

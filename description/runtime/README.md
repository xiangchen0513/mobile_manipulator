# 只读运行参考

这三份小型数据是正式 runtime 的输入，不是新机器人模型，也不用于重新导出 USD。它们消除了 GUI / Mission 对历史 generated 的依赖。物理资产、质量、惯性、碰撞、视觉、关节参数均未修改。

- `kinematics_v02.urdf`：从已验证展开 URDF 逐项复制所有 link 名称和完整 joint（origin、axis、limit、mimic）。只用于 FK/Jacobian；不含 visual、collision、inertial，不可当作 physics 导入模型。34 个 joint XML 属性/子节点保持一致，32 组 FK/Jacobian 对照误差为零。
- `merged_frames_v02.json`：已验证 fixed-joint merge frame report 的字节一致副本。用于实际 cylinder collider 与四轮 frame 的匹配，不推测 collider 身份。
- `grasp_corridor_reference.json`：从通过的 C2 trial 提取当前遮挡检查实际读取的 pose/mesh-bound 字段；只在离线几何分析中使用，不向 PhysX 写 pose，不参与运动规划。

原始来源与 SHA-256 见 `provenance.json` 和 corridor 数据内的 provenance。原始完整 evidence 已进入仓库外 pre-v1.0 archive；来源路径是历史记录，不是 runtime 文件依赖。以后模型确实发生变化时，必须重新导出并验证这些参考，不能只改这里的数据来制造 PASS。

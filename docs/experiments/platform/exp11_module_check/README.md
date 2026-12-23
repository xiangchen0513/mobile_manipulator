# exp11 模块重构与实机只读输入

[首轮离线配对](20261222_modular_equivalence_report.md) · [第二轮补充报告原件](../../../research/experiments/exp11_module_check/20261222_round2_real_io_and_verify_supplement.md)

第二轮原件受 SHA256 保护，部分相对链接少回退一级。下面提供正确入口。未获取本机 `generated/` 数据时，按目录名恢复对应归档。

- **背景**　[模块指南](../../../research/20261222_module_guide.md) · [实机计划](../../../guides/20261222_real_hardware_plan.md) · [任务书](../../../handoffs/2026-12/20261222_gemini_post_refactor_real_io.md)
- **复现**　[命令](../../../../launch/experiments/exp11_module_check/COMMAND.md) · [比较器](../../../../launch/experiments/exp11_module_check/equivalence_checks.py) · [场景输入](../../../../mobile_manipulator/scene/inputs.py) · [采集说明](../../../../mobile_manipulator/real_io/README.md)
- **测试**　[实机回放](../../../../tests/perception/test_real_io_replay.py) · [场景扩展](../../../../tests/foundation/test_scene_roles_and_config_extensions.py) · [比较器反例](../../../../tests/integration/test_equivalence_checker_counterexamples.py)
- **本机产物**　[两组实拍回放](../../../../generated/real_io/20261222_server_offline_verify/) · [NUC 采集包](../../../../generated/real_io/20261222_readonly/real_io_nuc.tar.gz) · [第二轮 CPU、cuRobo、合成输入与清单](../../../../generated/experiments/exp11_module_check/20261222_post_refactor_round2_verify/)

旧录像离线回放、合成输入校验、现场采集和实机动作分别记录。重构后的 Isaac/USD/PhysX 验收仍待进行。

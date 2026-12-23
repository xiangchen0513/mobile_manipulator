# 测试体系目录与日常离线验证命令

本目录按职责将单元测试与冻结物理回归脚本分类组织，确保：
- 日常离线 `unittest discover` 按分组精准发现，零遗漏、零重复；
- 历史冻结 Beta1/2/3 物理回归脚本（存在 SHA256 文件路径校验或工具互引）保留于 `tests/` 根目录物理路径不破坏兼容性。

## 目录结构

| 目录 / 位置 | 类别 | 内容说明 |
|---|---|---|
| `tests/perception/` | A/C（当前正式研究） | 传感器退化（N0–N3）、统一局部环境（`UnifiedLocalEnvironment`）、候选库、在线/离线诊断、实机只读回放与 `nuc_static_v1` 反例测试 |
| `tests/grasping/` | A/C（当前正式研究） | 抓取接口、夹爪帧适配、非中心解析基线、独立 OBB 碰撞审计、在线观测回放隔离、YCB 与 v2 复合几何评测 |
| `tests/scenes/` | A（当前正式研究） | 正式主场景入口与 22 预设等价性、exp04 货架开发集、随机货架生成器与 JSON 往返、M2D.5 行为回归 |
| `tests/integration/` | A（当前正式研究） | 12 类模块目录、零重依赖加载、YAML 配置驱动切换、严格报错、新旧兼容桩回归与 17 类抓姿等价判据反例 |
| `tests/foundation/` | B（底层平台与安全基线） | Safety-1 接触安全、启动设备契约、Runtime 命令契约、按场景类型角色与配置扩展补测，以及历史动态遮挡/平行夹爪/轮视/配置迁移/Safety-2A |
| `tests/legacy/` | D（历史专项兼容） | 早期 `experiment1_table50` 场景测试与早期 RL-2 Active-View RGB-D 感知测试 |
| `tests/` 根目录 + `support/` + `data/` | B（冻结物理基线回归） | Beta1/2/3 Isaac Sim 物理验收脚本（`test_arm_position_control.py`、`test_planar_base_control.py`、`test_gripper_position_control.py`、`run_beta2_regression.py`、`summarize_beta*.py`、`check_*.py`、`demo_gui_smoke.py`），因路径/SHA256 锁定保留原位 |

## 推荐日常离线验证命令（仓库根目录执行，零 Isaac 依赖）

### 1. 当前正式研究全量离线测试（日常主命令）

```bash
python3 -B -m unittest discover -s tests/perception -t . -v && \
python3 -B -m unittest discover -s tests/grasping -t . -v && \
python3 -B -m unittest discover -s tests/scenes -t . -v && \
python3 -B -m unittest discover -s tests/integration -t . -v
```

### 2. 基础平台无仿真离线测试（基础 Python 环境）

```bash
python3 -B -m unittest \
  tests.foundation.test_contact_safety \
  tests.foundation.test_launch_device \
  tests.foundation.test_sim_runtime_commands \
  tests.foundation.test_scene_roles_and_config_extensions -v
```

> 说明：`tests/foundation/` 下另含 5 项带特定依赖或历史基线前提的测试（均已在 `76b410c` 同口径复核，0 项新回归）：
> - `test_dynamic_occluder.py`：需 PyTorch（`env_curobo` 离线 4/5 通过，1 项原有 `MultiObjectTableSceneCfg.occluder` 失败）；
> - `test_parallel_gripper.py`：`ParallelConfigurationTests` 需 PyTorch（`env_curobo` 4/4 通过），`ParallelUsdTests` 需 `pxr`（待 Isaac 复验）；
> - `test_wheel_visuals.py`：需 `pxr`（待 Isaac 复验）；
> - `test_contact_policy.py`、`test_configuration.py`：存在 `76b410c` 既有的历史契约漂移（16 个多物体/货架预设无 `.occluder` 属性；M2B 后 `WristCameraConfig` 新增 `extra_data_types`），未弱化旧断言也未改旧快照，已由 `test_scene_roles_and_config_extensions.py` 全覆盖补测。

### 3. 历史专项离线测试（保留兼容性）

```bash
python3 -B -m unittest discover -s tests/legacy -t . -v
```

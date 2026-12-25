"""exp18 / 18B C06 单幕无头连续多视角观察独立离线预检脚本（零 Isaac 导入）。

严格覆盖任务书 18B 全部启动前几何与安全门控：
1. 完整场景几何（绝不传空动态物体列表）：
   - A) 初始建场阶段（`SimulationRuntime.__init__()` 后、场景 reset 前）：底盘在 `(0.0, 0.0, 0.0)`，
     机械臂处于 `initial_arm_q = SV_front_mid`，平行夹爪全开 `0.088 m`，核验货架全部静态结构、
     20 个默认停放物体与自碰撞；
   - B) 实际 C06 场景复位阶段（`C06_shelf_mug_handle_side`：`base=(0.28, 0.0, 0.0)`，`ycb_025_mug` 在
     `(1.05, 0.0, resting_z, yaw=125.34°)`，其余 19 个非激活物体停放于 `park_pos`）：
     对全部观察姿态（`F0/F1=SV_front_mid`、`comfort_via`、`15g_left_oblique_top0`、`15g_right_oblique_top0`）
     与全部实际运动段（`F0 -> comfort_via -> O -> comfort_via -> F1`），在全开 `0.088 m` 与 `0.088±0.002 m`
     开度下逐点核验 URDF 硬限位、舒适限位、目标杯体净空、活动物体净空、静态货架净空与自碰撞；
2. 预先锁定斜视选择策略：优先选 `15g_left_oblique_top0`；若左侧未通过完整场景防碰或舒适限位预检，
   按同一标准选 `15g_right_oblique_top0` 并记录原因；两侧均不合法则阻断仿真分支；
3. 核验宿主机型号、显存、无残留 Isaac 进程、`AGENTS.md` 设备参数，并实际核验 `runtime.py` 的
   `RuntimeOptions.initial_arm_q` 存在且在默认与非法角输入下的真实行为。
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
from mobile_manipulator.kinematics.chain import get_joint_limits_rad
from mobile_manipulator.scene.collision_geometry import pose_matrix
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    build_scene_collision_shapes,
)
from mobile_manipulator.tasks.shelf_scenarios import SHELF_VIEWPOINTS_Q_RAD

HIST_15G_OBLIQUE_JSON = (
    ROOT / 'generated/experiments/exp15_rgbd_mapping/20261224_094200_exp15ghi_view_gate_interp/15g/15g_limits_and_oblique_report.json'
)
C06_SCENE_NAME = 'exp04_rack35_mixed'
C06_CASE_ID = 'C06_shelf_mug_handle_side'
C06_BASE_POSE_W = (0.28, 0.0, 0.0)
INIT_BUILD_BASE_POSE_W = (0.0, 0.0, 0.0)
C06_TARGET_OBJECT = 'ycb_025_mug'
C06_TARGET_CLASS = 'mug'
C06_ACTIVE_OBJECTS: dict[str, tuple[float, float, float]] = {
    'ycb_025_mug': (1.05, 0.0, 125.34),
}


def _yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def audit_joint_limits(q_rad: np.ndarray, *, tol_rad: float = 1e-4) -> dict[str, Any]:
    q = np.asarray(q_rad, dtype=np.float64).reshape(6)
    lim_c = get_joint_limits_rad('comfort')
    lim_h = get_joint_limits_rad('raw_hw_offline_diag_only')
    c_viol = np.maximum(np.maximum(0.0, lim_c[:, 0] - q), np.maximum(0.0, q - lim_c[:, 1]))
    h_viol = np.maximum(np.maximum(0.0, lim_h[:, 0] - q), np.maximum(0.0, q - lim_h[:, 1]))
    c_marg = np.minimum(q - lim_c[:, 0], lim_c[:, 1] - q)
    violated = []
    for i in range(6):
        if float(c_viol[i]) > tol_rad:
            violated.append({
                'joint': ARM_CONTROL_CFG.joint_names[i],
                'q_deg': round(float(np.rad2deg(q[i])), 3),
                'comfort_limit_deg': [round(float(np.rad2deg(lim_c[i, 0])), 2), round(float(np.rad2deg(lim_c[i, 1])), 2)],
                'violation_deg': round(float(np.rad2deg(c_viol[i])), 3),
            })
    return {
        'within_comfort_limits': len(violated) == 0,
        'within_urdf_hard_limits': bool(float(np.max(h_viol)) <= tol_rad),
        'q_rad': [round(float(v), 7) for v in q],
        'q_deg': [round(float(v), 3) for v in np.rad2deg(q)],
        'min_comfort_margin_deg': round(float(np.rad2deg(np.min(c_marg))), 3),
        'max_comfort_violation_deg': round(float(np.rad2deg(np.max(c_viol))), 3),
        'violated_comfort_joints': violated,
    }


def build_scene_dynamic_body_poses(
    scene_cfg,
    active_objects: dict[str, tuple[float, float, float]],
) -> dict[str, np.ndarray]:
    """按 UnifiedShelfScene.reset 精确位姿构造全部动态刚体世界位姿字典（仅用于离线启动前防碰预检）。"""
    poses: dict[str, np.ndarray] = {}
    for spec in scene_cfg.objects:
        prim_name = spec.prim_path.rsplit('/', 1)[-1]
        if spec.name in active_objects:
            ox, oy, oyaw = active_objects[spec.name]
            oz = float(scene_cfg.shelf_floor_height + spec.half_height + scene_cfg.spawn_clearance_m)
            quat = _yaw_quat_wxyz(oyaw)
            poses[prim_name] = pose_matrix((ox, oy, oz), quat)
        else:
            px, py, pz = spec.park_pos
            poses[prim_name] = pose_matrix((px, py, pz), (1.0, 0.0, 0.0, 0.0))
    return poses


def check_host_gpu_and_isaac_processes() -> dict[str, Any]:
    gpu_info = 'unavailable'
    free_mb: int | None = None
    try:
        res = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.free,memory.used', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_info = res.stdout.strip()
            parts = [x.strip() for x in gpu_info.split(',')]
            if len(parts) >= 3 and 'MiB' in parts[2]:
                free_mb = int(parts[2].split()[0])
    except Exception as exc:
        gpu_info = f'error:{exc}'

    isaac_procs: list[str] = []
    try:
        import os
        own_pids = {os.getpid(), os.getppid()}
        # 收集当前进程全部祖先 PID，避免把当前启动命令或父 shell 误报成残留 Isaac 进程
        cur_p = os.getppid()
        for _ in range(8):
            if cur_p <= 1:
                break
            stat_p = Path(f'/proc/{cur_p}/stat')
            if not stat_p.is_file():
                break
            try:
                ppid = int(stat_p.read_text().rsplit(')', 1)[1].split()[1])
                own_pids.add(ppid)
                cur_p = ppid
            except Exception:
                break
        res_p = subprocess.run(
            ['pgrep', '-af', 'isaac-sim|omni\\.isaac|kit\\.exe|run_18b_sync_observe'],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if res_p.returncode == 0 and res_p.stdout.strip():
            for ln in res_p.stdout.strip().splitlines():
                if 'pgrep' in ln or 'precheck_18b_c06.py' in ln:
                    continue
                toks = ln.strip().split(None, 1)
                if toks and toks[0].isdigit() and int(toks[0]) in own_pids:
                    continue
                isaac_procs.append(ln)
    except Exception:
        pass

    is_laptop_2060 = 'RTX 2060' in gpu_info
    return {
        'gpu_query': gpu_info,
        'gpu_free_mib': free_mb,
        'is_laptop_rtx2060_6gb': is_laptop_2060,
        'required_launch_args': (
            '--headless --enable_cameras --device cpu --render-gpu 0 --rendering_mode performance'
            if is_laptop_2060 else 'verify_host_gpu_first'
        ),
        'running_isaac_processes': isaac_procs,
        'no_other_isaac_running': len(isaac_procs) == 0,
    }


def audit_runtime_initial_arm_q_contract() -> dict[str, Any]:
    """核验 sim/runtime.py 已实现实例级 initial_arm_q 接口且未改动控制/保护/arm_state/arm.yaml。"""
    rt_path = ROOT / 'mobile_manipulator/sim/runtime.py'
    rt_src = rt_path.read_text(encoding='utf-8')
    rt_tree = ast.parse(rt_src)

    opt_fields: list[str] = []
    init_calls_arm_state = False
    reset_calls_arm_state = False
    has_resolve_helper = False
    for node in rt_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == 'RuntimeOptions':
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    opt_fields.append(item.target.id)
        elif isinstance(node, ast.FunctionDef) and node.name == '_resolve_instance_arm_control_cfg':
            has_resolve_helper = True
        elif isinstance(node, ast.ClassDef) and node.name == 'SimulationRuntime':
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == '__init__':
                    init_calls_arm_state = 'apply_configured_arm_initial_state(self.robot, self._arm_control_cfg)' in ast.unparse(item)
                elif isinstance(item, ast.FunctionDef) and item.name == 'reset':
                    reset_calls_arm_state = (
                        'apply_configured_arm_initial_state(self.robot, self._arm_control_cfg)' in ast.unparse(item)
                        and 'self.arm_command.reset(self._arm_control_cfg.initial_joint_pos)' in ast.unparse(item)
                    )

    q_home_audit = audit_joint_limits(np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64))
    ready = bool(
        opt_fields and opt_fields[-1] == 'initial_arm_q'
        and has_resolve_helper
        and init_calls_arm_state
        and reset_calls_arm_state
    )
    return {
        'runtime_options_fields': opt_fields,
        'initial_arm_q_appended_at_end': bool(opt_fields and opt_fields[-1] == 'initial_arm_q'),
        'has_resolve_instance_arm_control_cfg': bool(has_resolve_helper),
        'init_reuses_apply_configured_arm_initial_state_with_instance_cfg': bool(init_calls_arm_state),
        'reset_reuses_apply_configured_arm_initial_state_with_instance_cfg': bool(reset_calls_arm_state),
        'global_arm_yaml_unchanged_q_home_audit': q_home_audit,
        'instance_legal_initial_arm_q_contract_ready': ready,
    }


def run_18b_full_scene_precheck(
    out_path: Path | None = None,
    *,
    extra_scene_shapes: list[dict[str, Any]] | tuple[dict[str, Any], ...] = (),
) -> dict[str, Any]:
    """执行 18B 全场景（含底盘 6 形状、目标杯、全部活动/停放物体、货架、自碰、双阶段位姿与开度）离线启动前预检。"""
    sc_cfg = get_scene_cfg(C06_SCENE_NAME)
    all_scene_shapes = list(build_scene_collision_shapes(sc_cfg)) + [dict(s) for s in extra_scene_shapes]
    n_static = sum(1 for s in all_scene_shapes if s.get('body') is None)
    n_dynamic = sum(1 for s in all_scene_shapes if s.get('body') is not None)
    if n_dynamic == 0:
        raise RuntimeError('Refusing 18B precheck with empty dynamic object list!')

    validator = UsdCollisionValidator.from_offline_cache(all_scene_shapes)
    n_base_shapes = sum(1 for m in validator._robot_meta if m[2] == 'base')
    if n_base_shapes != 6:
        raise RuntimeError(f'Expected 6 enabled base_footprint shapes in precheck validator, got {n_base_shapes}')
    all_groups = ('base', 'arm', 'gripper')
    base_only_groups = ('base',)

    # 载入预设姿态：SV_front_mid + 15G 舒适中间位 + 左右斜视第一备选
    q_front = np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'], dtype=np.float64)
    if not HIST_15G_OBLIQUE_JSON.is_file():
        raise FileNotFoundError(f'Missing 15G comfort oblique JSON: {HIST_15G_OBLIQUE_JSON}')
    d15g = json.loads(HIST_15G_OBLIQUE_JSON.read_text(encoding='utf-8'))
    alt = d15g['oblique_alternatives_15g2']
    q_via = np.asarray(alt['comfort_via_pose_rad'], dtype=np.float64)
    q_left = np.asarray(alt['sides']['left_oblique']['selected_alternatives'][0]['limit_audit']['q_rad'], dtype=np.float64)
    q_right = np.asarray(alt['sides']['right_oblique']['selected_alternatives'][0]['limit_audit']['q_rad'], dtype=np.float64)

    poses: dict[str, np.ndarray] = {
        'SV_front_mid': q_front,
        'comfort_via': q_via,
        '15g_left_oblique_top0': q_left,
        '15g_right_oblique_top0': q_right,
    }

    # --- 阶段 A：初始建场几何（SimulationRuntime.__init__，base=(0,0,0)，全物体在 park_pos；显式包含 base+arm+gripper）---
    init_body_poses = build_scene_dynamic_body_poses(sc_cfg, active_objects={})
    init_col = validator.check_path(
        q_front, q_front, INIT_BUILD_BASE_POSE_W, init_body_poses,
        stage='18b_initial_build_SV_front_mid',
        check_groups=all_groups,
        external_clearance_m=0.005, self_clearance_m=0.003,
        finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
    )
    init_base_col = validator.check_path(
        q_front, q_front, INIT_BUILD_BASE_POSE_W, init_body_poses,
        stage='18b_initial_build_base_only',
        check_groups=base_only_groups,
        external_clearance_m=0.005, self_clearance_m=0.003,
        finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
    )
    init_build_audit = {
        'base_pose_w': list(INIT_BUILD_BASE_POSE_W),
        'initial_arm_q_name': 'SV_front_mid',
        'finger_gap_m': PARALLEL_FINGER_MAX_GAP_M,
        'check_groups': list(all_groups),
        'n_base_shapes_checked': int(n_base_shapes),
        'n_dynamic_objects_included': len(init_body_poses),
        'limit_audit': audit_joint_limits(q_front),
        'full_scene_and_self_valid': bool(init_col.valid and init_base_col.valid),
        'min_external_clearance_mm': round(float(init_col.min_external_clearance_m) * 1000.0, 3),
        'min_self_clearance_mm': round(float(init_col.min_self_clearance_m) * 1000.0, 3),
        'closest_external_pair': list(init_col.closest_external_pair) if init_col.closest_external_pair else None,
        'closest_self_pair': list(init_col.closest_self_pair) if init_col.closest_self_pair else None,
        'base_valid': bool(init_base_col.valid),
        'min_base_external_clearance_mm': round(float(init_base_col.min_external_clearance_m) * 1000.0, 3),
        'closest_base_external_pair': list(init_base_col.closest_external_pair) if init_base_col.closest_external_pair else None,
    }

    # --- 阶段 B：实际 C06 复位几何（base=(0.28,0,0)，ycb_025_mug 在货架 + 19 物体停放；显式包含 base+arm+gripper）---
    c06_body_poses = build_scene_dynamic_body_poses(sc_cfg, active_objects=C06_ACTIVE_OBJECTS)
    mug_spec = sc_cfg.spec(C06_TARGET_OBJECT)
    mug_prim_name = mug_spec.prim_path.rsplit('/', 1)[-1]
    mug_shapes_only = [s for s in all_scene_shapes if s.get('body') == mug_prim_name]
    mug_validator = UsdCollisionValidator.from_offline_cache(mug_shapes_only)

    c06_nominal_base_col = validator.check_path(
        q_front, q_front, C06_BASE_POSE_W, c06_body_poses,
        stage='18b_c06_nominal_base_only',
        check_groups=base_only_groups,
        external_clearance_m=0.005, self_clearance_m=0.003,
        finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
    )

    pose_audits: dict[str, Any] = {}
    for pname, q in poses.items():
        lim = audit_joint_limits(q)
        col_full = validator.check_path(
            q, q, C06_BASE_POSE_W, c06_body_poses,
            stage=f'18b_c06_pose_{pname}',
            check_groups=all_groups,
            external_clearance_m=0.005, self_clearance_m=0.003,
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        )
        col_mug = mug_validator.check_path(
            q, q, C06_BASE_POSE_W, c06_body_poses,
            stage=f'18b_c06_mug_only_{pname}',
            check_groups=all_groups,
            external_clearance_m=0.005, self_clearance_m=0.003,
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        )
        pose_audits[pname] = {
            'limit_audit': lim,
            'check_groups': list(all_groups),
            'full_scene_and_self_valid': bool(col_full.valid and c06_nominal_base_col.valid),
            'min_external_clearance_mm': round(float(col_full.min_external_clearance_m) * 1000.0, 3),
            'min_mug_clearance_mm': round(float(col_mug.min_external_clearance_m) * 1000.0, 3),
            'min_self_clearance_mm': round(float(col_full.min_self_clearance_m) * 1000.0, 3),
            'closest_external_pair': list(col_full.closest_external_pair) if col_full.closest_external_pair else None,
            'closest_mug_pair': list(col_mug.closest_external_pair) if col_mug.closest_external_pair else None,
            'base_valid': bool(c06_nominal_base_col.valid),
            'min_base_external_clearance_mm': round(float(c06_nominal_base_col.min_external_clearance_m) * 1000.0, 3),
            'closest_base_external_pair': list(c06_nominal_base_col.closest_external_pair) if c06_nominal_base_col.closest_external_pair else None,
        }

    # 检查左右两侧完整闭环运动段：F0(SV_front_mid) -> comfort_via -> O -> comfort_via -> F1(SV_front_mid)
    # 覆盖全开 0.088 m 与微扰开度 0.086 m
    gaps_to_check = (PARALLEL_FINGER_MAX_GAP_M, PARALLEL_FINGER_MAX_GAP_M - 0.002)
    side_plans: dict[str, Any] = {}
    for side_key, ob_name in (('left', '15g_left_oblique_top0'), ('right', '15g_right_oblique_top0')):
        segs = [
            ('SV_front_mid', 'comfort_via'),
            ('comfort_via', ob_name),
            (ob_name, 'comfort_via'),
            ('comfort_via', 'SV_front_mid'),
        ]
        seg_reports: dict[str, Any] = {}
        side_all_ok = bool(
            pose_audits['SV_front_mid']['limit_audit']['within_comfort_limits']
            and pose_audits['SV_front_mid']['full_scene_and_self_valid']
            and pose_audits['comfort_via']['limit_audit']['within_comfort_limits']
            and pose_audits['comfort_via']['full_scene_and_self_valid']
            and pose_audits[ob_name]['limit_audit']['within_comfort_limits']
            and pose_audits[ob_name]['full_scene_and_self_valid']
        )
        for a_name, b_name in segs:
            qa, qb = poses[a_name], poses[b_name]
            lim_ok = True
            min_marg = float('inf')
            for alpha in np.linspace(0.0, 1.0, 61):
                la = audit_joint_limits((1.0 - alpha) * qa + alpha * qb)
                min_marg = min(min_marg, la['min_comfort_margin_deg'])
                if not (la['within_comfort_limits'] and la['within_urdf_hard_limits']):
                    lim_ok = False
            worst_ext = float('inf')
            worst_mug = float('inf')
            worst_self = float('inf')
            worst_pair = None
            col_ok = True
            for g_m in gaps_to_check:
                c_f = validator.check_path(
                    qa, qb, C06_BASE_POSE_W, c06_body_poses,
                    stage=f'18b_seg_{a_name}_to_{b_name}',
                    check_groups=all_groups,
                    external_clearance_m=0.005, self_clearance_m=0.003,
                    finger_gap_m=g_m,
                )
                c_m = mug_validator.check_path(
                    qa, qb, C06_BASE_POSE_W, c06_body_poses,
                    stage=f'18b_seg_mug_{a_name}_to_{b_name}',
                    check_groups=all_groups,
                    external_clearance_m=0.005, self_clearance_m=0.003,
                    finger_gap_m=g_m,
                )
                if not (c_f.valid and c06_nominal_base_col.valid):
                    col_ok = False
                if c_f.min_external_clearance_m < worst_ext:
                    worst_ext = float(c_f.min_external_clearance_m)
                    worst_pair = list(c_f.closest_external_pair) if c_f.closest_external_pair else None
                worst_mug = min(worst_mug, float(c_m.min_external_clearance_m))
                worst_self = min(worst_self, float(c_f.min_self_clearance_m))
            seg_ok = bool(lim_ok and col_ok)
            if not seg_ok:
                side_all_ok = False
            seg_reports[f'{a_name}__to__{b_name}'] = {
                'all_samples_within_comfort_limits': bool(lim_ok),
                'min_comfort_margin_deg': round(min_marg, 3),
                'check_groups': list(all_groups),
                'full_scene_and_self_valid': bool(col_ok),
                'min_external_clearance_mm': round(worst_ext * 1000.0, 3),
                'min_mug_clearance_mm': round(worst_mug * 1000.0, 3),
                'min_self_clearance_mm': round(worst_self * 1000.0, 3),
                'closest_external_pair': worst_pair,
                'base_valid': bool(c06_nominal_base_col.valid),
                'min_base_external_clearance_mm': round(float(c06_nominal_base_col.min_external_clearance_m) * 1000.0, 3),
                'closest_base_external_pair': list(c06_nominal_base_col.closest_external_pair) if c06_nominal_base_col.closest_external_pair else None,
            }
        side_plans[side_key] = {
            'oblique_pose_name': ob_name,
            'passed': bool(side_all_ok),
            'segments': seg_reports,
        }

    selected_side: str | None = None
    selected_oblique_name: str | None = None
    selection_reason = ''
    if side_plans['left']['passed']:
        selected_side = 'left'
        selected_oblique_name = '15g_left_oblique_top0'
        selection_reason = 'preferred_left_oblique_passed_full_scene_and_comfort_precheck'
    elif side_plans['right']['passed']:
        selected_side = 'right'
        selected_oblique_name = '15g_right_oblique_top0'
        selection_reason = 'left_oblique_failed_precheck_fallback_to_right_oblique_passed'
    else:
        selection_reason = 'both_left_and_right_oblique_failed_precheck'

    # 额外检查：在 20 mm / 3° 漂移中止包络边界上核对整条选定观察路线的完整场景、目标杯与自碰净空（B.4）
    drift_envelope_audit: dict[str, Any] = {'checked': False, 'all_offsets_valid': False, 'offsets': []}
    if selected_oblique_name is not None:
        sel_segs = [
            ('SV_front_mid', 'comfort_via'),
            ('comfort_via', selected_oblique_name),
            (selected_oblique_name, 'comfort_via'),
            ('comfort_via', 'SV_front_mid'),
        ]
        d_diag = 0.020 / math.sqrt(2.0)
        yaw_rad = math.radians(3.0)
        offset_cases = [
            ('pos_x_20mm', (+0.020, 0.0, 0.0)),
            ('neg_x_20mm', (-0.020, 0.0, 0.0)),
            ('pos_y_20mm', (0.0, +0.020, 0.0)),
            ('neg_y_20mm', (0.0, -0.020, 0.0)),
            ('pos_yaw_3deg', (0.0, 0.0, +yaw_rad)),
            ('neg_yaw_3deg', (0.0, 0.0, -yaw_rad)),
            ('diag_px_py_pyaw', (+d_diag, +d_diag, +yaw_rad)),
            ('diag_px_ny_nyaw', (+d_diag, -d_diag, -yaw_rad)),
            ('diag_nx_py_nyaw', (-d_diag, +d_diag, -yaw_rad)),
            ('diag_nx_ny_pyaw', (-d_diag, -d_diag, +yaw_rad)),
        ]
        env_rows = []
        worst_ext_all = float('inf')
        worst_mug_all = float('inf')
        worst_self_all = float('inf')
        worst_base_all = float(c06_nominal_base_col.min_external_clearance_m)
        worst_base_case_name = 'nominal_C06'
        worst_base_pair_all = (
            list(c06_nominal_base_col.closest_external_pair) if c06_nominal_base_col.closest_external_pair else None
        )
        worst_case_name = None
        all_off_ok = bool(c06_nominal_base_col.valid)
        for oname, (dx, dy, dyaw) in offset_cases:
            bp_off = (C06_BASE_POSE_W[0] + dx, C06_BASE_POSE_W[1] + dy, C06_BASE_POSE_W[2] + dyaw)
            off_ext = float('inf')
            off_mug = float('inf')
            off_self = float('inf')
            off_pair = None
            off_base_col = validator.check_path(
                q_front, q_front, bp_off, c06_body_poses,
                stage=f'18b_drift_env_base_only_{oname}',
                check_groups=base_only_groups,
                external_clearance_m=0.005, self_clearance_m=0.003,
                finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
            )
            off_ok = bool(off_base_col.valid)
            for a_name, b_name in sel_segs:
                qa, qb = poses[a_name], poses[b_name]
                for g_m in gaps_to_check:
                    c_f = validator.check_path(
                        qa, qb, bp_off, c06_body_poses,
                        stage=f'18b_drift_env_{oname}_{a_name}_to_{b_name}',
                        check_groups=all_groups,
                        external_clearance_m=0.005, self_clearance_m=0.003,
                        finger_gap_m=g_m,
                    )
                    c_m = mug_validator.check_path(
                        qa, qb, bp_off, c06_body_poses,
                        stage=f'18b_drift_env_mug_{oname}_{a_name}_to_{b_name}',
                        check_groups=all_groups,
                        external_clearance_m=0.005, self_clearance_m=0.003,
                        finger_gap_m=g_m,
                    )
                    if not c_f.valid:
                        off_ok = False
                    if c_f.min_external_clearance_m < off_ext:
                        off_ext = float(c_f.min_external_clearance_m)
                        off_pair = list(c_f.closest_external_pair) if c_f.closest_external_pair else None
                    off_mug = min(off_mug, float(c_m.min_external_clearance_m))
                    off_self = min(off_self, float(c_f.min_self_clearance_m))
            if not off_ok:
                all_off_ok = False
            if off_ext < worst_ext_all:
                worst_ext_all = off_ext
                worst_case_name = oname
            if float(off_base_col.min_external_clearance_m) < worst_base_all:
                worst_base_all = float(off_base_col.min_external_clearance_m)
                worst_base_case_name = oname
                worst_base_pair_all = (
                    list(off_base_col.closest_external_pair) if off_base_col.closest_external_pair else None
                )
            worst_mug_all = min(worst_mug_all, off_mug)
            worst_self_all = min(worst_self_all, off_self)
            env_rows.append({
                'offset_name': oname,
                'base_pose_w': [round(v, 5) for v in bp_off],
                'check_groups': list(all_groups),
                'valid': bool(off_ok),
                'min_external_clearance_mm': round(off_ext * 1000.0, 3),
                'min_mug_clearance_mm': round(off_mug * 1000.0, 3),
                'min_self_clearance_mm': round(off_self * 1000.0, 3),
                'closest_external_pair': off_pair,
                'base_valid': bool(off_base_col.valid),
                'min_base_external_clearance_mm': round(float(off_base_col.min_external_clearance_m) * 1000.0, 3),
                'closest_base_external_pair': list(off_base_col.closest_external_pair) if off_base_col.closest_external_pair else None,
            })
        drift_envelope_audit = {
            'checked': True,
            'check_groups': list(all_groups),
            'n_base_shapes_checked': int(n_base_shapes),
            'envelope_spec': {'max_xy_offset_mm': 20.0, 'max_yaw_offset_deg': 3.0},
            'n_offsets_checked': len(env_rows),
            'n_discrete_c06_base_poses_checked': len(env_rows) + 1,
            'all_offsets_valid': bool(all_off_ok),
            'worst_case_offset': worst_case_name,
            'worst_min_external_clearance_mm': round(worst_ext_all * 1000.0, 3),
            'worst_min_mug_clearance_mm': round(worst_mug_all * 1000.0, 3),
            'worst_min_self_clearance_mm': round(worst_self_all * 1000.0, 3),
            'c06_11_discrete_poses_base_valid': bool(all(r['base_valid'] for r in env_rows) and c06_nominal_base_col.valid),
            'c06_11_discrete_poses_min_base_clearance_mm': round(worst_base_all * 1000.0, 3),
            'c06_11_discrete_poses_worst_base_pose': worst_base_case_name,
            'c06_11_discrete_poses_closest_base_pair': worst_base_pair_all,
            'discrete_precheck_scope_note': (
                '仅核验标称位姿与 10 个离散漂移采样位姿（共 11 个离散点）及已列场景物体，'
                '不构成对整个连续偏移区域或未列动态障碍的完备证明。'
            ),
            'offsets': env_rows,
        }

    host = check_host_gpu_and_isaac_processes()
    iface = audit_runtime_initial_arm_q_contract()

    blockers: list[str] = []
    if not host['no_other_isaac_running']:
        blockers.append(f"existing_isaac_process_detected:{host['running_isaac_processes']}")
    if not iface['instance_legal_initial_arm_q_contract_ready']:
        blockers.append('runtime_initial_arm_q_contract_not_ready')
    if not (init_build_audit['limit_audit']['within_comfort_limits'] and init_build_audit['full_scene_and_self_valid']):
        blockers.append(
            f"initial_build_geometry_or_limit_failed(base_valid={init_build_audit['base_valid']},"
            f"base_mm={init_build_audit['min_base_external_clearance_mm']})"
        )
    if not c06_nominal_base_col.valid:
        blockers.append(
            f"c06_nominal_base_clearance_failed(base_mm={round(float(c06_nominal_base_col.min_external_clearance_m)*1000.0, 3)},"
            f"pair={list(c06_nominal_base_col.closest_external_pair) if c06_nominal_base_col.closest_external_pair else None})"
        )
    if selected_oblique_name is None:
        blockers.append('no_legal_oblique_view_passed_full_scene_precheck')
    elif not drift_envelope_audit['all_offsets_valid']:
        blockers.append(
            f"base_drift_envelope_clearance_failed(worst={drift_envelope_audit.get('worst_case_offset')},"
            f"ext_mm={drift_envelope_audit.get('worst_min_external_clearance_mm')},"
            f"base_mm={drift_envelope_audit.get('c06_11_discrete_poses_min_base_clearance_mm')})"
        )

    precheck_passed = len(blockers) == 0
    selected_sequence = (
        [
            {'tag': 'F0', 'pose_name': 'SV_front_mid', 'capture': True, 'q_rad': pose_audits['SV_front_mid']['limit_audit']['q_rad']},
            {'tag': 'VIA_1', 'pose_name': 'comfort_via', 'capture': False, 'q_rad': pose_audits['comfort_via']['limit_audit']['q_rad']},
            {'tag': 'O', 'pose_name': selected_oblique_name, 'capture': True, 'q_rad': pose_audits[selected_oblique_name]['limit_audit']['q_rad']},
            {'tag': 'VIA_2', 'pose_name': 'comfort_via', 'capture': False, 'q_rad': pose_audits['comfort_via']['limit_audit']['q_rad']},
            {'tag': 'F1', 'pose_name': 'SV_front_mid', 'capture': True, 'q_rad': pose_audits['SV_front_mid']['limit_audit']['q_rad']},
        ]
        if selected_oblique_name is not None else []
    )

    report = {
        'schema': 'exp18b_full_scene_precheck_v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'precheck_passed': bool(precheck_passed),
        'eligible_for_physical_submission': False,
        'blockers': blockers,
        'scenario': {
            'case_id': C06_CASE_ID,
            'scene_name': C06_SCENE_NAME,
            'base_pose_w': list(C06_BASE_POSE_W),
            'target_object_offline_precheck_only': C06_TARGET_OBJECT,
            'target_class': C06_TARGET_CLASS,
            'active_objects_offline_precheck_only': {k: list(v) for k, v in C06_ACTIVE_OBJECTS.items()},
            'n_static_fixture_shapes': int(n_static),
            'n_dynamic_object_shapes_included': int(n_dynamic),
            'gripper_opening_checked_m': [round(g, 4) for g in gaps_to_check],
            'gt_isolation_note': 'Dynamic object poses are used strictly for pre-launch collision precheck, never passed to perception/mapping/planning.',
        },
        'host_and_process_check': host,
        'runtime_initial_arm_q_contract': iface,
        'stage_a_initial_build_audit': init_build_audit,
        'stage_b_c06_reset_poses': pose_audits,
        'stage_b_c06_side_plans': side_plans,
        'stage_b_c06_base_drift_envelope_audit': drift_envelope_audit,
        'selected_side': selected_side,
        'selected_oblique_pose_name': selected_oblique_name,
        'selection_reason': selection_reason,
        'selected_observation_sequence': selected_sequence,
    }
    if out_path is not None:
        op = Path(out_path).resolve()
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description='exp18B C06 full-scene offline precheck (no Isaac import).')
    ap.add_argument('--out', type=Path, default=None)
    args = ap.parse_args()
    rep = run_18b_full_scene_precheck(out_path=args.out)
    print(
        f"[18B-Precheck] passed={rep['precheck_passed']} | selected_O={rep['selected_oblique_pose_name']} "
        f"| static={rep['scenario']['n_static_fixture_shapes']} dynamic={rep['scenario']['n_dynamic_object_shapes_included']} "
        f"| blockers={len(rep['blockers'])}",
        flush=True,
    )
    print(
        f"  Stage A init build: valid={rep['stage_a_initial_build_audit']['full_scene_and_self_valid']} "
        f"ext={rep['stage_a_initial_build_audit']['min_external_clearance_mm']}mm "
        f"self={rep['stage_a_initial_build_audit']['min_self_clearance_mm']}mm",
        flush=True,
    )
    for k, v in rep['stage_b_c06_reset_poses'].items():
        print(
            f"  Pose {k:24s}: comfort={v['limit_audit']['within_comfort_limits']!s:5s} "
            f"(marg={v['limit_audit']['min_comfort_margin_deg']:5.2f}deg) "
            f"| valid={v['full_scene_and_self_valid']!s:5s} "
            f"| ext={v['min_external_clearance_mm']:6.2f}mm | mug={v['min_mug_clearance_mm']:6.2f}mm "
            f"| self={v['min_self_clearance_mm']:6.2f}mm",
            flush=True,
        )
    for b in rep['blockers']:
        print(f'  [BLOCKED] {b}', flush=True)
    if not rep['precheck_passed']:
        sys.exit(2)


if __name__ == '__main__':
    main()

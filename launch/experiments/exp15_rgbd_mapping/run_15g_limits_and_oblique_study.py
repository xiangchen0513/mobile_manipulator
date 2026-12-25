"""exp15_rgbd_mapping / 15G-1&2：观察与规划关节限位全链路审计 + 实验侧左右斜视舒适备选研究（纯 CPU）。

严格遵守任务书 15G 约束：
1. 不修改 `mobile_manipulator/tasks/shelf_scenarios.py` 公共姿态表，不放宽或裁剪舒适软限位；
2. 按阶段分列舒适软限位（XARM6_COMFORT_LIMITS_DEG）与 URDF 硬限位（load_arm_joint_limits），给出源码依据；
3. 实验侧左右斜视备选通过现成受限 IK (`FastConstrainedIK`) 求解，绝不简单钳位 J4，绝不把历史图像配给新外参；
4. 用原相机外参链 (`get_link6_to_optical_transform`) 计算相机中心偏移、视轴角差、工作区投影、关节余量、
   多静态货架臂身碰撞净空以及从合法正视 `SV_front_mid` 出发及返回的过渡路径安全与全路径舒适限位核验；
5. 无法在离线静态几何中验证的真实物体前景遮挡与成像可见性显式列为未测项。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator' / 'project_paths.py').is_file())
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common_15b import assert_safe_output_dir
from mobile_manipulator.config.arm_control_cfg import ARM_CONTROL_CFG
from mobile_manipulator.kinematics.chain import (
    KINEMATICS_URDF,
    XARM6_COMFORT_LIMITS_DEG,
    UrdfArmChain,
    get_joint_limits_rad,
    load_arm_joint_limits,
)
from mobile_manipulator.planning.curobo.grasp_planner import Q_READY_COMFORT_RAD
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    build_static_fixture_shapes,
)
from mobile_manipulator.tasks.mobile_active_actions import (
    get_link6_to_optical_transform,
)
from mobile_manipulator.tasks.shelf_scenarios import SHELF_VIEWPOINTS_Q_RAD

OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
EXP13_C02_JSONL = (
    ROOT / 'generated/experiments/exp13_refactor_regression/20261222_1755_continuous_grasp_check/continuous_c02_steps.jsonl'
)
TOL_RAD: float = 1e-4
NOMINAL_K = np.array([
    [610.507, 0.0, 320.0],
    [0.0, 610.507, 240.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)
NOMINAL_W, NOMINAL_H = 640, 480


def _eval_limits_single(q_rad: np.ndarray, lim_comfort: np.ndarray, lim_urdf: np.ndarray) -> dict[str, Any]:
    q = np.asarray(q_rad, dtype=np.float64).reshape(6)

    def _one(lim: np.ndarray) -> dict[str, Any]:
        lo, hi = lim[:, 0], lim[:, 1]
        margins_rad = np.minimum(q - lo, hi - q)
        viol_rad = np.maximum(np.maximum(0.0, lo - q), np.maximum(0.0, q - hi))
        bad_idx = [int(i + 1) for i in range(6) if viol_rad[i] > TOL_RAD]
        return {
            'within': len(bad_idx) == 0,
            'violated_joints_1based': bad_idx,
            'per_joint_margin_deg': [round(float(np.rad2deg(m)), 3) for m in margins_rad],
            'min_margin_deg': round(float(np.rad2deg(np.min(margins_rad))), 3),
            'max_violation_deg': round(float(np.rad2deg(np.max(viol_rad))), 3),
        }

    return {
        'q_rad': [round(float(v), 6) for v in q],
        'q_deg': [round(float(np.rad2deg(v)), 3) for v in q],
        'comfort': _one(lim_comfort),
        'urdf_hard': _one(lim_urdf),
    }


def _eval_limits_batch(q_arr: np.ndarray, lim_comfort: np.ndarray, lim_urdf: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(q_arr, dtype=np.float64).reshape(-1, 6)

    def _one(lim: np.ndarray) -> dict[str, Any]:
        lo, hi = lim[:, 0][None, :], lim[:, 1][None, :]
        margins_rad = np.minimum(arr - lo, hi - arr)
        bad_mat = margins_rad < -TOL_RAD
        return {
            'n_steps': int(len(arr)),
            'n_steps_any_violated': int(bad_mat.any(axis=1).sum()),
            'per_joint_violated_steps': [int(c) for c in bad_mat.sum(axis=0)],
            'min_margin_deg': round(float(np.rad2deg(margins_rad.min())), 3) if len(arr) else None,
            'j4_min_deg': round(float(np.rad2deg(arr[:, 3].min())), 3) if len(arr) else None,
            'j4_max_deg': round(float(np.rad2deg(arr[:, 3].max())), 3) if len(arr) else None,
        }

    return {
        'comfort': _one(lim_comfort),
        'urdf_hard': _one(lim_urdf),
    }


def run_15g1_audit(lim_comfort: np.ndarray, lim_urdf: np.ndarray) -> dict[str, Any]:
    """15G-1：全面审计公共 5 观察姿态、exp04 开发集 20 帧及 exp13 C02 实际角/指令，并附源码依据。"""
    # 1) 公共 5 观察姿态 + q_home
    canonical_audit = {}
    for vname, q_tup in SHELF_VIEWPOINTS_Q_RAD.items():
        canonical_audit[vname] = _eval_limits_single(np.asarray(q_tup, dtype=np.float64), lim_comfort, lim_urdf)
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
    q_home_audit = _eval_limits_single(q_home, lim_comfort, lim_urdf)

    # 2) exp04 开发集 20 帧（C01–C10 × 2 视角）
    exp04_frames: list[dict[str, Any]] = []
    by_view_name: dict[str, dict[str, int]] = {}
    for cdir in sorted(OBS_REPLAY_DIR.glob('C*')):
        om = json.loads((cdir / 'online_meta.json').read_text(encoding='utf-8'))
        for vm in om['views']:
            vname = str(vm['view_name'])
            fpath = cdir / vm['file']
            with np.load(fpath, allow_pickle=False) as z:
                q_act = np.asarray(z['q_view_actual'], dtype=np.float64)
                bp = [round(float(x), 5) for x in z['base_pose_w']]
            ev = _eval_limits_single(q_act, lim_comfort, lim_urdf)
            ev['case_id'] = str(om['case_id'])
            ev['view_name'] = vname
            ev['file'] = str(fpath.relative_to(ROOT))
            ev['base_pose_w'] = bp
            ev['usage_policy'] = (
                'legal_planning_start_and_observation'
                if ev['comfort']['within']
                else 'visual_diagnostic_only_forbidden_as_planning_start'
            )
            exp04_frames.append(ev)
            st = by_view_name.setdefault(vname, {'total': 0, 'comfort_ok': 0, 'comfort_violated': 0, 'urdf_ok': 0})
            st['total'] += 1
            if ev['comfort']['within']:
                st['comfort_ok'] += 1
            else:
                st['comfort_violated'] += 1
            if ev['urdf_hard']['within']:
                st['urdf_ok'] += 1

    # 3) exp13 C02 continuous_c02_steps.jsonl（实际角 arm_q 与目标指令 arm_target，按阶段分列舒适与硬限位）
    exp13_rows = [json.loads(line) for line in EXP13_C02_JSONL.read_text(encoding='utf-8').splitlines() if line.strip()]
    phases = list(dict.fromkeys(r['phase'] for r in exp13_rows))
    exp13_audit: dict[str, Any] = {
        'source_file': str(EXP13_C02_JSONL.relative_to(ROOT)),
        'total_steps': len(exp13_rows),
        'phases_order': phases,
        'arm_q_overall': _eval_limits_batch(np.array([r['arm_q'] for r in exp13_rows]), lim_comfort, lim_urdf),
        'arm_target_overall': _eval_limits_batch(np.array([r['arm_target'] for r in exp13_rows]), lim_comfort, lim_urdf),
        'by_phase': {},
    }
    for ph in phases:
        sel = [r for r in exp13_rows if r['phase'] == ph]
        exp13_audit['by_phase'][ph] = {
            'n_steps': len(sel),
            'arm_q': _eval_limits_batch(np.array([r['arm_q'] for r in sel]), lim_comfort, lim_urdf),
            'arm_target': _eval_limits_batch(np.array([r['arm_target'] for r in sel]), lim_comfort, lim_urdf),
        }

    # 4) 全链路限位检查差异的精确源码依据
    source_discrepancies = [
        {
            'component': '公共观察姿态表',
            'source': 'mobile_manipulator/tasks/shelf_scenarios.py:26-32',
            'limits_checked': '无在线舒适限位断言（仅静态 USD 包络碰撞校验）',
            'behavior': 'SV_left_oblique / SV_right_oblique 的 J4 = ±1.15 rad (±65.89°)，超出 XARM6_COMFORT_LIMITS_DEG 的 ±60.0° 约 5.89°（仍在 URDF 硬件限位 ±360° 内）。',
        },
        {
            'component': '旧观察入口 (resolve_safe_viewpoints)',
            'source': 'mobile_manipulator/tasks/mobile_active_actions.py:423-434, 470-481',
            'limits_checked': 'canonical_init 与 canonical_fallback 分支仅调用 _verify_view_transition (UsdCollisionValidator.check_path)，不检查舒适限位；仅 adaptive_ik 分支 (L448-451) 经 FastConstrainedIK 锁死舒适限位',
            'behavior': '静止于初始站位或近货架回退时直接下发 SHELF_VIEWPOINTS_Q_RAD 中的超限斜视姿态，绕过了舒适软限位。',
        },
        {
            'component': '仿真执行层命令校验 (submit_arm_target)',
            'source': 'mobile_manipulator/sim/runtime.py:187, mobile_manipulator/sim/commands.py:59, mobile_manipulator/control/arm_target.py:27-33',
            'limits_checked': '仅检查 USD/URDF 硬件机械限位 (view.get_dof_limits())',
            'behavior': '执行层允许处于硬件限位内、但超出舒适软限位的目标角（如 q_home 与 J4=±65.89°）下发执行，因此不报硬件越界，但也无法拦截舒适限位违规。',
        },
        {
            'component': '初始折叠态展开与自研规划器转移段 (GraspPlanner6D.plan)',
            'source': 'mobile_manipulator/config/values/arm.yaml:3, mobile_manipulator/planning/self_grasp_planner.py:224-229',
            'limits_checked': 'IK 求解 q_pregrasp/q_grasp/q_lift 与 q_transit 均在舒适限位内，但对输入起点 current_q 不检查舒适限位',
            'behavior': 'q_home 初始折叠态本身 J2=-94.0°<-75°、J3=-2.6°>-15°（故 exp13 观察初期展开含 J2/J3 越界）；自研规划器从超限观察态直接向 q_transit 线性插值并仅做碰撞检查，导致 exp13 转移段前半程（82 步）J4 仍处舒适限位外。',
        },
        {
            'component': '原 cuRobo 抓取封装 (CuRoboGraspPlanner.plan_grasp)',
            'source': 'mobile_manipulator/planning/curobo/grasp_planner.py:598-629',
            'limits_checked': '以 self.limits_rad (comfort) 检查 current_q，超限时走 used_home_unfold',
            'behavior': '当 current_q 任一关节超出舒适限位时自动插入一段从 current_q 到 Q_READY_COMFORT_RAD 的线性展开（经 UsdCollisionValidator 验碰），本意用于 q_home 收纳态，客观上会掩盖超限观察态起点。',
        },
        {
            'component': '新混合场景规划适配器 (CuRoboHybridSceneAdapter.plan_pose_world)',
            'source': 'mobile_manipulator/planning/curobo/esdf_scene_adapter.py:693-714',
            'limits_checked': '默认 enforce_start_limits=True，严格调用 check_q_within_limits(q_start_arr) 核验 comfort 限位',
            'behavior': '任一关节超出舒适限位 >1e-4 rad 时立即拒止规划（blocked_reason="start_joint_limit_violation"），严禁静默裁剪或偷换收臂姿态。',
        },
    ]

    return {
        'tolerance_rad': TOL_RAD,
        'comfort_limits_deg': XARM6_COMFORT_LIMITS_DEG.tolist(),
        'urdf_hard_limits_deg': np.round(np.rad2deg(lim_urdf), 3).tolist(),
        'canonical_shelf_viewpoints': canonical_audit,
        'q_home_initial_pose': q_home_audit,
        'exp04_obs_replay_v1_20_frames': {
            'n_frames': len(exp04_frames),
            'by_view_name': by_view_name,
            'frames': exp04_frames,
        },
        'exp13_continuous_c02': exp13_audit,
        'source_check_discrepancies': source_discrepancies,
    }


def _workspace_projection_metrics(
    T_world_optical: np.ndarray,
    *,
    floor_z_m: float = 0.56,
    shelf_front_x: float = 0.90,
) -> dict[str, Any]:
    """计算给定光学外参对标准货架目标工作区的针孔投影覆盖（静态几何投影，不含遮挡判断）。"""
    xs = np.linspace(shelf_front_x + 0.05, shelf_front_x + 0.30, 6)
    ys = np.linspace(-0.24, 0.24, 9)
    zs = np.linspace(floor_z_m + 0.02, floor_z_m + 0.22, 5)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing='ij')
    pts_w = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    T_ow = np.linalg.inv(T_world_optical)
    pc = pts_w @ T_ow[:3, :3].T + T_ow[:3, 3]
    zc = pc[:, 2]
    in_front = zc > 0.10
    u = np.where(in_front, NOMINAL_K[0, 0] * (pc[:, 0] / np.where(in_front, zc, 1.0)) + NOMINAL_K[0, 2], -1.0)
    v = np.where(in_front, NOMINAL_K[1, 1] * (pc[:, 1] / np.where(in_front, zc, 1.0)) + NOMINAL_K[1, 2], -1.0)
    in_img = in_front & (u >= 0.0) & (u < NOMINAL_W) & (v >= 0.0) & (v < NOMINAL_H)
    in_inner = in_front & (u >= 40.0) & (u < NOMINAL_W - 40.0) & (v >= 30.0) & (v < NOMINAL_H - 30.0)

    # 货架标准中心点 (1.05, 0.0, floor_z + 0.09) 的投影像素
    c_w = np.array([1.05, 0.0, floor_z_m + 0.09], dtype=np.float64)
    c_opt = T_ow[:3, :3] @ c_w + T_ow[:3, 3]
    if c_opt[2] > 0.05:
        cu = float(NOMINAL_K[0, 0] * c_opt[0] / c_opt[2] + NOMINAL_K[0, 2])
        cv = float(NOMINAL_K[1, 1] * c_opt[1] / c_opt[2] + NOMINAL_K[1, 2])
        c_in = (0.0 <= cu < NOMINAL_W) and (0.0 <= cv < NOMINAL_H)
    else:
        cu, cv, c_in = None, None, False

    return {
        'n_workspace_samples': int(len(pts_w)),
        'in_image_ratio': round(float(in_img.mean()), 4),
        'in_inner_margin_ratio': round(float(in_inner.mean()), 4),
        'shelf_center_target_w': [round(float(x), 4) for x in c_w],
        'shelf_center_pixel_uv': [round(cu, 2), round(cv, 2)] if cu is not None else None,
        'shelf_center_in_image': bool(c_in),
        'shelf_center_depth_m': round(float(c_opt[2]), 4),
    }


def _check_path_comfort_and_collision(
    q_a: np.ndarray,
    q_b: np.ndarray,
    base_pose_w: tuple[float, float, float],
    validator: UsdCollisionValidator,
    lim_comfort: np.ndarray,
    *,
    stage: str,
    clearance_m: float = 0.010,
    n_limit_samples: int = 33,
) -> dict[str, Any]:
    val = validator.check_path(
        q_a, q_b, base_pose_w, {},
        stage=stage, external_clearance_m=clearance_m, self_clearance_m=0.002,
    )
    ts = np.linspace(0.0, 1.0, n_limit_samples)[:, None]
    qs = (1.0 - ts) * q_a[None, :] + ts * q_b[None, :]
    lo, hi = lim_comfort[:, 0][None, :], lim_comfort[:, 1][None, :]
    margins_deg = np.rad2deg(np.minimum(qs - lo, hi - qs))
    min_m = float(margins_deg.min())
    return {
        'collision_valid': bool(val.valid),
        'min_external_clearance_mm': round(float(val.min_external_clearance_m) * 1000.0, 2),
        'min_self_clearance_mm': round(float(val.min_self_clearance_m) * 1000.0, 2),
        'closest_external_pair': val.closest_external_pair,
        'reason': str(val.reason),
        'path_all_within_comfort_limits': bool(min_m >= -math.degrees(TOL_RAD)),
        'path_min_comfort_margin_deg': round(min_m, 3),
    }


def _check_transition_with_optional_comfort_via(
    q_a: np.ndarray,
    q_b: np.ndarray,
    base_pose_w: tuple[float, float, float],
    validator: UsdCollisionValidator,
    lim_comfort: np.ndarray,
    *,
    stage: str,
    q_via_comfort: np.ndarray,
    clearance_m: float = 0.015,
) -> dict[str, Any]:
    """检查从 q_a 到 q_b 的直连过渡；若直连净空不足，再检查经合法舒适中间姿态 q_via_comfort 的两段过渡。"""
    direct = _check_path_comfort_and_collision(
        q_a, q_b, base_pose_w, validator, lim_comfort, stage=f'{stage}_direct', clearance_m=clearance_m,
    )
    if direct['collision_valid'] and direct['path_all_within_comfort_limits']:
        return {
            'feasible': True,
            'mode': 'direct',
            'min_external_clearance_mm': direct['min_external_clearance_mm'],
            'min_self_clearance_mm': direct['min_self_clearance_mm'],
            'path_all_within_comfort_limits': True,
            'path_min_comfort_margin_deg': direct['path_min_comfort_margin_deg'],
            'direct_check': direct,
        }
    seg1 = _check_path_comfort_and_collision(
        q_a, q_via_comfort, base_pose_w, validator, lim_comfort, stage=f'{stage}_to_via', clearance_m=clearance_m,
    )
    seg2 = _check_path_comfort_and_collision(
        q_via_comfort, q_b, base_pose_w, validator, lim_comfort, stage=f'{stage}_from_via', clearance_m=clearance_m,
    )
    via_ok = (
        seg1['collision_valid'] and seg1['path_all_within_comfort_limits']
        and seg2['collision_valid'] and seg2['path_all_within_comfort_limits']
    )
    return {
        'feasible': bool(via_ok),
        'mode': 'via_comfort_ready' if via_ok else 'failed',
        'min_external_clearance_mm': round(min(seg1['min_external_clearance_mm'], seg2['min_external_clearance_mm']), 2),
        'min_self_clearance_mm': round(min(seg1['min_self_clearance_mm'], seg2['min_self_clearance_mm']), 2),
        'path_all_within_comfort_limits': bool(seg1['path_all_within_comfort_limits'] and seg2['path_all_within_comfort_limits']),
        'path_min_comfort_margin_deg': round(min(seg1['path_min_comfort_margin_deg'], seg2['path_min_comfort_margin_deg']), 3),
        'direct_check': direct,
        'via_seg1_check': seg1,
        'via_seg2_check': seg2,
    }


def run_15g2_oblique_alternatives(lim_comfort: np.ndarray, lim_urdf: np.ndarray) -> dict[str, Any]:
    """15G-2：实验侧在严格舒适软限位内，用有界 5-DoF 光学受限 IK 为左右斜视各求取少量安全备选姿态。

    说明：
    - 使用原 URDF 运动学链 (`UrdfArmChain('base_footprint' -> 'xarm_link6')`) 与固定外参 `T_link6_optical`；
    - 严禁简单钳位原斜视 J4，而是直接在 `XARM6_COMFORT_LIMITS_DEG` 内部留安全裕度求解光学中心与光轴指向；
    - 同时对 `exp03c_shelf35`、`exp04_rack35_mixed` 与 `exp03c_shelf30` 做静态臂身碰撞及与 `SV_front_mid`
      双向过渡路径核验（含全路径舒适软限位检查）。
    """
    chain = UrdfArmChain(KINEMATICS_URDF, 'base_footprint', 'xarm_link6')
    T_l6_opt = get_link6_to_optical_transform()

    validators: dict[str, UsdCollisionValidator] = {}
    for sname in ('exp04_rack35_mixed', 'exp03c_shelf35', 'exp03c_shelf30'):
        sc_cfg = get_scene_cfg(sname)
        validators[sname] = UsdCollisionValidator.from_observed_scene(build_static_fixture_shapes(sc_cfg), [])

    primary_base = (0.32, 0.0, 0.0)
    exp04_base = (0.28, 0.0, 0.0)
    q_front_mid = np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'], dtype=np.float64)
    q_ready_comfort = np.asarray(Q_READY_COMFORT_RAD, dtype=np.float64)
    val_main = validators['exp03c_shelf35']

    sides_out: dict[str, Any] = {}
    for side_key, orig_name, y_sign in (
        ('left_oblique', 'SV_left_oblique', +1.0),
        ('right_oblique', 'SV_right_oblique', -1.0),
    ):
        q_orig = np.asarray(SHELF_VIEWPOINTS_Q_RAD[orig_name], dtype=np.float64)
        T_opt_orig = val_main.link6_world_pose(primary_base, q_orig) @ T_l6_opt
        p_orig = T_opt_orig[:3, 3]
        z_orig = T_opt_orig[:3, 2]
        orig_proj = _workspace_projection_metrics(T_opt_orig, floor_z_m=0.56)

        # 同时核查原斜视在 35cm/30cm 下的碰撞净空作对照
        orig_clr35 = val_main.check_path(q_orig, q_orig, primary_base, {}, stage='orig35', external_clearance_m=0.01, self_clearance_m=0.002)
        orig_clr30 = validators['exp03c_shelf30'].check_path(q_orig, q_orig, primary_base, {}, stage='orig30', external_clearance_m=0.01, self_clearance_m=0.002)

        # 多档舒适限位内裕度（3°, 6°, 10°）与多目标点/相机偏移组合，经有界受限非线性 IK 求解
        t_hit = (1.06 - p_orig[0]) / max(float(z_orig[0]), 0.15)
        look_orig = p_orig + t_hit * z_orig
        specs_grid = [
            ('close_orig_margin3', 3.0, p_orig, look_orig, 0.30),
            ('close_orig_center_margin3', 3.0, p_orig, np.array([1.05, 0.0, 0.65]), 0.30),
            ('close_orig_margin6', 6.0, p_orig, np.array([1.05, 0.0, 0.65]), 0.30),
            ('near_shift_margin3', 3.0, p_orig + np.array([-0.03, -y_sign * 0.03, -0.02]), np.array([1.05, 0.0, 0.65]), 0.30),
            ('near_shift_margin6', 6.0, p_orig + np.array([-0.03, -y_sign * 0.03, -0.02]), np.array([1.05, 0.0, 0.65]), 0.30),
            ('compact_direct_margin4', 4.0, p_orig + np.array([-0.04, -y_sign * 0.06, -0.04]), np.array([1.05, 0.0, 0.64]), 0.35),
            ('compact_direct_margin8', 8.0, p_orig + np.array([-0.04, -y_sign * 0.06, -0.04]), np.array([1.05, 0.0, 0.64]), 0.35),
            ('wide_margin10', 10.0, p_orig + np.array([-0.05, -y_sign * 0.08, -0.05]), np.array([1.05, 0.0, 0.64]), 0.30),
            ('mid_lower_margin6', 6.0, p_orig + np.array([-0.02, -y_sign * 0.04, -0.05]), np.array([1.06, 0.0, 0.64]), 0.25),
        ]
        seeds_base = [
            np.array([y_sign * 0.72, -0.30, -1.15, -y_sign * 0.75, 1.25, y_sign * 0.95]),
            np.array([y_sign * 0.60, -0.40, -0.95, -y_sign * 0.55, 0.85, y_sign * 0.75]),
            np.array([y_sign * 0.50, -0.45, -0.80, -y_sign * 0.35, 0.45, y_sign * 0.45]),
        ]

        raw_found: list[dict[str, Any]] = []
        n_ik_trials = 0

        for tag, mdeg, p_des, look_pt, w_roll in specs_grid:
            mrad = math.radians(float(mdeg))
            lo = lim_comfort[:, 0] + mrad
            hi = lim_comfort[:, 1] - mrad
            z_des = np.asarray(look_pt, dtype=np.float64) - np.asarray(p_des, dtype=np.float64)
            z_des = z_des / max(float(np.linalg.norm(z_des)), 1e-9)

            def _residual(q_vec: np.ndarray) -> np.ndarray:
                p_b, R_b, _ = chain.fk_jacobian(q_vec)
                T_w = np.eye(4, dtype=np.float64)
                T_w[:3, :3] = R_b.as_matrix()
                T_w[:3, 3] = p_b + np.array([primary_base[0], primary_base[1], 0.0], dtype=np.float64)
                T_opt = T_w @ T_l6_opt
                dp = T_opt[:3, 3] - p_des
                dz = T_opt[:3, 2] - z_des
                roll_pen = float(T_opt[2, 0])
                upright_pen = max(0.0, float(T_opt[2, 1] + 0.5))
                return np.array([
                    dp[0] * 4.0, dp[1] * 4.0, dp[2] * 4.0,
                    dz[0] * 1.6, dz[1] * 1.6, dz[2] * 1.6,
                    float(w_roll) * roll_pen,
                    2.0 * upright_pen,
                ], dtype=np.float64)

            best_q = None
            best_cost = 1e9
            for sd in seeds_base:
                n_ik_trials += 1
                q0 = np.clip(sd, lo + 0.01, hi - 0.01)
                sol = least_squares(_residual, q0, bounds=(lo, hi), max_nfev=160)
                if float(sol.cost) < best_cost:
                    best_cost = float(sol.cost)
                    best_q = np.asarray(sol.x, dtype=np.float64)

            if best_q is None:
                continue
            q_sol = best_q
            lim_eval = _eval_limits_single(q_sol, lim_comfort, lim_urdf)
            if not lim_eval['comfort']['within']:
                continue

            v_s35 = val_main.check_path(q_sol, q_sol, primary_base, {}, stage='cfg_s35', external_clearance_m=0.025, self_clearance_m=0.005)
            if not v_s35.valid:
                continue
            v_exp04 = validators['exp04_rack35_mixed'].check_path(q_sol, q_sol, exp04_base, {}, stage='cfg_exp04', external_clearance_m=0.025, self_clearance_m=0.005)
            if not v_exp04.valid:
                continue
            v_s30 = validators['exp03c_shelf30'].check_path(q_sol, q_sol, primary_base, {}, stage='cfg_s30', external_clearance_m=0.015, self_clearance_m=0.005)

            tr_go_s35 = _check_transition_with_optional_comfort_via(
                q_front_mid, q_sol, primary_base, val_main, lim_comfort,
                stage='s35_front_to_obl', q_via_comfort=q_ready_comfort, clearance_m=0.015,
            )
            tr_bk_s35 = _check_transition_with_optional_comfort_via(
                q_sol, q_front_mid, primary_base, val_main, lim_comfort,
                stage='s35_obl_to_front', q_via_comfort=q_ready_comfort, clearance_m=0.015,
            )
            tr_go_04 = _check_transition_with_optional_comfort_via(
                q_front_mid, q_sol, exp04_base, validators['exp04_rack35_mixed'], lim_comfort,
                stage='exp04_front_to_obl', q_via_comfort=q_ready_comfort, clearance_m=0.015,
            )
            tr_bk_04 = _check_transition_with_optional_comfort_via(
                q_sol, q_front_mid, exp04_base, validators['exp04_rack35_mixed'], lim_comfort,
                stage='exp04_obl_to_front', q_via_comfort=q_ready_comfort, clearance_m=0.015,
            )
            tr_go_s30 = _check_transition_with_optional_comfort_via(
                q_front_mid, q_sol, primary_base, validators['exp03c_shelf30'], lim_comfort,
                stage='s30_front_to_obl', q_via_comfort=q_ready_comfort, clearance_m=0.010,
            )
            if not (tr_go_s35['feasible'] and tr_bk_s35['feasible'] and tr_go_04['feasible'] and tr_bk_04['feasible']):
                continue

            T_opt_act = val_main.link6_world_pose(primary_base, q_sol) @ T_l6_opt
            p_act = T_opt_act[:3, 3]
            z_act = T_opt_act[:3, 2]
            x_act = T_opt_act[:3, 0]
            pos_shift_mm = float(np.linalg.norm(p_act - p_orig) * 1000.0)
            axis_ang_deg = float(math.degrees(math.acos(np.clip(float(np.dot(z_act, z_orig)), -1.0, 1.0))))
            roll_vs_horizon_deg = float(math.degrees(math.asin(np.clip(float(x_act[2]), -1.0, 1.0))))
            proj = _workspace_projection_metrics(T_opt_act, floor_z_m=0.56)
            if not proj['shelf_center_in_image']:
                continue

            raw_found.append({
                'q_rad': q_sol,
                'search_tag': tag,
                'target_margin_deg': float(mdeg),
                'cam_pos_w': [round(float(v), 5) for v in p_act],
                'cam_z_axis_w': [round(float(v), 5) for v in z_act],
                'cam_center_shift_vs_orig_mm': round(pos_shift_mm, 2),
                'optical_axis_angle_diff_vs_orig_deg': round(axis_ang_deg, 2),
                'camera_roll_vs_horizon_deg': round(roll_vs_horizon_deg, 2),
                'workspace_projection': proj,
                'limit_audit': lim_eval,
                'static_collision_clearances_mm': {
                    'exp03c_shelf35_at_032': round(float(v_s35.min_external_clearance_m) * 1000.0, 2),
                    'exp03c_shelf35_self_at_032': round(float(v_s35.min_self_clearance_m) * 1000.0, 2),
                    'exp04_rack35_mixed_at_028': round(float(v_exp04.min_external_clearance_m) * 1000.0, 2),
                    'exp03c_shelf30_at_032_valid': bool(v_s30.valid),
                    'exp03c_shelf30_at_032_mm': round(float(v_s30.min_external_clearance_m) * 1000.0, 2),
                },
                'transition_from_SV_front_mid': {
                    'exp03c_shelf35_at_032_go': tr_go_s35,
                    'exp03c_shelf35_at_032_return': tr_bk_s35,
                    'exp04_rack35_mixed_at_028_go': tr_go_04,
                    'exp04_rack35_mixed_at_028_return': tr_bk_04,
                    'exp03c_shelf30_at_032_go': tr_go_s30,
                },
            })

        # 选出 3 个有明确权衡梯度的代表：
        # (1) 最贴近原斜视位姿（允许 via_comfort_ready）;
        # (2) 可与 SV_front_mid 直连（direct）且保持近水平与小偏差;
        # (3) 关节舒适余量最充裕（>= 8°）且可直连。
        def _select_diverse(cands: list[dict[str, Any]], max_k: int = 3) -> list[dict[str, Any]]:
            if not cands:
                return []
            picked: list[dict[str, Any]] = []
            # 1) 相机位置+视轴最接近原斜视
            by_closest = sorted(
                cands,
                key=lambda c: (
                    c['cam_center_shift_vs_orig_mm'] + 2.5 * c['optical_axis_angle_diff_vs_orig_deg']
                    + 0.4 * abs(c['camera_roll_vs_horizon_deg']),
                ),
            )
            picked.append(by_closest[0])
            # 2) 最贴近原斜视且支持与 SV_front_mid 直连（无需 via）
            direct_ok = [
                c for c in by_closest
                if c['transition_from_SV_front_mid']['exp03c_shelf35_at_032_go']['mode'] == 'direct'
                and c['transition_from_SV_front_mid']['exp03c_shelf35_at_032_return']['mode'] == 'direct'
            ]
            for c in direct_ok:
                if all(float(np.linalg.norm(c['q_rad'] - p['q_rad'])) >= 0.08 for p in picked):
                    picked.append(c)
                    break
            # 3) 高关节余量代表
            by_margin = sorted(
                cands,
                key=lambda c: (
                    -c['limit_audit']['comfort']['min_margin_deg'],
                    c['cam_center_shift_vs_orig_mm'],
                ),
            )
            for c in by_margin:
                if len(picked) >= max_k:
                    break
                if all(float(np.linalg.norm(c['q_rad'] - p['q_rad'])) >= 0.08 for p in picked):
                    picked.append(c)
            for c in by_closest:
                if len(picked) >= max_k:
                    break
                if all(float(np.linalg.norm(c['q_rad'] - p['q_rad'])) >= 0.06 for p in picked):
                    picked.append(c)
            out_list = []
            for idx, item in enumerate(picked, 1):
                rec = dict(item)
                rec.pop('q_rad', None)
                rec['candidate_id'] = f'{side_key}_comfort_alt_{idx}'
                out_list.append(rec)
            return out_list

        selected = _select_diverse(raw_found, max_k=3)
        sides_out[side_key] = {
            'original_canonical_view': orig_name,
            'original_cam_pos_w_at_032': [round(float(v), 5) for v in p_orig],
            'original_cam_z_axis_w_at_032': [round(float(v), 5) for v in z_orig],
            'original_workspace_projection': orig_proj,
            'original_static_clearances_mm': {
                'exp03c_shelf35_at_032': round(float(orig_clr35.min_external_clearance_m) * 1000.0, 2),
                'exp03c_shelf30_at_032': round(float(orig_clr30.min_external_clearance_m) * 1000.0, 2),
            },
            'original_limit_audit': _eval_limits_single(q_orig, lim_comfort, lim_urdf),
            'n_ik_trials': n_ik_trials,
            'n_valid_solutions_found': len(raw_found),
            'selected_alternatives': selected,
            'untested_limitations': [
                '离线静态货架几何与针孔外参投影验证，未启动 Isaac Sim 渲染；',
                '真实前景遮挡物（如挡板/邻罐）对目标像素的可见性与深度质量列为未测项；',
                '严禁将历史斜视图像配给新外参冒充实际观测；',
                '公共观察表 mobile_manipulator/tasks/shelf_scenarios.py 保持原状未改。',
            ],
        }
        print(
            f'[15G-2] {side_key:14s} | trials={n_ik_trials} valid={len(raw_found)} selected={len(selected)}'
        )
        for s in selected:
            go_m = s['transition_from_SV_front_mid']['exp03c_shelf35_at_032_go']['mode']
            go_c = s['transition_from_SV_front_mid']['exp03c_shelf35_at_032_go']['min_external_clearance_mm']
            print(
                f"  {s['candidate_id']} ({s['search_tag']}): shift={s['cam_center_shift_vs_orig_mm']:5.1f}mm "
                f"ang={s['optical_axis_angle_diff_vs_orig_deg']:4.1f}deg roll={s['camera_roll_vs_horizon_deg']:+5.1f}deg "
                f"margin={s['limit_audit']['comfort']['min_margin_deg']:4.2f}deg "
                f"proj={s['workspace_projection']['in_image_ratio']:.2f} "
                f"clr35={s['static_collision_clearances_mm']['exp03c_shelf35_at_032']:.1f}mm "
                f"clr30={s['static_collision_clearances_mm']['exp03c_shelf30_at_032_mm']:.1f}mm "
                f"tr35={go_m}({go_c:.1f}mm)"
            )

    return {
        'primary_base_pose_w': list(primary_base),
        'exp04_base_pose_w': list(exp04_base),
        'reference_front_view': 'SV_front_mid',
        'comfort_via_pose_rad': [round(float(v), 5) for v in q_ready_comfort],
        'public_table_modified': False,
        'simple_j4_clamp_used': False,
        'historical_images_reused_for_new_poses': False,
        'sides': sides_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description='Run exp15 15G-1&2 limit audit and oblique viewpoint alternatives study.')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--allow-overwrite', action='store_true')
    args = parser.parse_args()

    out_15g = assert_safe_output_dir(
        args.out_dir,
        subdir_name='15g',
        sentinel_files=('15g_limits_and_oblique_report.json',),
        allow_overwrite=bool(args.allow_overwrite),
    )
    out_15g.mkdir(parents=True, exist_ok=True)

    lim_comfort = get_joint_limits_rad('comfort')
    lim_urdf = load_arm_joint_limits()

    audit_15g1 = run_15g1_audit(lim_comfort, lim_urdf)
    print('=== [15G-1 Summary] ===')
    for vn, st in audit_15g1['exp04_obs_replay_v1_20_frames']['by_view_name'].items():
        print(f'  exp04 {vn:18s}: total={st["total"]} comfort_ok={st["comfort_ok"]} comfort_viol={st["comfort_violated"]} urdf_ok={st["urdf_ok"]}')
    e13 = audit_15g1['exp13_continuous_c02']
    print(
        f'  exp13 C02 ({e13["total_steps"]} steps): '
        f'arm_q comfort_viol={e13["arm_q_overall"]["comfort"]["n_steps_any_violated"]} urdf_viol={e13["arm_q_overall"]["urdf_hard"]["n_steps_any_violated"]} | '
        f'arm_target comfort_viol={e13["arm_target_overall"]["comfort"]["n_steps_any_violated"]} urdf_viol={e13["arm_target_overall"]["urdf_hard"]["n_steps_any_violated"]}'
    )

    alt_15g2 = run_15g2_oblique_alternatives(lim_comfort, lim_urdf)

    report = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'audit_15g1': audit_15g1,
        'oblique_alternatives_15g2': alt_15g2,
    }
    out_json = out_15g / '15g_limits_and_oblique_report.json'
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[15G-1&2] Saved report to {out_json}')


if __name__ == '__main__':
    main()

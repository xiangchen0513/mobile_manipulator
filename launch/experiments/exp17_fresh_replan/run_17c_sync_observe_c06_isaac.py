"""exp17 / 17C C06 单幕无头纯观察同步采集前置核验与入口脚本（零抓取、零换位、零 snap）。

严格遵守任务书 17C-2 与 17C-3 硬性前置门控：
1. 在导入 Isaac / 启动仿真前，先执行纯 CPU 前置核验 `run_17c_sim_precheck()`：
   - 核对宿主机型号、显存、无残留 Isaac 进程及 AGENTS.md 设备参数（笔记本 RTX 2060 -> `--device cpu --render-gpu 0`）；
   - 预核验 C06 场景 (`exp04_rack35_mixed`, `base=(0.28, 0.0, 0.0)`) 下 `SV_front_mid`、15G 舒适斜视备选
     与 `SV_front_mid <-> comfort_via <-> oblique` 全程关节舒适限位及静态/自碰撞 OBB 净空；
   - 审计冻结初态 `ARM_CONTROL_CFG.initial_joint_pos` (`q_home`) 及现有 `SimulationRuntime.__init__` / `reset` /
     `apply_configured_arm_initial_state` 公共接口，确认是否能**在不修改冻结配置/运行时、不调用 `snap_arm_q` 瞬移、
     且不从超舒适限位 `q_home` 强行展开**的前提下建立合法初态；
2. 若前置条件未全部满足，本脚本立即停止仿真分支并写出完整阻塞证据 JSON，绝不启动 Isaac Sim，
   也绝不绕过门控或把历史图像配上新外参冒充新观测。
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import json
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
from mobile_manipulator.scene.scene_cfg import get_scene_cfg
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    build_static_fixture_shapes,
)
from mobile_manipulator.tasks.shelf_scenarios import SHELF_VIEWPOINTS_Q_RAD

HIST_15G_OBLIQUE_JSON = (
    ROOT / 'generated/experiments/exp15_rgbd_mapping/20261224_094200_exp15ghi_view_gate_interp/15g/15g_limits_and_oblique_report.json'
)
C06_BASE_POSE_W = (0.28, 0.0, 0.0)
C06_SCENE_NAME = 'exp04_rack35_mixed'


def _audit_q_limits(q_rad: np.ndarray, *, tol_rad: float = 1e-4) -> dict[str, Any]:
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
        'q_deg': [round(float(v), 3) for v in np.rad2deg(q)],
        'min_comfort_margin_deg': round(float(np.rad2deg(np.min(c_marg))), 3),
        'max_comfort_violation_deg': round(float(np.rad2deg(np.max(c_viol))), 3),
        'violated_comfort_joints': violated,
    }


def _audit_frozen_runtime_initial_state_interface() -> dict[str, Any]:
    """用 AST 静态审计 `sim/runtime.py` 与 `control/arm_state.py`，确认能否无 snap/无改冻结配置建立合法初态。"""
    rt_path = ROOT / 'mobile_manipulator/sim/runtime.py'
    as_path = ROOT / 'mobile_manipulator/control/arm_state.py'
    rt_tree = ast.parse(rt_path.read_text(encoding='utf-8'))
    as_tree = ast.parse(as_path.read_text(encoding='utf-8'))

    runtime_options_fields: list[str] = []
    reset_args: list[str] = []
    init_args: list[str] = []
    has_snap_arm_q = False

    for node in rt_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == 'RuntimeOptions':
            for item in node.body:
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    runtime_options_fields.append(item.target.id)
        if isinstance(node, ast.ClassDef) and node.name == 'SimulationRuntime':
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    if item.name == '__init__':
                        init_args = [a.arg for a in item.args.args + item.args.kwonlyargs]
                    elif item.name == 'reset':
                        reset_args = [a.arg for a in item.args.args + item.args.kwonlyargs]
                    elif item.name == 'snap_arm_q':
                        has_snap_arm_q = True

    arm_state_checks_default_buffer = 'default_joint_pos' in as_path.read_text(encoding='utf-8')
    arm_init_param_tokens = ('initial_arm_q', 'arm_init_q', 'initial_joint_pos', 'arm_q')
    runtime_supports_custom_legal_arm_init = any(
        any(tok in arg for tok in arm_init_param_tokens)
        for arg in (*runtime_options_fields, *init_args, *reset_args)
    )
    q_home_audit = _audit_q_limits(np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64))

    return {
        'runtime_file': str(rt_path.relative_to(ROOT)),
        'arm_state_file': str(as_path.relative_to(ROOT)),
        'arm_yaml_initial_joint_pos_audit': q_home_audit,
        'runtime_options_fields': runtime_options_fields,
        'simulation_runtime_init_args': init_args,
        'simulation_runtime_reset_args': reset_args,
        'runtime_has_snap_arm_q_teleport': has_snap_arm_q,
        'arm_state_verifies_against_default_joint_pos': arm_state_checks_default_buffer,
        'runtime_supports_custom_legal_arm_init_without_snap_or_frozen_edit': bool(runtime_supports_custom_legal_arm_init),
        'can_establish_legal_comfort_initial_state_under_17c2_rules': bool(
            q_home_audit['within_comfort_limits'] or runtime_supports_custom_legal_arm_init
        ),
    }


def _check_host_gpu_and_processes() -> dict[str, Any]:
    gpu_info = 'unavailable'
    try:
        res = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.free,memory.used', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            gpu_info = res.stdout.strip()
    except Exception as exc:
        gpu_info = f'error:{exc}'

    isaac_procs: list[str] = []
    try:
        res_p = subprocess.run(['pgrep', '-af', 'isaac-sim|omni\\.isaac|kit\\.exe|capture_and_verify'], capture_output=True, text=True, timeout=5, check=False)
        if res_p.returncode == 0 and res_p.stdout.strip():
            isaac_procs = [ln for ln in res_p.stdout.strip().splitlines() if 'pgrep' not in ln]
    except Exception:
        pass

    is_laptop_2060 = 'RTX 2060' in gpu_info
    return {
        'gpu_query': gpu_info,
        'is_laptop_rtx2060_6gb': is_laptop_2060,
        'required_agents_md_device_args': '--headless --device cpu --render-gpu 0 --rendering_mode performance' if is_laptop_2060 else 'verify_host_gpu_first',
        'running_isaac_processes': isaac_procs,
        'no_other_isaac_running': len(isaac_procs) == 0,
    }


def _preverify_c06_observation_poses_and_transitions() -> dict[str, Any]:
    """用已知静态货架几何预核验 SV_front_mid、15G 舒适斜视备选及两两过渡的限位与碰撞净空。"""
    sc_cfg = get_scene_cfg(C06_SCENE_NAME)
    static_shapes = build_static_fixture_shapes(sc_cfg)
    validator = UsdCollisionValidator.from_observed_scene(static_shapes, [])

    q_front = np.asarray(SHELF_VIEWPOINTS_Q_RAD['SV_front_mid'], dtype=np.float64)
    q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)

    poses: dict[str, np.ndarray] = {'SV_front_mid': q_front}
    q_via = None
    if HIST_15G_OBLIQUE_JSON.is_file():
        d15g = json.loads(HIST_15G_OBLIQUE_JSON.read_text(encoding='utf-8'))
        alt = d15g['oblique_alternatives_15g2']
        q_via = np.asarray(alt['comfort_via_pose_rad'], dtype=np.float64)
        poses['comfort_via'] = q_via
        for side in ('left_oblique', 'right_oblique'):
            sels = alt['sides'][side]['selected_alternatives']
            if sels:
                poses[f'15g_{side}_top0'] = np.asarray(sels[0]['limit_audit']['q_rad'], dtype=np.float64)

    pose_audits: dict[str, Any] = {}
    for name, q in poses.items():
        lim = _audit_q_limits(q)
        col = validator.check_path(
            q, q, C06_BASE_POSE_W, {}, stage=f'17c_pose_{name}',
            external_clearance_m=0.005, self_clearance_m=0.003,
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        )
        pose_audits[name] = {
            'limit_audit': lim,
            'static_and_self_valid': bool(col.valid),
            'min_external_clearance_mm': round(float(col.min_external_clearance_m) * 1000.0, 2),
            'min_self_clearance_mm': round(float(col.min_self_clearance_m) * 1000.0, 2),
            'closest_external_pair': list(col.closest_external_pair) if col.closest_external_pair else None,
        }

    # 检查合法观察序列段（SV_front_mid -> comfort_via -> 15g_oblique -> comfort_via -> SV_front_mid）
    transitions: dict[str, Any] = {}
    pairs_to_check = []
    if 'comfort_via' in poses:
        pairs_to_check.append(('SV_front_mid', 'comfort_via'))
        for ob_name in ('15g_left_oblique_top0', '15g_right_oblique_top0'):
            if ob_name in poses:
                pairs_to_check.append(('comfort_via', ob_name))
                pairs_to_check.append((ob_name, 'comfort_via'))
        pairs_to_check.append(('comfort_via', 'SV_front_mid'))
    # 也记录 q_home -> SV_front_mid（展示为何从 q_home 展开违反舒适限位！）
    for a_name, b_name in pairs_to_check:
        qa, qb = poses[a_name], poses[b_name]
        lim_ok = True
        min_marg = float('inf')
        for alpha in np.linspace(0.0, 1.0, 41):
            la = _audit_q_limits((1.0 - alpha) * qa + alpha * qb)
            min_marg = min(min_marg, la['min_comfort_margin_deg'])
            if not la['within_comfort_limits']:
                lim_ok = False
        col = validator.check_path(
            qa, qb, C06_BASE_POSE_W, {}, stage=f'17c_trans_{a_name}_to_{b_name}',
            external_clearance_m=0.005, self_clearance_m=0.003,
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        )
        transitions[f'{a_name}__to__{b_name}'] = {
            'all_samples_within_comfort_limits': bool(lim_ok),
            'min_comfort_margin_deg': round(min_marg, 3),
            'static_and_self_valid': bool(col.valid),
            'min_external_clearance_mm': round(float(col.min_external_clearance_m) * 1000.0, 2),
            'min_self_clearance_mm': round(float(col.min_self_clearance_m) * 1000.0, 2),
        }

    # 显式检查冻结 q_home -> SV_front_mid（反例记录）
    q_home_lim = _audit_q_limits(q_home)
    return {
        'scene_name': C06_SCENE_NAME,
        'base_pose_w': list(C06_BASE_POSE_W),
        'n_static_fixture_shapes': len(static_shapes),
        'poses': pose_audits,
        'legal_observation_transitions': transitions,
        'frozen_q_home_to_front_mid_blocked_reason': (
            f"q_home violates comfort limits at J2 ({q_home_lim['q_deg'][1]}deg < -75deg) "
            f"and J3 ({q_home_lim['q_deg'][2]}deg > -15deg); unfolding from q_home is forbidden by 17C-2."
            if not q_home_lim['within_comfort_limits'] else None
        ),
    }


def run_17c_sim_precheck(out_dir: Path | None = None) -> dict[str, Any]:
    """执行 17C-2 无头纯观察仿真全量前置核验，返回机器可验证的放行/阻塞结论。"""
    host = _check_host_gpu_and_processes()
    iface = _audit_frozen_runtime_initial_state_interface()
    obs_plan = _preverify_c06_observation_poses_and_transitions()

    blockers: list[str] = []
    if not host['no_other_isaac_running']:
        blockers.append(f"existing_isaac_process_detected:{host['running_isaac_processes']}")
    if not iface['can_establish_legal_comfort_initial_state_under_17c2_rules']:
        blockers.append(
            'BLOCKED_INITIAL_STATE_INTERFACE_CANNOT_ESTABLISH_LEGAL_COMFORT_START_WITHOUT_SNAP_OR_FROZEN_EDIT: '
            'ARM_CONTROL_CFG.initial_joint_pos (q_home) violates comfort limits (J2=-94.0deg, J3=-2.6deg), '
            'and frozen SimulationRuntime.__init__/reset() + apply_configured_arm_initial_state() expose no '
            'parameter to establish a legal comfort-limit initial arm state without modifying frozen config/runtime, '
            'calling forbidden snap_arm_q(), or unfolding from the violating q_home.'
        )

    all_legal_obs_valid = all(
        v['limit_audit']['within_comfort_limits'] and v['static_and_self_valid']
        for v in obs_plan['poses'].values()
    ) and all(
        v['all_samples_within_comfort_limits'] and v['static_and_self_valid']
        for v in obs_plan['legal_observation_transitions'].values()
    )
    if not all_legal_obs_valid:
        blockers.append('legal_observation_poses_or_transitions_failed_preverification')

    precheck_passed = len(blockers) == 0
    report = {
        'schema': 'exp17c_sim_precheck_v1',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'sim_precondition_passed': bool(precheck_passed),
        'isaac_launched': False,
        'eligible_for_physical_submission': False,
        'legal_observation_poses_and_transitions_ready': bool(all_legal_obs_valid),
        'blockers': blockers,
        'host_and_process_check': host,
        'frozen_initial_state_interface_audit': iface,
        'c06_observation_preverification': obs_plan,
        'minimal_next_authorization_needed': (
            'Add an explicit, audited optional initial_arm_q parameter to SimulationRuntime.reset() '
            '(or authorize a comfort-safe initial pose preset for observation experiments) so a legal '
            'comfort-limit start (e.g. SV_front_mid or comfort_via) can be established cleanly at scene reset '
            'without snap_arm_q teleport or unfolding from out-of-comfort-limit q_home.'
            if not precheck_passed else None
        ),
    }
    if out_dir is not None:
        out_p = Path(out_dir).resolve() / '17c/17c_sim_precheck_and_status.json'
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description='exp17 17C C06 headless pure-observation sync capture (precheck gated).')
    parser.add_argument('--out-dir', type=str, required=True)
    parser.add_argument('--precheck-only', action='store_true')
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    rep = run_17c_sim_precheck(out_dir=out_dir)
    print(
        f"[17C-Precheck] passed={rep['sim_precondition_passed']} "
        f"| legal_obs_ready={rep['legal_observation_poses_and_transitions_ready']} "
        f"| blockers={len(rep['blockers'])}",
        flush=True,
    )
    for b in rep['blockers']:
        print(f'  [BLOCKED] {b}', flush=True)

    if args.precheck_only or (not rep['sim_precondition_passed']):
        print('[17C] Preconditions not met (or --precheck-only set): stopping Isaac simulation branch cleanly without launching Isaac Sim.', flush=True)
        return

    # 仅在未来授权建立合法初态接口后才会到达此处（禁止 snap、禁止从超限 q_home 展开、禁止抓取/换位）
    raise RuntimeError(
        'Unexpected fallthrough: legal non-snap initial-state hook in SimulationRuntime.reset() '
        'must be wired explicitly before launching Isaac Sim.'
    )


if __name__ == '__main__':
    main()

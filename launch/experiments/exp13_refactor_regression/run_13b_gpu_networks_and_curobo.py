"""exp13 任务 13B（GPU 独立环境部分）：EdgeGraspNet-std / GraspGen-X Diffusion 全字段配对与双规划器同输入对照。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP11_DIR = ROOT / 'launch/experiments/exp11_module_check'
for _p in (ROOT, EXP11_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from equivalence_checks import assert_proposals_equivalent
from launch.experiments.exp13_refactor_regression.run_13b_cpu_combos_and_isolation import (
    inspect_planner_trajectory_metrics,
)
from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.contracts.online_geometry import EstimatedObjectSpec
from mobile_manipulator.modules.pipeline import run_configured_pipeline
from mobile_manipulator.perception.online_replay import (
    build_fusion_and_obs_from_replay,
    load_online_observation_case,
)
from mobile_manipulator.planning.grasp_planners import create_grasp_planner

BASELINE_DIR = ROOT / 'generated/experiments/exp11_module_check/20261222_pre_refactor_baseline'
CONFIG_DIR = ROOT / 'launch/experiments/exp11_module_check/configs'
OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'


def _angle_deg(a, b) -> float:
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))))


def _per_candidate_diffs(old_list: list[dict[str, Any]], new_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for idx, (o, n) in enumerate(zip(old_list, new_list)):
        c_mm = float(np.linalg.norm(np.array(o['grasp_center']) - np.array(n['grasp_center'])) * 1000.0)
        app_deg = _angle_deg(o['approach_dir'], n['approach_dir'])
        cls_deg = _angle_deg(o['closing_dir'], n['closing_dir'])
        w_mm = abs(float(o['predicted_width_m']) - float(n['predicted_width_m'])) * 1000.0
        os_ = o.get('raw_quality_score')
        ns_ = n.get('raw_quality_score')
        s_diff = abs(float(os_) - float(ns_)) if (os_ is not None and ns_ is not None) else None
        rows.append({
            'rank_idx': idx,
            'old_id': o['candidate_id'],
            'new_id': n['candidate_id'],
            'id_match': o['candidate_id'] == n['candidate_id'],
            'center_diff_mm': round(c_mm, 5),
            'approach_diff_deg': round(app_deg, 5),
            'closing_diff_deg': round(cls_deg, 5),
            'width_diff_mm': round(w_mm, 5),
            'score_diff': (round(s_diff, 6) if s_diff is not None else None),
            'old_center': [round(float(x), 6) for x in o['grasp_center']],
            'new_center': [round(float(x), 6) for x in n['grasp_center']],
            'old_width_m': round(float(o['predicted_width_m']), 6),
            'new_width_m': round(float(n['predicted_width_m']), 6),
            'old_score': os_,
            'new_score': ns_,
        })
    return rows


def run_edgegrasp(out_path: Path) -> None:
    import torch

    old = json.loads((BASELINE_DIR / 'edgegrasp_std_live_baseline.json').read_text(encoding='utf-8'))
    res = run_configured_pipeline(
        CONFIG_DIR / 'grasp_offcenter.yaml',
        overrides=[
            'case_id=C08_shelf_mug_handle_back',
            'reachability.prior=none',
            'evaluate_four_stages=false',
            'include_proposals=true',
            'grasp_generation.method=edgegrasp_std',
            'grasp_generation.params.device=cuda',
            'grasp_generation.params.seed=42',
            'grasp_generation.params.max_return_grasps=50',
        ],
    )
    assert res['source_kind'] == 'live_online', f"Expected live_online, got {res['source_kind']}"
    ev = assert_proposals_equivalent(
        old['proposals'], res['proposals'], profile='gpu_fp32_network', label='edgegrasp_std_live_exp13'
    )
    payload = {
        'method': 'edgegrasp_std',
        'source_kind': res['source_kind'],
        'python': sys.executable,
        'torch_version': torch.__version__,
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'seed': 42,
        'uncontrollable_nondeterminism_note_zh': 'PyTorch CUDA PointNet++/scatter 原子归约在 FP32 GPU 上存在微弱浮点顺序非确定性，已按 gpu_fp32_network 严格容差检验。',
        'actual_backend': res['actual_backends']['grasp_generation'],
        'provenance': res['provenance'],
        'tolerance_profile': ev['tolerance_profile'],
        'comparison_summary': ev['comparison'],
        'passed': True,
        'per_candidate_diffs': _per_candidate_diffs(old['proposals'], res['proposals']),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13B-EdgeGrasp] PASSED (n={len(res["proposals"])}, summary={ev["comparison"]}) -> {out_path}')


def run_graspgenx(out_path: Path) -> None:
    import torch

    old = json.loads((BASELINE_DIR / 'graspgenx_diff_live_baseline.json').read_text(encoding='utf-8'))
    res = run_configured_pipeline(
        CONFIG_DIR / 'grasp_offcenter.yaml',
        overrides=[
            'case_id=C02_shelf_simple_box',
            'reachability.prior=none',
            'evaluate_four_stages=false',
            'include_proposals=true',
            'grasp_generation.method=graspgenx_diff',
            'grasp_generation.params.num_grasps=64',
            'grasp_generation.params.seed=42',
        ],
    )
    assert res['source_kind'] == 'live_online', f"Expected live_online, got {res['source_kind']}"
    ev = assert_proposals_equivalent(
        old['proposals'], res['proposals'], profile='gpu_fp32_diffusion', label='graspgenx_diff_live_exp13'
    )
    payload = {
        'method': 'graspgenx_diff',
        'source_kind': res['source_kind'],
        'python': sys.executable,
        'torch_version': torch.__version__,
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        'seed': 42,
        'uncontrollable_nondeterminism_note_zh': 'GraspGen-X Diffusion 多步去噪在 CUDA FP32 存在轻微核执行数值差异，已固定 seed=42 并按 gpu_fp32_diffusion 严格全字段容差核验。',
        'actual_backend': res['actual_backends']['grasp_generation'],
        'provenance': res['provenance'],
        'tolerance_profile': ev['tolerance_profile'],
        'comparison_summary': ev['comparison'],
        'passed': True,
        'per_candidate_diffs': _per_candidate_diffs(old['proposals'], res['proposals']),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13B-GraspGenX] PASSED (n={len(res["proposals"])}, summary={ev["comparison"]}) -> {out_path}')


def run_curobo_planner_compare(out_path: Path) -> None:
    """同一明确抓姿、起点、开口与在线环境下，分别运行 self_grasp_planner_6d 与 curobo_grasp_planner，逐段核查连续性、限位、OBB 与 FK 一致性。"""
    rows = json.loads((BASELINE_DIR / 'fixed_plan_cases_baseline.json').read_text(encoding='utf-8'))
    cases_out: dict[str, Any] = {}

    for fc in rows:
        case = load_online_observation_case(OBS_REPLAY_DIR / fc['case_id'], max_views=2, strict_view_count=True)
        built = build_fusion_and_obs_from_replay(case)
        gd = fc['grasp']
        grasp = GraspPose6D(**{
            k: (tuple(float(x) for x in v) if isinstance(v, list) else v)
            for k, v in gd.items()
        })
        ts = fc.get('target_object_spec')
        t_spec = EstimatedObjectSpec(name=ts['name'], shape=ts['shape'], size=tuple(float(x) for x in ts['size'])) if ts else None
        T_t = np.asarray(fc['target_world_pose'], dtype=np.float64) if fc.get('target_world_pose') is not None else None
        q_start = np.asarray(fc['q_start_canon'], dtype=np.float64)
        base_pose = tuple(float(v) for v in fc['base_pose_w'])
        flips = tuple(bool(x) for x in fc['allowed_flips'])

        per_planner = {}
        for pmethod, pkwargs in (
            ('self_grasp_planner_6d', dict(table_height_m=float(fc['floor_z_m']))),
            (
                'curobo_grasp_planner',
                dict(
                    table_height_m=float(fc['floor_z_m']),
                    limit_mode='comfort',
                    collision_sphere_buffer=0.002,
                    warmup_iterations=2,
                ),
            ),
        ):
            planner = create_grasp_planner(pmethod, **pkwargs)
            try:
                res = planner.plan_grasp(
                    q_start,
                    grasp,
                    base_pose,
                    validator=built['online_validator'],
                    scene_body_poses={},
                    target_object_spec=t_spec,
                    target_world_pose=T_t,
                    allowed_flips=flips,
                    held_object_proxy_source=str(fc['held_object_proxy_source']),
                    require_held_object_check=True,
                    check_closing_sweep=True,
                )
                per_planner[pmethod] = inspect_planner_trajectory_metrics(
                    plan_result=res, grasp=grasp, base_pose_w=base_pose, q_start=q_start
                )
            finally:
                planner.close()

        cases_out[fc['tag']] = {
            'case_id': fc['case_id'],
            'candidate_id': fc['candidate_id'],
            'expected_pass_or_reject': 'pass' if fc['self_plan']['valid'] else 'reject',
            'planners': per_planner,
            'note_zh': '两规划器接收完全相同的显式抓姿、起点、开口与在线碰撞验证器；可行解轨迹允许不同，但均须通过限位、段间连续性、FK 一致性与独立 4 阶段 OBB 审计。',
        }

    payload = {
        'python': sys.executable,
        'cases': cases_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'[13B-TwoPlanners] COMPLETED ({len(cases_out)} cases) -> {out_path}')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['edgegrasp', 'graspgenx', 'curobo_planner_compare'])
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    if args.mode == 'edgegrasp':
        run_edgegrasp(args.out)
    elif args.mode == 'graspgenx':
        run_graspgenx(args.out)
    elif args.mode == 'curobo_planner_compare':
        run_curobo_planner_compare(args.out)


if __name__ == '__main__':
    main()

"""Stage 0: 在未修改 mobile_manipulator 源码前，用旧入口采集小样本行为与接口基准。

运行示例（在仓库根目录）：
  python3 -B launch/experiments/exp11_module_check/capture_baseline.py --mode cpu --out-dir generated/experiments/exp11_module_check/20261222_pre_refactor_baseline
  PYTHONPATH=$PWD/third_party/curobo:$PWD $HOME/miniconda3/envs/env_curobo/bin/python -B launch/experiments/exp11_module_check/capture_baseline.py --mode curobo --out-dir generated/experiments/exp11_module_check/20261222_pre_refactor_baseline
  $HOME/miniconda3/envs/env_edgegrasp/bin/python -B launch/experiments/exp11_module_check/capture_baseline.py --mode edgegrasp --out-dir generated/experiments/exp11_module_check/20261222_pre_refactor_baseline
  $HOME/miniconda3/envs/env_graspgenx/bin/python -B launch/experiments/exp11_module_check/capture_baseline.py --mode graspgenx --out-dir generated/experiments/exp11_module_check/20261222_pre_refactor_baseline
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OBS_REPLAY_DIR = ROOT / 'generated/experiments/exp04_batch1_diag/obs_replay_v1'
EDGEGRASP_CACHE = ROOT / 'generated/experiments/exp06_batch3/edgegrasp/edgegrasp_std_raw_proposals.json'
GRASPGENX_CACHE = ROOT / 'generated/experiments/exp06_batch3/graspgenx/graspgenx_moe_raw_proposals.json'
RM4D_PATH = ROOT / 'generated/experiments/exp02_rm4d_comfort_map/latest_xarm6_comfort_rm4d.npz'
LITE_UNET_CKPT = ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints/best_lite_unet.pt'


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _to_jsonable(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, '__dataclass_fields__'):
        return _to_jsonable(asdict(obj))
    return str(obj)


def _dump_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(payload), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def _ast_hash_function(file_path: Path, func_name: str) -> str:
    tree = ast.parse(file_path.read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == func_name:
            return hashlib.sha256(ast.dump(node, include_attributes=False).encode('utf-8')).hexdigest()
    raise KeyError(f'Function {func_name} not found in {file_path}')


def _capture_old_api_snapshot(out_dir: Path) -> dict[str, Any]:
    """锁定重构前的旧导入符号、签名、AST 指纹、BatchIK.solve 行标记和受影响静态文件 SHA256。"""
    modules_to_inspect = [
        'mobile_manipulator.tasks.grasp_executor_6dof',
        'mobile_manipulator.planning.curobo_xarm6_model',
        'mobile_manipulator.planning.curobo_batch_ik',
        'mobile_manipulator.planning.curobo_grasp_planner',
        'mobile_manipulator.perception.grasp_interface',
        'mobile_manipulator.perception.offcenter_grasp_generator',
        'mobile_manipulator.perception.vgn_grasp_generator',
        'mobile_manipulator.perception.edgegrasp_adapter',
        'mobile_manipulator.perception.graspgenx_adapter',
        'mobile_manipulator.perception.grasp_candidate_store',
        'mobile_manipulator.perception.grasp_diagnostics',
        'mobile_manipulator.perception.observation_replay',
        'mobile_manipulator.perception.observed_grasp_candidates',
        'mobile_manipulator.perception.compound_geom_eval',
        'mobile_manipulator.perception.m2b_offline_eval',
        'mobile_manipulator.perception.multiview_fusion',
        'mobile_manipulator.perception.unified_local_env',
        'mobile_manipulator.perception.segmenter',
        'mobile_manipulator.perception.rgbd',
        'mobile_manipulator.kinematics.rm4d',
        'mobile_manipulator.control.arm_kinematics',
    ]

    mod_info: dict[str, Any] = {}
    for mname in modules_to_inspect:
        mod = importlib.import_module(mname)
        pub_names = sorted(k for k in vars(mod).keys() if not k.startswith('__'))
        sigs: dict[str, str] = {}
        for k in pub_names:
            val = getattr(mod, k)
            if inspect.isfunction(val) or inspect.isclass(val):
                try:
                    sigs[k] = str(inspect.signature(val))
                except (TypeError, ValueError):
                    sigs[k] = '<no_signature>'
        mod_info[mname] = dict(
            file=str(Path(mod.__file__).resolve().relative_to(ROOT)),
            symbol_count=len(pub_names),
            symbols=pub_names,
            signatures=sigs,
        )

    exec_path = ROOT / 'mobile_manipulator/tasks/grasp_executor_6dof.py'
    frozen_ast_hashes = {
        fn: _ast_hash_function(exec_path, fn)
        for fn in ('_apply_optional_base_hold', '_move_arm_tracked', 'execute_grasp_6dof')
    }

    # Check BatchIK.solve profile7.py line markers
    from mobile_manipulator.planning.curobo_batch_ik import BatchIK
    src_lines, _ = inspect.getsourcelines(BatchIK.solve)
    profile7_markers = [
        'if self.per_slot:',
        'for slot in range(self.capacity',
        'p=t.as_tensor',
        'result=self.ik.solve_pose',
        'ids=result.debug_info',
        'vals=t.cat',
        'for k,(ix,r,_,_)',
        'times.append',
    ]
    marker_hits = {
        m: [i for i, ln in enumerate(src_lines) if ln.strip().startswith(m)]
        for m in profile7_markers
    }

    pinned_files = [
        'mobile_manipulator/sim/runtime.py',
        'mobile_manipulator/tasks/random_shelf_dev_v01_mixed36.json',
        'mobile_manipulator/tasks/random_shelf_dev_v01_ycb36.json',
        'mobile_manipulator/tasks/random_shelf_dev_v02_single_class_mixed36.json',
        'mobile_manipulator/tasks/random_shelf_dev_v02_single_class_ycb36.json',
    ]
    file_hashes = {rel: _sha256_file(ROOT / rel) for rel in pinned_files}

    snap = dict(
        python=sys.executable,
        python_version=sys.version.split()[0],
        modules=mod_info,
        frozen_executor_ast_hashes=frozen_ast_hashes,
        profile7_batch_ik_markers=marker_hits,
        file_sha256=file_hashes,
    )
    _dump_json(out_dir / 'old_api_snapshot.json', snap)
    return snap


def _serialize_proposal(p) -> dict[str, Any]:
    return dict(
        candidate_id=p.candidate_id,
        source_method=p.source_method,
        grasp_center=[float(x) for x in p.grasp_center],
        approach_dir=[float(x) for x in p.approach_dir],
        closing_dir=[float(x) for x in p.closing_dir],
        predicted_width_m=float(p.predicted_width_m),
        frame_id=p.frame_id,
        units=p.units,
        raw_quality_score=(float(p.raw_quality_score) if p.raw_quality_score is not None else None),
        grasp_depth_m=(float(p.grasp_depth_m) if p.grasp_depth_m is not None else None),
        gripper_convention=p.gripper_convention,
        pregrasp_opening_m=(float(p.pregrasp_opening_m) if p.pregrasp_opening_m is not None else None),
        tcp_offset_z_m=(float(p.tcp_offset_z_m) if p.tcp_offset_z_m is not None else None),
        extract_clear_x_m=(float(p.extract_clear_x_m) if p.extract_clear_x_m is not None else None),
        metadata=_to_jsonable(p.metadata),
    )


def _serialize_validation(v) -> dict[str, Any] | None:
    if v is None:
        return None
    return dict(
        valid=bool(v.valid),
        min_external_clearance_m=float(v.min_external_clearance_m),
        min_self_clearance_m=float(v.min_self_clearance_m),
        closest_external_pair=list(v.closest_external_pair) if v.closest_external_pair else None,
        closest_self_pair=list(v.closest_self_pair) if v.closest_self_pair else None,
        samples_checked=int(v.samples_checked),
        stage=str(v.stage),
        reason=str(v.reason),
    )


def _serialize_trajectory_plan(plan) -> dict[str, Any]:
    return dict(
        valid=bool(plan.valid),
        reason=str(plan.reason),
        q_transit=list(plan.q_transit) if plan.q_transit is not None else None,
        q_pregrasp=list(plan.q_pregrasp) if plan.q_pregrasp is not None else None,
        q_grasp=list(plan.q_grasp) if plan.q_grasp is not None else None,
        q_lift=list(plan.q_lift) if plan.q_lift is not None else None,
        q_micro_lift=list(plan.q_micro_lift) if plan.q_micro_lift is not None else None,
        q_extract_waypoints=[list(wp) for wp in plan.q_extract_waypoints],
        flipped_180=bool(plan.flipped_180),
        tcp_pos_err_m=float(plan.tcp_pos_err_m),
        tcp_rot_err_deg=float(plan.tcp_rot_err_deg),
        min_joint_margin_deg=float(plan.min_joint_margin_deg),
        sigma_min_6d=float(plan.sigma_min_6d),
        retract_mode=str(plan.retract_mode),
        held_object_checked=bool(plan.held_object_checked),
        held_object_proxy_source=str(plan.held_object_proxy_source),
        pregrasp_validation=_serialize_validation(plan.pregrasp_validation),
        approach_validation=_serialize_validation(plan.approach_validation),
        closing_validation=_serialize_validation(plan.closing_validation),
        extract_validation=_serialize_validation(plan.extract_validation),
    )


def _load_cached_edgegrasp_proposals(case_id: str, n_views: int):
    from mobile_manipulator.perception.grasp_interface import GraspCandidateProposal
    rows = json.loads(EDGEGRASP_CACHE.read_text(encoding='utf-8'))
    entry = [r for r in rows if r['case_id'] == case_id and int(r['n_views']) == int(n_views)][0]
    props = []
    for p in entry['proposals']:
        props.append(GraspCandidateProposal(
            candidate_id=str(p['candidate_id']),
            source_method=str(entry['method']),
            grasp_center=tuple(float(v) for v in p['edge_pose_origin_w']),
            approach_dir=tuple(float(v) for v in p['edge_approach_dir_w']),
            closing_dir=tuple(float(v) for v in p['edge_closing_dir_w']),
            predicted_width_m=float(p['predicted_width_m']),
            frame_id='world',
            units='m',
            raw_quality_score=float(p['raw_score']),
            gripper_convention='edgegrasp_panda',
            metadata=dict(raw_rank=int(p['raw_rank']), raw_logit=float(p['raw_logit']), source_kind='cached_readonly_replay'),
        ))
    return props, entry


def _extract_validator_world_boxes(validator) -> list[dict[str, Any]]:
    from mobile_manipulator.scene.collision_geometry import world_box
    out = []
    for sh in validator.scene_shapes:
        if 'local_min' not in sh:
            continue
        c, R, h = world_box(sh, {})
        out.append(dict(
            name=str(sh.get('path', '')),
            p=[float(x) for x in c],
            R=[[float(v) for v in row] for row in R],
            size=[float(2.0 * x) for x in h],
        ))
    return out


def _run_phase_contact_auditor_baseline() -> dict[str, Any]:
    """用固定模拟事件流验证原 PhaseContactAuditor 的阶段分类、去重、序列推进和计数。"""
    from launch.experiments.exp04_batch1_diag.capture_and_verify_batch1_isaac import PhaseContactAuditor

    class FakeObserver:
        def __init__(self):
            self.support_colliders = {'/World/Robot/wheel_fl/col'}
            self.event_sequence = 0
            self.recent_events = []
            self.active = {}

    class FakeRuntime:
        def __init__(self):
            self.collision_observer = FakeObserver()

    rt = FakeRuntime()
    aud = PhaseContactAuditor(rt, '/World/Scene/Obj_box')

    stream = [
        ('transit', 1, [('/World/Robot/xarm_link1/col', '/World/Robot/xarm_link2/col')], {}),
        ('transit', 2, [('/World/Robot/wheel_fl/col', '/World/Ground/Plane')], {}),
        ('transit', 3, [('/World/Robot/xarm_left_finger/col', '/World/Scene/Obj_box/mesh')], {}),
        ('approach', 4, [('/World/Robot/xarm_right_finger/col', '/World/Scene/Obj_box/mesh')],
         {('/World/Robot/xarm_right_finger/col', '/World/Scene/Obj_box/mesh'): True}),
        ('approach', 5, [('/World/Robot/xarm_link6/col', '/World/Scene/Obj_box/mesh')], {}),
        ('close', 6, [('/World/Robot/xarm_left_finger/col', '/World/Scene/Obj_box/mesh')], {}),
        ('close', 7, [('/World/Robot/xarm_left_finger/col', '/World/Scene/Obs_barrier/mesh')], {}),
        ('micro_lift', 8, [('/World/Scene/Obj_box/mesh', '/World/Scene/Shelf/Floor/mesh')], {}),
        ('extract', 9, [('/World/Scene/Obj_box/mesh', '/World/Scene/Shelf/Floor/mesh')], {}),
        ('extract', 10, [('/World/Scene/Obj_box/mesh', '/World/Scene/Obs_barrier/mesh')], {}),
        ('extract', 11, [('/World/Scene/Obj_box/mesh', '/World/Scene/Shelf/Ceiling/mesh')], {}),
        ('extract', 12, [('/World/Robot/xarm_link5/col', '/World/Scene/Shelf/Ceiling/mesh')], {}),
        ('hold', 13, [('/World/Scene/Shelf/Floor/mesh', '/World/Scene/Shelf/Post_FL/mesh')], {}),
        # Duplicate sequence <= last_seq must not re-count event, but active still counts
        ('hold', 13, [('/World/Robot/xarm_link6/col', '/World/Scene/Obj_box/mesh')],
         {('/World/Robot/xarm_left_finger/col', '/World/Scene/Obj_box/mesh'): True}),
    ]
    for phase, seq, ev_pairs, act in stream:
        aud.set_phase(phase)
        rt.collision_observer.event_sequence = seq
        rt.collision_observer.recent_events = [{'sequence': seq, 'pair': list(p)} for p in ev_pairs]
        rt.collision_observer.active = dict(act)
        aud.poll()

    return dict(
        counts=dict(aud.counts),
        summary=aud.summary(),
        last_seq=int(aud.last_seq),
    )


def run_cpu_baseline(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print('[Stage0-CPU] Capturing old API snapshot & AST hashes...')
    _capture_old_api_snapshot(out_dir)

    from mobile_manipulator.kinematics.rm4d import ComfortRM4D
    from mobile_manipulator.perception.compound_geom_eval import (
        evaluate_candidate_compound_geom,
        load_exact_object_geometry,
    )
    from mobile_manipulator.perception.grasp_candidate_store import (
        BasePoseEvaluationRecord,
        GraspCandidateIntrinsicRecord,
        GraspCandidateStore,
        make_base_pose_key,
    )
    from mobile_manipulator.perception.grasp_diagnostics import (
        compute_offline_gt_grasp_diagnostics,
        compute_online_grasp_diagnostics,
    )
    from mobile_manipulator.perception.grasp_interface import (
        GripperFrameAdapter,
        evaluate_proposals_four_stages,
    )
    from mobile_manipulator.perception.observation_replay import (
        build_fusion_and_obs_from_replay,
        load_offline_gt_case,
        load_online_observation_case,
    )
    from mobile_manipulator.perception.offcenter_grasp_generator import make_grasp_generator
    from mobile_manipulator.perception.segmenter import DegradedSegmenter, OracleSegmenter
    from mobile_manipulator.perception.unified_local_env import UnifiedLocalEnvironment
    from mobile_manipulator.scene.collision_geometry import pose_matrix
    from mobile_manipulator.scene.scene_cfg import get_scene_cfg
    from mobile_manipulator.tasks.grasp_executor_6dof import FastConstrainedIK, GraspPlanner6D

    rm4d = ComfortRM4D.load(RM4D_PATH)
    c02_case = load_online_observation_case(OBS_REPLAY_DIR / 'C02_shelf_simple_box', max_views=2)
    c10_case = load_online_observation_case(OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor', max_views=2)
    c08_case = load_online_observation_case(OBS_REPLAY_DIR / 'C08_shelf_mug_handle_back', max_views=2)

    # 1. Segmentation baseline on C02 view 0
    print('[Stage0-CPU] Capturing segmentation baseline (Oracle + Degraded seed=101)...')
    v0 = c02_case.views[0]
    ctx = dict(oracle_target_mask=v0.target_mask, oracle_obstacle_mask=v0.obstacle_mask, trial_key='C02_v0', seed=101)
    seg_oracle = OracleSegmenter(min_target_pixels=80).predict(rgb=v0.rgb, target_class=c02_case.target_class, depth_m=v0.depth_m, context=ctx)
    seg_deg = DegradedSegmenter(condition_id='N2_moderate', seed=101, min_target_pixels=80).predict(rgb=v0.rgb, target_class=c02_case.target_class, depth_m=v0.depth_m, context=ctx)
    seg_baseline = dict(
        case_id=c02_case.case_id,
        view_name=v0.view_name,
        mask_source=v0.mask_source,
        oracle=dict(
            target_found=bool(seg_oracle.target_found),
            target_confidence=float(seg_oracle.target_confidence),
            target_pixels=int(seg_oracle.target_mask.sum()),
            obstacle_pixels=int(seg_oracle.obstacle_mask.sum()),
            target_mask_sha256=_sha256_array(seg_oracle.target_mask),
            obstacle_mask_sha256=_sha256_array(seg_oracle.obstacle_mask),
        ),
        degraded_N2_seed101=dict(
            target_found=bool(seg_deg.target_found),
            target_confidence=float(seg_deg.target_confidence),
            target_pixels=int(seg_deg.target_mask.sum()),
            obstacle_pixels=int(seg_deg.obstacle_mask.sum()),
            target_mask_sha256=_sha256_array(seg_deg.target_mask),
            obstacle_mask_sha256=_sha256_array(seg_deg.obstacle_mask),
            degradation_diag=seg_deg.segmentation_metadata.get('degradation_diag'),
        ),
    )
    _dump_json(out_dir / 'cpu_segmentation_baseline.json', seg_baseline)

    # 2. Grasp generation & four-stage evaluation baseline
    print('[Stage0-CPU] Capturing grasp generation & four-stage self-planning baseline...')
    c02_built = build_fusion_and_obs_from_replay(c02_case, rm4d=rm4d)
    c10_built = build_fusion_and_obs_from_replay(c10_case, rm4d=rm4d)
    c08_built = build_fusion_and_obs_from_replay(c08_case, rm4d=rm4d)

    adapter = GripperFrameAdapter()
    planner_c02 = GraspPlanner6D(table_height_m=c02_case.floor_z_m)

    grasp_baseline: dict[str, Any] = {}
    for m_name in ('centered_analytical', 'offcenter_analytical', 'offcenter_pos_only'):
        gen = make_grasp_generator(m_name)
        props = gen.generate(c02_built['obs'])
        ev = evaluate_proposals_four_stages(
            props, c02_built['obs'],
            adapter=adapter, planner=planner_c02, validator=c02_built['online_validator'],
            q_plan_start=c02_case.q_start_canon, k_plan_budget=16,
            rm4d=rm4d, rm4d_min_threshold=0.05, use_method_raw_score_order=True,
            enable_online_gripper_target_check=True, require_held_object_check=True, check_closing_sweep=True,
        )
        grasp_baseline[f'C02_2v__{m_name}'] = dict(
            method=m_name,
            n_generated=len(props),
            proposals=[_serialize_proposal(p) for p in props],
            n_stage1_raw=ev.n_stage1_raw_proposals,
            n_stage2_adapted_ok=ev.n_stage2_adapted_ok,
            n_stage2_l1_pass=ev.n_stage2_l1_pass,
            n_stage2_prefilter_pass=ev.n_stage2_prefilter_pass,
            n_stage3_entered_plan=ev.n_stage3_entered_plan,
            n_stage3_plan_feasible=ev.n_stage3_plan_feasible,
            stage2_reject_reasons=ev.stage2_reject_reasons,
            stage3_failure_stages=ev.stage3_failure_stages,
            held_object_checked=ev.held_object_checked,
            held_object_proxy_source=ev.held_object_proxy_source,
            collision_audit_summary=ev.collision_audit_summary,
            feasible_ids=[it.adapted.proposal.candidate_id for it in ev.planned_feasible],
            top_feasible=(
                dict(
                    candidate_id=ev.planned_feasible[0].adapted.proposal.candidate_id,
                    pre_rank=ev.planned_feasible[0].pre_rank,
                    rm4d_score=ev.planned_feasible[0].rm4d_score,
                    palm_gap_mm=ev.planned_feasible[0].palm_gap_mm,
                    grasp=_to_jsonable(ev.planned_feasible[0].adapted.grasp),
                    plan=_serialize_trajectory_plan(ev.planned_feasible[0].plan),
                )
                if ev.planned_feasible else None
            ),
        )

    # C10 offcenter_analytical (known rejected case)
    gen_c10 = make_grasp_generator('offcenter_analytical')
    props_c10 = gen_c10.generate(c10_built['obs'])
    ev_c10 = evaluate_proposals_four_stages(
        props_c10, c10_built['obs'],
        adapter=adapter, planner=planner_c02, validator=c10_built['online_validator'],
        q_plan_start=c10_case.q_start_canon, k_plan_budget=16,
        rm4d=rm4d, rm4d_min_threshold=0.05, use_method_raw_score_order=True,
        enable_online_gripper_target_check=True, require_held_object_check=True, check_closing_sweep=True,
    )
    grasp_baseline['C10_2v__offcenter_analytical'] = dict(
        method='offcenter_analytical',
        n_generated=len(props_c10),
        proposals=[_serialize_proposal(p) for p in props_c10[:20]],
        n_stage1_raw=ev_c10.n_stage1_raw_proposals,
        n_stage2_adapted_ok=ev_c10.n_stage2_adapted_ok,
        n_stage2_l1_pass=ev_c10.n_stage2_l1_pass,
        n_stage2_prefilter_pass=ev_c10.n_stage2_prefilter_pass,
        n_stage3_entered_plan=ev_c10.n_stage3_entered_plan,
        n_stage3_plan_feasible=ev_c10.n_stage3_plan_feasible,
        stage2_reject_reasons=ev_c10.stage2_reject_reasons,
        stage3_failure_stages=ev_c10.stage3_failure_stages,
        held_object_checked=ev_c10.held_object_checked,
        held_object_proxy_source=ev_c10.held_object_proxy_source,
        collision_audit_summary=ev_c10.collision_audit_summary,
        feasible_ids=[it.adapted.proposal.candidate_id for it in ev_c10.planned_feasible],
    )

    # C08 cached edgegrasp_std (known mug network proposals, k=32 so we definitely hit a feasible one!)
    props_c08, c08_cache_entry = _load_cached_edgegrasp_proposals('C08_shelf_mug_handle_back', 2)
    ev_c08 = evaluate_proposals_four_stages(
        props_c08, c08_built['obs'],
        adapter=adapter, planner=planner_c02, validator=c08_built['online_validator'],
        q_plan_start=c08_case.q_start_canon, k_plan_budget=32,
        rm4d=None, rm4d_min_threshold=None, use_method_raw_score_order=True,
        enable_online_gripper_target_check=True, require_held_object_check=True, check_closing_sweep=True,
    )
    grasp_baseline['C08_2v__cached_edgegrasp_std'] = dict(
        method='edgegrasp_std',
        source_kind='cached_readonly_replay',
        cache_file=str(EDGEGRASP_CACHE.relative_to(ROOT)),
        n_generated=len(props_c08),
        n_stage1_raw=ev_c08.n_stage1_raw_proposals,
        n_stage2_adapted_ok=ev_c08.n_stage2_adapted_ok,
        n_stage2_l1_pass=ev_c08.n_stage2_l1_pass,
        n_stage2_prefilter_pass=ev_c08.n_stage2_prefilter_pass,
        n_stage3_entered_plan=ev_c08.n_stage3_entered_plan,
        n_stage3_plan_feasible=ev_c08.n_stage3_plan_feasible,
        stage2_reject_reasons=ev_c08.stage2_reject_reasons,
        stage3_failure_stages=ev_c08.stage3_failure_stages,
        held_object_checked=ev_c08.held_object_checked,
        held_object_proxy_source=ev_c08.held_object_proxy_source,
        feasible_ids=[it.adapted.proposal.candidate_id for it in ev_c08.planned_feasible],
        top_feasible=(
            dict(
                candidate_id=ev_c08.planned_feasible[0].adapted.proposal.candidate_id,
                pre_rank=ev_c08.planned_feasible[0].pre_rank,
                grasp=_to_jsonable(ev_c08.planned_feasible[0].adapted.grasp),
                plan=_serialize_trajectory_plan(ev_c08.planned_feasible[0].plan),
            )
            if ev_c08.planned_feasible else None
        ),
    )
    _dump_json(out_dir / 'cpu_grasp_and_plan_baseline.json', grasp_baseline)

    # 3. Fixed planning test cases (C02 positive, C10 rejected, C08 network positive/first)
    print('[Stage0-CPU] Exporting fixed planner cases and fixed IK endpoint fixture...')
    c02_pos_prop = make_grasp_generator('offcenter_analytical').generate(c02_built['obs'])[0]
    c02_pos_ad = adapter.adapt(c02_pos_prop, c02_built['obs'], planner=planner_c02)
    # Pick C10 first adapted proposal (explicitly rejected candidate in C10!)
    c10_rej_prop = props_c10[0]
    c10_rej_ad = adapter.adapt(c10_rej_prop, c10_built['obs'], planner=planner_c02)
    # Pick C08 first feasible (or first L1-passing) edgegrasp_std proposal
    if ev_c08.planned_feasible:
        c08_net_ad = ev_c08.planned_feasible[0].adapted
    else:
        c08_net_ad = [adapter.adapt(p, c08_built['obs'], planner=planner_c02) for p in props_c08 if adapter.adapt(p, c08_built['obs'], planner=planner_c02).l1_ok][0]

    def _plan_case_bundle(tag: str, case, built, ad):
        est = built['est']
        if est is not None and est.valid:
            t_spec = est.to_estimated_spec('estimated_target')
            T_t = est.world_pose_matrix()
            hsrc = 'est_geometry'
        else:
            from mobile_manipulator.perception.grasp_interface import build_online_held_proxy_from_points
            t_spec, T_t, hmeta = build_online_held_proxy_from_points(built['obs'].target_points_w, floor_z_m=case.floor_z_m)
            hsrc = str(hmeta['source'])
        allowed = tuple(ad.proposal.metadata.get('allowed_flips', (False, True)))
        plan = planner_c02.plan(
            case.q_start_canon, ad.grasp, case.base_pose_w,
            validator=built['online_validator'], scene_body_poses={},
            target_object_spec=t_spec, target_world_pose=T_t,
            early_exit=True, allowed_flips=allowed,
            held_object_proxy_source=hsrc, require_held_object_check=True, check_closing_sweep=True,
        )
        return dict(
            tag=tag,
            case_id=case.case_id,
            candidate_id=ad.proposal.candidate_id,
            source_method=ad.proposal.source_method,
            base_pose_w=[float(x) for x in case.base_pose_w],
            q_start_canon=[float(x) for x in case.q_start_canon],
            floor_z_m=float(case.floor_z_m),
            allowed_flips=[bool(fl) for fl in allowed],
            held_object_proxy_source=hsrc,
            target_object_spec=dict(name=t_spec.name, shape=t_spec.shape, size=list(t_spec.size)) if t_spec is not None else None,
            target_world_pose=T_t.tolist() if T_t is not None else None,
            grasp=_to_jsonable(ad.grasp),
            self_plan=_serialize_trajectory_plan(plan),
        )

    fixed_plan_cases = [
        _plan_case_bundle('C02_pos_offcenter', c02_case, c02_built, c02_pos_ad),
        _plan_case_bundle('C10_rej_offcenter', c10_case, c10_built, c10_rej_ad),
        _plan_case_bundle('C08_net_edgegrasp_std', c08_case, c08_built, c08_net_ad),
    ]
    _dump_json(out_dir / 'fixed_plan_cases_baseline.json', fixed_plan_cases)

    # 4. Independent IK endpoints fixture + FastConstrainedIK baseline
    ik = FastConstrainedIK()
    rng = np.random.default_rng(20261222)
    fixed_seeds = rng.uniform(ik.limits[:, 0] + 0.05, ik.limits[:, 1] - 0.05, size=(8, 6)).astype(np.float64)
    c02_boxes = _extract_validator_world_boxes(c02_built['online_validator'])
    c10_boxes = _extract_validator_world_boxes(c10_built['online_validator'])
    c08_boxes = _extract_validator_world_boxes(c08_built['online_validator'])

    boxes_by_tag = {
        'C02_pos_offcenter': c02_boxes,
        'C10_rej_offcenter': c10_boxes,
        'C08_net_edgegrasp_std': c08_boxes,
    }
    ad_by_tag = {
        'C02_pos_offcenter': (c02_case, c02_pos_ad),
        'C10_rej_offcenter': (c10_case, c10_rej_ad),
        'C08_net_edgegrasp_std': (c08_case, c08_net_ad),
    }

    endpoints = []
    cpu_ik_results = []
    from scipy.spatial.transform import Rotation
    for tag, (case, ad) in ad_by_tag.items():
        g = ad.grasp
        bx, by, byaw = case.base_pose_w
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ ik.p_off
        arm_R = R_root @ ik.r_off_mat
        for fl in (False, True):
            R_w = g.rotation_matrix(flip_180=fl)
            for role, pre in (('grasp', False), ('pregrasp', True)):
                p_w = g.eef_position_w() - (R_w[:, 2] * g.pregrasp_backoff_m if pre else 0.0)
                uid = f'{tag}__f{int(fl)}__{role}'
                p_arm = arm_R.T @ (p_w - arm_p)
                R_arm = arm_R.T @ R_w

                branches = []
                for s_idx, sd in enumerate(fixed_seeds):
                    q_sol, ok, pe, re = ik.solve(p_arm, R_arm, sd)
                    mdeg, s6d = ik.metrics_at_tcp(q_sol, g.tcp_offset_z_m)
                    branches.append(dict(
                        seed_index=s_idx,
                        q_rad=[float(x) for x in q_sol],
                        success=bool(ok),
                        pos_err_m=float(pe),
                        rot_err_rad=float(re),
                        min_margin_deg=float(mdeg),
                        sigma_min_6d=float(s6d),
                    ))
                endpoints.append(dict(
                    uid=uid,
                    tag=tag,
                    flip_180=fl,
                    endpoint_role=role,
                    base_pose_w=[float(x) for x in case.base_pose_w],
                    flange_pos_w=[float(x) for x in p_w],
                    flange_rot_w=[[float(v) for v in row] for row in R_w],
                    finger_gap_m=float(g.resolved_pregrasp_opening_m()),
                    tcp_offset_z_m=float(g.tcp_offset_z_m),
                    world_boxes=boxes_by_tag[tag],
                    seeds_rad=fixed_seeds.tolist(),
                ))
                cpu_ik_results.append(dict(
                    uid=uid,
                    any_success=any(b['success'] for b in branches),
                    branches=branches,
                ))

    _dump_json(out_dir / 'ik_endpoints_fixture.json', endpoints)
    _dump_json(out_dir / 'cpu_ik_baseline.json', cpu_ik_results)

    # 5. UnifiedLocalEnvironment + Online/Offline Diagnostics + v2 Compound Geom + Candidate Store
    print('[Stage0-CPU] Capturing UnifiedLocalEnvironment, diagnostics, v2 geom eval, and candidate store baseline...')
    env_c02 = UnifiedLocalEnvironment.from_replay_case(c02_case)
    diag_online = compute_online_grasp_diagnostics(c02_pos_ad.grasp, env_c02, flipped_180=False)

    gt_c02 = load_offline_gt_case(OBS_REPLAY_DIR / 'C02_shelf_simple_box')
    cfg_shelf = get_scene_cfg(c02_case.scene_name)
    t_spec_gt = cfg_shelf.spec(gt_c02.target_object)
    t_geom_gt = load_exact_object_geometry(t_spec_gt)
    T_gt = pose_matrix(gt_c02.gt_target_pos, gt_c02.gt_target_quat)
    static_boxes_v2 = cfg_shelf.static_box_specs()
    v2_res = evaluate_candidate_compound_geom(
        c02_pos_ad.grasp,
        target_spec=t_spec_gt,
        target_pos_w=gt_c02.gt_target_pos,
        target_quat_wxyz=gt_c02.gt_target_quat,
        neighbor_specs_and_poses=[],
        static_box_specs=static_boxes_v2,
        flipped_180=False,
    )
    static_boxes_obb = [
        (np.asarray(c, dtype=np.float64), np.eye(3, dtype=np.float64), 0.5 * np.asarray(sz, dtype=np.float64))
        for _, sz, c in static_boxes_v2
    ]
    diag_offline = compute_offline_gt_grasp_diagnostics(
        c02_pos_ad.grasp,
        gt_target_geom=t_geom_gt,
        T_world_gt_target=T_gt,
        floor_z_m=c02_case.floor_z_m,
        static_box_specs=static_boxes_obb,
        flipped_180=False,
    )
    store = GraspCandidateStore()
    rec = GraspCandidateIntrinsicRecord.from_grasp_pose(
        candidate_id='C02_off_0001',
        method='offcenter_analytical',
        method_version='v1',
        method_params={},
        source_subbranch='front_offset',
        case_id=c02_case.case_id,
        scene_name=c02_case.scene_name,
        n_views_used=2,
        views_used=[v.view_name for v in c02_case.views],
        obs_base_pose_w=c02_case.base_pose_w,
        grasp=c02_pos_ad.grasp,
        raw_score=c02_pos_prop.raw_quality_score,
        raw_rank=1,
        online_diagnostics=diag_online,
    )
    store.add_candidate(rec)
    store.add_evaluation(BasePoseEvaluationRecord(
        candidate_id='C02_off_0001',
        base_pose_key=make_base_pose_key(c02_case.base_pose_w),
        base_pose_w=list(c02_case.base_pose_w),
        planner_name='self_grasp_planner_6d',
        eval_status='planned_ok',
        ik_feasible=True,
        flipped_180=bool(fixed_plan_cases[0]['self_plan']['flipped_180']),
    ))
    _dump_json(out_dir / 'cpu_env_diag_v2_baseline.json', dict(
        target_pts_count=int(len(env_c02.get_target_points(frame='world', resolution_m=None))),
        obstacle_pts_count=int(len(env_c02.get_obstacle_points(frame='world', resolution_m=None))),
        diag_online=diag_online,
        diag_offline=diag_offline,
        v2_res=_to_jsonable(v2_res),
        store_summary=store.summary_by_method(),
    ))

    # 6. PhaseContactAuditor replay baseline
    print('[Stage0-CPU] Capturing PhaseContactAuditor synthetic stream baseline...')
    _dump_json(out_dir / 'cpu_phase_contact_auditor_baseline.json', _run_phase_contact_auditor_baseline())
    print('[Stage0-CPU] Done ->', out_dir)


def run_curobo_baseline(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print('[Stage0-cuRobo] Running SemanticSegmenter, BatchIK, CuRoboGraspPlanner, and VGN...')

    # 1. SemanticSegmenter (PyTorch CPU)
    from mobile_manipulator.perception.observation_replay import (
        build_fusion_and_obs_from_replay,
        load_online_observation_case,
    )
    from mobile_manipulator.perception.segmenter import SemanticSegmenter

    c02_case = load_online_observation_case(OBS_REPLAY_DIR / 'C02_shelf_simple_box', max_views=2)
    v0 = c02_case.views[0]
    sem_seg = SemanticSegmenter(LITE_UNET_CKPT, device='cpu')
    sres = sem_seg.predict(rgb=v0.rgb, target_class=c02_case.target_class, depth_m=v0.depth_m)
    _dump_json(out_dir / 'curobo_env_semantic_seg_baseline.json', dict(
        python=sys.executable,
        checkpoint=str(LITE_UNET_CKPT.relative_to(ROOT)),
        target_found=bool(sres.target_found),
        target_confidence=float(sres.target_confidence),
        target_pixels=int(sres.target_mask.sum()),
        obstacle_pixels=int(sres.obstacle_mask.sum()),
        target_mask_sha256=_sha256_array(sres.target_mask),
        obstacle_mask_sha256=_sha256_array(sres.obstacle_mask),
        metadata=sres.segmentation_metadata,
    ))

    # 2. VGN live inference on C02 2v
    from mobile_manipulator.perception.vgn_grasp_generator import VGNPretrainedGraspGenerator
    c02_built = build_fusion_and_obs_from_replay(c02_case)
    vgn_gen = VGNPretrainedGraspGenerator(device='cpu', use_open3d_if_available=False)
    vgn_rep = vgn_gen.infer_from_saved_views(c02_case.views, c02_built['obs'])
    _dump_json(out_dir / 'curobo_env_vgn_baseline.json', dict(
        python=sys.executable,
        vgn_source_path=vgn_rep.vgn_source_path,
        weights_path=vgn_rep.weights_path,
        device=vgn_rep.device,
        qual_vol_max=vgn_rep.qual_vol_max,
        n_raw_grasps=vgn_rep.n_raw_grasps,
        n_target_associated=vgn_rep.n_target_associated,
        tsdf_meta=vgn_rep.tsdf_meta,
        raw_proposals=[_serialize_proposal(p) for p in vgn_rep.raw_proposals_world[:20]],
        target_proposals=[_serialize_proposal(p) for p in vgn_rep.target_proposals_world],
    ))

    # 3. cuRobo BatchIK on fixed endpoints fixture
    from mobile_manipulator.planning.curobo_batch_ik import BatchIK, Query
    endpoints = json.loads((out_dir / 'ik_endpoints_fixture.json').read_text(encoding='utf-8'))
    cpu_ik = json.loads((out_dir / 'cpu_ik_baseline.json').read_text(encoding='utf-8'))
    asset_dir = out_dir / 'curobo_assets'
    asset_dir.mkdir(exist_ok=True)
    solver = BatchIK(capacity=8, asset_dir=asset_dir, multi_env=True, num_seeds=8, seed=42, diagnostic='full', per_slot=True)
    reqs = [
        Query(
            uid=ep['uid'],
            base=tuple(ep['base_pose_w']),
            position=np.asarray(ep['flange_pos_w'], dtype=np.float64),
            rotation=np.asarray(ep['flange_rot_w'], dtype=np.float64),
            gap=float(ep['finger_gap_m']),
            boxes=[dict(p=np.asarray(b['p']), R=np.asarray(b['R']), size=np.asarray(b['size'])) for b in ep['world_boxes']],
            seeds=np.asarray(ep['seeds_rad'], dtype=np.float32),
        )
        for ep in endpoints
    ]
    sol_opt = solver.solve(reqs, verify_only=False)
    # verify_only using CPU IK solutions as explicit q seeds
    reqs_verify = [
        Query(
            uid=ep['uid'],
            base=tuple(ep['base_pose_w']),
            position=np.asarray(ep['flange_pos_w'], dtype=np.float64),
            rotation=np.asarray(ep['flange_rot_w'], dtype=np.float64),
            gap=float(ep['finger_gap_m']),
            boxes=[dict(p=np.asarray(b['p']), R=np.asarray(b['R']), size=np.asarray(b['size'])) for b in ep['world_boxes']],
            seeds=np.asarray([b['q_rad'] for b in cpu_row['branches']], dtype=np.float32),
        )
        for ep, cpu_row in zip(endpoints, cpu_ik)
    ]
    sol_ver = solver.solve(reqs_verify, verify_only=True)
    solver.close()
    _dump_json(out_dir / 'curobo_batch_ik_baseline.json', dict(
        python=sys.executable,
        optimize=[dict(uid=s['uid'], values=s['values'].tolist()) for s in sol_opt],
        verify_only=[dict(uid=s['uid'], values=s['values'].tolist()) for s in sol_ver],
    ))

    # 4. CuRoboGraspPlanner on fixed plan cases (C02 pos, C10 rej, C08 net)
    from mobile_manipulator.perception.observed_grasp_candidates import EstimatedObjectSpec
    from mobile_manipulator.planning.curobo_grasp_planner import CuRoboGraspPlanner
    from mobile_manipulator.tasks.grasp_executor_6dof import GraspPose6D

    fixed_cases = json.loads((out_dir / 'fixed_plan_cases_baseline.json').read_text(encoding='utf-8'))
    built_by_case = {
        'C02_shelf_simple_box': c02_built,
        'C10_shelf_pudding_corridor_neighbor': build_fusion_and_obs_from_replay(
            load_online_observation_case(OBS_REPLAY_DIR / 'C10_shelf_pudding_corridor_neighbor', max_views=2)
        ),
        'C08_shelf_mug_handle_back': build_fusion_and_obs_from_replay(
            load_online_observation_case(OBS_REPLAY_DIR / 'C08_shelf_mug_handle_back', max_views=2)
        ),
    }
    cu_planner = CuRoboGraspPlanner(limit_mode='comfort', collision_sphere_buffer=0.002, warmup_iterations=2)
    cu_out = []
    try:
        for fc in fixed_cases:
            g = GraspPose6D(**{
                k: (tuple(v) if isinstance(v, list) else v)
                for k, v in fc['grasp'].items()
            })
            built = built_by_case[fc['case_id']]
            ts = fc['target_object_spec']
            t_spec = EstimatedObjectSpec(name=ts['name'], shape=ts['shape'], size=tuple(ts['size'])) if ts else None
            T_t = np.asarray(fc['target_world_pose'], dtype=np.float64) if fc['target_world_pose'] is not None else None
            res = cu_planner.plan_grasp(
                np.asarray(fc['q_start_canon'], dtype=np.float64),
                g,
                tuple(fc['base_pose_w']),
                validator=built['online_validator'],
                scene_body_poses={},
                target_object_spec=t_spec,
                target_world_pose=T_t,
                allowed_flips=tuple(fc['allowed_flips']),
                held_object_proxy_source=fc['held_object_proxy_source'],
                require_held_object_check=True,
                check_closing_sweep=True,
            )
            cu_out.append(dict(
                tag=fc['tag'],
                case_id=fc['case_id'],
                candidate_id=fc['candidate_id'],
                curobo_success=bool(res.curobo_success),
                independent_audit_valid=bool(res.independent_audit_valid),
                valid=bool(res.valid),
                reason=str(res.reason),
                failure_stage=str(res.failure_stage),
                flipped_180=bool(res.flipped_180),
                used_home_unfold=bool(res.used_home_unfold),
                tcp_pos_err_m=float(res.tcp_pos_err_m),
                tcp_rot_err_deg=float(res.tcp_rot_err_deg),
                min_joint_margin_deg=float(res.min_joint_margin_deg),
                held_object_checked=bool(res.held_object_checked),
                held_object_proxy_source=str(res.held_object_proxy_source),
                curobo_stage_status=dict(res.curobo_stage_status),
                segment_endpoints={k: v[-1].tolist() for k, v in res.segments.items() if len(v) > 0},
                segment_lengths={k: int(len(v)) for k, v in res.segments.items()},
                pregrasp_validation=_serialize_validation(res.pregrasp_validation),
                approach_validation=_serialize_validation(res.approach_validation),
                closing_validation=_serialize_validation(res.closing_validation),
                extract_validation=_serialize_validation(res.extract_validation),
            ))
    finally:
        cu_planner.destroy()
    _dump_json(out_dir / 'curobo_grasp_planner_baseline.json', dict(
        python=sys.executable,
        curobo_path=str(cu_planner.curobo_path),
        curobo_version=str(cu_planner.curobo_version),
        cases=cu_out,
    ))
    print('[Stage0-cuRobo] Done ->', out_dir)


def run_edgegrasp_baseline(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print('[Stage0-EdgeGrasp] Running EdgeGraspNetGenerator(edgegrasp_std) on C08 2v...')
    from mobile_manipulator.perception.edgegrasp_adapter import EdgeGraspNetGenerator
    from mobile_manipulator.perception.observation_replay import (
        build_fusion_and_obs_from_replay,
        load_online_observation_case,
    )
    c08_case = load_online_observation_case(OBS_REPLAY_DIR / 'C08_shelf_mug_handle_back', max_views=2)
    c08_built = build_fusion_and_obs_from_replay(c08_case)
    gen = EdgeGraspNetGenerator(use_vn=False, device='cuda', seed=42)
    props, res = gen.generate(c08_built['obs'], max_return_grasps=50)
    _dump_json(out_dir / 'edgegrasp_std_live_baseline.json', dict(
        python=sys.executable,
        variant='edgegrasp_std',
        seed=42,
        n_proposals=len(props),
        n_total_edges_before_mask=res.n_total_edges_before_mask,
        n_valid_edges_scored=res.n_valid_edges_scored,
        proposals=[_serialize_proposal(p) for p in props],
    ))
    print('[Stage0-EdgeGrasp] Done ->', out_dir)


def run_graspgenx_baseline(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print('[Stage0-GraspGenX] Running GraspGenXGenerator(diffusion) on C02 2v...')
    from mobile_manipulator.perception.graspgenx_adapter import GraspGenXGenerator
    from mobile_manipulator.perception.observation_replay import (
        build_fusion_and_obs_from_replay,
        load_online_observation_case,
    )
    c02_case = load_online_observation_case(OBS_REPLAY_DIR / 'C02_shelf_simple_box', max_views=2)
    c02_built = build_fusion_and_obs_from_replay(c02_case)
    gen = GraspGenXGenerator(num_grasps=64, seed=42)
    res = gen.infer_pointcloud(c02_built['obs'].target_points_w, mode='diffusion', num_grasps=64)
    props = gen.proposals_from_result(res, c02_built['obs'], method_label='graspgenx_diff')
    _dump_json(out_dir / 'graspgenx_diff_live_baseline.json', dict(
        python=sys.executable,
        mode='diffusion',
        seed=42,
        n_proposals=len(props),
        n_diff=res.n_diff,
        n_obb=res.n_obb,
        proposals=[_serialize_proposal(p) for p in props],
    ))
    print('[Stage0-GraspGenX] Done ->', out_dir)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['cpu', 'curobo', 'edgegrasp', 'graspgenx'])
    ap.add_argument('--out-dir', required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if args.mode == 'cpu':
        run_cpu_baseline(out_dir)
    elif args.mode == 'curobo':
        run_curobo_baseline(out_dir)
    elif args.mode == 'edgegrasp':
        run_edgegrasp_baseline(out_dir)
    elif args.mode == 'graspgenx':
        run_graspgenx_baseline(out_dir)


if __name__ == '__main__':
    main()

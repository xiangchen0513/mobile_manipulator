"""M2D-2 五组公平传统基线与 M2D-3 同初态多动作顺序配对诊断执行引擎。

严格遵守科研公平性与零真值隔离规范：
1. 五组传统基线（B1_1V_Direct / B2_FixedBase_FixedSeq / B3_FixedBase_Adaptive /
   B4_Staged_ObsThenMove / B5_Joint_Greedy）与五组动作顺序对照（O1_Direct / O2_ObsFirst /
   O3_MoveFirst / O4_ObsThenMove / O5_MoveThenObs）共享完全相同的感知、多视角融合、
   全自由度 6-DoF 抓取规划、连续底盘运动与真实 PhysX 执行后端；绝不人为削弱基线自由度；
2. B5_Joint_Greedy 严格在未来 Ch.4 Masked PPO 共用的 DynamicActionSet (view ∪ base ∪ grasp)
   上以纯在线可观测特征联合打分决策；
3. 每个决策步的候选抓取均通过 build_candidate_evaluation_record(..., strict_feature_whitelist=True)
   按规范落盘，未执行候选物理标签严格为 None，同步积累第三章探索性物理样本。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import os
import time
import numpy as np

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.control.mobile_base_nav import (
    BaseMotionConfig,
    BaseMoveReport,
    move_base_continuous,
)
from mobile_manipulator.kinematics.rm4d import ComfortRM4D
from mobile_manipulator.perception.m2b_offline_eval import (
    compute_estimation_errors,
    offline_gt_verify_candidate,
)
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.segmenter import BaseSegmenter, OracleSegmenter
from mobile_manipulator.perception.task_frame import BasePose2D, IdealSimBasePoseProvider, TaskFrame
from mobile_manipulator.tasks.grasp_executor_6dof import (
    GraspExecutionReport,
    GraspPlanner6D,
    UsdCollisionValidator,
    build_candidate_evaluation_record,
    build_static_fixture_shapes,
    execute_grasp_6dof,
)
from mobile_manipulator.tasks.mobile_active_actions import (
    VIEWPOINT_NAMES,
    ActionCandidate,
    DynamicActionSet,
    build_dynamic_action_set,
    execute_viewpoint_capture,
    resolve_safe_viewpoints,
)
from mobile_manipulator.tasks.scenarios.shelf_scenarios import ShelfScenarioSpec


def _yaw_quat_wxyz(yaw_deg: float) -> tuple[float, float, float, float]:
    half = 0.5 * math.radians(float(yaw_deg))
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def reset_shelf_scenario(
    runtime,
    spec: ShelfScenarioSpec,
    *,
    render: bool = False,
    render_every: int = 2,
    settle_steps: int = 35,
):
    """按 ShelfScenarioSpec 精确复原同初态（机器人底盘位姿 + 激活物体位姿 + 其余物体停放后方）。"""
    obj_poses = {}
    for nm, (ox, oy, oyaw) in spec.active_objects.items():
        qw, qx, qy, qz = _yaw_quat_wxyz(oyaw)
        obj_poses[nm] = (ox, oy, runtime.scene.resting_z(nm), qw, qx, qy, qz)
    runtime.reset(
        base_pose=spec.base_pose,
        active_target=spec.target_object,
        object_poses=obj_poses,
    )
    stride = max(1, int(render_every))
    for s_i in range(settle_steps):
        if runtime.step(render=bool(render and (s_i % stride == 0 or s_i == settle_steps - 1))) is None:
            raise RuntimeError('Simulation stopped during scenario reset settle')


def _opt_float(d: dict, key: str, default: float) -> float:
    """仅当键缺失或值为 None 时回退默认值，严禁把合法 0.0 当成缺失值。"""
    val = d.get(key)
    return float(default) if val is None else float(val)


def _opt_int(d: dict, key: str, default: int) -> int:
    """仅当键缺失或值为 None 时回退默认值，严禁把合法 0 当成缺失值。"""
    val = d.get(key)
    return int(default) if val is None else int(val)


def heuristic_grasp_success_proxy(feats: dict) -> float:
    """纯在线可观测几何/运动学质量代理分 ∈ [0, 1]（供自适应停观与联合贪心使用，零真值）。"""
    margin = _opt_float(feats, 'min_joint_margin_deg', 0.0)
    pre_clr = _opt_float(feats, 'online_pregrasp_clearance_m', 0.0)
    app_clr = _opt_float(feats, 'online_approach_clearance_m', 0.0)
    min_clr = min(pre_clr, app_clr)
    palm_gap = _opt_float(feats, 'palm_vs_est_target_gap_m', 0.0)
    corr_free = _opt_float(feats, 'corridor_known_free_ratio', 0.0)
    corr_unk = _opt_float(feats, 'corridor_unknown_ratio', 1.0)
    corr_obs = _opt_float(feats, 'corridor_known_occupied_obs_ratio', 0.0)
    bi_vis = _opt_float(feats, 'contact_bilateral_vis', 0.0)
    uncertain = bool(feats.get('obs_geometry_uncertain', True))
    n_tviews = _opt_int(feats, 'mv_num_target_views', 1)
    rm4d_sc = _opt_float(feats, 'rm4d_score', 0.0)

    s_margin = float(np.clip(margin / 22.0, 0.0, 1.0))
    s_clr = float(np.clip(min_clr / 0.025, 0.0, 1.0))
    s_palm = float(np.clip(palm_gap / 0.015, 0.0, 1.0))
    s_vis = 0.45 * corr_free + 0.35 * bi_vis + 0.20 * (1.0 - corr_unk)
    score = (
        0.24 * s_margin
        + 0.22 * s_clr
        + 0.14 * s_palm
        + 0.14 * float(np.clip(rm4d_sc, 0.0, 1.0))
        + 0.26 * float(np.clip(s_vis, 0.0, 1.0))
        - 0.35 * corr_obs
        - (0.14 if uncertain else 0.0)
        + (0.04 if n_tviews >= 2 else 0.0)
    )
    return float(np.clip(score, 0.0, 0.99))


def is_high_confidence_grasp(feats: dict, *, min_margin_deg: float = 12.0, min_proxy: float = 0.72) -> bool:
    """统一在线高质量抓取停观判据（B3 自适应观察与 B4 分阶段免移动共用，零真值）。"""
    min_clr = min(
        _opt_float(feats, 'online_pregrasp_clearance_m', -1.0),
        _opt_float(feats, 'online_approach_clearance_m', -1.0),
    )
    return bool(
        heuristic_grasp_success_proxy(feats) >= min_proxy
        and _opt_float(feats, 'min_joint_margin_deg', 0.0) >= min_margin_deg
        and min_clr >= 0.012
        and _opt_float(feats, 'palm_vs_est_target_gap_m', 0.0) >= 0.004
        and _opt_float(feats, 'corridor_unknown_ratio', 1.0) <= 0.30
        and _opt_float(feats, 'corridor_known_occupied_obs_ratio', 1.0) <= 0.05
        and _opt_float(feats, 'contact_bilateral_vis', 0.0) >= 0.45
    )


def score_joint_greedy_action(
    action: ActionCandidate,
    action_set: DynamicActionSet,
    *,
    max_base_moves: int = 2,
    num_base_moves: int = 0,
    views_since_last_move: int = 1,
    require_post_move_view: bool = False,
) -> float:
    """B5/B5b 同候选联合贪心（Joint-Greedy）统一效用函数 U(a)，严格仅使用机器人相对在线可观测特征。"""
    f = action.features
    best_grasp_proxy = (
        max(heuristic_grasp_success_proxy(ga.features) for ga in action_set.grasp_actions)
        if action_set.grasp_actions else 0.0
    )
    grasp_headroom = max(0.22, 1.0 - best_grasp_proxy)

    if action.kind == 'grasp':
        if require_post_move_view and num_base_moves > 0 and views_since_last_move == 0:
            return -1.0
        return round(heuristic_grasp_success_proxy(f), 4)

    if action.kind == 'view':
        if bool(f.get('already_visited', False)):
            return -1.0
        unk = float(f.get('expected_unknown_gain', 0.0))
        corr = float(f.get('expected_corridor_gain', 0.0))
        par = float(f.get('camera_parallax_m', 0.0))
        cost = float(f.get('arm_joint_cost_rad', 0.0))
        post_move_bonus = 0.22 if views_since_last_move == 0 else 0.0
        if not action_set.target_ever_found:
            u = 0.68 + 0.95 * unk + 0.28 * par + post_move_bonus - 0.05 * cost
        else:
            u = grasp_headroom * (1.15 * corr + 0.70 * unk + 0.18 * par) + post_move_bonus - 0.06 - 0.035 * cost
            if not action_set.can_grasp_now:
                u += 0.35 * (corr + unk)
        return round(float(u), 4)

    if action.kind == 'base':
        if num_base_moves >= max_base_moves or views_since_last_move == 0:
            return -1.0
        rm_cand = float(f.get('cand_rm4d_best', 0.0))
        rm_gain = float(f.get('expected_rm4d_gain', 0.0))
        unb = float(f.get('expected_unblock_gain', 0.0))
        unb_delta = float(f.get('expected_unblock_delta', 0.0))
        m_cost = float(f.get('base_move_cost', 0.0))
        if not action_set.target_ever_found:
            u = 0.56 + 1.15 * unb + 0.50 * max(0.0, unb_delta) - 0.42 * m_cost
        elif not action_set.can_grasp_now:
            u = 0.58 + 0.85 * rm_cand + 0.90 * max(0.0, rm_gain) + 0.55 * unb - 0.32 * m_cost
        else:
            u = (
                grasp_headroom * (1.25 * max(0.0, rm_gain) + 0.65 * max(0.0, unb_delta) + 0.40 * unb)
                - 0.14
                - 0.36 * m_cost
            )
        return round(float(u), 4)

    return -1e6


def _pick_best_view_action(action_set: DynamicActionSet, *, allow_visited: bool = False) -> ActionCandidate | None:
    cands = [a for a in action_set.view_actions if allow_visited or not bool(a.features.get('already_visited', False))]
    if not cands:
        return None
    return max(
        cands,
        key=lambda a: (
            1.5 * float(a.features.get('expected_corridor_gain', 0.0))
            + 1.0 * float(a.features.get('expected_unknown_gain', 0.0))
            + 0.22 * float(a.features.get('camera_parallax_m', 0.0))
            - 0.05 * float(a.features.get('arm_joint_cost_rad', 0.0))
        ),
    )


def _pick_best_base_action(action_set: DynamicActionSet) -> ActionCandidate | None:
    if not action_set.base_actions:
        return None
    if action_set.target_ever_found:
        return max(
            action_set.base_actions,
            key=lambda a: (
                0.85 * float(a.features.get('cand_rm4d_best', 0.0))
                + 0.95 * max(0.0, float(a.features.get('expected_rm4d_gain', 0.0)))
                + 0.55 * float(a.features.get('expected_unblock_gain', 0.0))
                - 0.32 * float(a.features.get('base_move_cost', 0.0))
            ),
        )
    return max(
        action_set.base_actions,
        key=lambda a: (
            1.20 * float(a.features.get('expected_unblock_gain', 0.0))
            + 0.50 * max(0.0, float(a.features.get('expected_unblock_delta', 0.0)))
            - 0.35 * float(a.features.get('base_move_cost', 0.0))
        ),
    )


@dataclass
class EpisodeResult:
    """单幕完整评测结果（含成败、动作轨迹、全量物理代价、定位/估计误差与离线真值诊断）。"""
    policy_name: str
    scenario_id: str
    category: str
    scene_name: str
    target_object: str
    target_class: str
    success: bool
    executed_grasp: bool
    physical_collision: bool
    failure_stage: str
    reason: str
    num_views: int
    num_base_moves: int
    base_translation_m: float
    base_rotation_rad: float
    arm_joint_travel_rad: float
    sim_duration_s: float
    wall_duration_s: float
    composite_motion_cost: float
    init_base_pose: tuple[float, float, float]
    final_base_pose: tuple[float, float, float]
    init_target_found: bool
    init_target_mask_pixels: int
    init_target_raw_pixels: int | None
    target_ever_found: bool
    final_center_err_mm: float | None
    final_width_err_mm: float | None
    final_local_unknown_ratio: float
    final_num_feasible_grasps: int
    decided_grasp_candidate_id: str | None
    executed_grasp_candidate_id: str | None
    decided_grasp_rank: int | None
    selected_grasp_rank: int | None
    requested_grasp_rank: int | None
    probe_sampling_status: str | None
    forced_termination_reason: str | None
    grasped_without_post_move_view: bool
    selected_grasp_pitch_deg: float | None
    selected_grasp_azimuth_deg: float | None
    selected_offline_gt_ok: bool | None
    extracted_end_clearance_m: float | None
    hold_end_clearance_m: float | None
    base_hold_peak_trans_mm: float | None
    base_hold_final_trans_mm: float | None
    base_hold_peak_yaw_deg: float | None
    base_hold_final_yaw_deg: float | None
    episode_uid: str = ''
    executor_version: str = 'v2_direct_transit'
    speed_profile: str = 'default'
    physics_device: str = ''
    arm_speed_params: dict[str, float] = field(default_factory=dict)
    lift_peak_dz_m: float | None = None
    hold_min_dz_m: float | None = None
    hold_final_dz_m: float | None = None
    hold_slip_mm: float | None = None
    failure_category: str = ''
    grasp_transition_mode: str | None = None
    direct_to_transit_clearance_m: float | None = None
    direct_to_transit_block_reason: str | None = None
    obstacle_max_drift_m: float = 0.0
    total_planning_calls: int = 0
    total_planning_ms: float = 0.0
    total_action_build_ms: float = 0.0
    init_valid_target_depth_points: int = 0
    action_sequence_summary: list[str] = field(default_factory=list)
    action_trace: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _pick_best_proxy_grasp_action(action_set: DynamicActionSet) -> ActionCandidate | None:
    if not action_set.grasp_actions:
        return None
    return max(action_set.grasp_actions, key=lambda ga: heuristic_grasp_success_proxy(ga.features))


def _pick_best_high_conf_grasp_action(
    action_set: DynamicActionSet,
    *,
    min_margin_deg: float = 12.0,
    min_proxy: float = 0.72,
) -> ActionCandidate | None:
    cands = [
        ga for ga in action_set.grasp_actions
        if is_high_confidence_grasp(ga.features, min_margin_deg=min_margin_deg, min_proxy=min_proxy)
    ]
    if not cands:
        return None
    return max(cands, key=lambda ga: heuristic_grasp_success_proxy(ga.features))


def check_direct_to_transit_safe(
    q_cur: np.ndarray,
    q_transit: np.ndarray,
    base_pose_w: tuple[float, float, float],
    online_validator: UsdCollisionValidator,
    *,
    pregrasp_opening_m: float | None = None,
    external_clearance_m: float = 0.008,
    self_clearance_m: float = 0.003,
) -> tuple[bool, float, str]:
    """校验观察结束后从 q_cur 直接过渡至 q_transit 是否安全无碰（零真值在线校验器）。

    同时校验：
    1. 在当前姿态 q_cur 上收窄/调节预开口前（全张开态）自身无碰；
    2. 按实际预开口宽度从 q_cur 线性插值至 q_transit 满足外部净空 >= 8 mm 且无自碰。
    受阻时返回 (False, min_clr, reason)，调用方须回退经 q_home 过渡。
    """
    q_c = np.asarray(q_cur, dtype=np.float64)
    q_t = np.asarray(q_transit, dtype=np.float64)
    v_cur = online_validator.check_path(
        q_c, q_c, base_pose_w, {},
        stage='direct_to_transit_cur',
        external_clearance_m=external_clearance_m,
        self_clearance_m=self_clearance_m,
        finger_gap_m=None,
    )
    if not v_cur.valid:
        return False, round(float(v_cur.min_external_clearance_m), 4), v_cur.reason
    v_dir = online_validator.check_path(
        q_c, q_t, base_pose_w, {},
        stage='direct_to_transit',
        external_clearance_m=external_clearance_m,
        self_clearance_m=self_clearance_m,
        finger_gap_m=pregrasp_opening_m,
    )
    min_clr = round(float(min(v_cur.min_external_clearance_m, v_dir.min_external_clearance_m)), 4)
    return bool(v_dir.valid), min_clr, v_dir.reason


def classify_episode_failure_category(
    *,
    success: bool,
    executed_grasp: bool,
    physical_collision: bool,
    failure_stage: str,
    forced_termination_reason: str | None,
    target_ever_found: bool,
    final_num_planned: int,
) -> str:
    """将单幕结果归入清晰互斥诊断大类，区分成功、碰撞、未检出、无候选、规划拒止、预算耗尽和执行失败。"""
    if success:
        return 'success'
    if physical_collision:
        return 'collision'
    if failure_stage == 'probe_rank_unavailable':
        return 'probe_rank_unavailable'
    if not target_ever_found or failure_stage == 'L0_target_not_found':
        return 'target_not_found'
    if executed_grasp:
        return 'execution_failed'
    fr = str(forced_termination_reason or '')
    if any(tok in fr for tok in ('max_steps', 'max_views', 'budget')):
        if final_num_planned == 0:
            return 'budget_exhausted_no_candidates'
        return 'budget_exhausted'
    if final_num_planned <= 0:
        return 'no_candidates'
    return 'planning_rejected'


# 执行器速度档显式注册表（严禁静默修改历史版本名对应的参数）
EXECUTOR_SPEED_PROFILES: dict[str, dict[str, object]] = {
    'default': dict(
        version_suffix='',
        view_arm_speed=0.85,
        transit_arm_speed=0.85,
        approach_arm_speed=0.35,
        lift_arm_speed=0.35,
        description='默认执行器速度（全段原速，与历史 M2D.5 / Exp04 v0.1 60 幕一致）',
    ),
    'freespace_only': dict(
        version_suffix='_freespace_only',
        view_arm_speed=2.2,
        transit_arm_speed=2.2,
        approach_arm_speed=0.35,
        lift_arm_speed=0.35,
        description='真正仅加速自由空间非接触段（视点转移/q_transit/q_pregrasp），接近/闭合/微抬/抽出/抬升/2s 悬停与默认完全一致',
    ),
    'legacy_fast_all': dict(
        version_suffix='_fast_freespace',
        view_arm_speed=2.2,
        transit_arm_speed=2.2,
        approach_arm_speed=0.45,
        lift_arm_speed=0.45,
        description='历史兼容加速档（保留 dc1f3d6/aafd168 原始版本名 *_fast_freespace 与实际参数 2.2/2.2/0.45/0.45 以供追溯）',
    ),
}


class MobileGraspEpisodeRunner:
    """统一物理评测与多步决策闭环运行器（五组基线、公平对照与 M2D-3 动作顺序诊断严格共用）。"""

    def __init__(
        self,
        runtime,
        *,
        rm4d: ComfortRM4D,
        planner: GraspPlanner6D,
        segmenter: BaseSegmenter,
        gt_validator: UsdCollisionValidator,
        base_cfg: BaseMotionConfig = BaseMotionConfig(),
        k_plan_budget: int = 16,
        extra_unbudgeted_plan_sample: int = 0,
        run_id: str | None = None,
        session_tag: str | None = None,
        initial_episode_counter: int = 0,
        allow_direct_to_transit: bool = True,
        record_all_decision_steps: bool = True,
        degradation_condition: str = 'N0_clean',
        degradation_seed: int = 101,
        fast_free_space: bool = False,
        speed_profile: str | None = None,
        viewpoint_profile: str = 'classic',
        render: bool = False,
        render_every: int = 2,
        verbose: bool = True,
    ):
        from mobile_manipulator.perception.sensor_degradation import get_degradation_spec

        self.runtime = runtime
        self.rm4d = rm4d
        self.planner = planner
        self.segmenter = segmenter
        self.gt_validator = gt_validator
        self.base_cfg = base_cfg
        self.k_plan_budget = int(k_plan_budget)
        self.extra_unbudgeted_plan_sample = int(extra_unbudgeted_plan_sample)
        self.run_id = str(run_id or time.strftime('%Y%m%d_%H%M%S'))
        self.session_tag = str(session_tag or f"{time.strftime('%H%M%S')}_p{os.getpid() % 10000:04d}")
        self._episode_counter = int(initial_episode_counter)
        self.allow_direct_to_transit = bool(allow_direct_to_transit)
        resolved_profile = str(speed_profile) if speed_profile is not None else ('legacy_fast_all' if fast_free_space else 'default')
        if resolved_profile not in EXECUTOR_SPEED_PROFILES:
            raise ValueError(f'Unknown speed_profile {resolved_profile!r}; choose from {tuple(EXECUTOR_SPEED_PROFILES)}')
        prof = EXECUTOR_SPEED_PROFILES[resolved_profile]
        self.speed_profile = resolved_profile
        self.fast_free_space = (resolved_profile != 'default')
        base_ver = 'v2_direct_transit' if self.allow_direct_to_transit else 'v1_forced_home'
        self.executor_version = f'{base_ver}{prof["version_suffix"]}'
        self.view_arm_speed = float(prof['view_arm_speed'])
        self.transit_arm_speed = float(prof['transit_arm_speed'])
        self.approach_arm_speed = float(prof['approach_arm_speed'])
        self.lift_arm_speed = float(prof['lift_arm_speed'])
        self.reset_settle_steps = 35
        self.record_all_decision_steps = bool(record_all_decision_steps)
        self.degradation_condition = str(degradation_condition)
        self.degradation_seed = int(degradation_seed)
        self.degradation_spec = get_degradation_spec(self.degradation_condition)
        self.viewpoint_profile = str(viewpoint_profile).strip().lower()
        self.render = bool(render)
        self.render_every = max(1, int(render_every))
        self.verbose = bool(verbose)
        self.static_fixture_shapes = build_static_fixture_shapes(runtime.scene.cfg)
        self._oracle_helper = OracleSegmenter(min_target_pixels=1)

    def _log(self, msg: str):
        if self.verbose:
            print(msg, flush=True)

    def run_episode(
        self,
        spec: ShelfScenarioSpec,
        policy_name: str,
        *,
        candidate_records_out: list[dict] | None = None,
        extra_metadata: dict | None = None,
        grasp_rank_override: int | None = None,
        custom_base_goal_task: BasePose2D | None = None,
        episode_uid_override: str | None = None,
    ) -> EpisodeResult:
        """在相同初始场景下运行指定基线或动作顺序策略，返回完整审计结果并记录 Ch.3 候选样本。"""
        t_wall0 = time.perf_counter()
        self._episode_counter += 1
        episode_idx = self._episode_counter
        episode_uid = str(episode_uid_override or f'{self.run_id}:{self.session_tag}:ep{episode_idx:04d}')
        reset_shelf_scenario(
            self.runtime, spec, render=self.render, render_every=self.render_every, settle_steps=self.reset_settle_steps,
        )
        step0 = self.runtime.steps

        # 离线真值快照（严禁传入任何在线感知/规划/决策接口，仅用于执行结束后评测与元数据记录）
        gt_scene_poses = self.runtime.scene.collision_body_poses()
        gt_target_spec = self.runtime.scene.specs[spec.target_object]
        gt_target_pos, gt_target_quat = self.runtime.scene.object_pose(spec.target_object)
        other_objects_init_pos = {
            k: obj.data.root_state_w[0, :3].detach().cpu().numpy().copy()
            for k, obj in self.runtime.scene.objects.items()
            if k != spec.target_object and k in spec.active_objects
        }

        # 建立 task_frame + 理想底盘位姿提供器 + 多视角双轨融合引擎
        task_frame = TaskFrame.identity()
        pose_provider = IdealSimBasePoseProvider(runtime=self.runtime, task_frame=task_frame)
        scene_cfg = self.runtime.scene.cfg
        fusion = MultiViewSceneFusion(
            pose_provider=pose_provider,
            static_fixture_shapes=self.static_fixture_shapes,
            rm4d=self.rm4d,
            floor_z_m=scene_cfg.shelf_floor_height,
            shelf_clearance_m=scene_cfg.shelf_clearance_m,
            shelf_front_edge_x=scene_cfg.shelf_front_edge_x,
        )

        init_base_t = pose_provider.get_base_pose_task()
        action_trace: list[dict] = []
        action_seq_summary: list[str] = []
        num_views = 0
        num_base_moves = 0
        views_since_last_move = 0
        decision_step_counter = 0
        total_planning_calls = 0
        total_planning_ms = 0.0
        total_action_build_ms = 0.0
        pending_step_asets: list[DynamicActionSet] = []
        recorded_step_indices: set[int] = set()
        base_trans = 0.0
        base_rot = 0.0
        arm_travel = 0.0
        any_collision = False
        init_target_found = False
        init_target_mask_pixels = 0
        init_target_raw_pixels: int | None = None
        init_valid_target_depth_points = 0

        def _capture_and_fuse(vp_name: str, *, allow_fallback_any: bool = True) -> tuple[bool, str]:
            nonlocal num_views, arm_travel, any_collision
            q_cur = np.asarray(self.runtime.actual_arm_q(), dtype=np.float64)
            online_val, _, _ = fusion.build_online_validator()
            vps = resolve_safe_viewpoints(
                fusion, q_cur=q_cur, planner=self.planner, online_validator=online_val,
                viewpoint_profile=self.viewpoint_profile,
                view_names=(vp_name,) if not allow_fallback_any else (vp_name, *[v for v in VIEWPOINT_NAMES if v != vp_name]),
            )
            chosen_vp = next((v for v in vps if v.view_name == vp_name), vps[0] if (allow_fallback_any and vps) else None)
            if chosen_vp is None:
                action_trace.append(dict(kind='view', name=vp_name, ok=False, reason='no_safe_viewpoint_ik'))
                action_seq_summary.append(f'V_FAIL:{vp_name}')
                return False, 'no_safe_viewpoint_ik'
            return _execute_resolved_view(chosen_vp)

        def _execute_resolved_view(vp) -> tuple[bool, str]:
            nonlocal num_views, arm_travel, any_collision, views_since_last_move
            nonlocal init_target_found, init_target_mask_pixels, init_target_raw_pixels, init_valid_target_depth_points
            hold_w = pose_provider.get_base_pose_world()
            ok_v, frame, tr_v, v_reason = execute_viewpoint_capture(
                self.runtime, vp, speed=self.view_arm_speed, render=self.render, render_every=self.render_every,
                base_hold_pose_w=hold_w,
            )
            arm_travel += tr_v
            if not ok_v or frame is None:
                if 'contact_safety_stop' in v_reason:
                    any_collision = True
                action_trace.append(dict(kind='view', name=vp.view_name, ok=False, reason=v_reason))
                action_seq_summary.append(f'V_FAIL:{vp.view_name}')
                return False, v_reason
            # 参数化传感器深度退化注入（在分割与融合之前构造隔离帧，杜绝下游任何模块旁路读取未退化原始深度）
            online_frame = frame
            depth_deg_meta: dict = {'depth_degraded': False}
            view_trial_key = f'{spec.scenario_id}::v{num_views + 1}::{vp.view_name}'
            if self.degradation_spec.depth_cfg.enabled:
                from types import SimpleNamespace
                from mobile_manipulator.perception.sensor_degradation import _derive_seed, degrade_depth_map

                d_rng = np.random.default_rng(_derive_seed(self.degradation_seed, f'depth::{view_trial_key}'))
                deg_depth, deg_valid, depth_deg_meta = degrade_depth_map(
                    frame.depth_m,
                    frame.valid_depth,
                    self.degradation_spec.depth_cfg,
                    rng=d_rng,
                )
                # 仅复制在线允许字段与退化后深度，显式切断对原始 frame.depth_m 的引用
                attrs = {k: getattr(frame, k) for k in dir(frame) if not k.startswith('_') and not callable(getattr(frame, k))}
                attrs['depth_m'] = deg_depth
                attrs['valid_depth'] = deg_valid
                online_frame = SimpleNamespace(**attrs)

            from mobile_manipulator.perception.segmentation import build_segmenter_context

            rgb_u8 = np.asarray(online_frame.rgb, dtype=np.uint8)[:, :, :3]
            seg_ctx = build_segmenter_context(
                self.segmenter,
                valid_depth=np.asarray(online_frame.valid_depth, dtype=bool),
                oracle_frame=online_frame,
                target_prim_prefix=gt_target_spec.prim_path,
                trial_key=view_trial_key,
                seed=self.degradation_seed,
            )
            seg = self.segmenter.predict(
                rgb=rgb_u8,
                target_class=spec.target_class,
                depth_m=np.asarray(online_frame.depth_m, dtype=np.float32),
                context=seg_ctx,
            )
            depth_f64 = np.asarray(online_frame.depth_m, dtype=np.float64)
            eff_valid_depth = (
                np.asarray(online_frame.valid_depth, dtype=bool)
                & np.isfinite(depth_f64)
                & (depth_f64 > 0.05)
                & (depth_f64 < 2.2)
            )
            valid_t_depth_pts = int((eff_valid_depth & np.asarray(seg.target_mask, dtype=bool)).sum())
            upd = fusion.update(online_frame, seg)
            num_views += 1
            views_since_last_move += 1
            if num_views == 1:
                init_target_found = bool(upd.latest_target_found)
                init_target_mask_pixels = int(upd.latest_target_mask_pixels)
                init_target_raw_pixels = upd.latest_target_raw_pixels
                init_valid_target_depth_points = valid_t_depth_pts
            bp_now = pose_provider.get_base_pose_task()
            T_t_opt = task_frame.world_to_task_pose(np.asarray(frame.T_world_optical, dtype=np.float64))
            q_act = [round(float(x), 4) for x in self.runtime.actual_arm_q()]
            action_trace.append(dict(
                kind='view',
                name=vp.view_name,
                source=vp.source,
                ok=True,
                base_pose=[round(x, 4) for x in bp_now.as_tuple()],
                camera_pos_task=[round(float(x), 4) for x in T_t_opt[:3, 3]],
                camera_z_dir_task=[round(float(x), 4) for x in T_t_opt[:3, 2]],
                actual_arm_q=q_act,
                target_found=bool(upd.latest_target_found),
                target_mask_pixels=int(upd.latest_target_mask_pixels),
                target_raw_pixels=upd.latest_target_raw_pixels,
                valid_target_depth_points=valid_t_depth_pts,
                target_ever_found=bool(upd.target_ever_found),
                voxel_gain=upd.voxel_coverage_gain,
                local_unknown=upd.mv_features['mv_local_unknown_ratio'],
                arm_travel_rad=round(tr_v, 3),
                degradation_condition=self.degradation_condition,
                depth_degraded=bool(depth_deg_meta.get('depth_degraded', False)),
                mask_degraded=bool(seg.segmentation_metadata.get('degradation_diag', {}).get('mask_degraded', False)),
            ))
            action_seq_summary.append(f'V:{vp.view_name}({"F" if upd.latest_target_found else "NF"})')
            self._log(
                f'  [{policy_name}|{spec.scenario_id}] VIEW {vp.view_name} ({vp.source}) @ '
                f'base=({bp_now.x:.2f},{bp_now.y:+.2f},{math.degrees(bp_now.yaw):+.0f}°) '
                f'| found={upd.latest_target_found} (px={upd.latest_target_mask_pixels}/raw={upd.latest_target_raw_pixels}) '
                f'| unk={upd.mv_features["mv_local_unknown_ratio"]:.2f}'
            )
            return True, 'ok'

        def _execute_base_move(goal_t: BasePose2D, label: str = 'move', *, fixed_goal: bool = False) -> BaseMoveReport:
            nonlocal num_base_moves, base_trans, base_rot, arm_travel, any_collision, views_since_last_move
            online_val, _, _ = fusion.build_online_validator()
            rep = move_base_continuous(
                self.runtime,
                pose_provider,
                goal_t,
                validator=online_val,
                cfg=self.base_cfg,
                render=self.render,
                render_every=self.render_every,
            )
            base_trans += rep.translation_m
            base_rot += rep.rotation_rad
            arm_travel += rep.arm_tuck_travel_rad
            if rep.physical_collision:
                any_collision = True
            if rep.success and rep.reason != 'already_at_goal':
                num_base_moves += 1
                views_since_last_move = 0
            action_trace.append(dict(
                kind='base',
                label=label,
                fixed_goal=bool(fixed_goal),
                ok=rep.success,
                reason=rep.reason,
                goal=[round(x, 3) for x in goal_t.as_tuple()],
                final=[round(x, 3) for x in rep.final_pose_task],
                pos_err_mm=rep.pos_err_mm,
                yaw_err_deg=rep.yaw_err_deg,
                translation_m=rep.translation_m,
                rotation_rad=rep.rotation_rad,
                min_clr_m=rep.min_path_clearance_m,
                max_rp_deg=rep.max_rp_deg,
            ))
            action_seq_summary.append(
                f'B:{label}({rep.final_pose_task[0]:.2f},{rep.final_pose_task[1]:+.2f})'
                if rep.success else f'B_FAIL:{label}({rep.reason})'
            )
            self._log(
                f'  [{policy_name}|{spec.scenario_id}] BASE {label} -> '
                f'({rep.final_pose_task[0]:.2f},{rep.final_pose_task[1]:+.2f},{math.degrees(rep.final_pose_task[2]):+.1f}°) '
                f'| ok={rep.success} ({rep.reason}) | err={rep.pos_err_mm:.1f}mm/{rep.yaw_err_deg:.1f}° '
                f'| trans={rep.translation_m:.2f}m | max_rp={rep.max_rp_deg:.2f}°'
            )
            return rep

        def _flush_intermediate_candidates(*, skip_step_index: int | None = None):
            if not self.record_all_decision_steps or candidate_records_out is None:
                return
            for p_aset in pending_step_asets:
                if p_aset.step_index == skip_step_index or p_aset.step_index in recorded_step_indices:
                    continue
                self._record_candidates(
                    candidate_records_out, spec, policy_name, p_aset, executed_cand=None,
                    exec_report=None, gt_target_spec=gt_target_spec, gt_target_pos=gt_target_pos,
                    gt_target_quat=gt_target_quat, gt_scene_poses=gt_scene_poses,
                    extra_metadata=extra_metadata, episode_idx=episode_idx,
                    episode_uid=episode_uid, is_final_decision_step=False,
                    decided_cand_id=None, forced_reason=None,
                )
                recorded_step_indices.add(p_aset.step_index)

        def _build_actions(*, allow_base: bool, step_idx: int | None = None) -> DynamicActionSet:
            nonlocal decision_step_counter, total_planning_calls, total_planning_ms, total_action_build_ms
            decision_step_counter += 1
            s_idx = int(step_idx) if step_idx is not None else decision_step_counter
            q_cur = np.asarray(self.runtime.actual_arm_q(), dtype=np.float64)
            retract_mode = (
                'vertical'
                if not bool(getattr(scene_cfg, 'include_ceiling', True))
                or getattr(scene_cfg, 'rack_style', '') == 'open_table'
                else 'shelf_extract'
            )
            aset = build_dynamic_action_set(
                fusion,
                step_index=s_idx,
                q_cur=q_cur,
                rm4d=self.rm4d,
                planner=self.planner,
                target_class=spec.target_class,
                retract_mode=retract_mode,
                k_plan_budget=self.k_plan_budget,
                allow_base_actions=allow_base,
                num_base_moves_so_far=num_base_moves,
                base_cfg=self.base_cfg,
                extra_unbudgeted_plan_sample=self.extra_unbudgeted_plan_sample,
                viewpoint_profile=self.viewpoint_profile,
            )
            pipe = aset.pipeline_result
            total_planning_calls += int(pipe.num_planned)
            total_planning_ms += float(pipe.timings_ms.get('online_planning_ms', 0.0))
            total_action_build_ms += float(aset.build_ms)
            pending_step_asets.append(aset)
            action_trace.append(dict(
                kind='action_set',
                step_index=int(aset.step_index),
                base_pose=[round(x, 4) for x in aset.base_pose_task.as_tuple()],
                target_ever_found=bool(aset.target_ever_found),
                can_grasp_now=bool(aset.can_grasp_now),
                num_coarse=int(pipe.num_coarse_generated),
                num_planned=int(pipe.num_planned),
                num_feasible=int(pipe.num_planning_feasible),
                num_l2_ik_rejected=int(pipe.num_l2_ik_rejected),
                num_l3_collision_rejected=int(pipe.num_l3_collision_rejected),
                num_l4_collision_rejected=int(pipe.num_l4_collision_rejected),
                planning_ms=round(float(pipe.timings_ms.get('online_planning_ms', 0.0)), 2),
                build_ms=round(float(aset.build_ms), 2),
                view_action_ids=[a.action_id for a in aset.view_actions],
                base_action_ids=[a.action_id for a in aset.base_actions],
                grasp_action_ids=[a.action_id for a in aset.grasp_actions],
            ))
            return aset

        def _execute_selected_grasp(
            aset: DynamicActionSet,
            *,
            decided_cand=None,
            forced_reason: str | None = None,
        ) -> tuple[GraspExecutionReport | None, object | None, dict]:
            nonlocal arm_travel, any_collision
            pipe = aset.pipeline_result
            feasible = [c for c in pipe.candidates if c.plan is not None and c.plan.valid]
            used_stale_after_move = bool(num_base_moves > 0 and views_since_last_move == 0)
            _flush_intermediate_candidates(skip_step_index=aset.step_index)

            if not feasible:
                probe_status = 'no_feasible_candidate' if grasp_rank_override is not None else None
                self._record_candidates(
                    candidate_records_out, spec, policy_name, aset, executed_cand=None,
                    exec_report=None, gt_target_spec=gt_target_spec, gt_target_pos=gt_target_pos,
                    gt_target_quat=gt_target_quat, gt_scene_poses=gt_scene_poses,
                    extra_metadata=extra_metadata, episode_idx=episode_idx,
                    episode_uid=episode_uid, is_final_decision_step=True,
                    decided_cand_id=None, forced_reason=forced_reason,
                )
                recorded_step_indices.add(aset.step_index)
                return None, None, dict(
                    decided_grasp_candidate_id=None,
                    executed_grasp_candidate_id=None,
                    decided_grasp_rank=None,
                    requested_grasp_rank=grasp_rank_override,
                    probe_sampling_status=probe_status,
                    forced_termination_reason=forced_reason,
                    grasped_without_post_move_view=False,
                )

            probe_status: str | None = None
            decided_id: str | None = None
            decided_rank: int | None = None
            if grasp_rank_override is not None:
                if 1 <= grasp_rank_override <= len(feasible):
                    chosen = feasible[grasp_rank_override - 1]
                    decided_id = chosen.candidate_id
                    decided_rank = int(chosen.rank)
                    probe_status = 'sampled_requested_rank'
                else:
                    # 严格禁止请求排名越界时静默回退首选：标记为不可采样、物理标签保持 None
                    probe_status = 'rank_unavailable'
                    self._record_candidates(
                        candidate_records_out, spec, policy_name, aset, executed_cand=None,
                        exec_report=None, gt_target_spec=gt_target_spec, gt_target_pos=gt_target_pos,
                        gt_target_quat=gt_target_quat, gt_scene_poses=gt_scene_poses,
                        extra_metadata=extra_metadata, episode_idx=episode_idx,
                        episode_uid=episode_uid, is_final_decision_step=True,
                        decided_cand_id=None, forced_reason='probe_rank_unavailable',
                    )
                    recorded_step_indices.add(aset.step_index)
                    action_trace.append(dict(
                        kind='probe_skip',
                        requested_rank=int(grasp_rank_override),
                        num_feasible=len(feasible),
                        reason=f'requested_rank_{grasp_rank_override}_exceeds_feasible_{len(feasible)}',
                    ))
                    action_seq_summary.append(f'G_SKIP(req_rk{grasp_rank_override}>feas{len(feasible)})')
                    return None, None, dict(
                        failure_stage='probe_rank_unavailable',
                        reason=f'requested_rank_{grasp_rank_override}_exceeds_feasible_{len(feasible)}',
                        decided_grasp_candidate_id=None,
                        executed_grasp_candidate_id=None,
                        decided_grasp_rank=None,
                        requested_grasp_rank=int(grasp_rank_override),
                        probe_sampling_status=probe_status,
                        forced_termination_reason='probe_rank_unavailable',
                        grasped_without_post_move_view=False,
                    )
            elif decided_cand is not None:
                by_id = {c.candidate_id: c for c in feasible}
                if decided_cand.candidate_id not in by_id:
                    raise RuntimeError(
                        f'Action-execution mismatch: decided candidate {decided_cand.candidate_id!r} '
                        f'not found in feasible candidates {list(by_id.keys())}'
                    )
                chosen = by_id[decided_cand.candidate_id]
                decided_id = chosen.candidate_id
                decided_rank = int(chosen.rank)
            else:
                chosen = feasible[0]
                if forced_reason is None:
                    decided_id = chosen.candidate_id
                    decided_rank = int(chosen.rank)

            # 规划仍以规范 q_home 为基准保证公平；执行前优先校验 q_cur -> q_transit 无碰直连，
            # 仅在直连受阻（或关闭直连开关）时安全回退经 q_home 过渡。
            q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
            q_cur = np.asarray(self.runtime.actual_arm_q(), dtype=np.float64)
            base_w = pose_provider.get_base_pose_world()
            grasp_transition_mode = 'already_near_home'
            direct_transit_clr_m: float | None = None
            direct_transit_block_reason: str | None = None
            need_return_home = float(np.max(np.abs(q_cur - q_home))) > 0.05
            if need_return_home and self.allow_direct_to_transit and chosen.plan is not None and chosen.plan.q_transit is not None:
                ok_dir, dir_clr, dir_reason = check_direct_to_transit_safe(
                    q_cur,
                    np.asarray(chosen.plan.q_transit, dtype=np.float64),
                    base_w,
                    aset.online_validator,
                    pregrasp_opening_m=chosen.grasp.resolved_pregrasp_opening_m(),
                )
                direct_transit_clr_m = dir_clr
                if ok_dir:
                    need_return_home = False
                    grasp_transition_mode = 'direct_to_transit'
                else:
                    grasp_transition_mode = 'fallback_via_home'
                    direct_transit_block_reason = dir_reason
            elif need_return_home:
                grasp_transition_mode = 'forced_via_home'

            if need_return_home:
                ok_h, h_reason, tr_h = _move_arm_tracked_safe(
                    self.runtime, q_home, speed=self.transit_arm_speed, render=self.render, render_every=self.render_every,
                    base_hold_pose_w=base_w,
                )
                arm_travel += tr_h
                if not ok_h:
                    if h_reason == 'contact_safety_stop':
                        any_collision = True
                    self._record_candidates(
                        candidate_records_out, spec, policy_name, aset, executed_cand=None,
                        exec_report=None, gt_target_spec=gt_target_spec, gt_target_pos=gt_target_pos,
                        gt_target_quat=gt_target_quat, gt_scene_poses=gt_scene_poses,
                        extra_metadata=extra_metadata, episode_idx=episode_idx,
                        episode_uid=episode_uid, is_final_decision_step=True,
                        decided_cand_id=decided_id, forced_reason=forced_reason,
                    )
                    recorded_step_indices.add(aset.step_index)
                    return None, chosen, dict(
                        reason=f'return_home_before_grasp_failed:{h_reason}',
                        decided_grasp_candidate_id=decided_id,
                        executed_grasp_candidate_id=None,
                        decided_grasp_rank=decided_rank,
                        requested_grasp_rank=grasp_rank_override,
                        probe_sampling_status=probe_status,
                        forced_termination_reason=forced_reason,
                        grasped_without_post_move_view=False,
                        grasp_transition_mode=grasp_transition_mode,
                        direct_to_transit_clearance_m=direct_transit_clr_m,
                        direct_to_transit_block_reason=direct_transit_block_reason,
                    )

            rep = execute_grasp_6dof(
                self.runtime,
                self.planner,
                aset.online_validator,
                chosen.grasp,
                trial_name=f'{policy_name}_{spec.scenario_id}',
                object_name=spec.target_object,
                angle_label=f'p{chosen.pitch_deg:.0f}_a{chosen.azimuth_deg:+.0f}',
                base_pose=base_w,
                render=self.render,
                render_every=self.render_every,
                transit_speed=self.transit_arm_speed,
                approach_speed=self.approach_arm_speed,
                lift_speed=self.lift_arm_speed,
                online_planning_mode=True,
                precomputed_plan=chosen.plan,
                hold_base_during_grasp=True,
            )
            arm_travel += rep.arm_joint_travel_rad
            if rep.physical_collision:
                any_collision = True

            # 仅用于离线评测（绝不影响在线执行）
            gt_ok, gt_stage = offline_gt_verify_candidate(
                chosen,
                gt_target_spec=gt_target_spec,
                gt_target_pos=gt_target_pos,
                gt_target_quat=gt_target_quat,
                gt_validator=self.gt_validator,
                gt_scene_poses=gt_scene_poses,
                planner=self.planner,
                q_home=q_home,
                base_pose=base_w,
            )
            action_trace.append(dict(
                kind='grasp',
                decided_candidate_id=decided_id,
                executed_candidate_id=chosen.candidate_id,
                candidate_id=chosen.candidate_id,
                decided_rank=decided_rank,
                rank=chosen.rank,
                requested_rank=grasp_rank_override,
                forced_termination_reason=forced_reason,
                grasped_without_post_move_view=used_stale_after_move,
                grasp_transition_mode=grasp_transition_mode,
                direct_to_transit_clearance_m=direct_transit_clr_m,
                direct_to_transit_block_reason=direct_transit_block_reason,
                pitch_deg=chosen.pitch_deg,
                azimuth_deg=chosen.azimuth_deg,
                base_pose=[round(x, 4) for x in pose_provider.get_base_pose_task().as_tuple()],
                success=bool(rep.success),
                failure_stage=rep.failure_stage,
                reason=rep.reason,
                physical_collision=rep.physical_collision,
                obstacle_max_drift_m=rep.obstacle_max_drift_m,
                offline_gt_ok=bool(gt_ok),
                offline_gt_stage=gt_stage,
                ext_clr_mm=round(rep.extracted_end_clearance_m * 1000.0, 1) if rep.extracted_end_clearance_m is not None else None,
                hold_clr_mm=round(rep.hold_end_clearance_m * 1000.0, 1) if rep.hold_end_clearance_m is not None else None,
                base_hold_peak_trans_mm=rep.base_hold_peak_trans_mm,
                base_hold_final_trans_mm=rep.base_hold_final_trans_mm,
                base_hold_peak_yaw_deg=rep.base_hold_peak_yaw_deg,
            ))
            action_seq_summary.append(
                f'G:{chosen.candidate_id}(rk{chosen.rank}{",noPV" if used_stale_after_move else ""}'
                f'{",dirTr" if grasp_transition_mode == "direct_to_transit" else ""})'
                f'->{"PASS" if rep.success else "FAIL"}'
            )
            self._log(
                f'  [{policy_name}|{spec.scenario_id}] GRASP id={chosen.candidate_id} rank={chosen.rank} '
                f'(dec={decided_id}, forced={forced_reason}, noPV={used_stale_after_move}, tr={grasp_transition_mode}, '
                f'p={chosen.pitch_deg:.0f}°,az={chosen.azimuth_deg:+.0f}°) -> '
                f'{"PASS" if rep.success else "FAIL@" + rep.failure_stage} | {rep.reason} '
                f'| gtOK={gt_ok} | col={rep.physical_collision} | obsDrift={rep.obstacle_max_drift_m*1000:.1f}mm '
                f'| holdPeak={rep.base_hold_peak_trans_mm}mm'
            )
            self._record_candidates(
                candidate_records_out, spec, policy_name, aset, executed_cand=chosen,
                exec_report=rep, gt_target_spec=gt_target_spec, gt_target_pos=gt_target_pos,
                gt_target_quat=gt_target_quat, gt_scene_poses=gt_scene_poses,
                extra_metadata=extra_metadata, episode_idx=episode_idx,
                episode_uid=episode_uid, is_final_decision_step=True,
                decided_cand_id=decided_id, forced_reason=forced_reason,
            )
            recorded_step_indices.add(aset.step_index)
            return rep, chosen, dict(
                offline_gt_ok=bool(gt_ok),
                offline_gt_stage=gt_stage,
                decided_grasp_candidate_id=decided_id,
                executed_grasp_candidate_id=chosen.candidate_id,
                decided_grasp_rank=decided_rank,
                requested_grasp_rank=grasp_rank_override,
                probe_sampling_status=probe_status,
                forced_termination_reason=forced_reason,
                grasped_without_post_move_view=used_stale_after_move,
                grasp_transition_mode=grasp_transition_mode,
                direct_to_transit_clearance_m=direct_transit_clr_m,
                direct_to_transit_block_reason=direct_transit_block_reason,
            )

        # =====================================================================
        # 步骤 0：所有策略从完全相同的初始视角（spec.view_sequence[0]）起步
        # =====================================================================
        first_view = spec.view_sequence[0] if spec.view_sequence else 'SV_front_mid'
        ok_init, init_reason = _capture_and_fuse(first_view)
        if not ok_init:
            return self._pack_result(
                policy_name, spec, False, False, any_collision, 'init_view_failed', init_reason,
                num_views, num_base_moves, base_trans, base_rot, arm_travel,
                step0, t_wall0, init_base_t, pose_provider.get_base_pose_task(),
                init_target_found, init_target_mask_pixels, init_target_raw_pixels,
                fusion, None, None, None, {}, gt_target_spec, gt_target_pos, gt_target_quat,
                action_seq_summary, action_trace,
                episode_uid=episode_uid,
                obstacle_max_drift_m=0.0,
                total_planning_calls=total_planning_calls,
                total_planning_ms=total_planning_ms,
                total_action_build_ms=total_action_build_ms,
                init_valid_target_depth_points=init_valid_target_depth_points,
            )

        final_aset: DynamicActionSet | None = None
        exec_rep: GraspExecutionReport | None = None
        exec_cand = None
        exec_meta: dict = {}

        def _run_staged_policy(max_base_moves: int):
            nonlocal final_aset, exec_rep, exec_cand, exec_meta
            # Stage 1: 初始站位自适应观察（若已有高置信抓法则立即执行，否则最多补拍 1 个高增益视角）
            aset = _build_actions(allow_base=True)
            best_hc = _pick_best_high_conf_grasp_action(aset, min_margin_deg=15.0)
            if not aset.target_ever_found or best_hc is None:
                best_v = _pick_best_view_action(aset)
                if best_v is not None and best_v.viewpoint is not None:
                    ok_v, _ = _execute_resolved_view(best_v.viewpoint)
                    aset = _build_actions(allow_base=True)
                    best_hc = _pick_best_high_conf_grasp_action(aset, min_margin_deg=15.0) if not any_collision else None
                    if not ok_v and any_collision:
                        final_aset = aset
                        exec_meta = dict(forced_termination_reason='contact_safety_stop')
                        return

            # Stage 2: 最多执行 max_base_moves 次“RM4D/解遮挡选位 -> 连续移动 -> 移后强制重观察”
            decided_ga = best_hc
            forced_r: str | None = None
            for _ in range(max_base_moves):
                if decided_ga is not None or any_collision:
                    break
                best_b = _pick_best_base_action(aset)
                if best_b is None or best_b.base_stance is None:
                    break
                m_rep = _execute_base_move(best_b.base_stance.goal_pose_task, label=best_b.action_id)
                if any_collision:
                    forced_r = 'contact_safety_stop'
                    aset = _build_actions(allow_base=False)
                    break
                if not m_rep.success:
                    # 移动失败后严禁使用旧站位计划，必须先基于当前真实位姿重建候选
                    forced_r = f'base_move_failed:{m_rep.reason}'
                    aset = _build_actions(allow_base=False)
                    break
                # 移后在新位姿下强制执行至少 1 次新鲜腕部重观察（若仍未检出目标，补拍 1 次最佳视角）
                post_aset = _build_actions(allow_base=False)
                post_v = _pick_best_view_action(post_aset, allow_visited=True)
                if post_v is not None and post_v.viewpoint is not None:
                    _execute_resolved_view(post_v.viewpoint)
                else:
                    _capture_and_fuse('SV_front_mid')
                if any_collision:
                    forced_r = 'contact_safety_stop'
                    aset = _build_actions(allow_base=False)
                    break
                if not fusion.target_ever_found:
                    post_aset2 = _build_actions(allow_base=False)
                    post_v2 = _pick_best_view_action(post_aset2, allow_visited=False)
                    if post_v2 is not None and post_v2.viewpoint is not None:
                        _execute_resolved_view(post_v2.viewpoint)
                aset = _build_actions(allow_base=(num_base_moves < max_base_moves))
                decided_ga = _pick_best_high_conf_grasp_action(aset, min_margin_deg=15.0)

            final_aset = aset
            if any_collision:
                exec_meta = dict(forced_termination_reason=forced_r or 'contact_safety_stop')
                return
            if decided_ga is not None and decided_ga.grasp_candidate is not None:
                exec_rep, exec_cand, exec_meta = _execute_selected_grasp(
                    final_aset, decided_cand=decided_ga.grasp_candidate, forced_reason=None,
                )
            else:
                fb_ga = _pick_best_proxy_grasp_action(final_aset)
                exec_rep, exec_cand, exec_meta = _execute_selected_grasp(
                    final_aset,
                    decided_cand=fb_ga.grasp_candidate if fb_ga is not None else None,
                    forced_reason=forced_r or 'staged_final_fallback',
                )

        def _run_joint_greedy_policy(*, max_steps: int = 5, max_base_moves: int = 2, require_post_move_view: bool = False):
            nonlocal final_aset, exec_rep, exec_cand, exec_meta
            forced_r: str | None = None
            need_rebuild_before_fallback = False
            for _ in range(max_steps):
                aset = _build_actions(allow_base=(num_base_moves < max_base_moves))
                final_aset = aset
                all_acts = aset.all_actions
                if not all_acts:
                    forced_r = 'no_actions_available'
                    break
                scored = [
                    (
                        score_joint_greedy_action(
                            a, aset,
                            max_base_moves=max_base_moves,
                            num_base_moves=num_base_moves,
                            views_since_last_move=views_since_last_move,
                            require_post_move_view=require_post_move_view,
                        ),
                        a,
                    )
                    for a in all_acts
                ]
                scored.sort(key=lambda x: -x[0])
                best_u, best_a = scored[0]
                action_trace.append(dict(
                    kind='decision_step',
                    step_index=aset.step_index,
                    chosen_action_id=best_a.action_id,
                    chosen_kind=best_a.kind,
                    chosen_utility=best_u,
                    top3=[[a.action_id, u] for u, a in scored[:3]],
                ))
                if best_u <= -0.5:
                    forced_r = 'low_utility_fallback'
                    break
                if best_a.kind == 'grasp' and best_a.grasp_candidate is not None:
                    # 严格按选中候选 ID 执行，确保决策动作与执行动作 100% 一致
                    exec_rep, exec_cand, exec_meta = _execute_selected_grasp(
                        aset, decided_cand=best_a.grasp_candidate, forced_reason=None,
                    )
                    return
                if best_a.kind == 'view' and best_a.viewpoint is not None:
                    ok_v, v_r = _execute_resolved_view(best_a.viewpoint)
                    if not ok_v:
                        forced_r = f'view_failed_rebuilt_fallback:{v_r}'
                        need_rebuild_before_fallback = True
                        break
                elif best_a.kind == 'base' and best_a.base_stance is not None:
                    m_rep = _execute_base_move(best_a.base_stance.goal_pose_task, label=best_a.action_id)
                    if not m_rep.success:
                        forced_r = f'base_failed_rebuilt_fallback:{m_rep.reason}'
                        need_rebuild_before_fallback = True
                        break
            else:
                forced_r = 'max_steps_fallback'
                need_rebuild_before_fallback = True

            if any_collision:
                exec_meta = dict(forced_termination_reason='contact_safety_stop')
                return

            # 若受限为移后必须重观察且当前刚移动完尚未重观察，先补采 1 帧新鲜视角再做收尾评估
            if require_post_move_view and num_base_moves > 0 and views_since_last_move == 0:
                pv_aset = _build_actions(allow_base=False)
                pv = _pick_best_view_action(pv_aset, allow_visited=True)
                if pv is not None and pv.viewpoint is not None:
                    _execute_resolved_view(pv.viewpoint)
                else:
                    _capture_and_fuse('SV_front_mid')
                need_rebuild_before_fallback = True

            # 失败或步数耗尽后，严禁回退执行旧站位计划：必须先基于当前真实位姿重建候选集
            if need_rebuild_before_fallback or final_aset is None:
                final_aset = _build_actions(allow_base=False)

            if any_collision:
                exec_meta = dict(forced_termination_reason='contact_safety_stop')
                return

            fb_ga = _pick_best_proxy_grasp_action(final_aset)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(
                final_aset,
                decided_cand=fb_ga.grasp_candidate if fb_ga is not None else None,
                forced_reason=forced_r or 'fallback_grasp',
            )

        # =====================================================================
        # 分发执行基线 (B1..B6, B4b, B5b) 或动作顺序诊断 (O1..O5, O5b)
        # =====================================================================
        if policy_name in ('B1_1V_Direct', 'O1_Direct'):
            final_aset = _build_actions(allow_base=False)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(final_aset)

        elif policy_name == 'B2_FixedBase_FixedSeq':
            for vname in spec.view_sequence[1:3]:
                _capture_and_fuse(vname)
            final_aset = _build_actions(allow_base=False)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(final_aset)

        elif policy_name == 'B3_FixedBase_Adaptive':
            decided_ga = None
            forced_r = None
            for _ in range(3):
                final_aset = _build_actions(allow_base=False)
                decided_ga = _pick_best_high_conf_grasp_action(final_aset)
                if decided_ga is not None:
                    break
                if num_views >= 3:
                    forced_r = 'max_views_fallback'
                    break
                best_v = _pick_best_view_action(final_aset)
                if best_v is None or best_v.viewpoint is None:
                    forced_r = 'no_more_views_fallback'
                    break
                ok_v, v_r = _execute_resolved_view(best_v.viewpoint)
                if not ok_v:
                    forced_r = f'view_failed_rebuilt_fallback:{v_r}'
                    final_aset = _build_actions(allow_base=False)
                    break
            else:
                final_aset = _build_actions(allow_base=False)
                decided_ga = _pick_best_high_conf_grasp_action(final_aset)
                if decided_ga is None:
                    forced_r = 'max_views_fallback'

            if not any_collision:
                if decided_ga is not None and decided_ga.grasp_candidate is not None:
                    exec_rep, exec_cand, exec_meta = _execute_selected_grasp(
                        final_aset, decided_cand=decided_ga.grasp_candidate, forced_reason=None,
                    )
                else:
                    fb_ga = _pick_best_proxy_grasp_action(final_aset)
                    exec_rep, exec_cand, exec_meta = _execute_selected_grasp(
                        final_aset,
                        decided_cand=fb_ga.grasp_candidate if fb_ga is not None else None,
                        forced_reason=forced_r or 'adaptive_final_fallback',
                    )
            else:
                exec_meta = dict(forced_termination_reason='contact_safety_stop')

        elif policy_name == 'B4_Staged_ObsThenMove':
            _run_staged_policy(max_base_moves=1)

        elif policy_name == 'B4b_Staged_2Moves':
            _run_staged_policy(max_base_moves=2)

        elif policy_name == 'B5_Joint_Greedy':
            _run_joint_greedy_policy(max_steps=5, max_base_moves=2, require_post_move_view=False)

        elif policy_name == 'B5b_Joint_Greedy_ReqPostView':
            _run_joint_greedy_policy(max_steps=6, max_base_moves=2, require_post_move_view=True)

        elif policy_name == 'B6_Rule_Hybrid_InitDetect':
            # Codex 提出的极简强规则：首帧未检出采用 B4 分阶段方法，否则采用 B5 联合贪心（仅依赖首帧在线布尔量）
            if not init_target_found:
                action_trace.append(dict(kind='hybrid_dispatch', init_target_found=False, branch='B4_Staged_ObsThenMove'))
                action_seq_summary.append('DISPATCH:B4')
                _run_staged_policy(max_base_moves=1)
            else:
                action_trace.append(dict(kind='hybrid_dispatch', init_target_found=True, branch='B5_Joint_Greedy'))
                action_seq_summary.append('DISPATCH:B5')
                _run_joint_greedy_policy(max_steps=5, max_base_moves=2, require_post_move_view=False)

        elif policy_name == 'O2_ObsFirst':
            # [V1] -> 最佳补充腕部观察 -> 抓取（固定底盘）
            aset = _build_actions(allow_base=False)
            best_v = _pick_best_view_action(aset)
            if best_v is not None and best_v.viewpoint is not None:
                _execute_resolved_view(best_v.viewpoint)
            final_aset = _build_actions(allow_base=False)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(final_aset)

        elif policy_name == 'O3_MoveFirst':
            # [V1] -> 连续移动底盘 -> 直接利用 task_frame 已有地图规划抓取（不做移后重观察）
            aset = _build_actions(allow_base=True)
            goal_b = custom_base_goal_task
            fixed_g = goal_b is not None
            if goal_b is None:
                best_b = _pick_best_base_action(aset)
                goal_b = best_b.base_stance.goal_pose_task if (best_b and best_b.base_stance) else None
            if goal_b is not None:
                _execute_base_move(goal_b, label='O3_move_first', fixed_goal=fixed_g)
            final_aset = _build_actions(allow_base=False)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(final_aset)

        elif policy_name == 'O4_ObsThenMove':
            # [V1] -> 初始站位补充观察 -> 连续移动底盘 -> 移后重观察 -> 抓取（总计 3 视 + 1 移）
            aset1 = _build_actions(allow_base=True)
            best_v1 = _pick_best_view_action(aset1)
            if best_v1 is not None and best_v1.viewpoint is not None:
                _execute_resolved_view(best_v1.viewpoint)
            aset2 = _build_actions(allow_base=True)
            goal_b = custom_base_goal_task
            fixed_g = goal_b is not None
            if goal_b is None:
                best_b = _pick_best_base_action(aset2)
                goal_b = best_b.base_stance.goal_pose_task if (best_b and best_b.base_stance) else None
            if goal_b is not None:
                m_rep = _execute_base_move(goal_b, label='O4_obs_then_move', fixed_goal=fixed_g)
                if m_rep.success:
                    aset3 = _build_actions(allow_base=False)
                    best_v2 = _pick_best_view_action(aset3, allow_visited=True)
                    if best_v2 is not None and best_v2.viewpoint is not None:
                        _execute_resolved_view(best_v2.viewpoint)
                    else:
                        _capture_and_fuse('SV_front_mid')
            final_aset = _build_actions(allow_base=False)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(final_aset)

        elif policy_name == 'O5_MoveThenObs':
            # [V1] -> 直接先移动底盘 -> 移后重观察（未检出时补拍 1 视） -> 抓取（典型 2 视 + 1 移）
            aset1 = _build_actions(allow_base=True)
            goal_b = custom_base_goal_task
            fixed_g = goal_b is not None
            if goal_b is None:
                best_b = _pick_best_base_action(aset1)
                goal_b = best_b.base_stance.goal_pose_task if (best_b and best_b.base_stance) else None
            if goal_b is not None:
                m_rep = _execute_base_move(goal_b, label='O5_move_then_obs', fixed_goal=fixed_g)
                if m_rep.success:
                    aset2 = _build_actions(allow_base=False)
                    best_v = _pick_best_view_action(aset2, allow_visited=True)
                    if best_v is not None and best_v.viewpoint is not None:
                        _execute_resolved_view(best_v.viewpoint)
                    else:
                        _capture_and_fuse('SV_front_mid')
                    if not fusion.target_ever_found:
                        aset2b = _build_actions(allow_base=False)
                        best_v2 = _pick_best_view_action(aset2b, allow_visited=False)
                        if best_v2 is not None and best_v2.viewpoint is not None:
                            _execute_resolved_view(best_v2.viewpoint)
            final_aset = _build_actions(allow_base=False)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(final_aset)

        elif policy_name == 'O5b_MoveThen2Obs':
            # 等观察预算对照：[V1] -> 移动底盘 -> 移后复观 -> 移后补观 -> 抓取（与 O4 严格同为 3 视 + 1 移）
            aset1 = _build_actions(allow_base=True)
            goal_b = custom_base_goal_task
            fixed_g = goal_b is not None
            if goal_b is None:
                best_b = _pick_best_base_action(aset1)
                goal_b = best_b.base_stance.goal_pose_task if (best_b and best_b.base_stance) else None
            if goal_b is not None:
                m_rep = _execute_base_move(goal_b, label='O5b_move_then_2obs', fixed_goal=fixed_g)
                if m_rep.success:
                    aset2 = _build_actions(allow_base=False)
                    best_v1 = _pick_best_view_action(aset2, allow_visited=True)
                    if best_v1 is not None and best_v1.viewpoint is not None:
                        _execute_resolved_view(best_v1.viewpoint)
                    else:
                        _capture_and_fuse('SV_front_mid')
                    aset3 = _build_actions(allow_base=False)
                    best_v2 = _pick_best_view_action(aset3, allow_visited=False)
                    if best_v2 is not None and best_v2.viewpoint is not None:
                        _execute_resolved_view(best_v2.viewpoint)
            final_aset = _build_actions(allow_base=False)
            exec_rep, exec_cand, exec_meta = _execute_selected_grasp(final_aset)

        else:
            raise ValueError(f'Unknown policy_name: {policy_name!r}')

        # 若本幕未进入 _execute_selected_grasp（如中途安全急停），同样刷出所有已生成的决策步候选
        _flush_intermediate_candidates(skip_step_index=None)

        # 统计全幕非目标邻物最大位移扰动（无论是否执行抓取）
        obs_max_drift = float(exec_rep.obstacle_max_drift_m) if exec_rep is not None else 0.0
        for k_o, p0_o in other_objects_init_pos.items():
            p1_o = self.runtime.scene.objects[k_o].data.root_state_w[0, :3].detach().cpu().numpy()
            obs_max_drift = max(obs_max_drift, float(np.linalg.norm(p1_o - p0_o)))
        obs_max_drift = round(obs_max_drift, 4)

        if exec_rep is not None:
            ok = bool(exec_rep.success)
            executed_grasp = bool(exec_rep.executed)
            f_stage = exec_rep.failure_stage
            f_reason = exec_rep.reason
        else:
            ok = False
            executed_grasp = False
            if exec_meta.get('failure_stage'):
                f_stage = str(exec_meta['failure_stage'])
                f_reason = str(exec_meta.get('reason', f_stage))
            elif not fusion.target_ever_found:
                f_stage = 'L0_target_not_found'
                f_reason = 'target_not_found_after_episode'
            else:
                f_stage = 'no_feasible_grasp'
                f_reason = exec_meta.get('reason', 'no_planning_feasible_candidate')

        return self._pack_result(
            policy_name, spec, ok, executed_grasp, any_collision, f_stage, f_reason,
            num_views, num_base_moves, base_trans, base_rot, arm_travel,
            step0, t_wall0, init_base_t, pose_provider.get_base_pose_task(),
            init_target_found, init_target_mask_pixels, init_target_raw_pixels,
            fusion, final_aset, exec_rep, exec_cand, exec_meta,
            gt_target_spec, gt_target_pos, gt_target_quat, action_seq_summary, action_trace,
            episode_uid=episode_uid,
            obstacle_max_drift_m=obs_max_drift,
            total_planning_calls=total_planning_calls,
            total_planning_ms=total_planning_ms,
            total_action_build_ms=total_action_build_ms,
            init_valid_target_depth_points=init_valid_target_depth_points,
        )

    def _record_candidates(
        self,
        records_out: list[dict] | None,
        spec: ShelfScenarioSpec,
        policy_name: str,
        aset: DynamicActionSet,
        *,
        executed_cand,
        exec_report: GraspExecutionReport | None,
        gt_target_spec,
        gt_target_pos: np.ndarray,
        gt_target_quat: np.ndarray,
        gt_scene_poses: dict[str, np.ndarray],
        extra_metadata: dict | None,
        episode_idx: int = 0,
        episode_uid: str = '',
        is_final_decision_step: bool = True,
        decided_cand_id: str | None = None,
        forced_reason: str | None = None,
    ):
        if records_out is None:
            return
        pipe = aset.pipeline_result
        base_w = aset.base_pose_task.as_tuple()
        q_home = np.asarray(ARM_CONTROL_CFG.initial_joint_pos, dtype=np.float64)
        est_errs = (
            compute_estimation_errors(pipe.estimate, gt_target_spec, gt_target_pos, gt_target_quat)
            if pipe.estimate.valid else {}
        )
        ep_key = episode_uid or f'{self.run_id}:{self.session_tag}:ep{episode_idx:04d}'
        all_planned = [*pipe.candidates, *pipe.unbudgeted_planned_candidates]
        for cand in all_planned:
            is_exec = (executed_cand is not None and cand.in_online_plan_budget and cand.candidate_id == executed_cand.candidate_id)
            if is_exec or (cand.in_online_plan_budget and cand.rank == 1):
                gt_ok, gt_stage = offline_gt_verify_candidate(
                    cand,
                    gt_target_spec=gt_target_spec,
                    gt_target_pos=gt_target_pos,
                    gt_target_quat=gt_target_quat,
                    gt_validator=self.gt_validator,
                    gt_scene_poses=gt_scene_poses,
                    planner=self.planner,
                    q_home=q_home,
                    base_pose=base_w,
                )
            else:
                gt_ok, gt_stage = None, None
            feats = dict(cand.features)
            if cand.rank > 0:
                feats['rank'] = int(cand.rank)
            feats['online_score'] = float(cand.online_score)
            rec_uid = f'{ep_key}:s{aset.step_index:02d}:{policy_name}:{spec.scenario_id}:{cand.candidate_id}'
            meta = dict(
                stage='exp04_dev',
                run_id=self.run_id,
                session_tag=self.session_tag,
                episode_uid=ep_key,
                episode_index=int(episode_idx),
                decision_step=int(aset.step_index),
                is_final_decision_step=bool(is_final_decision_step),
                executor_version=self.executor_version,
                in_online_plan_budget=bool(cand.in_online_plan_budget),
                policy_name=policy_name,
                scenario_id=spec.scenario_id,
                category=spec.category,
                scene_name=spec.scene_name,
                target_object=spec.target_object,
                target_class=spec.target_class,
                segmenter=getattr(self.segmenter, 'backend_name', type(self.segmenter).__name__),
                base_pose_task=[round(x, 4) for x in base_w],
                decided_grasp_candidate_id=decided_cand_id,
                forced_termination_reason=forced_reason,
                offline_gt_ok=bool(gt_ok) if gt_ok is not None else None,
                offline_gt_stage=gt_stage,
                est_center_err_mm=est_errs.get('center_err_mm'),
                est_width_err_mm=est_errs.get('width_err_mm'),
                **(extra_metadata or {}),
            )
            rec = build_candidate_evaluation_record(
                record_uid=rec_uid,
                candidate_id=f'{policy_name}_{spec.scenario_id}_{cand.candidate_id}',
                pre_plan_features=cand.pre_plan_features if cand.pre_plan_features else None,
                features=feats,
                grasp=cand.grasp,
                metadata=meta,
                strict_feature_whitelist=True,
                report=exec_report if is_exec else None,
                plan=cand.plan,
                l1_ok=cand.l1_ok,
                l1_reason=cand.l1_reason,
            )
            records_out.append(rec)

    def _pack_result(
        self,
        policy_name: str,
        spec: ShelfScenarioSpec,
        success: bool,
        executed_grasp: bool,
        physical_collision: bool,
        failure_stage: str,
        reason: str,
        num_views: int,
        num_base_moves: int,
        base_trans: float,
        base_rot: float,
        arm_travel: float,
        step0: int,
        t_wall0: float,
        init_base_t: BasePose2D,
        final_base_t: BasePose2D,
        init_target_found: bool,
        init_target_mask_pixels: int,
        init_target_raw_pixels: int | None,
        fusion: MultiViewSceneFusion,
        final_aset: DynamicActionSet | None,
        exec_rep: GraspExecutionReport | None,
        exec_cand,
        exec_meta: dict,
        gt_target_spec,
        gt_target_pos: np.ndarray,
        gt_target_quat: np.ndarray,
        action_seq_summary: list[str],
        action_trace: list[dict],
        *,
        episode_uid: str = '',
        obstacle_max_drift_m: float = 0.0,
        total_planning_calls: int = 0,
        total_planning_ms: float = 0.0,
        total_action_build_ms: float = 0.0,
        init_valid_target_depth_points: int = 0,
    ) -> EpisodeResult:
        mv_feats = fusion.observable_multiview_features()
        c_err, w_err = None, None
        n_feas = 0
        n_final_planned = 0
        if final_aset is not None:
            n_feas = int(final_aset.pipeline_result.num_planning_feasible)
            n_final_planned = int(final_aset.pipeline_result.num_planned)
            if final_aset.pipeline_result.estimate.valid:
                errs = compute_estimation_errors(
                    final_aset.pipeline_result.estimate, gt_target_spec, gt_target_pos, gt_target_quat,
                )
                c_err = errs.get('center_err_mm')
                w_err = errs.get('width_err_mm')
        comp_cost = round(1.0 * num_views + 2.0 * base_trans + 0.7 * base_rot + 0.15 * arm_travel, 3)
        fail_cat = classify_episode_failure_category(
            success=bool(success),
            executed_grasp=bool(executed_grasp),
            physical_collision=bool(physical_collision),
            failure_stage=failure_stage,
            forced_termination_reason=exec_meta.get('forced_termination_reason'),
            target_ever_found=bool(fusion.target_ever_found),
            final_num_planned=n_final_planned,
        )
        return EpisodeResult(
            policy_name=policy_name,
            scenario_id=spec.scenario_id,
            category=spec.category,
            scene_name=spec.scene_name,
            target_object=spec.target_object,
            target_class=spec.target_class,
            success=bool(success),
            executed_grasp=bool(executed_grasp),
            physical_collision=bool(physical_collision),
            failure_stage=failure_stage,
            reason=reason,
            num_views=int(num_views),
            num_base_moves=int(num_base_moves),
            base_translation_m=round(base_trans, 4),
            base_rotation_rad=round(base_rot, 4),
            arm_joint_travel_rad=round(arm_travel, 3),
            sim_duration_s=round((self.runtime.steps - step0) * self.runtime.dt, 3),
            wall_duration_s=round(time.perf_counter() - t_wall0, 3),
            composite_motion_cost=comp_cost,
            init_base_pose=tuple(round(v, 4) for v in init_base_t.as_tuple()),
            final_base_pose=tuple(round(v, 4) for v in final_base_t.as_tuple()),
            init_target_found=bool(init_target_found),
            init_target_mask_pixels=int(init_target_mask_pixels),
            init_target_raw_pixels=init_target_raw_pixels,
            target_ever_found=bool(fusion.target_ever_found),
            final_center_err_mm=c_err,
            final_width_err_mm=w_err,
            final_local_unknown_ratio=float(mv_feats['mv_local_unknown_ratio']),
            final_num_feasible_grasps=n_feas,
            decided_grasp_candidate_id=exec_meta.get('decided_grasp_candidate_id'),
            executed_grasp_candidate_id=exec_meta.get('executed_grasp_candidate_id'),
            decided_grasp_rank=exec_meta.get('decided_grasp_rank'),
            selected_grasp_rank=int(exec_cand.rank) if exec_cand is not None else None,
            requested_grasp_rank=exec_meta.get('requested_grasp_rank'),
            probe_sampling_status=exec_meta.get('probe_sampling_status'),
            forced_termination_reason=exec_meta.get('forced_termination_reason'),
            grasped_without_post_move_view=bool(exec_meta.get('grasped_without_post_move_view', False)),
            selected_grasp_pitch_deg=float(exec_cand.pitch_deg) if exec_cand is not None else None,
            selected_grasp_azimuth_deg=float(exec_cand.azimuth_deg) if exec_cand is not None else None,
            selected_offline_gt_ok=exec_meta.get('offline_gt_ok'),
            extracted_end_clearance_m=exec_rep.extracted_end_clearance_m if exec_rep is not None else None,
            hold_end_clearance_m=exec_rep.hold_end_clearance_m if exec_rep is not None else None,
            base_hold_peak_trans_mm=exec_rep.base_hold_peak_trans_mm if exec_rep is not None else None,
            base_hold_final_trans_mm=exec_rep.base_hold_final_trans_mm if exec_rep is not None else None,
            base_hold_peak_yaw_deg=exec_rep.base_hold_peak_yaw_deg if exec_rep is not None else None,
            base_hold_final_yaw_deg=exec_rep.base_hold_final_yaw_deg if exec_rep is not None else None,
            episode_uid=episode_uid,
            executor_version=self.executor_version,
            speed_profile=self.speed_profile,
            physics_device=str(getattr(getattr(self.runtime, 'options', None), 'device', '')),
            arm_speed_params=dict(
                view_arm_speed=self.view_arm_speed,
                transit_arm_speed=self.transit_arm_speed,
                approach_arm_speed=self.approach_arm_speed,
                lift_arm_speed=self.lift_arm_speed,
            ),
            lift_peak_dz_m=exec_rep.lift_peak_dz_m if exec_rep is not None else None,
            hold_min_dz_m=exec_rep.hold_min_dz_m if exec_rep is not None else None,
            hold_final_dz_m=exec_rep.hold_final_dz_m if exec_rep is not None else None,
            hold_slip_mm=(
                round(max(0.0, float(exec_rep.lift_peak_dz_m) - float(exec_rep.hold_min_dz_m)) * 1000.0, 2)
                if (exec_rep is not None and exec_rep.L6_lift_achieved) else None
            ),
            failure_category=fail_cat,
            grasp_transition_mode=exec_meta.get('grasp_transition_mode'),
            direct_to_transit_clearance_m=exec_meta.get('direct_to_transit_clearance_m'),
            direct_to_transit_block_reason=exec_meta.get('direct_to_transit_block_reason'),
            obstacle_max_drift_m=round(float(obstacle_max_drift_m), 4),
            total_planning_calls=int(total_planning_calls),
            total_planning_ms=round(float(total_planning_ms), 2),
            total_action_build_ms=round(float(total_action_build_ms), 2),
            init_valid_target_depth_points=int(init_valid_target_depth_points),
            action_sequence_summary=action_seq_summary,
            action_trace=action_trace,
        )


def _move_arm_tracked_safe(runtime, q_target, *, speed: float = 0.85, render: bool, render_every: int, base_hold_pose_w=None):
    from mobile_manipulator.tasks.grasp_executor_6dof import _move_arm_tracked
    return _move_arm_tracked(
        runtime, q_target, speed=float(speed), tol=0.03, timeout_s=8.0,
        render=render, render_every=render_every, settle_steps=6,
        base_hold_pose_w=base_hold_pose_w,
    )

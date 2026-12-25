"""完整 6-DoF 抓取规划器统一切换入口（自研 GraspPlanner6D vs cuRobo CuRoboGraspPlanner）。

关键边界：
1. 显式展示并强制检查各规划器的内部 IK 绑定：
   - `self_grasp_planner_6d` 内部绑定 `dls_constrained_ik`（`FastConstrainedIK`）；
   - `curobo_grasp_planner` 内部绑定 `curobo_internal_ik`（cuRobo `MotionPlanner` GPU IK/TrajOpt/PRM）；
   若调用方传入不兼容的 `ik_backend` 覆盖，立即抛出 `UnsupportedCombinationError`，禁止静默忽略；
2. 两个后端均执行完整预抓、直线进近、闭合扫掠、持物代理微抬/抽出/外抬，并强制保留独立 15 轴 OBB 审计。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Protocol

import numpy as np

from mobile_manipulator.contracts.grasp_types import (
    GraspPose6D,
    TrajectoryPlan,
    ValidationResult,
    assess_trajectory_plan_completeness,
)
from mobile_manipulator.modules.spec import (
    CategorySpec,
    ModuleConfigError,
    ModuleDependencyError,
    ModuleOption,
    UnsupportedCombinationError,
)
from mobile_manipulator.planning.self_grasp_planner import GraspPlanner6D
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator


def classify_self_plan_failure_detail(plan: TrajectoryPlan) -> str:
    """返回 R3.2 细粒度失败阶段标签（优先使用规划器直接记录的真实分支诊断）。"""
    if plan.failure_stage_detail:
        return str(plan.failure_stage_detail)
    if plan.valid:
        comp = assess_trajectory_plan_completeness(plan)
        return 'ok' if comp['independent_audit_valid'] else 'unverified_kinematic_only'
    if plan.q_grasp is None:
        if 'invalid_' in str(plan.reason):
            return 'invalid_input'
        return 'grasp_ik_failed'
    if plan.pregrasp_validation is None:
        return 'unverified_kinematic_only'
    if not plan.pregrasp_validation.valid:
        return 'transit_collision' if 'transit' in str(plan.pregrasp_validation.reason) else 'pregrasp_collision'
    rsn = str(
        (plan.approach_validation.reason if plan.approach_validation and not plan.approach_validation.valid else plan.reason)
        or ''
    )
    if 'held_object_unchecked' in rsn:
        return 'held_object_unchecked'
    if 'closing_sweep_skipped' in rsn:
        return 'closing_sweep_skipped'
    if 'closing_sweep' in rsn:
        return 'closing_collision'
    if 'micro_lift' in rsn:
        return 'micro_lift_collision'
    if 'extract' in rsn:
        return 'extract_collision'
    if 'lift' in rsn:
        return 'post_lift_collision'
    if 'approach' in rsn:
        return 'approach_collision'
    return 'invalid_input' if 'invalid_' in rsn else f'other:{rsn[:24]}'


def classify_self_plan_failure_stage(plan: TrajectoryPlan) -> str:
    """与原 grasping/interface.py::evaluate_proposals_four_stages 严格一致的失败阶段归类。"""
    if plan.valid:
        return 'PASS'
    if plan.failure_stage_detail == 'invalid_input' or str(plan.reason).startswith('invalid_'):
        return 'L0_invalid_input'
    if plan.failure_stage_detail == 'unverified_kinematic_only' or plan.reason == 'unverified_kinematic_only':
        return 'L3_unverified_kinematic_only'
    if plan.q_grasp is None:
        return 'L2_ik'
    if plan.pregrasp_validation is not None and not plan.pregrasp_validation.valid:
        return 'L3_transit_pregrasp'
    rsn = str(
        (plan.approach_validation.reason if plan.approach_validation and not plan.approach_validation.valid else plan.reason)
        or ''
    )
    if 'held_object_unchecked' in rsn:
        return 'L4_held_object_unchecked'
    if 'closing_sweep_skipped' in rsn:
        return 'L4_closing_sweep_skipped'
    if 'closing_sweep' in rsn:
        return 'L4_closing_neighbor_pinch'
    if 'micro_lift' in rsn:
        return 'L4_micro_lift'
    if 'extract' in rsn:
        return 'L4_shelf_extract'
    if 'lift' in rsn:
        return 'L4_post_lift'
    if 'approach' in rsn:
        return 'L4_approach'
    return f'L4_other:{rsn[:24]}'


@dataclass
class UnifiedGraspPlanResult:
    """统一完整抓取规划输出（保留原始后端对象 raw_plan 与兼容 TrajectoryPlan，不抹平能力差异）。"""
    backend_id: str
    internal_ik_backend: str
    valid: bool
    independent_audit_valid: bool
    reason: str
    failure_stage: str
    flipped_180: bool
    tcp_pos_err_m: float
    tcp_rot_err_deg: float
    min_joint_margin_deg: float
    held_object_checked: bool
    held_object_proxy_source: str
    trajectory_plan: TrajectoryPlan
    pregrasp_validation: ValidationResult | None = None
    approach_validation: ValidationResult | None = None
    closing_validation: ValidationResult | None = None
    extract_validation: ValidationResult | None = None
    segments: dict[str, np.ndarray] = field(default_factory=dict)
    backend_stage_status: dict[str, Any] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)
    raw_plan: Any = None
    # R3.2 / R3.3 细粒度分阶段诊断与核验完整性摘要
    failure_stage_detail: str = ''
    flip_diagnostics: tuple[dict[str, Any], ...] = ()
    eligible_for_execution: bool = False
    verification_summary: dict[str, Any] = field(default_factory=dict)


class BaseGraspPlanner(Protocol):
    backend_id: str
    internal_ik_backend: str

    def check_geometry_applicable(self, grasp: GraspPose6D) -> tuple[bool, str]:
        ...

    def plan_grasp(
        self,
        current_q: np.ndarray,
        grasp: GraspPose6D,
        base_pose: tuple[float, float, float],
        *,
        validator: UsdCollisionValidator,
        scene_body_poses: dict[str, np.ndarray] | None = None,
        target_prim_prefix: str = '',
        target_object_spec: Any = None,
        target_world_pose: np.ndarray | None = None,
        pregrasp_clearance_m: float = 0.005,
        approach_clearance_m: float = 0.003,
        extract_clearance_m: float = 0.003,
        allowed_flips: tuple[bool, ...] = (False, True),
        held_object_proxy_source: str = 'none_unchecked',
        require_held_object_check: bool = True,
        check_closing_sweep: bool = True,
        early_exit: bool = True,
    ) -> UnifiedGraspPlanResult:
        ...

    def close(self) -> None:
        ...


class SelfGraspPlannerAdapter:
    """自研 GraspPlanner6D 薄适配器（严格透传原 plan()，内部绑定 FastConstrainedIK）。"""

    backend_id = 'self_grasp_planner_6d'
    internal_ik_backend = 'dls_constrained_ik'

    def __init__(self, *, table_height_m: float = 0.50, ik_backend: str | None = None):
        if ik_backend is not None and str(ik_backend) != self.internal_ik_backend:
            raise UnsupportedCombinationError(
                f"Planner {self.backend_id!r} internally binds IK solver {self.internal_ik_backend!r} "
                f"(FastConstrainedIK) and cannot be overridden with ik_backend={ik_backend!r}."
            )
        self.planner = GraspPlanner6D(table_height_m=float(table_height_m))

    def check_geometry_applicable(self, grasp: GraspPose6D) -> tuple[bool, str]:
        return self.planner.check_geometry_applicable(grasp)

    def plan_grasp(
        self,
        current_q: np.ndarray,
        grasp: GraspPose6D,
        base_pose: tuple[float, float, float],
        *,
        validator: UsdCollisionValidator,
        scene_body_poses: dict[str, np.ndarray] | None = None,
        target_prim_prefix: str = '',
        target_object_spec: Any = None,
        target_world_pose: np.ndarray | None = None,
        pregrasp_clearance_m: float = 0.005,
        approach_clearance_m: float = 0.003,
        extract_clearance_m: float = 0.003,
        allowed_flips: tuple[bool, ...] = (False, True),
        held_object_proxy_source: str = 'none_unchecked',
        require_held_object_check: bool = True,
        check_closing_sweep: bool = True,
        early_exit: bool = True,
    ) -> UnifiedGraspPlanResult:
        t0 = time.perf_counter()
        plan = self.planner.plan(
            current_q,
            grasp,
            base_pose,
            validator=validator,
            scene_body_poses=(scene_body_poses or {}),
            target_prim_prefix=target_prim_prefix,
            target_object_spec=target_object_spec,
            target_world_pose=target_world_pose,
            pregrasp_clearance_m=pregrasp_clearance_m,
            approach_clearance_m=approach_clearance_m,
            extract_clearance_m=extract_clearance_m,
            early_exit=early_exit,
            allowed_flips=allowed_flips,
            held_object_proxy_source=held_object_proxy_source,
            require_held_object_check=require_held_object_check,
            check_closing_sweep=check_closing_sweep,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stage = classify_self_plan_failure_stage(plan)
        detail = classify_self_plan_failure_detail(plan)
        completeness = assess_trajectory_plan_completeness(
            plan,
            require_held_object_check=True,
            require_closing_sweep=True,
        )
        audit_ok = bool(completeness['independent_audit_valid'])
        return UnifiedGraspPlanResult(
            backend_id=self.backend_id,
            internal_ik_backend=self.internal_ik_backend,
            valid=bool(plan.valid),
            independent_audit_valid=audit_ok,
            reason=str(plan.reason),
            failure_stage=stage,
            flipped_180=bool(plan.flipped_180),
            tcp_pos_err_m=float(plan.tcp_pos_err_m),
            tcp_rot_err_deg=float(plan.tcp_rot_err_deg),
            min_joint_margin_deg=float(plan.min_joint_margin_deg),
            held_object_checked=bool(plan.held_object_checked),
            held_object_proxy_source=str(plan.held_object_proxy_source),
            trajectory_plan=plan,
            pregrasp_validation=plan.pregrasp_validation,
            approach_validation=plan.approach_validation,
            closing_validation=plan.closing_validation,
            extract_validation=plan.extract_validation,
            segments={},
            backend_stage_status={
                'self_planner_valid': bool(plan.valid),
                'failure_stage_detail': detail,
                'verification_mode': completeness['mode'],
            },
            timings_ms={'total_ms': round(dt_ms, 2)},
            raw_plan=plan,
            failure_stage_detail=detail,
            flip_diagnostics=plan.flip_diagnostics,
            eligible_for_execution=bool(completeness['eligible_for_execution']),
            verification_summary=completeness,
        )

    def close(self) -> None:
        return None


class CuRoboGraspPlannerAdapter:
    """cuRobo v2 完整抓取规划器薄适配器（按需加载，内部绑定 MotionPlanner GPU IK，强制保留独立 OBB 审计）。"""

    backend_id = 'curobo_grasp_planner'
    internal_ik_backend = 'curobo_internal_ik'

    def __init__(
        self,
        *,
        table_height_m: float = 0.50,
        ik_backend: str | None = None,
        limit_mode: str = 'comfort',
        collision_sphere_buffer: float = 0.002,
        warmup_iterations: int = 2,
        include_target_in_pregrasp_scene: bool = True,
        **planner_kwargs: Any,
    ):
        if ik_backend is not None and str(ik_backend) != self.internal_ik_backend:
            raise UnsupportedCombinationError(
                f"Planner {self.backend_id!r} internally binds cuRobo MotionPlanner IK ({self.internal_ik_backend!r}) "
                f"and cannot inject external ik_backend={ik_backend!r} (independent curobo_batch_ik is a separate endpoint solver)."
            )
        try:
            import torch
        except ImportError as exc:
            raise ModuleDependencyError(
                "Planner 'curobo_grasp_planner' requires PyTorch + CUDA + project-local third_party/curobo "
                "(use env_curobo with PYTHONPATH=$PWD/third_party/curobo:$PWD)."
            ) from exc
        if not torch.cuda.is_available():
            raise ModuleDependencyError("Planner 'curobo_grasp_planner' requires CUDA GPU, but torch.cuda.is_available() is False.")
        try:
            from mobile_manipulator.planning.curobo.grasp_planner import CuRoboGraspPlanner
        except Exception as exc:
            raise ModuleDependencyError(
                f"Planner 'curobo_grasp_planner' cannot import project-local third_party/curobo: {exc}"
            ) from exc

        self._l1_checker = GraspPlanner6D(table_height_m=float(table_height_m))
        self.include_target_in_pregrasp_scene = bool(include_target_in_pregrasp_scene)
        self.planner = CuRoboGraspPlanner(
            limit_mode=str(limit_mode),
            collision_sphere_buffer=float(collision_sphere_buffer),
            warmup_iterations=int(warmup_iterations),
            **planner_kwargs,
        )
        self.curobo_path = self.planner.curobo_path
        self.curobo_version = self.planner.curobo_version

    def check_geometry_applicable(self, grasp: GraspPose6D) -> tuple[bool, str]:
        return self._l1_checker.check_geometry_applicable(grasp)

    def plan_grasp(
        self,
        current_q: np.ndarray,
        grasp: GraspPose6D,
        base_pose: tuple[float, float, float],
        *,
        validator: UsdCollisionValidator,
        scene_body_poses: dict[str, np.ndarray] | None = None,
        target_prim_prefix: str = '',
        target_object_spec: Any = None,
        target_world_pose: np.ndarray | None = None,
        pregrasp_clearance_m: float = 0.005,
        approach_clearance_m: float = 0.003,
        extract_clearance_m: float = 0.003,
        allowed_flips: tuple[bool, ...] = (False, True),
        held_object_proxy_source: str = 'none_unchecked',
        require_held_object_check: bool = True,
        check_closing_sweep: bool = True,
        early_exit: bool = True,
        reload_scene: bool = True,
    ) -> UnifiedGraspPlanResult:
        _ = early_exit  # cuRobo 内部固定按段串行失败即退
        res = self.planner.plan_grasp(
            current_q,
            grasp,
            base_pose,
            validator=validator,
            scene_body_poses=(scene_body_poses or {}),
            target_prim_prefix=target_prim_prefix,
            target_object_spec=target_object_spec,
            target_world_pose=target_world_pose,
            pregrasp_clearance_m=pregrasp_clearance_m,
            approach_clearance_m=approach_clearance_m,
            extract_clearance_m=extract_clearance_m,
            allowed_flips=allowed_flips,
            held_object_proxy_source=held_object_proxy_source,
            require_held_object_check=require_held_object_check,
            check_closing_sweep=check_closing_sweep,
            include_target_in_pregrasp_scene=self.include_target_in_pregrasp_scene,
            reload_scene=reload_scene,
        )
        tp = res.to_trajectory_plan_compatible()
        completeness = assess_trajectory_plan_completeness(
            tp,
            require_held_object_check=True,
            require_closing_sweep=True,
        )
        return UnifiedGraspPlanResult(
            backend_id=self.backend_id,
            internal_ik_backend=self.internal_ik_backend,
            valid=bool(res.valid),
            independent_audit_valid=bool(res.independent_audit_valid and completeness['independent_audit_valid']),
            reason=str(res.reason),
            failure_stage=str(res.failure_stage),
            flipped_180=bool(res.flipped_180),
            tcp_pos_err_m=float(res.tcp_pos_err_m),
            tcp_rot_err_deg=float(res.tcp_rot_err_deg),
            min_joint_margin_deg=float(res.min_joint_margin_deg),
            held_object_checked=bool(res.held_object_checked),
            held_object_proxy_source=str(res.held_object_proxy_source),
            trajectory_plan=tp,
            pregrasp_validation=res.pregrasp_validation,
            approach_validation=res.approach_validation,
            closing_validation=res.closing_validation,
            extract_validation=res.extract_validation,
            segments=dict(res.segments),
            backend_stage_status=dict(res.curobo_stage_status),
            timings_ms=dict(res.timings_ms),
            raw_plan=res,
            failure_stage_detail=str(res.failure_stage),
            eligible_for_execution=bool(res.valid and completeness['eligible_for_execution']),
            verification_summary=completeness,
        )

    def close(self) -> None:
        if getattr(self, 'planner', None) is not None:
            self.planner.destroy()
            self.planner = None


def create_grasp_planner(planner_id: str, **kwargs: Any):
    """按稳定 ID 构造可切换完整抓取规划器（严禁静默降级或忽略非法 ik_backend 覆盖）。"""
    pid = str(planner_id).strip()
    if pid == 'self_grasp_planner_6d':
        return SelfGraspPlannerAdapter(**kwargs)
    if pid == 'curobo_grasp_planner':
        return CuRoboGraspPlannerAdapter(**kwargs)
    raise ModuleConfigError(
        f"Unknown grasp planner {planner_id!r}; available planners: ('self_grasp_planner_6d', 'curobo_grasp_planner')."
    )


GRASP_PLANNING_CATEGORY = CategorySpec(
    category_id='grasp_planning',
    order=9,
    title_zh='完整抓取轨迹规划',
    package_path='mobile_manipulator/planning/',
    summary_zh='自研纯 CPU 6-DoF 分段抓取规划器与项目内 cuRobo v2 GPU 绕障轨迹优化规划器（均强制独立 OBB 审计）。',
    switchable_via_config=True,
    options=(
        ModuleOption(
            option_id='self_grasp_planner_6d',
            category_id='grasp_planning',
            title_zh='自研 6-DoF 分段抓取规划器（默认基线）',
            summary_zh='基于内部 FastConstrainedIK 求解预抓/抓取/微抬/水平抽出/外抬航点，并经 UsdCollisionValidator 15 轴 OBB 校验。',
            impl_path='mobile_manipulator/planning/self_grasp_planner.py::GraspPlanner6D（适配层 planning/grasp_planners.py）',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='current_q、GraspPose6D、base_pose、UsdCollisionValidator、在线持物代理',
            outputs_zh='UnifiedGraspPlanResult（封装 TrajectoryPlan + 全阶段 ValidationResult）',
            env_deps_zh='基础环境（纯 NumPy + SciPy，单候选约 0.3–0.5 s）',
            limitations_zh='内部固定绑定 dls_constrained_ik；自由段使用固定前向过渡点 q_transit，无 3D 全局绕障能力',
            example_zh="create_grasp_planner('self_grasp_planner_6d', table_height_m=0.50)",
        ),
        ModuleOption(
            option_id='curobo_grasp_planner',
            category_id='grasp_planning',
            title_zh='cuRobo v2 GPU 多阶段绕障规划器',
            summary_zh='基于项目内 third_party/curobo 的 PRM + B-spline 轨迹优化，支持动态平行指球、attached_object 持物抽出、3D 绕障与强制独立 OBB 审计。',
            impl_path='mobile_manipulator/planning/curobo/grasp_planner.py::CuRoboGraspPlanner（适配层 planning/grasp_planners.py）',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='current_q、GraspPose6D、base_pose、UsdCollisionValidator、在线持物代理',
            outputs_zh='UnifiedGraspPlanResult（封装 CuRoboGraspPlanResult + 分段稠密轨迹 + 独立 OBB 审计）',
            env_deps_zh='env_curobo（CUDA GPU + PYTHONPATH=$PWD/third_party/curobo:$PWD，RTX 2060 单候选热身约 4–5 s）',
            limitations_zh='内部固定绑定 cuRobo MotionPlanner IK（不接受外部独立 IK 注入）；球模型与 OBB 存在差异，须以独立 OBB 审计为最终放行门',
            example_zh="create_grasp_planner('curobo_grasp_planner', collision_sphere_buffer=0.002)",
        ),
        ModuleOption(
            option_id='curobo_known_qpre_cspace',
            category_id='grasp_planning',
            title_zh='cuRobo 指定已知 q_pre 构型保持规划（第六批实验索引）',
            summary_zh='通过覆写 plan_pose_free 将自由段改为 plan_cspace，确保到达已知预抓构型 q_pre（不能单独保证后续抓持锁支）。',
            impl_path='launch/experiments/exp09_batch6/chains.py::Planner（仅索引，不从公共包导入）',
            availability='historical_experiment',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='标准 plan_grasp 输入 + 已知合法 q_pre',
            outputs_zh='CuRoboGraspPlanResult',
            env_deps_zh='env_curobo',
            limitations_zh='仅覆盖自由段到 q_pre；第六批已验证 4 例成功但未纳入默认规划器',
            example_zh='见 launch/experiments/exp09_batch6/COMMAND.md',
        ),
    ),
    notes_zh='若通过配置对某规划器传入与其内部绑定不符的 ik_backend，将直接抛出 UnsupportedCombinationError。',
)

__all__ = [
    'GraspPlanner6D',
    'UnifiedGraspPlanResult',
    'BaseGraspPlanner',
    'SelfGraspPlannerAdapter',
    'CuRoboGraspPlannerAdapter',
    'classify_self_plan_failure_stage',
    'create_grasp_planner',
    'GRASP_PLANNING_CATEGORY',
]

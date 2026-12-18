"""最小通用 6-DoF 抓取候选接口与夹爪坐标系适配器。

设计目标（避免过度抽象，直接服务传统解析几何基线与后续外部论文方法接入）：
1. 统一在线输入契约 `GraspObservationInput`：严格只含在线可观测传感器/融合状态，禁止动态物体三维真值；
2. 统一方法无关候选输出 `GraspCandidateProposal`：覆盖抓取中心、旋转矩阵、接近方向、闭合方向、预测夹持宽度、
   原始质量分、坐标系与单位、候选唯一 ID/来源及原始夹爪约定；
   - 不强制外部方法先经过圆柱/长方体几何拟合；
   - 不强制外部方法必须经过 RM4D 或现有 `fast_score` 预筛才能生成候选；
3. 显式夹爪帧与 TCP 转换器 `GripperFrameAdapter`：
   - 严禁把外部网络（Contact-GraspNet / GraspNet-1B / VGN / GIGA / AnyGrasp 等）输出的 6-DoF 姿态未经转换
     直接送入当前 xArm6 平行夹爪规划器/执行器；
   - 统一负责坐标系变换（camera/task -> world）、局部轴重排、掌基/指基到夹持中心平移、有效指长与
     88 mm 最大开口（规划上限 80 mm）约束及基于估计几何或点云后缘的 `extract_clear_x_m` 计算；
4. 四阶段独立对照评估 `evaluate_proposals_four_stages(...)`：
   - Stage 1: 方法原始输出候选（`raw_proposals`）
   - Stage 2: 统一夹爪适配与 L1/可选预筛后候选（`gripper_adapted`）
   - Stage 3: 统一运动学、碰撞与持物出架轨迹规划结果（`planned`）
   - Stage 4: 统一完整 PhysX 执行与离线复核挂接位（`executed`）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any, Protocol, Sequence

import numpy as np

from mobile_manipulator.tasks.grasp_executor_6dof import (
    DEFAULT_TCP_OFFSET_Z_M,
    GraspPlanner6D,
    GraspPose6D,
    MAX_SAFE_GRASP_WIDTH_M,
    PARALLEL_FINGER_MAX_GAP_M,
    TrajectoryPlan,
    UsdCollisionValidator,
    build_grasp_rotation,
    compute_adaptive_pregrasp_opening,
)
from mobile_manipulator.perception.observed_grasp_candidates import (
    LINK6_COLLIDER_LOCAL_MAX,
    SingleViewGeometryEstimate,
)


# ---------------------------------------------------------------------------
# 1. 夹爪坐标系与几何约定表（禁止盲目透传外部抓姿）
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GripperConvention:
    """描述某一抓取方法输出的局部抓取坐标系与物理夹爪几何约定。

    注：
    - `approach_axis` / `closing_axis` 取值为 `('+x', '-x', '+y', '-y', '+z', '-z')`，
      表示在方法原生抓取旋转矩阵 R 的哪一列对应“指向物体的接近方向”与“两指开合方向”；
    - `origin_type`:
        * `'grasp_center'`：原点位于两指夹持接触中心；
        * `'palm_base'`   ：原点位于夹爪掌基/法兰面，沿 `+approach` 偏移 `origin_to_grasp_center_m` 到夹持中心；
        * `'finger_base'` ：原点位于指根，沿 `+approach` 偏移 `depth`（或默认 `origin_to_grasp_center_m`）到夹持中心；
    - 外部仓库预设值基于论文与官方文档整理，实际拉仓首次接入时必须结合对方可视化函数实测复核！
    """
    name: str
    approach_axis: str
    closing_axis: str
    origin_type: str = 'grasp_center'
    origin_to_grasp_center_m: float = 0.0
    max_opening_m: float = 0.080
    finger_depth_m: float = 0.058
    requires_checkout_visual_verification: bool = False
    notes: str = ''


GRIPPER_CONVENTIONS: dict[str, GripperConvention] = {
    'xarm_parallel_internal': GripperConvention(
        name='xarm_parallel_internal',
        approach_axis='+z',
        closing_axis='+y',
        origin_type='grasp_center',
        origin_to_grasp_center_m=0.0,
        max_opening_m=PARALLEL_FINGER_MAX_GAP_M,
        finger_depth_m=0.05885,  # fingertip 0.162 - link6 palm front 0.10315
        requires_checkout_visual_verification=False,
        notes='本平台 xArm6 平行夹爪内部约定（Z=approach, Y=closing, 原点=夹持中心）。',
    ),
    'contact_graspnet_panda': GripperConvention(
        name='contact_graspnet_panda',
        approach_axis='+z',
        closing_axis='+x',
        origin_type='palm_base',
        origin_to_grasp_center_m=0.1034,  # Franka Panda palm_base -> fingertip grasp center
        max_opening_m=0.080,
        finger_depth_m=0.050,
        requires_checkout_visual_verification=True,
        notes='Contact-GraspNet / ACRONYM Franka Panda 约定（Z=approach, X=closing, 原点在掌基）；首次接入须可视化复核。',
    ),
    'graspnet_1b_api': GripperConvention(
        name='graspnet_1b_api',
        approach_axis='+x',
        closing_axis='+y',
        origin_type='finger_base',
        origin_to_grasp_center_m=0.020,  # 若 proposal 提供 grasp_depth_m 则优先用 depth
        max_opening_m=0.100,
        finger_depth_m=0.040,
        requires_checkout_visual_verification=True,
        notes='GraspNet-1Billion / AnyGrasp graspnetAPI 约定（X=approach, Y=closing, 含 depth）；首次接入须用 plot_gripper_pro_max 实测核验。',
    ),
    'vgn_giga_panda': GripperConvention(
        name='vgn_giga_panda',
        approach_axis='+z',
        closing_axis='+y',
        origin_type='grasp_center',
        origin_to_grasp_center_m=0.0,
        max_opening_m=0.080,
        finger_depth_m=0.050,
        requires_checkout_visual_verification=True,
        notes='ETHZ VGN / UT-Austin GIGA Franka Panda 约定（Z=approach, Y=closing, 原点在指尖中心）；首次接入须用 panda_grasp.py 核验。',
    ),
}


def _extract_signed_axis(R: np.ndarray, axis_spec: str) -> np.ndarray:
    sign = -1.0 if axis_spec.startswith('-') else 1.0
    col_map = {'x': 0, 'y': 1, 'z': 2}
    ax = axis_spec.lstrip('+-').lower()
    if ax not in col_map:
        raise ValueError(f'Invalid axis_spec {axis_spec!r}')
    v = sign * np.asarray(R[:, col_map[ax]], dtype=np.float64)
    n = float(np.linalg.norm(v))
    if n < 1e-8:
        raise ValueError(f'Degenerate rotation column for {axis_spec!r}')
    return v / n


# ---------------------------------------------------------------------------
# 2. 在线零真值输入与通用抓取候选输出
# ---------------------------------------------------------------------------

@dataclass
class GraspObservationInput:
    """抓取候选生成器的最小在线输入（严格不含动态物体三维真值或资产 ID）。"""
    target_points_w: np.ndarray
    obstacle_points_w: np.ndarray
    base_pose_w: tuple[float, float, float]
    camera_poses_w: tuple[np.ndarray, ...] = ()
    floor_z_m: float = 0.50
    shelf_front_edge_x: float = 0.90
    shelf_clearance_m: float = 0.35
    retract_mode: str = 'shelf_extract'
    target_class: str = 'unknown'
    # 以下均为可选在线表示：外部网络完全可以忽略 est_geometry 而直接消费点云或 view_frames_history
    est_geometry: SingleViewGeometryEstimate | None = None
    local_grid: Any = None
    view_frames_history: tuple[dict[str, Any], ...] = ()
    task_frame: Any = None
    T_world_camera_latest: np.ndarray | None = None
    gripper_max_opening_m: float = PARALLEL_FINGER_MAX_GAP_M
    gripper_max_safe_width_m: float = MAX_SAFE_GRASP_WIDTH_M


@dataclass(frozen=True)
class GraspCandidateProposal:
    """方法无关的通用 6-DoF 抓取候选表示（供解析几何、点云网络、体素/TSDF 网络统一输出）。"""
    candidate_id: str
    source_method: str
    grasp_center: tuple[float, float, float]
    approach_dir: tuple[float, float, float]
    closing_dir: tuple[float, float, float]
    predicted_width_m: float
    frame_id: str = 'world'            # 'world' | 'task' | 'camera'
    units: str = 'm'                   # 仅允许 'm' 或显式 'mm'（适配器自动归一化到 m）
    rotation_matrix_3x3: tuple[tuple[float, float, float], ...] | None = None
    raw_quality_score: float | None = None
    grasp_depth_m: float | None = None
    gripper_convention: str = 'xarm_parallel_internal'
    # 可选的直接提供给适配器计算抽出/掌部参数的局部元数据（严格纯在线量）
    pregrasp_opening_m: float | None = None
    tcp_offset_z_m: float | None = None
    extract_clear_x_m: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def resolved_rotation_matrix(self) -> np.ndarray:
        if self.rotation_matrix_3x3 is not None:
            return np.asarray(self.rotation_matrix_3x3, dtype=np.float64)
        return build_grasp_rotation(
            np.asarray(self.approach_dir, dtype=np.float64),
            np.asarray(self.closing_dir, dtype=np.float64),
        )


class GraspGeneratorProtocol(Protocol):
    """可插拔抓取候选生成器最小协议（不强制几何拟合或 RM4D 预筛）。"""
    name: str

    def generate(self, obs: GraspObservationInput) -> list[GraspCandidateProposal]:
        ...


# ---------------------------------------------------------------------------
# 3. 显式夹爪与坐标系适配器（外部抓姿 -> 本平台 GraspPose6D）
# ---------------------------------------------------------------------------

@dataclass
class AdaptedGraspCandidate:
    """经 GripperFrameAdapter 转换并校验后的平台标准候选。"""
    proposal: GraspCandidateProposal
    grasp: GraspPose6D | None
    adapted_ok: bool
    reject_reason: str
    l1_ok: bool
    l1_reason: str
    world_grasp_center: tuple[float, float, float] | None = None
    world_approach_dir: tuple[float, float, float] | None = None
    world_closing_dir: tuple[float, float, float] | None = None
    adapted_tcp_offset_z_m: float | None = None
    adapted_extract_clear_x_m: float | None = None


class GripperFrameAdapter:
    """将任意来源的 `GraspCandidateProposal` 安全、显式转换为本平台 xArm6 平行夹爪 `GraspPose6D`。"""

    def __init__(
        self,
        *,
        conventions: dict[str, GripperConvention] | None = None,
        pregrasp_margin_m: float = 0.022,
        extract_safety_margin_m: float = 0.045,
        default_tcp_offset_z_m: float = DEFAULT_TCP_OFFSET_Z_M,
        max_tcp_offset_z_m: float = 0.155,
    ):
        self.conventions = dict(GRIPPER_CONVENTIONS)
        if conventions:
            self.conventions.update(conventions)
        self.pregrasp_margin_m = float(pregrasp_margin_m)
        self.extract_safety_margin_m = float(extract_safety_margin_m)
        self.default_tcp_offset_z_m = float(default_tcp_offset_z_m)
        self.max_tcp_offset_z_m = float(max_tcp_offset_z_m)

    def _frame_to_world(
        self,
        frame_id: str,
        obs: GraspObservationInput,
    ) -> np.ndarray:
        if frame_id == 'world':
            return np.eye(4, dtype=np.float64)
        if frame_id == 'camera':
            if obs.T_world_camera_latest is not None:
                return np.asarray(obs.T_world_camera_latest, dtype=np.float64)
            if obs.camera_poses_w:
                return np.asarray(obs.camera_poses_w[-1], dtype=np.float64)
            raise ValueError("Proposal frame_id='camera' requires obs.T_world_camera_latest or obs.camera_poses_w")
        if frame_id == 'task':
            if obs.task_frame is not None:
                p0 = obs.task_frame.task_to_world_points(np.zeros((1, 3), dtype=np.float64))[0]
                px = obs.task_frame.task_to_world_points(np.array([[1.0, 0.0, 0.0]], dtype=np.float64))[0] - p0
                py = obs.task_frame.task_to_world_points(np.array([[0.0, 1.0, 0.0]], dtype=np.float64))[0] - p0
                pz = obs.task_frame.task_to_world_points(np.array([[0.0, 0.0, 1.0]], dtype=np.float64))[0] - p0
                T = np.eye(4, dtype=np.float64)
                T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = px, py, pz, p0
                return T
            return np.eye(4, dtype=np.float64)
        raise ValueError(f'Unsupported frame_id={frame_id!r}')

    def _compute_tail_extract_clear_x(
        self,
        gc_w: np.ndarray,
        obs: GraspObservationInput,
    ) -> float:
        """基于在线估计物体后边界或实测目标点云 +X 最远点计算安全出架目标 X（不依赖圆柱/长方体拟合）。"""
        max_x_candidates = [float(gc_w[0]) + 0.030]  # 保守最小后半厚 30 mm
        if obs.est_geometry is not None and obs.est_geometry.valid and obs.est_geometry.est_center_w is not None and obs.est_geometry.est_size_xyz is not None:
            ec = obs.est_geometry.est_center_w
            dx, dy, _ = obs.est_geometry.est_size_xyz
            hx = 0.5 * (abs(math.cos(obs.est_geometry.est_yaw_rad)) * float(dx) + abs(math.sin(obs.est_geometry.est_yaw_rad)) * float(dy))
            max_x_candidates.append(float(ec[0]) + hx)
        if obs.target_points_w is not None and len(obs.target_points_w) > 0:
            max_x_candidates.append(float(np.percentile(obs.target_points_w[:, 0], 99)))
        est_back_x = max(max_x_candidates)
        rear_tail_x = max(0.0, est_back_x - float(gc_w[0]))
        return float(obs.shelf_front_edge_x - rear_tail_x - self.extract_safety_margin_m)

    def _compute_adaptive_tcp_z(
        self,
        gc_w: np.ndarray,
        app_w: np.ndarray,
        obs: GraspObservationInput,
    ) -> float:
        """为未指定 tcp_offset_z_m 的外部抓姿按在线点云或估计 OBB 自适应留出 5 mm 掌部净空。"""
        back_dir = -app_w
        protrusion_back = 0.0
        if obs.est_geometry is not None and obs.est_geometry.valid and obs.est_geometry.est_center_w is not None and obs.est_geometry.est_size_xyz is not None:
            T_est = obs.est_geometry.world_pose_matrix()
            R_est = T_est[:3, :3]
            half = 0.5 * np.asarray(obs.est_geometry.est_size_xyz, dtype=np.float64)
            c_rel = T_est[:3, 3] - gc_w
            protrusion_back = max(
                protrusion_back,
                float(np.dot(c_rel, back_dir))
                + abs(float(np.dot(R_est[:, 0], back_dir))) * float(half[0])
                + abs(float(np.dot(R_est[:, 1], back_dir))) * float(half[1])
                + abs(float(np.dot(R_est[:, 2], back_dir))) * float(half[2]),
            )
        elif obs.target_points_w is not None and len(obs.target_points_w) > 0:
            proj = (obs.target_points_w - gc_w[None, :]) @ back_dir
            protrusion_back = max(protrusion_back, float(np.percentile(proj, 98)))

        palm_front_z = float(LINK6_COLLIDER_LOCAL_MAX[2])  # 0.10315 m
        req_tcp = palm_front_z + protrusion_back + 0.005
        return float(np.clip(max(self.default_tcp_offset_z_m, req_tcp), self.default_tcp_offset_z_m, self.max_tcp_offset_z_m))

    def adapt(
        self,
        proposal: GraspCandidateProposal,
        obs: GraspObservationInput,
        *,
        planner: GraspPlanner6D | None = None,
    ) -> AdaptedGraspCandidate:
        if proposal.gripper_convention not in self.conventions:
            return AdaptedGraspCandidate(
                proposal=proposal, grasp=None, adapted_ok=False,
                reject_reason=f'unknown_gripper_convention:{proposal.gripper_convention}',
                l1_ok=False, l1_reason='adapter_rejected',
            )
        conv = self.conventions[proposal.gripper_convention]
        scale = 0.001 if proposal.units == 'mm' else (1.0 if proposal.units == 'm' else None)
        if scale is None:
            return AdaptedGraspCandidate(
                proposal=proposal, grasp=None, adapted_ok=False,
                reject_reason=f'unsupported_units:{proposal.units}',
                l1_ok=False, l1_reason='adapter_rejected',
            )

        T_w_f = self._frame_to_world(proposal.frame_id, obs)
        R_w_f = T_w_f[:3, :3]
        t_w_f = T_w_f[:3, 3]

        p_f = np.asarray(proposal.grasp_center, dtype=np.float64) * scale
        if proposal.rotation_matrix_3x3 is not None:
            R_f = np.asarray(proposal.rotation_matrix_3x3, dtype=np.float64)
            app_f = _extract_signed_axis(R_f, conv.approach_axis)
            cls_f = _extract_signed_axis(R_f, conv.closing_axis)
        else:
            # 若未提供 3x3 旋转矩阵，默认 proposal 的 approach_dir / closing_dir 已明确给出物理方向
            app_f = np.asarray(proposal.approach_dir, dtype=np.float64)
            cls_f = np.asarray(proposal.closing_dir, dtype=np.float64)
            app_f /= max(float(np.linalg.norm(app_f)), 1e-9)
            cls_f = cls_f - float(np.dot(cls_f, app_f)) * app_f
            cls_f /= max(float(np.linalg.norm(cls_f)), 1e-9)

        # 掌基 / 指基 -> 夹持中心平移
        shift_m = 0.0
        if conv.origin_type == 'palm_base':
            shift_m = float(proposal.grasp_depth_m * scale) if proposal.grasp_depth_m is not None else float(conv.origin_to_grasp_center_m)
        elif conv.origin_type == 'finger_base':
            shift_m = float(proposal.grasp_depth_m * scale) if proposal.grasp_depth_m is not None else float(conv.origin_to_grasp_center_m)
        gc_f = p_f + app_f * shift_m

        gc_w = R_w_f @ gc_f + t_w_f
        app_w = R_w_f @ app_f
        app_w /= max(float(np.linalg.norm(app_w)), 1e-9)
        cls_w = R_w_f @ cls_f
        cls_w = cls_w - float(np.dot(cls_w, app_w)) * app_w
        if float(np.linalg.norm(cls_w)) < 1e-6:
            return AdaptedGraspCandidate(
                proposal=proposal, grasp=None, adapted_ok=False,
                reject_reason='collinear_approach_and_closing',
                l1_ok=False, l1_reason='adapter_rejected',
            )
        cls_w /= float(np.linalg.norm(cls_w))

        width_m = float(proposal.predicted_width_m) * scale
        if width_m <= 0.0:
            return AdaptedGraspCandidate(
                proposal=proposal, grasp=None, adapted_ok=False,
                reject_reason='non_positive_width',
                l1_ok=False, l1_reason='adapter_rejected',
            )

        if proposal.pregrasp_opening_m is not None:
            pre_open_m = float(proposal.pregrasp_opening_m)
        else:
            w_unc = float(obs.est_geometry.width_uncertainty_m) if (obs.est_geometry is not None and obs.est_geometry.valid) else 0.008
            pre_open_m = compute_adaptive_pregrasp_opening(
                width_m,
                margin_m=self.pregrasp_margin_m + 0.5 * w_unc,
                max_opening_m=obs.gripper_max_opening_m,
            )

        tcp_z = float(proposal.tcp_offset_z_m) if proposal.tcp_offset_z_m is not None else self._compute_adaptive_tcp_z(gc_w, app_w, obs)
        extract_x = float(proposal.extract_clear_x_m) if proposal.extract_clear_x_m is not None else self._compute_tail_extract_clear_x(gc_w, obs)

        grasp = GraspPose6D(
            grasp_center_w=(float(gc_w[0]), float(gc_w[1]), float(gc_w[2])),
            approach_dir_w=(float(app_w[0]), float(app_w[1]), float(app_w[2])),
            closing_axis_w=(float(cls_w[0]), float(cls_w[1]), float(cls_w[2])),
            grasp_width_m=width_m,
            label=f'{proposal.source_method}:{proposal.candidate_id}',
            pregrasp_opening_m=pre_open_m,
            pregrasp_backoff_m=float(proposal.metadata.get('pregrasp_backoff_m', 0.075)),
            lift_height_m=0.13,
            tcp_offset_z_m=tcp_z,
            retract_mode=obs.retract_mode,
            micro_lift_m=0.04,
            shelf_front_edge_x=float(obs.shelf_front_edge_x),
            extract_clear_x_m=extract_x,
            extract_step_m=0.03,
            post_extract_lift_m=0.12,
        )

        if planner is not None:
            l1_ok, l1_rsn = planner.check_geometry_applicable(grasp)
        else:
            l1_ok = (width_m <= obs.gripper_max_safe_width_m)
            l1_rsn = 'ok' if l1_ok else f'width_{width_m*1000:.1f}mm_exceeds_max'

        return AdaptedGraspCandidate(
            proposal=proposal,
            grasp=grasp,
            adapted_ok=True,
            reject_reason='ok',
            l1_ok=bool(l1_ok),
            l1_reason=str(l1_rsn),
            world_grasp_center=grasp.grasp_center_w,
            world_approach_dir=grasp.approach_dir_w,
            world_closing_dir=grasp.closing_axis_w,
            adapted_tcp_offset_z_m=round(tcp_z, 5),
            adapted_extract_clear_x_m=round(extract_x, 4),
        )


# ---------------------------------------------------------------------------
# 4. 四阶段解耦比较管线（原始抓姿 -> 夹爪适配 -> 统一规划 -> 完整物理执行挂接）
# ---------------------------------------------------------------------------

@dataclass
class PlannedProposalItem:
    adapted: AdaptedGraspCandidate
    plan: TrajectoryPlan
    pre_rank: int
    rm4d_score: float | None = None
    palm_gap_mm: float | None = None


@dataclass
class FourStageEvaluationResult:
    """支持独立比较任意抓取方法在 4 个解耦阶段的表现（不强制 RM4D 预筛）。"""
    source_method: str
    n_stage1_raw_proposals: int
    n_stage2_adapted_ok: int
    n_stage2_l1_pass: int
    n_stage2_prefilter_pass: int
    n_stage3_entered_plan: int
    n_stage3_plan_feasible: int
    stage2_reject_reasons: dict[str, int]
    stage3_failure_stages: dict[str, int]
    planned_feasible: list[PlannedProposalItem]
    timings_ms: dict[str, float]


def evaluate_proposals_four_stages(
    proposals: Sequence[GraspCandidateProposal],
    obs: GraspObservationInput,
    *,
    adapter: GripperFrameAdapter,
    planner: GraspPlanner6D,
    validator: UsdCollisionValidator,
    q_plan_start: np.ndarray,
    k_plan_budget: int = 16,
    rm4d: Any = None,
    rm4d_min_threshold: float | None = None,
    use_method_raw_score_order: bool = True,
    target_object_spec: Any = None,
    target_world_pose: np.ndarray | None = None,
    validator_scene_poses: dict[str, np.ndarray] | None = None,
    validator_target_prefix: str = '',
) -> FourStageEvaluationResult:
    """在统一夹爪适配与运动规划器下，独立评测任意方法输出的候选列表。

    - 若 `rm4d_min_threshold is None`，不强制启用 RM4D 预筛（完全尊重外部方法原始候选排序）；
    - 若 `use_method_raw_score_order=True`，按方法自身 `raw_quality_score` 降序截取预算 `k_plan_budget`，
      便于公平对比“外部网络原生排序”与“RM4D/混合排序”。
    """
    t0 = time.perf_counter()
    source_name = proposals[0].source_method if proposals else 'empty'
    rej_reasons: dict[str, int] = {}
    adapted_ok_list: list[AdaptedGraspCandidate] = []
    l1_pass_list: list[AdaptedGraspCandidate] = []

    for prop in proposals:
        ad = adapter.adapt(prop, obs, planner=planner)
        if not ad.adapted_ok:
            rej_reasons[ad.reject_reason] = rej_reasons.get(ad.reject_reason, 0) + 1
            continue
        adapted_ok_list.append(ad)
        if not ad.l1_ok:
            rk = ad.l1_reason.split('(')[0]
            rej_reasons[f'L1:{rk}'] = rej_reasons.get(f'L1:{rk}', 0) + 1
            continue
        l1_pass_list.append(ad)
    t_adapt_ms = (time.perf_counter() - t0) * 1000.0

    # 可选 RM4D 评分 / 预筛（默认不强制！）
    scored: list[tuple[float, float | None, AdaptedGraspCandidate]] = []
    bx = np.array([[float(obs.base_pose_w[0])]], dtype=np.float64)
    by = np.array([[float(obs.base_pose_w[1])]], dtype=np.float64)
    byaw = float(obs.base_pose_w[2])
    for ad in l1_pass_list:
        assert ad.grasp is not None
        rm_s: float | None = None
        if rm4d is not None:
            rm_s = float(rm4d.query_base_scores(
                np.asarray(ad.grasp.grasp_center_w),
                np.asarray(ad.grasp.approach_dir_w),
                bx, by, base_yaw=byaw, mode='comfort',
            )[0, 0])
            if rm4d_min_threshold is not None and rm_s <= float(rm4d_min_threshold):
                rej_reasons['prefilter:rm4d'] = rej_reasons.get('prefilter:rm4d', 0) + 1
                continue
        if use_method_raw_score_order and ad.proposal.raw_quality_score is not None:
            rank_score = float(ad.proposal.raw_quality_score)
        elif rm_s is not None:
            rank_score = rm_s
        else:
            rank_score = 0.0
        scored.append((rank_score, rm_s, ad))

    scored.sort(key=lambda x: -x[0])
    to_plan = scored[:max(0, int(k_plan_budget))]

    # 若外部方法未提供显式拟合几何，可用实测目标点云 AABB 构造纯在线持物扫掠包围盒
    if target_object_spec is None and obs.est_geometry is not None and obs.est_geometry.valid:
        target_object_spec = obs.est_geometry.to_estimated_spec('estimated_target')
        target_world_pose = obs.est_geometry.world_pose_matrix()

    t_p0 = time.perf_counter()
    stage3_failures: dict[str, int] = {}
    feasible_items: list[PlannedProposalItem] = []
    for rk, (_, rm_s, ad) in enumerate(to_plan, 1):
        assert ad.grasp is not None
        allowed_flips = tuple(ad.proposal.metadata.get('allowed_flips', (False, True)))
        plan = planner.plan(
            q_plan_start, ad.grasp, obs.base_pose_w,
            validator=validator,
            scene_body_poses=(validator_scene_poses or {}),
            target_prim_prefix=validator_target_prefix,
            target_object_spec=target_object_spec,
            target_world_pose=target_world_pose,
            early_exit=True,
            allowed_flips=allowed_flips,
        )
        if plan.valid:
            feasible_items.append(PlannedProposalItem(
                adapted=ad,
                plan=plan,
                pre_rank=rk,
                rm4d_score=rm_s,
                palm_gap_mm=ad.proposal.metadata.get('palm_gap_mm'),
            ))
        else:
            if plan.q_grasp is None:
                st = 'L2_ik'
            elif plan.pregrasp_validation is not None and not plan.pregrasp_validation.valid:
                st = 'L3_transit_pregrasp'
            else:
                rsn = str((plan.approach_validation.reason if plan.approach_validation and not plan.approach_validation.valid else plan.reason) or '')
                if 'micro_lift' in rsn:
                    st = 'L4_micro_lift'
                elif 'extract' in rsn:
                    st = 'L4_shelf_extract'
                elif 'lift' in rsn:
                    st = 'L4_post_lift'
                elif 'approach' in rsn:
                    st = 'L4_approach'
                else:
                    st = f'L4_other:{rsn[:24]}'
            stage3_failures[st] = stage3_failures.get(st, 0) + 1
    t_plan_ms = (time.perf_counter() - t_p0) * 1000.0

    return FourStageEvaluationResult(
        source_method=source_name,
        n_stage1_raw_proposals=len(proposals),
        n_stage2_adapted_ok=len(adapted_ok_list),
        n_stage2_l1_pass=len(l1_pass_list),
        n_stage2_prefilter_pass=len(scored),
        n_stage3_entered_plan=len(to_plan),
        n_stage3_plan_feasible=len(feasible_items),
        stage2_reject_reasons=rej_reasons,
        stage3_failure_stages=stage3_failures,
        planned_feasible=feasible_items,
        timings_ms=dict(
            adapt_ms=round(t_adapt_ms, 2),
            plan_ms=round(t_plan_ms, 2),
            total_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        ),
    )

"""正逆运动学统一入口与可切换独立 IK 适配层（CPU DLS IK / GPU cuRobo BatchIK）。

设计边界：
1. 输入严格明确为世界系法兰目标（`xarm_link6`）、底盘 `(x, y, yaw)`、场景立方体、空夹爪开口及关节种子；
2. 完整保留全部初值分支（`branches`）、原 `q`、翻转标记与来源，避免展平后丢支；
3. 明确区分仅运动学求解（`dls_constrained_ik`）与球模型碰撞批量 IK（`curobo_batch_ik`），
   且所有端点解后续仍须经独立 15 轴 OBB 审计（`requires_independent_obb_audit=True`）；
4. 缺 CUDA/cuRobo 依赖或请求不支持能力（如对纯运动学 DLS 要求场景碰撞检查）时显式报错，禁止静默回退。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Protocol, Sequence

import numpy as np

from mobile_manipulator.contracts.grasp_types import GraspPose6D
from mobile_manipulator.contracts.gripper_geometry import PARALLEL_FINGER_MAX_GAP_M
from mobile_manipulator.contracts.math_utils import _rotmat_to_rotvec
from mobile_manipulator.kinematics.dls_ik import FastConstrainedIK
from mobile_manipulator.modules.spec import (
    CategorySpec,
    ModuleConfigError,
    ModuleDependencyError,
    ModuleOption,
    UnsupportedCombinationError,
)


@dataclass
class IKPoseRequest:
    """独立 IK 求解请求（世界系 xarm_link6 法兰目标，单位 m / rad）。"""
    uid: str
    base_pose_w: tuple[float, float, float]
    flange_pos_w: np.ndarray
    flange_rot_w: np.ndarray
    finger_gap_m: float = PARALLEL_FINGER_MAX_GAP_M
    world_boxes: tuple[dict[str, Any], ...] = ()
    seeds_rad: np.ndarray | None = None
    flip_180: bool | None = None
    endpoint_role: str = ''
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_grasp_pose(
        cls,
        uid: str,
        base_pose_w: tuple[float, float, float],
        grasp: GraspPose6D,
        *,
        flip_180: bool = False,
        pregrasp: bool = False,
        world_boxes: Sequence[dict[str, Any]] = (),
        seeds_rad: np.ndarray | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> 'IKPoseRequest':
        """与 `planning.curobo.batch_ik.Query.grasp` 数学严格一致的端点构造器。"""
        R = grasp.rotation_matrix(flip_180=bool(flip_180))
        backoff = float(grasp.pregrasp_backoff_m) if pregrasp else 0.0
        p = np.asarray(grasp.grasp_center_w, dtype=np.float64) - R[:, 2] * (float(grasp.tcp_offset_z_m) + backoff)
        if not np.allclose(p, grasp.eef_position_w() - R[:, 2] * backoff, atol=1e-7):
            raise ValueError('inconsistent TCP')
        return cls(
            uid=str(uid),
            base_pose_w=(float(base_pose_w[0]), float(base_pose_w[1]), float(base_pose_w[2])),
            flange_pos_w=p,
            flange_rot_w=R,
            finger_gap_m=float(grasp.resolved_pregrasp_opening_m()),
            world_boxes=tuple(world_boxes),
            seeds_rad=(None if seeds_rad is None else np.asarray(seeds_rad, dtype=np.float64)),
            flip_180=bool(flip_180),
            endpoint_role=('pregrasp' if pregrasp else 'grasp'),
            metadata=dict(metadata or {}),
        )


@dataclass(frozen=True)
class IKBranchSolution:
    """单个初值通道返回的关节解及误差/来源记录（绝不丢弃多解或种子归属）。"""
    q_rad: tuple[float, ...]
    success: bool
    feasible: bool
    pos_err_m: float
    rot_err_rad: float
    seed_index: int
    source_backend: str


@dataclass
class IKPoseResult:
    """单个端点的独立 IK 求解汇总结果（完整保留多分支与原始后端对象）。"""
    uid: str
    backend_id: str
    flip_180: bool | None
    endpoint_role: str
    any_success: bool
    any_feasible: bool
    branches: tuple[IKBranchSolution, ...]
    best_q_rad: tuple[float, ...] | None
    verify_only: bool
    collision_checked_by_solver: bool
    requires_independent_obb_audit: bool = True
    solve_ms: float = 0.0
    raw_result: Any = None


class BaseIKSolver(Protocol):
    backend_id: str
    supports_scene_collision: bool

    def solve_batch(self, requests: Sequence[IKPoseRequest], *, verify_only: bool = False) -> list[IKPoseResult]:
        ...

    def solve_one(self, request: IKPoseRequest, *, verify_only: bool = False) -> IKPoseResult:
        ...

    def close(self) -> None:
        ...


class FastConstrainedIKAdapter:
    """纯 NumPy 受限 DLS IK 适配器（仅运动学求解，不做场景碰撞检查）。"""

    backend_id = 'dls_constrained_ik'
    supports_scene_collision = False

    def __init__(
        self,
        *,
        max_iter: int = 180,
        damping: float = 0.04,
        pos_tol: float = 0.0025,
        rot_tol: float = math.radians(1.2),
        require_scene_collision: bool = False,
    ):
        if require_scene_collision:
            raise UnsupportedCombinationError(
                "IK backend 'dls_constrained_ik' (FastConstrainedIK) is kinematic-only and does not check "
                "scene collisions. Use 'curobo_batch_ik' (diagnostic='full') or perform independent OBB audit separately."
            )
        self.ik = FastConstrainedIK()
        self.max_iter = int(max_iter)
        self.damping = float(damping)
        self.pos_tol = float(pos_tol)
        self.rot_tol = float(rot_tol)

    def _default_seeds(self, req: IKPoseRequest) -> np.ndarray:
        bx, by, byaw = req.base_pose_w
        from scipy.spatial.transform import Rotation
        R_root = Rotation.from_euler('z', float(byaw)).as_matrix()
        arm_p = np.array([float(bx), float(by), 0.0]) + R_root @ self.ik.p_off
        rel = np.asarray(req.flange_pos_w, dtype=np.float64) - arm_p
        yaw_seed = float(np.clip(
            math.atan2(rel[1], max(rel[0], 0.05)) - byaw,
            self.ik.limits[0, 0] + 0.08, self.ik.limits[0, 1] - 0.08,
        ))
        return np.array([
            [yaw_seed, -0.30, -1.00, 0.0,  1.15, 0.0],
            [yaw_seed,  0.20, -1.30, 0.0,  1.05, 0.0],
            [yaw_seed, -0.15, -0.70, 0.0, -0.45, 0.0],
            [yaw_seed,  0.15, -1.05, 0.0, -0.55, 0.0],
            [yaw_seed, -0.45, -0.55, 0.0,  0.35, 0.0],
            [yaw_seed, -0.05, -0.45, 0.0, -0.40, 0.0],
        ], dtype=np.float64)

    def solve_one(self, request: IKPoseRequest, *, verify_only: bool = False) -> IKPoseResult:
        return self.solve_batch([request], verify_only=verify_only)[0]

    def solve_batch(self, requests: Sequence[IKPoseRequest], *, verify_only: bool = False) -> list[IKPoseResult]:
        if verify_only and any(r.seeds_rad is None for r in requests):
            raise ValueError('explicit seeds_rad required for verify_only=True')

        out: list[IKPoseResult] = []
        for req in requests:
            t0 = time.perf_counter()
            p_arm, R_arm = self.ik.world_to_arm(req.base_pose_w, req.flange_pos_w, req.flange_rot_w)
            seeds = (
                np.asarray(req.seeds_rad, dtype=np.float64).reshape(-1, 6)
                if req.seeds_rad is not None
                else self._default_seeds(req)
            )
            branches: list[IKBranchSolution] = []
            raw_rows: list[dict[str, Any]] = []
            for s_idx, sd in enumerate(seeds):
                if verify_only:
                    q_in = np.asarray(sd, dtype=np.float64).copy()
                    in_lim = bool(
                        np.all(q_in >= self.ik.limits[:, 0] - 1e-6)
                        and np.all(q_in <= self.ik.limits[:, 1] + 1e-6)
                    )
                    p_fk, R_fk, _ = self.ik.fk_jac(q_in)
                    pe = float(np.linalg.norm(p_arm - p_fk))
                    re = float(np.linalg.norm(_rotmat_to_rotvec(R_arm @ R_fk.T)))
                    ok = bool(in_lim and pe <= self.pos_tol and re <= self.rot_tol)
                    q_sol = q_in
                else:
                    q_sol, ok, pe, re = self.ik.solve(
                        p_arm, R_arm, sd,
                        max_iter=self.max_iter,
                        damping=self.damping,
                        pos_tol=self.pos_tol,
                        rot_tol=self.rot_tol,
                    )
                br = IKBranchSolution(
                    q_rad=tuple(float(v) for v in q_sol),
                    success=bool(ok),
                    feasible=bool(ok),
                    pos_err_m=float(pe),
                    rot_err_rad=float(re),
                    seed_index=int(s_idx),
                    source_backend=self.backend_id,
                )
                branches.append(br)
                raw_rows.append(dict(q=np.asarray(q_sol, dtype=np.float64), ok=bool(ok), pos_err_m=float(pe), rot_err_rad=float(re), seed_index=int(s_idx)))

            best = next((b for b in branches if b.feasible), None)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            out.append(IKPoseResult(
                uid=req.uid,
                backend_id=self.backend_id,
                flip_180=req.flip_180,
                endpoint_role=req.endpoint_role,
                any_success=any(b.success for b in branches),
                any_feasible=any(b.feasible for b in branches),
                branches=tuple(branches),
                best_q_rad=(best.q_rad if best is not None else None),
                verify_only=bool(verify_only),
                collision_checked_by_solver=False,
                requires_independent_obb_audit=True,
                solve_ms=round(dt_ms, 3),
                raw_result=raw_rows,
            ))
        return out

    def close(self) -> None:
        return None


class CuRoboBatchIKAdapter:
    """cuRobo GPU 批量独立 IK 适配器（按需加载 planning.curobo.batch_ik，仅支持空夹爪与立方体环境）。"""

    backend_id = 'curobo_batch_ik'

    def __init__(
        self,
        *,
        capacity: int = 8,
        asset_dir: str | Path | None = None,
        multi_env: bool = True,
        num_seeds: int = 8,
        seed: int = 42,
        diagnostic: str = 'full',
        per_slot: bool = True,
    ):
        try:
            import torch
        except ImportError as exc:
            raise ModuleDependencyError(
                "IK backend 'curobo_batch_ik' requires PyTorch + CUDA + project-local third_party/curobo "
                "(use env_curobo with PYTHONPATH=$PWD/third_party/curobo:$PWD)."
            ) from exc
        if not torch.cuda.is_available():
            raise ModuleDependencyError("IK backend 'curobo_batch_ik' requires CUDA GPU, but torch.cuda.is_available() is False.")
        try:
            from mobile_manipulator.planning.curobo.batch_ik import BatchIK, Query
            from mobile_manipulator.planning.curobo.xarm6_model import GENERATED_CUROBO_ASSETS_DIR, assert_project_local_curobo
            self.curobo_path, self.curobo_version = assert_project_local_curobo()
        except Exception as exc:
            raise ModuleDependencyError(
                f"IK backend 'curobo_batch_ik' cannot import project-local third_party/curobo: {exc}"
            ) from exc

        self._Query = Query
        adir = Path(asset_dir) if asset_dir is not None else (GENERATED_CUROBO_ASSETS_DIR / 'batch_ik_assets')
        adir.mkdir(parents=True, exist_ok=True)
        self.diagnostic = str(diagnostic)
        self.supports_scene_collision = (self.diagnostic == 'full')
        self.solver = BatchIK(
            capacity=int(capacity),
            asset_dir=adir,
            multi_env=bool(multi_env),
            num_seeds=int(num_seeds),
            seed=int(seed),
            diagnostic=self.diagnostic,
            per_slot=bool(per_slot),
        )

    def solve_one(self, request: IKPoseRequest, *, verify_only: bool = False) -> IKPoseResult:
        return self.solve_batch([request], verify_only=verify_only)[0]

    def solve_batch(self, requests: Sequence[IKPoseRequest], *, verify_only: bool = False) -> list[IKPoseResult]:
        if not requests:
            return []
        t0 = time.perf_counter()
        queries = []
        for req in requests:
            if req.metadata.get('attached_object') is not None:
                raise UnsupportedCombinationError(
                    "IK backend 'curobo_batch_ik' supports empty grippers only (no attached_object)."
                )
            boxes = [
                dict(
                    p=np.asarray(b['p'], dtype=np.float64),
                    R=np.asarray(b['R'], dtype=np.float64),
                    size=np.asarray(b['size'], dtype=np.float64),
                )
                for b in req.world_boxes
            ]
            seeds = None if req.seeds_rad is None else np.asarray(req.seeds_rad, dtype=np.float32)
            queries.append(self._Query(
                uid=req.uid,
                base=req.base_pose_w,
                position=np.asarray(req.flange_pos_w, dtype=np.float64),
                rotation=np.asarray(req.flange_rot_w, dtype=np.float64),
                gap=float(req.finger_gap_m),
                boxes=boxes,
                seeds=seeds,
            ))

        raw_sols = self.solver.solve(queries, verify_only=bool(verify_only))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        per_ms = dt_ms / max(1, len(requests))

        out: list[IKPoseResult] = []
        for req, raw in zip(requests, raw_sols):
            vals = np.asarray(raw['values'], dtype=np.float64)
            branches = tuple(
                IKBranchSolution(
                    q_rad=tuple(float(x) for x in row[:6]),
                    success=bool(row[6] > 0.5),
                    feasible=bool(row[7] > 0.5),
                    pos_err_m=float(row[8]),
                    rot_err_rad=float(row[9]),
                    seed_index=int(round(float(row[10]))),
                    source_backend=self.backend_id,
                )
                for row in vals
            )
            best = next((b for b in branches if b.feasible), None)
            if best is None:
                best = next((b for b in branches if b.success), None)
            out.append(IKPoseResult(
                uid=req.uid,
                backend_id=self.backend_id,
                flip_180=req.flip_180,
                endpoint_role=req.endpoint_role,
                any_success=any(b.success for b in branches),
                any_feasible=any(b.feasible for b in branches),
                branches=branches,
                best_q_rad=(best.q_rad if best is not None else None),
                verify_only=bool(verify_only),
                collision_checked_by_solver=(self.diagnostic == 'full'),
                requires_independent_obb_audit=True,
                solve_ms=round(per_ms, 3),
                raw_result=raw,
            ))
        return out

    def close(self) -> None:
        if getattr(self, 'solver', None) is not None:
            self.solver.close()
            self.solver = None


def create_ik_solver(backend_id: str, **kwargs: Any):
    """按稳定 ID 构造可切换独立 IK 求解器（严禁静默替换或忽略非法参数）。"""
    bid = str(backend_id).strip()
    if bid == 'dls_constrained_ik':
        return FastConstrainedIKAdapter(**kwargs)
    if bid == 'curobo_batch_ik':
        return CuRoboBatchIKAdapter(**kwargs)
    if bid == 'urdf_arm_chain_fk':
        raise UnsupportedCombinationError(
            "'urdf_arm_chain_fk' only provides FK and geometric Jacobian, not an IK solver."
        )
    raise ModuleConfigError(
        f"Unknown IK backend {backend_id!r}; available switchable IK backends: ('dls_constrained_ik', 'curobo_batch_ik')."
    )


IK_CATEGORY = CategorySpec(
    category_id='ik',
    order=7,
    title_zh='正逆运动学（FK / 独立 IK）',
    package_path='mobile_manipulator/kinematics/',
    summary_zh='URDF 正运动学/雅可比、纯 CPU 受限 DLS IK 与 GPU 批量 cuRobo BatchIK（含原 q 核验）。',
    switchable_via_config=True,
    options=(
        ModuleOption(
            option_id='urdf_arm_chain_fk',
            category_id='ik',
            title_zh='URDF 固定链 FK / 雅可比',
            summary_zh='从冻结 kinematics_v02.urdf 提取 xArm6 运动学链并计算正运动学与 6×6 几何雅可比。',
            impl_path='mobile_manipulator/kinematics/chain.py::UrdfArmChain（兼容入口 control/arm_kinematics.py）',
            availability='standalone_only',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='关节角 q[6] (rad)',
            outputs_zh='(p_eef, R_eef, J_6x6)',
            env_deps_zh='基础环境（NumPy + SciPy）',
            limitations_zh='仅正运动学与雅可比，不包含 IK 求解器',
            example_zh='from mobile_manipulator.kinematics.chain import UrdfArmChain',
        ),
        ModuleOption(
            option_id='dls_constrained_ik',
            category_id='ik',
            title_zh='自研纯 CPU 受限 DLS IK',
            summary_zh='纯 NumPy 阻尼最小二乘受限 IK，严格锁死 XARM6_COMFORT_LIMITS_DEG，支持显式种子与 verify_only FK 核验。',
            impl_path='mobile_manipulator/kinematics/dls_ik.py::FastConstrainedIK（适配层 kinematics/ik.py::FastConstrainedIKAdapter）',
            availability='configurable',
            verification_status='verified_base_env',
            online_safe=True,
            inputs_zh='IKPoseRequest（世界法兰位姿、底盘 x/y/yaw、可选种子）',
            outputs_zh='IKPoseResult（保留全部种子分支 q、误差与 seed_index）',
            env_deps_zh='基础环境（NumPy + SciPy，无 CUDA/Isaac 依赖）',
            limitations_zh='纯运动学求解，不检查场景或自碰撞，必须配独立 OBB 审计',
            example_zh="create_ik_solver('dls_constrained_ik')",
        ),
        ModuleOption(
            option_id='curobo_batch_ik',
            category_id='ik',
            title_zh='cuRobo GPU 批量独立 IK',
            summary_zh='基于项目内 third_party/curobo 的 GPU 并行批量 IK，支持 full/self/kin/raw 四档、多环境逐槽开口与 verify_only 原 q 核验。',
            impl_path='mobile_manipulator/planning/curobo/batch_ik.py::BatchIK（适配层 kinematics/ik.py::CuRoboBatchIKAdapter）',
            availability='configurable',
            verification_status='verified_dedicated_env',
            online_safe=True,
            inputs_zh='IKPoseRequest 列表（世界法兰位姿、底盘、立方体环境、空夹爪开口、显式种子）',
            outputs_zh='IKPoseResult 列表（完整保留所有 lane 与 input_seed_index）',
            env_deps_zh='env_curobo（CUDA GPU + PYTHONPATH=$PWD/third_party/curobo:$PWD）',
            limitations_zh='仅支持空夹爪与立方体场景（不支持持物 attached_object），串行调用，球模型结果仍须独立 15 轴 OBB 复核；raw 仅限离线诊断',
            example_zh="create_ik_solver('curobo_batch_ik', capacity=8, num_seeds=8, diagnostic='full')",
        ),
        ModuleOption(
            option_id='stage1_legacy_dls_ik',
            category_id='ik',
            title_zh='阶段一历史顶抓 DLS IK（历史兼容）',
            summary_zh='M0 桌面顶抓阶段使用的 solve_dls_ik（宽容差 6 mm / 2°）。',
            impl_path='mobile_manipulator/tasks/graspability.py::solve_dls_ik',
            availability='historical_experiment',
            verification_status='verified_historical',
            online_safe=True,
            inputs_zh='UrdfArmChain、arm-base 目标位姿、种子、限位',
            outputs_zh='(q, ok, pos_err, rot_err)',
            env_deps_zh='基础环境（NumPy + SciPy）',
            limitations_zh='仅服务 Stage-1 历史环境，不用于 M2A+ 6-DoF 货架抓取',
            example_zh='from mobile_manipulator.tasks.graspability import solve_dls_ik',
        ),
    ),
    notes_zh='完整规划器内部的 IK 绑定由 planning/grasp_planners.py 显式声明，外部独立 IK 仅用于端点批量评估或对照，不得静默注入不兼容规划器。',
)

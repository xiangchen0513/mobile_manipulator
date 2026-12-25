"""16B 预抓轨迹独立安全核验模块（纯 CPU 离线/在线零真值，拦截 GPU 未知边界误放）。

核心职责与设计原则：
1. 独立参与总判定：不依赖 cuRobo GPU 默认碰撞代价放行，在规划输出之后独立核验全部航点及
   相邻航点间的连续运动（按几何位移自适应细分 + 保守半步扫掠包络半径膨胀）；
2. 前置强校验：核查地图契约/哈希、坐标系与底盘站位一致性（复用 `_resolve_esdf_grid_for_base_pose`）、
   轨迹起点、关节顺序、夹指预开口、15H/16A 感知绑定与预抓阶段目标代理启用状态；
3. 多源分层核验：
   - 关节舒适软限位与 URDF 硬限位（复用 `get_joint_limits_rad`）；
   - 非相邻连杆自碰撞与静态固定结构精确 15 轴 OBB SAT（复用 `UsdCollisionValidator`）；
   - 预测目标代理精确解析距离（预抓阶段强制启用）；
   - 三维 ESDF 球心严格三线性查询（复用 `UniformESDFGrid.query_points_detailed`）+
     球体积/扫掠体积体素相交检验（结合 1-Lipschitz 三角不等式，数学确定区分确认碰撞、
     图内未知、图外越界与已知自由）；
4. 四类标准判定（多项原因同时保留）：
   - `INPUT_INVALID`（输入无效）
   - `CONFIRMED_CONFLICT`（确认冲突）
   - `INSUFFICIENT_EVIDENCE`（证据不足）
   - `LIMITED_OFFLINE_PASS`（限定范围离线通过，仅适用于已核验预抓段，绝不直接授权物理提交）
5. 分部位透明统计：按 `fingers`（32 球）、`wrist`（36 球）、`arm_links`（68 球）、`base`（34 球）
   分列球心旧口径与扫掠体积新口径，并明确拆清地图外机械臂后段哪些已有静态/自碰撞 OBB 覆盖、
   哪些缺少传感器动态障碍证据，绝不以整臂统一比例充当放行门槛。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from mobile_manipulator.config import ARM_CONTROL_CFG
from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
)
from mobile_manipulator.kinematics.chain import UrdfArmChain, get_joint_limits_rad
from mobile_manipulator.perception.mappers.esdf_grid import (
    CANONICAL_AXIS_ORDER,
    CANONICAL_SIGN_CONVENTION,
    CANONICAL_UNITS,
    UniformESDFGrid,
    exact_aabb_sdf,
)
from mobile_manipulator.planning.curobo.esdf_scene_adapter import _resolve_esdf_grid_for_base_pose
from mobile_manipulator.planning.curobo.xarm6_model import (
    build_xarm6_collision_spheres_from_usd_cache,
    compute_parallel_finger_spheres_in_link6,
)
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.collision_geometry import world_box
from mobile_manipulator.scene.usd_collision_validator import (
    UsdCollisionValidator,
    _fast_box_separation,
)

STATUS_INPUT_INVALID = 'INPUT_INVALID'
STATUS_CONFIRMED_CONFLICT = 'CONFIRMED_CONFLICT'
STATUS_INSUFFICIENT_EVIDENCE = 'INSUFFICIENT_EVIDENCE'
STATUS_LIMITED_OFFLINE_PASS = 'LIMITED_OFFLINE_PASS'

ALL_VERIFIER_STATUSES: tuple[str, ...] = (
    STATUS_INPUT_INVALID,
    STATUS_CONFIRMED_CONFLICT,
    STATUS_INSUFFICIENT_EVIDENCE,
    STATUS_LIMITED_OFFLINE_PASS,
)

PART_NAMES: tuple[str, ...] = ('fingers', 'wrist', 'arm_links', 'base')
TASK_ZONE_PARTS: tuple[str, ...] = ('fingers', 'wrist')

OUTSIDE_GRID_POLICY_REQUIRE_SENSOR = 'require_sensor_evidence'
OUTSIDE_GRID_POLICY_STATIC_DECLARED = 'static_fixture_only_declared'


def _link_to_part(link_name: str) -> str:
    if link_name in ('xarm_left_finger', 'xarm_right_finger'):
        return 'fingers'
    if link_name == 'xarm_link6':
        return 'wrist'
    if link_name == 'base_footprint':
        return 'base'
    return 'arm_links'


@dataclass(frozen=True)
class PregraspSafetyVerifierConfig:
    """16B 独立预抓轨迹安全核验配置（默认零放宽，不自动放行未知区）。"""

    limit_mode: str = 'comfort'
    limit_tol_rad: float = 1e-4
    start_tol_rad: float = 1e-3
    max_sphere_step_m: float = 0.005
    max_joint_step_rad: float = 0.025
    apply_swept_half_step_pad: bool = True
    static_clearance_m: float = 0.002
    self_clearance_m: float = 0.003
    target_proxy_clearance_m: float = 0.0
    env_esdf_clearance_m: float = 0.0
    collision_sphere_buffer_m: float = 0.002
    require_target_proxy: bool = True
    outside_grid_policy: str = OUTSIDE_GRID_POLICY_REQUIRE_SENSOR
    enable_continuous_subdivision: bool = True
    enable_fixed_base_static_check: bool = True

    def __post_init__(self) -> None:
        if self.outside_grid_policy not in (
            OUTSIDE_GRID_POLICY_REQUIRE_SENSOR,
            OUTSIDE_GRID_POLICY_STATIC_DECLARED,
        ):
            raise ValueError(f'Unsupported outside_grid_policy={self.outside_grid_policy!r}')
        if float(self.max_sphere_step_m) <= 0.0 or float(self.max_joint_step_rad) <= 0.0:
            raise ValueError('max_sphere_step_m and max_joint_step_rad must be positive.')

    def to_dict(self) -> dict[str, Any]:
        return {
            'limit_mode': str(self.limit_mode),
            'limit_tol_rad': float(self.limit_tol_rad),
            'start_tol_rad': float(self.start_tol_rad),
            'max_sphere_step_m': float(self.max_sphere_step_m),
            'max_joint_step_rad': float(self.max_joint_step_rad),
            'apply_swept_half_step_pad': bool(self.apply_swept_half_step_pad),
            'static_clearance_m': float(self.static_clearance_m),
            'self_clearance_m': float(self.self_clearance_m),
            'target_proxy_clearance_m': float(self.target_proxy_clearance_m),
            'env_esdf_clearance_m': float(self.env_esdf_clearance_m),
            'collision_sphere_buffer_m': float(self.collision_sphere_buffer_m),
            'require_target_proxy': bool(self.require_target_proxy),
            'outside_grid_policy': str(self.outside_grid_policy),
            'enable_continuous_subdivision': bool(self.enable_continuous_subdivision),
            'enable_fixed_base_static_check': bool(self.enable_fixed_base_static_check),
        }


class RobotSphereKinematicsModel:
    """与 cuRobo `xarm6_model.py` 与冻结 URDF 严格同源的纯 CPU 170 球前向运动学模型。"""

    def __init__(self, *, collision_sphere_buffer_m: float = 0.002) -> None:
        self.chain = UrdfArmChain(KINEMATICS_URDF, 'base_footprint', 'xarm_link6')
        spheres_map, fidelity_audit = build_xarm6_collision_spheres_from_usd_cache(
            finger_gap_m=PARALLEL_FINGER_MAX_GAP_M,
        )
        self.fidelity_audit = fidelity_audit
        self.collision_sphere_buffer_m = float(collision_sphere_buffer_m)

        self._non_finger_links: tuple[str, ...] = (
            'base_footprint',
            'xarm_link1',
            'xarm_link2',
            'xarm_link3',
            'xarm_link4',
            'xarm_link5',
            'xarm_link6',
        )
        self._link_local_centers: dict[str, np.ndarray] = {}
        self._link_local_radii: dict[str, np.ndarray] = {}
        for lname in self._non_finger_links:
            rows = spheres_map[lname]
            self._link_local_centers[lname] = np.array([s['center'] for s in rows], dtype=np.float64)
            self._link_local_radii[lname] = np.array(
                [float(s['radius']) + self.collision_sphere_buffer_m for s in rows],
                dtype=np.float64,
            )

        self._path_steps: list[tuple[str, bool, np.ndarray, np.ndarray, np.ndarray]] = []
        for link, _parent, _jname, kind, xyz, rpy, axis in self.chain.path:
            R_fix = Rotation.from_euler('xyz', rpy).as_matrix().astype(np.float64)
            ax = np.asarray(axis, dtype=np.float64)
            nrm = float(np.linalg.norm(ax))
            if nrm > 1e-12:
                ax = ax / nrm
            self._path_steps.append((str(link), kind != 'fixed', np.asarray(xyz, dtype=np.float64), R_fix, ax))

        self.sphere_link_names: list[str] = []
        self.sphere_parts: list[str] = []
        for lname in self._non_finger_links:
            cnt = len(self._link_local_radii[lname])
            self.sphere_link_names.extend([lname] * cnt)
            self.sphere_parts.extend([_link_to_part(lname)] * cnt)
        for fname in ('xarm_left_finger', 'xarm_right_finger'):
            self.sphere_link_names.extend([fname] * 16)
            self.sphere_parts.extend(['fingers'] * 16)
        self.num_spheres = len(self.sphere_link_names)

    def compute_world_spheres(
        self,
        q_rad: np.ndarray,
        base_pose_w: Sequence[float],
        finger_gap_m: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """计算 `(170, 4)` 世界系 `[x, y, z, r]` 碰撞球与 `T_world_link6 (4, 4)`。"""
        q = np.asarray(q_rad, dtype=np.float64).reshape(6)
        bx, by, byaw = float(base_pose_w[0]), float(base_pose_w[1]), float(base_pose_w[2])
        cy, sy = math.cos(byaw), math.sin(byaw)
        pos = np.array([bx, by, 0.0], dtype=np.float64)
        R = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

        out = np.empty((self.num_spheres, 4), dtype=np.float64)
        cursor = 0

        def _write(lname: str, p_cur: np.ndarray, R_cur: np.ndarray) -> None:
            nonlocal cursor
            c_loc = self._link_local_centers[lname]
            r_loc = self._link_local_radii[lname]
            m = len(r_loc)
            out[cursor : cursor + m, :3] = c_loc @ R_cur.T + p_cur[None, :]
            out[cursor : cursor + m, 3] = r_loc
            cursor += m

        _write('base_footprint', pos, R)
        j_idx = 0
        for lname, is_mov, xyz, R_fix, ax in self._path_steps:
            pos = pos + R @ xyz
            R = R @ R_fix
            if is_mov:
                ang = float(q[j_idx])
                j_idx += 1
                R = R @ Rotation.from_rotvec(ax * ang).as_matrix()
            if lname in self._link_local_centers:
                _write(lname, pos, R)

        # 左右平行手指（与 link6 固连，0.0 mm 额外膨胀，与 cuRobo 模型一致）
        lf, rf = compute_parallel_finger_spheres_in_link6(float(finger_gap_m))
        for farr in (lf, rf):
            c_f = farr[:, :3].astype(np.float64)
            r_f = farr[:, 3].astype(np.float64)
            m = len(r_f)
            out[cursor : cursor + m, :3] = c_f @ R.T + pos[None, :]
            out[cursor : cursor + m, 3] = r_f
            cursor += m

        T_w_l6 = np.eye(4, dtype=np.float64)
        T_w_l6[:3, :3] = R
        T_w_l6[:3, 3] = pos
        return out, T_w_l6


_CACHED_SPHERE_MODEL: dict[float, RobotSphereKinematicsModel] = {}
_CACHED_ESDF_CREDIBILITY: dict[tuple[str, float], dict[str, Any]] = {}


def get_cached_sphere_model(collision_sphere_buffer_m: float = 0.002) -> RobotSphereKinematicsModel:
    key = round(float(collision_sphere_buffer_m), 6)
    if key not in _CACHED_SPHERE_MODEL:
        _CACHED_SPHERE_MODEL[key] = RobotSphereKinematicsModel(collision_sphere_buffer_m=key)
    return _CACHED_SPHERE_MODEL[key]


def audit_esdf_local_credibility(
    esdf_grid: UniformESDFGrid,
    *,
    lipschitz_tol_m: float | None = None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """17A 局部距离场几何可信度审计（绝不抹平、不取绝对值、不修改原始 esdf_m）。

    对所有有效观测体素（`eff_obs`）检验四类可复算的几何自洽条件：
    1. 后端截断/未传播上限检查（`saturated_cap_mask`）：当后端存在已知 `esdf_max_distance_m`
       （如 nvblox 默认 `2.0 m`）时，达到 `±esdf_max_distance_m` 的体素其幅值不可视作精确净空或穿透；
    2. 6-邻域 1-Lipschitz 局部梯度自洽（`lipschitz_violation_mask` / `sign_jump_violation_mask`）：
       任何精确欧氏有符号距离场在相邻体素间必满足 `|d(a) - d(b)| <= voxel_size + tol`；
       特别捕获掠射角漏种表面站点导致的相邻正负符号跳变（如 B2 `(46,49,8)=+22.36mm` vs `(46,49,7)=-20mm`）；
    3. 正距离上界自洽（`positive_overestimate_mask`）：若体素 `p` 宣称 `esdf(p) > 0`，
       但距最近有效观测非正体素中心 `q (esdf(q) <= 0)` 的欧氏距离 `d_to_nonpos(p) < esdf(p) - tol`，
       则 `esdf(p)` 高估了真实净空，不得用作可靠净空下界；
    4. 负距离幅值自洽（`negative_overestimate_mask`）：若体素 `p` 宣称 `esdf(p) < 0`，
       但距最近有效观测非负体素中心 `q (esdf(q) >= 0)` 的欧氏距离 `d_to_nonneg(p) < |esdf(p)| - tol`，
       则 `|esdf(p)|` 高估了穿透深度，不得宣称为精确物理穿透量。
    """
    vs = float(esdf_grid.voxel_size_m)
    tol = float(max(1e-3, 0.1 * vs) if lipschitz_tol_m is None else lipschitz_tol_m)
    cache_key = (esdf_grid.map_version_hash(), round(tol, 6))
    if use_cache and cache_key in _CACHED_ESDF_CREDIBILITY:
        return _CACHED_ESDF_CREDIBILITY[cache_key]

    eff_obs = esdf_grid._effective_voxel_observed_mask()
    e = esdf_grid.esdf_m.astype(np.float64)
    shape = e.shape

    nonpos_obs = eff_obs & (e <= 0.0)
    nonneg_obs = eff_obs & (e >= 0.0)
    if nonpos_obs.any():
        d_to_nonpos_m = distance_transform_edt(~nonpos_obs) * vs
    else:
        d_to_nonpos_m = np.full(shape, np.inf, dtype=np.float64)
    if nonneg_obs.any():
        d_to_nonneg_m = distance_transform_edt(~nonneg_obs) * vs
    else:
        d_to_nonneg_m = np.full(shape, np.inf, dtype=np.float64)

    # 1) 后端截断/未传播上限检测（仅当元数据声明或已知 nvblox 默认上限 2.0 m）
    meta_max_d = esdf_grid.metadata.get('esdf_max_distance_m')
    if meta_max_d is None and str(esdf_grid.backend_name).strip().lower() == 'nvblox_torch_mapper':
        meta_max_d = 2.0
    max_d_cap = float(meta_max_d) if meta_max_d is not None else None
    if max_d_cap is not None and math.isfinite(max_d_cap) and max_d_cap > 0.0:
        saturated_pos_mask = eff_obs & (e >= (max_d_cap - 1e-3))
        saturated_neg_mask = eff_obs & (e <= (-max_d_cap + 1e-3))
        saturated_cap_mask = saturated_pos_mask | saturated_neg_mask
    else:
        saturated_pos_mask = np.zeros(shape, dtype=bool)
        saturated_neg_mask = np.zeros(shape, dtype=bool)
        saturated_cap_mask = np.zeros(shape, dtype=bool)

    # 2) 6-邻域 1-Lipschitz 与符号跳变检查
    lip_bad = np.zeros(shape, dtype=bool)
    sign_jump_bad = np.zeros(shape, dtype=bool)
    axis_stats: dict[str, dict[str, Any]] = {}
    for ax, ax_name in enumerate(('x', 'y', 'z')):
        sl0 = [slice(None)] * 3
        sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1)
        sl1[ax] = slice(1, None)
        both = eff_obs[tuple(sl0)] & eff_obs[tuple(sl1)]
        e0 = e[tuple(sl0)]
        e1 = e[tuple(sl1)]
        diff = np.abs(e1 - e0)
        pair_lip = both & (diff > (vs + tol))
        pair_gt_2vs = both & (diff > (2.0 * vs))
        pair_sign_jump = pair_lip & ((e0 * e1) < 0.0)
        lip_bad[tuple(sl0)] |= pair_lip
        lip_bad[tuple(sl1)] |= pair_lip
        sign_jump_bad[tuple(sl0)] |= pair_sign_jump
        sign_jump_bad[tuple(sl1)] |= pair_sign_jump
        axis_stats[ax_name] = {
            'n_observed_adjacent_pairs': int(both.sum()),
            'n_pairs_gt_vs_plus_tol': int(pair_lip.sum()),
            'n_pairs_gt_2vs': int(pair_gt_2vs.sum()),
            'n_sign_flip_pairs_gt_vs_plus_tol': int(pair_sign_jump.sum()),
            'max_adjacent_abs_diff_mm': round(float(diff[both].max()) * 1000.0, 3) if both.any() else 0.0,
        }

    # 3) 正距离上界高估与负距离幅值高估
    pos_overest = eff_obs & (e > 0.0) & (e > (d_to_nonpos_m + tol))
    neg_overest = eff_obs & (e < 0.0) & ((-e) > (d_to_nonneg_m + tol))

    locally_inconsistent = saturated_cap_mask | lip_bad | pos_overest | neg_overest
    locally_credible = eff_obs & (~locally_inconsistent)

    n_obs = int(eff_obs.sum())
    n_inc = int(locally_inconsistent.sum())
    summary = {
        'map_version_hash': esdf_grid.map_version_hash(),
        'backend_name': str(esdf_grid.backend_name),
        'voxel_size_mm': round(vs * 1000.0, 3),
        'lipschitz_tol_mm': round(tol * 1000.0, 3),
        'backend_esdf_max_distance_cap_m': max_d_cap,
        'n_effective_observed_voxels': n_obs,
        'n_locally_credible_voxels': int(locally_credible.sum()),
        'n_locally_inconsistent_voxels': n_inc,
        'locally_inconsistent_ratio': round(float(n_inc) / max(1, n_obs), 5),
        'n_saturated_cap_voxels': int(saturated_cap_mask.sum()),
        'n_saturated_pos_cap_voxels': int(saturated_pos_mask.sum()),
        'n_saturated_neg_cap_voxels': int(saturated_neg_mask.sum()),
        'n_lipschitz_violation_voxels': int(lip_bad.sum()),
        'n_sign_jump_violation_voxels': int(sign_jump_bad.sum()),
        'n_positive_overestimate_voxels': int(pos_overest.sum()),
        'n_negative_overestimate_voxels': int(neg_overest.sum()),
        'max_positive_overestimate_excess_mm': (
            round(float(np.max(e[pos_overest] - d_to_nonpos_m[pos_overest])) * 1000.0, 3)
            if pos_overest.any() else 0.0
        ),
        'max_negative_overestimate_excess_mm': (
            round(float(np.max((-e[neg_overest]) - d_to_nonneg_m[neg_overest])) * 1000.0, 3)
            if neg_overest.any() else 0.0
        ),
        'adjacent_pair_stats': axis_stats,
    }
    res = {
        'eff_obs': eff_obs,
        'nonpos_obs': nonpos_obs,
        'nonneg_obs': nonneg_obs,
        'd_to_nonpos_m': d_to_nonpos_m,
        'd_to_nonneg_m': d_to_nonneg_m,
        'saturated_cap_mask': saturated_cap_mask,
        'saturated_pos_mask': saturated_pos_mask,
        'saturated_neg_mask': saturated_neg_mask,
        'lipschitz_violation_mask': lip_bad,
        'sign_jump_violation_mask': sign_jump_bad,
        'positive_overestimate_mask': pos_overest,
        'negative_overestimate_mask': neg_overest,
        'locally_inconsistent_mask': locally_inconsistent,
        'locally_credible_mask': locally_credible,
        'summary': summary,
    }
    if use_cache:
        if len(_CACHED_ESDF_CREDIBILITY) >= 32:
            _CACHED_ESDF_CREDIBILITY.clear()
        _CACHED_ESDF_CREDIBILITY[cache_key] = res
    return res


def evaluate_spheres_against_esdf_volume(
    esdf_grid: UniformESDFGrid,
    centers_in_grid_frame: np.ndarray,
    radii_m: np.ndarray,
    *,
    swept_pad_m: np.ndarray | float = 0.0,
    min_clearance_m: float = 0.0,
    credibility_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """对一组球体执行 17A 升级版核验：严格区分原始地图值、有效观测、局部可信度、直接几何交叠、膨胀包络风险与证据不足。

    核心数学与安全不变量：
    1. **绝不修改原始 `esdf_m`**，显式保留 `center_raw_distances_m`、`raw_center_clearance_unverified_m` 供审计；
    2. **局部几何可信度门控**（`audit_esdf_local_credibility`）：
       - 任何球心非零三线性角点或球体/扫掠体积相交体素落在 `locally_inconsistent_mask`（含 `±max_d` 饱和、
         6-邻域 1-Lipschitz 违背、正距离高估或负距离幅值高估）时，必标 `vol_map_inconsistent=True`、
         `vol_known_free=False`、`vol_min_free_clearance_m=NaN`（绝不把矛盾值如 14.36 mm 当作可靠净空下界！）；
       - 仅当体素局部几何可信时，才采用 1-Lipschitz 三角不等式或将 `r - (d_cen + esdf)` 记为可信度量穿透量；
       - 若球体直接包含有效观测的 `esdf <= 0` 体素中心（`d_cen < r_raw`），即使该体素幅值局部不一致（如 `-2.0 m`），
         依然拦截为直接几何交叠，但标 `vol_metric_penetration_trusted=False`、`vol_penetration_m=NaN`，
         仅报纯几何中心侵入量 `r_raw - d_cen` 与原始地图值，绝不将 `-2.0 m` 夸大为 2 m 物理穿透；
    3. **分离直接几何交叠与膨胀包络风险**：
       - `r_raw = radii + min_clearance_m`（无扫掠膨胀）触发交叠 -> `vol_direct_overlap=True`（确认冲突）；
       - `r_raw` 无交叠、仅 `r_swept = r_raw + pad` 触发相交 -> `vol_swept_envelope_risk=True`（保守拦截，不放行，
         同时不冒充确认直接碰撞或精确物理穿透）。
    """
    centers = np.asarray(centers_in_grid_frame, dtype=np.float64).reshape(-1, 3)
    radii = np.asarray(radii_m, dtype=np.float64).reshape(-1)
    m = len(centers)
    if len(radii) != m:
        raise ValueError(f'centers count {m} != radii count {len(radii)}')
    if np.ndim(swept_pad_m) == 0:
        pad = np.full((m,), float(swept_pad_m), dtype=np.float64)
    else:
        pad = np.asarray(swept_pad_m, dtype=np.float64).reshape(-1)
        if len(pad) != m:
            raise ValueError(f'swept_pad_m count {len(pad)} != centers count {m}')
    r_raw = radii + float(min_clearance_m)
    r_swept = r_raw + pad

    if m == 0:
        empty_b = np.empty((0,), dtype=bool)
        empty_f = np.empty((0,), dtype=np.float64)
        empty_i = np.empty((0,), dtype=np.int32)
        return {
            'center_reliable': empty_b,
            'center_all_corners_credible': empty_b,
            'center_nearest_observed': empty_b,
            'center_in_bounds': empty_b,
            'center_has_unknown_corner': empty_b,
            'center_distances_m': empty_f,
            'center_raw_distances_m': empty_f,
            'center_clearance_m': empty_f,
            'raw_center_clearance_unverified_m': empty_f,
            'vol_confirmed_collision': empty_b,
            'vol_direct_overlap': empty_b,
            'vol_swept_envelope_risk': empty_b,
            'vol_map_inconsistent': empty_b,
            'vol_has_saturated_cap_voxel': empty_b,
            'vol_cube_overlaps_nonpos_voxel': empty_b,
            'vol_unknown_in_bounds': empty_b,
            'vol_out_of_bounds': empty_b,
            'vol_known_free': empty_b,
            'vol_metric_penetration_trusted': empty_b,
            'vol_penetration_m': empty_f,
            'vol_voxel_center_inside_raw_sphere_m': empty_f,
            'vol_min_raw_esdf_m': empty_f,
            'vol_min_free_clearance_m': empty_f,
            'vol_conservative_nonpos_clearance_ub_m': empty_f,
            'vol_n_intersected_voxels': empty_i,
            'vol_n_observed_voxels': empty_i,
            'vol_n_unknown_voxels': empty_i,
            'vol_n_inconsistent_voxels': empty_i,
            'vol_n_confirmed_obstacle_voxels': empty_i,
            'collision_evidence_source': [],
            'swept_risk_evidence_source': [],
            'inconsistency_evidence_source': [],
        }

    cred = credibility_audit if credibility_audit is not None else audit_esdf_local_credibility(esdf_grid)
    eff_obs = cred['eff_obs']
    loc_cred = cred['locally_credible_mask']
    loc_incons = cred['locally_inconsistent_mask']
    sat_cap = cred['saturated_cap_mask']
    d_to_nonpos = cred['d_to_nonpos_m']
    esdf_arr = esdf_grid.esdf_m

    # 1) 球心严格三线性查询（有效观测 vs 原始未过滤插值）
    det = esdf_grid.query_points_detailed(centers)
    c_rel = det['reliable'].astype(bool)
    c_near = det['nearest_observed'].astype(bool)
    c_inb = det['in_bounds'].astype(bool)
    c_unk_corner = det['has_unknown_nonzero_corner'].astype(bool)
    c_dist = det['distances_m'].astype(np.float64)
    c_raw = det['raw_distances_m'].astype(np.float64)
    c_raw_clr_unverified = np.where(c_rel & np.isfinite(c_dist), c_dist - radii, np.nan)

    # 2) 球心非零三线性角点的局部几何可信度检验
    T_inv = np.linalg.inv(esdf_grid.pose_matrix())
    local = centers @ T_inv[:3, :3].T + T_inv[:3, 3]
    nx, ny, nz = esdf_grid.shape_xyz
    vs = float(esdf_grid.voxel_size_m)
    half_vs = 0.5 * vs
    half_span = np.array([0.5 * nx * vs, 0.5 * ny * vs, 0.5 * nz * vs], dtype=np.float64)
    cx_axis = (np.arange(nx, dtype=np.float64) - 0.5 * (nx - 1)) * vs
    cy_axis = (np.arange(ny, dtype=np.float64) - 0.5 * (ny - 1)) * vs
    cz_axis = (np.arange(nz, dtype=np.float64) - 0.5 * (nz - 1)) * vs

    f_ijk = local / vs + 0.5 * np.array([nx - 1, ny - 1, nz - 1], dtype=np.float64)[None, :]
    c_all_cred = np.zeros((m,), dtype=bool)
    c_has_incons_corner = np.zeros((m,), dtype=bool)
    idx_inb = np.nonzero(c_inb)[0]
    if len(idx_inb):
        fx_ok, fy_ok, fz_ok = f_ijk[idx_inb, 0], f_ijk[idx_inb, 1], f_ijk[idx_inb, 2]
        x0 = np.clip(np.floor(fx_ok).astype(np.int32), 0, nx - 1)
        y0 = np.clip(np.floor(fy_ok).astype(np.int32), 0, ny - 1)
        z0 = np.clip(np.floor(fz_ok).astype(np.int32), 0, nz - 1)
        x1 = np.minimum(x0 + 1, nx - 1)
        y1 = np.minimum(y0 + 1, ny - 1)
        z1 = np.minimum(z0 + 1, nz - 1)
        wx = fx_ok - x0
        wy = fy_ok - y0
        wz = fz_ok - z0
        wx0, wy0, wz0 = 1.0 - wx, 1.0 - wy, 1.0 - wz
        cnt_nz = np.zeros((len(idx_inb),), dtype=np.int32)
        cnt_cred = np.zeros((len(idx_inb),), dtype=np.int32)
        cnt_incons = np.zeros((len(idx_inb),), dtype=np.int32)
        for cx, cy, cz, w_c in (
            (x0, y0, z0, wx0 * wy0 * wz0),
            (x0, y0, z1, wx0 * wy0 * wz),
            (x0, y1, z0, wx0 * wy * wz0),
            (x0, y1, z1, wx0 * wy * wz),
            (x1, y0, z0, wx * wy0 * wz0),
            (x1, y0, z1, wx * wy0 * wz),
            (x1, y1, z0, wx * wy * wz0),
            (x1, y1, z1, wx * wy * wz),
        ):
            nz_w = w_c > 1e-7
            cnt_nz += nz_w.astype(np.int32)
            cnt_cred += (nz_w & loc_cred[cx, cy, cz]).astype(np.int32)
            cnt_incons += (nz_w & loc_incons[cx, cy, cz]).astype(np.int32)
        c_all_cred[idx_inb] = (cnt_nz > 0) & (cnt_cred == cnt_nz)
        c_has_incons_corner[idx_inb] = cnt_incons > 0

    # 球心可信净空仅当所有非零三线性角点既有效观测又局部几何自洽时有效！
    c_clr_credible = np.where(c_rel & c_all_cred & np.isfinite(c_dist), c_dist - radii, np.nan)

    # 3) 球体积 / 扫掠体积分项核验
    vol_direct = np.zeros((m,), dtype=bool)
    vol_swept_risk = np.zeros((m,), dtype=bool)
    vol_incons = np.zeros((m,), dtype=bool)
    vol_sat = np.zeros((m,), dtype=bool)
    vol_cube_nonpos = np.zeros((m,), dtype=bool)
    vol_unk = np.zeros((m,), dtype=bool)
    vol_pen_trusted = np.zeros((m,), dtype=bool)
    vol_pen = np.full((m,), np.nan, dtype=np.float64)
    vol_cen_in_raw = np.zeros((m,), dtype=np.float64)
    vol_min_raw_esdf = np.full((m,), np.nan, dtype=np.float64)
    vol_free_clr = np.full((m,), np.nan, dtype=np.float64)
    vol_cons_ub = np.full((m,), np.nan, dtype=np.float64)
    n_hit_arr = np.zeros((m,), dtype=np.int32)
    n_obs_arr = np.zeros((m,), dtype=np.int32)
    n_unk_arr = np.zeros((m,), dtype=np.int32)
    n_incons_arr = np.zeros((m,), dtype=np.int32)
    n_obs_col_arr = np.zeros((m,), dtype=np.int32)
    col_sources: list[str] = [''] * m
    swept_sources: list[str] = [''] * m
    incons_sources: list[str] = [''] * m

    vol_oob = (
        (~c_inb)
        | np.any((local - r_swept[:, None]) < (-half_span[None, :] - 1e-9), axis=1)
        | np.any((local + r_swept[:, None]) > (+half_span[None, :] + 1e-9), axis=1)
    )
    overlaps_grid = np.all(
        ((local + r_swept[:, None]) >= (-half_span[None, :] - 1e-9))
        & ((local - r_swept[:, None]) <= (+half_span[None, :] + 1e-9)),
        axis=1,
    )

    # 球心角点存在局部矛盾 -> 标地图不一致
    if c_has_incons_corner.any():
        vol_incons[c_has_incons_corner] = True
        for idx_i in np.nonzero(c_has_incons_corner)[0]:
            incons_sources[int(idx_i)] = 'center_trilinear_corner_locally_inconsistent'

    # 球心严格可信时的直接交叠与膨胀包络检查
    center_cred_ok = c_rel & c_all_cred & np.isfinite(c_dist)
    c_raw_pen = np.where(center_cred_ok, r_raw - c_dist, -np.inf)
    c_raw_col = c_raw_pen > 1e-9
    if c_raw_col.any():
        vol_direct[c_raw_col] = True
        vol_pen_trusted[c_raw_col] = True
        vol_pen[c_raw_col] = c_raw_pen[c_raw_col]
        for idx_c in np.nonzero(c_raw_col)[0]:
            col_sources[int(idx_c)] = 'esdf_center_strict_credible_trilinear'

    c_swept_pen = np.where(center_cred_ok & (pad > 1e-9) & (~vol_direct), r_swept - c_dist, -np.inf)
    c_swept_hit = c_swept_pen > 1e-9
    if c_swept_hit.any():
        vol_swept_risk[c_swept_hit] = True
        for idx_s in np.nonzero(c_swept_hit)[0]:
            swept_sources[int(idx_s)] = 'esdf_center_swept_envelope_only'

    # 球心在网格内但存在非零权重未知角点 -> 未知边界证据不足
    vol_unk |= (c_inb & (~c_rel))

    r_vox = r_swept / vs + 0.5
    ix0_all = np.maximum(0, np.floor(f_ijk[:, 0] - r_vox).astype(np.int32))
    ix1_all = np.minimum(nx - 1, np.ceil(f_ijk[:, 0] + r_vox).astype(np.int32))
    iy0_all = np.maximum(0, np.floor(f_ijk[:, 1] - r_vox).astype(np.int32))
    iy1_all = np.minimum(ny - 1, np.ceil(f_ijk[:, 1] + r_vox).astype(np.int32))
    iz0_all = np.maximum(0, np.floor(f_ijk[:, 2] - r_vox).astype(np.int32))
    iz1_all = np.minimum(nz - 1, np.ceil(f_ijk[:, 2] + r_vox).astype(np.int32))

    active_indices = np.nonzero(overlaps_grid)[0]
    for k in active_indices:
        ix0, ix1 = int(ix0_all[k]), int(ix1_all[k])
        iy0, iy1 = int(iy0_all[k]), int(iy1_all[k])
        iz0, iz1 = int(iz0_all[k]), int(iz1_all[k])
        if ix0 > ix1 or iy0 > iy1 or iz0 > iz1:
            continue
        rk_raw = float(r_raw[k])
        rk_swp = float(r_swept[k])
        pad_k = float(pad[k])
        lx, ly, lz = float(local[k, 0]), float(local[k, 1]), float(local[k, 2])

        dx_c = cx_axis[ix0 : ix1 + 1] - lx
        dy_c = cy_axis[iy0 : iy1 + 1] - ly
        dz_c = cz_axis[iz0 : iz1 + 1] - lz

        dx_b = np.maximum(np.abs(dx_c) - half_vs, 0.0)
        dy_b = np.maximum(np.abs(dy_c) - half_vs, 0.0)
        dz_b = np.maximum(np.abs(dz_c) - half_vs, 0.0)
        d_box_sq = dx_b[:, None, None] ** 2 + dy_b[None, :, None] ** 2 + dz_b[None, None, :] ** 2
        hit = d_box_sq <= (rk_swp * rk_swp + 1e-12)
        n_hit = int(hit.sum())
        if n_hit == 0:
            continue
        n_hit_arr[k] = n_hit

        sub_obs = eff_obs[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1]
        obs_hit = hit & sub_obs
        unk_hit = hit & (~sub_obs)
        n_obs_k = int(obs_hit.sum())
        n_unk_k = int(unk_hit.sum())
        n_obs_arr[k] = n_obs_k
        n_unk_arr[k] = n_unk_k
        if n_unk_k > 0:
            vol_unk[k] = True

        if n_obs_k > 0:
            sub_esdf = esdf_arr[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1].astype(np.float64)
            sub_cred = loc_cred[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1]
            sub_incons = loc_incons[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1]
            sub_sat = sat_cap[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1]
            sub_dnp = d_to_nonpos[ix0 : ix1 + 1, iy0 : iy1 + 1, iz0 : iz1 + 1]
            d_cen = np.sqrt(dx_c[:, None, None] ** 2 + dy_c[None, :, None] ** 2 + dz_c[None, None, :] ** 2)

            d_cen_o = d_cen[obs_hit]
            esdf_o = sub_esdf[obs_hit]
            cred_o = sub_cred[obs_hit]
            incons_o = sub_incons[obs_hit]
            sat_o = sub_sat[obs_hit]
            dnp_o = sub_dnp[obs_hit]

            vol_min_raw_esdf[k] = float(np.min(esdf_o))
            if (esdf_o <= 0.0).any():
                vol_cube_nonpos[k] = True

            # 可复算保守净空上界：到最近有效观测非正体素中心的距离上界 min(d_to_nonpos(v) + d_cen(c, v)) - r_raw
            if np.isfinite(dnp_o).any():
                vol_cons_ub[k] = float(np.min(dnp_o + d_cen_o)) - rk_raw

            n_inc_k = int(incons_o.sum())
            n_incons_arr[k] = n_inc_k
            if n_inc_k > 0:
                vol_incons[k] = True
                if sat_o.any():
                    vol_sat[k] = True
                    incons_sources[k] = 'saturated_max_distance_cap_voxel_in_sphere'
                elif not incons_sources[k]:
                    incons_sources[k] = 'locally_inconsistent_esdf_voxel_in_sphere'

            # --- 直接几何交叠（仅用 r_raw，零扫掠膨胀！）---
            # (a) 已知障碍体素中心（esdf <= 0）直接落入真实球内（不依赖幅值 1-Lipschitz！）
            dir_inside_all = (esdf_o <= 0.0) & (d_cen_o < rk_raw - 1e-9)
            dir_inside_cred = dir_inside_all & cred_o
            dir_inside_incons = dir_inside_all & (~cred_o)
            # (b) 局部可信近表面体素按 1-Lipschitz 确证表面侵入真实球内（不一致体素禁用此项！）
            dir_tri_cred = cred_o & (esdf_o > 0.0) & (esdf_o <= rk_raw) & ((d_cen_o + esdf_o) < rk_raw - 1e-9)
            dir_col = dir_inside_all | dir_tri_cred
            n_dir_v = int(dir_col.sum())
            n_obs_col_arr[k] = n_dir_v

            if n_dir_v > 0:
                vol_direct[k] = True
                if dir_inside_all.any():
                    vol_cen_in_raw[k] = float(np.max(rk_raw - d_cen_o[dir_inside_all]))
                # 仅由局部可信体素给出可信度量穿透量；若只有局部不一致负体素，绝不把 -2.0 m 写作 2 m 物理穿透！
                dir_cred_any = dir_inside_cred | dir_tri_cred
                if dir_cred_any.any():
                    pen_vals = rk_raw - (d_cen_o[dir_cred_any] + esdf_o[dir_cred_any])
                    max_p = float(np.max(pen_vals))
                    prev_p = float(vol_pen[k]) if math.isfinite(float(vol_pen[k])) else -np.inf
                    if max_p > prev_p:
                        vol_pen[k] = max_p
                        vol_pen_trusted[k] = True
                        col_sources[k] = (
                            'esdf_direct_credible_obstacle_voxel_inside_sphere'
                            if dir_inside_cred.any()
                            else 'esdf_direct_credible_lipschitz_surface_intrusion'
                        )
                elif dir_inside_incons.any() and not col_sources[k]:
                    # 确认球内包含负体素中心，但拒绝把矛盾/饱和负值当作精确穿透深度
                    col_sources[k] = (
                        'esdf_direct_saturated_neg_voxel_center_inside_sphere_untrusted_depth'
                        if (dir_inside_incons & sat_o).any()
                        else 'esdf_direct_inconsistent_neg_voxel_center_inside_sphere_untrusted_depth'
                    )

            # --- 膨胀包络风险（r_raw 无直接交叠，但 r_swept = r_raw + pad 触发相交）---
            if (not vol_direct[k]) and (pad_k > 1e-9):
                swp_inside = (esdf_o <= 0.0) & (d_cen_o < rk_swp - 1e-9)
                swp_tri = cred_o & (esdf_o > 0.0) & (esdf_o <= rk_swp) & ((d_cen_o + esdf_o) < rk_swp - 1e-9)
                if (swp_inside | swp_tri).any():
                    vol_swept_risk[k] = True
                    if not swept_sources[k]:
                        swept_sources[k] = (
                            'esdf_swept_envelope_obstacle_voxel'
                            if swp_inside.any()
                            else 'esdf_swept_envelope_credible_lipschitz'
                        )

            # --- 明确自由净空下界（仅当全无冲突、无包络风险、无未知、无越界且无地图不一致时才允许输出！）---
            if (
                (not vol_direct[k])
                and (not vol_swept_risk[k])
                and (not vol_unk[k])
                and (not vol_oob[k])
                and (not vol_incons[k])
            ):
                # 全部角点与相交体素均已通过局部自洽验证：取可信球心净空与体素 1-Lipschitz 上界的保守较小值
                c_free = float(c_dist[k] - rk_swp) if (center_cred_ok[k]) else float('inf')
                v_cons = float(np.min(esdf_o + d_cen_o)) - rk_swp
                best_lb = min(c_free, v_cons)
                if math.isfinite(best_lb):
                    vol_free_clr[k] = best_lb

    vol_known_free = (
        (~vol_direct)
        & (~vol_swept_risk)
        & (~vol_unk)
        & (~vol_oob)
        & (~vol_incons)
    )
    return {
        'center_reliable': c_rel,
        'center_all_corners_credible': c_all_cred,
        'center_nearest_observed': c_near,
        'center_in_bounds': c_inb,
        'center_has_unknown_corner': c_unk_corner,
        'center_distances_m': c_dist,
        'center_raw_distances_m': c_raw,
        'center_clearance_m': c_clr_credible,
        'raw_center_clearance_unverified_m': c_raw_clr_unverified,
        'vol_confirmed_collision': vol_direct,
        'vol_direct_overlap': vol_direct,
        'vol_swept_envelope_risk': vol_swept_risk,
        'vol_map_inconsistent': vol_incons,
        'vol_has_saturated_cap_voxel': vol_sat,
        'vol_cube_overlaps_nonpos_voxel': vol_cube_nonpos,
        'vol_unknown_in_bounds': vol_unk,
        'vol_out_of_bounds': vol_oob,
        'vol_known_free': vol_known_free,
        'vol_metric_penetration_trusted': vol_pen_trusted,
        'vol_penetration_m': vol_pen,
        'vol_voxel_center_inside_raw_sphere_m': vol_cen_in_raw,
        'vol_min_raw_esdf_m': vol_min_raw_esdf,
        'vol_min_free_clearance_m': vol_free_clr,
        'vol_conservative_nonpos_clearance_ub_m': vol_cons_ub,
        'vol_n_intersected_voxels': n_hit_arr,
        'vol_n_observed_voxels': n_obs_arr,
        'vol_n_unknown_voxels': n_unk_arr,
        'vol_n_inconsistent_voxels': n_incons_arr,
        'vol_n_confirmed_obstacle_voxels': n_obs_col_arr,
        'collision_evidence_source': col_sources,
        'swept_risk_evidence_source': swept_sources,
        'inconsistency_evidence_source': incons_sources,
    }


def verify_world_sphere_probes(
    esdf_grid: UniformESDFGrid,
    probes: Sequence[Mapping[str, Any]],
    *,
    min_clearance_m: float = 0.0,
) -> list[dict[str, Any]]:
    """独立核验一组世界系单球探针（覆盖 16B 未知边界漏碰与 17A 地图不一致反例）。"""
    if not probes:
        return []
    centers = np.array([p['world_xyz'] for p in probes], dtype=np.float64).reshape(-1, 3)
    radii = np.array([float(p['radius_m']) for p in probes], dtype=np.float64)
    cred = audit_esdf_local_credibility(esdf_grid)
    ev = evaluate_spheres_against_esdf_volume(
        esdf_grid,
        centers,
        radii,
        swept_pad_m=0.0,
        min_clearance_m=min_clearance_m,
        credibility_audit=cred,
    )
    rows: list[dict[str, Any]] = []
    for i, p in enumerate(probes):
        cats: list[str] = []
        sub_reasons: list[str] = []
        if bool(ev['vol_direct_overlap'][i]):
            cats.append(STATUS_CONFIRMED_CONFLICT)
            sub_reasons.append(ev['collision_evidence_source'][i] or 'direct_geometric_overlap')
        if bool(ev['vol_swept_envelope_risk'][i]):
            sub_reasons.append(ev['swept_risk_evidence_source'][i] or 'swept_envelope_risk')
        if bool(ev['vol_map_inconsistent'][i]):
            sub_reasons.append(ev['inconsistency_evidence_source'][i] or 'map_distance_inconsistency')
        if bool(ev['vol_unknown_in_bounds'][i]):
            sub_reasons.append('unknown_in_bounds')
        if bool(ev['vol_out_of_bounds'][i]):
            sub_reasons.append('out_of_bounds')
        if (
            bool(ev['vol_unknown_in_bounds'][i])
            or bool(ev['vol_out_of_bounds'][i])
            or bool(ev['vol_map_inconsistent'][i])
            or bool(ev['vol_swept_envelope_risk'][i])
        ):
            cats.append(STATUS_INSUFFICIENT_EVIDENCE)

        if STATUS_CONFIRMED_CONFLICT in cats:
            status = STATUS_CONFIRMED_CONFLICT
        elif STATUS_INSUFFICIENT_EVIDENCE in cats:
            status = STATUS_INSUFFICIENT_EVIDENCE
        else:
            status = STATUS_LIMITED_OFFLINE_PASS

        c_d = float(ev['center_distances_m'][i])
        c_raw = float(ev['center_raw_distances_m'][i])
        c_raw_clr = float(ev['raw_center_clearance_unverified_m'][i])
        v_free = float(ev['vol_min_free_clearance_m'][i])
        v_ub = float(ev['vol_conservative_nonpos_clearance_ub_m'][i])
        v_pen = float(ev['vol_penetration_m'][i])
        v_min_raw = float(ev['vol_min_raw_esdf_m'][i])
        rows.append({
            'probe_name': str(p.get('name', f'probe_{i}')),
            'voxel_ijk': p.get('voxel_ijk'),
            'world_xyz_m': [round(float(v), 6) for v in centers[i]],
            'radius_mm': round(float(radii[i]) * 1000.0, 3),
            'independent_status': status,
            'issue_categories': cats,
            'evidence_reasons': sub_reasons,
            'allow_pass': bool(status == STATUS_LIMITED_OFFLINE_PASS),
            'center_reliable': bool(ev['center_reliable'][i]),
            'center_all_corners_credible': bool(ev['center_all_corners_credible'][i]),
            'center_nearest_observed': bool(ev['center_nearest_observed'][i]),
            'center_has_unknown_corner': bool(ev['center_has_unknown_corner'][i]),
            'center_strict_esdf_mm': round(c_d * 1000.0, 4) if math.isfinite(c_d) else None,
            'center_raw_trilinear_esdf_mm': round(c_raw * 1000.0, 4) if math.isfinite(c_raw) else None,
            'raw_center_clearance_unverified_mm': round(c_raw_clr * 1000.0, 3) if math.isfinite(c_raw_clr) else None,
            'vol_confirmed_collision': bool(ev['vol_confirmed_collision'][i]),
            'vol_direct_overlap': bool(ev['vol_direct_overlap'][i]),
            'vol_swept_envelope_risk': bool(ev['vol_swept_envelope_risk'][i]),
            'vol_map_inconsistent': bool(ev['vol_map_inconsistent'][i]),
            'vol_has_saturated_cap_voxel': bool(ev['vol_has_saturated_cap_voxel'][i]),
            'vol_cube_overlaps_nonpos_voxel': bool(ev['vol_cube_overlaps_nonpos_voxel'][i]),
            'vol_unknown_in_bounds': bool(ev['vol_unknown_in_bounds'][i]),
            'vol_out_of_bounds': bool(ev['vol_out_of_bounds'][i]),
            'vol_known_free': bool(ev['vol_known_free'][i]),
            'vol_metric_penetration_trusted': bool(ev['vol_metric_penetration_trusted'][i]),
            'vol_penetration_mm': round(v_pen * 1000.0, 3) if math.isfinite(v_pen) else None,
            'vol_voxel_center_inside_raw_sphere_mm': round(float(ev['vol_voxel_center_inside_raw_sphere_m'][i]) * 1000.0, 3),
            'vol_min_raw_esdf_mm': round(v_min_raw * 1000.0, 3) if math.isfinite(v_min_raw) else None,
            'vol_free_clearance_mm': round(v_free * 1000.0, 3) if math.isfinite(v_free) else None,
            'vol_conservative_nonpos_clearance_ub_mm': round(v_ub * 1000.0, 3) if math.isfinite(v_ub) else None,
            'vol_n_intersected_voxels': int(ev['vol_n_intersected_voxels'][i]),
            'vol_n_observed_voxels': int(ev['vol_n_observed_voxels'][i]),
            'vol_n_unknown_voxels': int(ev['vol_n_unknown_voxels'][i]),
            'vol_n_inconsistent_voxels': int(ev['vol_n_inconsistent_voxels'][i]),
            'vol_n_confirmed_obstacle_voxels': int(ev['vol_n_confirmed_obstacle_voxels'][i]),
            'collision_evidence_source': ev['collision_evidence_source'][i] or None,
            'inconsistency_evidence_source': ev['inconsistency_evidence_source'][i] or None,
        })
    return rows


def _check_static_and_self_single_config(
    validator: UsdCollisionValidator,
    static_boxes: list[tuple[str, tuple[np.ndarray, np.ndarray, np.ndarray], float]],
    base_pose_w: tuple[float, float, float],
    q_rad: np.ndarray,
    finger_gap_m: float,
    *,
    static_clearance_m: float,
    self_clearance_m: float,
) -> dict[str, Any]:
    """对单构型使用 UsdCollisionValidator 的精确 15 轴 OBB SAT 检查静态固定结构与自碰撞。"""
    poses = validator._robot_body_poses(base_pose_w, q_rad, finger_gap_m=finger_gap_m)
    all_r_boxes = []
    for path_r, body_r, grp_r, c_loc, h_loc, rad_r in validator._robot_meta:
        mat = poses[body_r]
        wb = (mat[:3, :3] @ c_loc + mat[:3, 3], mat[:3, :3], h_loc)
        all_r_boxes.append((path_r, body_r, grp_r, wb, rad_r))

    min_ext = float('inf')
    ext_pair = None
    ext_body = None
    ext_world_pos = None
    for path_a, body_a, grp_a, box_a, rad_a in all_r_boxes:
        if grp_a not in ('arm', 'gripper'):
            continue
        ca = box_a[0]
        for path_b, box_b, rad_b in static_boxes:
            if math.isfinite(min_ext):
                d = box_b[0] - ca
                if math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b >= min_ext:
                    continue
            gap = _fast_box_separation(box_a, box_b)
            if gap < min_ext:
                min_ext = gap
                ext_pair = (path_a, path_b)
                ext_body = body_a
                ext_world_pos = ca.copy()

    min_self = float('inf')
    self_pair = None
    self_body = None
    self_world_pos = None
    for path_a, body_a, _, box_a, rad_a in all_r_boxes:
        is_tool = body_a in ('xarm_link6', 'xarm_left_finger', 'xarm_right_finger')
        is_mid = body_a in ('xarm_link3', 'xarm_link4', 'xarm_link5')
        if not (is_tool or is_mid):
            continue
        ca = box_a[0]
        for path_b, body_b, _, box_b, rad_b in all_r_boxes:
            check_pair = (
                (is_tool and body_b in ('base_footprint', 'xarm_link1', 'xarm_link2', 'xarm_link3'))
                or (is_mid and body_b == 'base_footprint')
            )
            if not check_pair:
                continue
            d = box_b[0] - ca
            sphere_lb = math.sqrt(float(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])) - rad_a - rad_b
            if math.isfinite(min_self) and sphere_lb >= min_self:
                continue
            gap = _fast_box_separation(box_a, box_b)
            if gap < min_self:
                min_self = gap
                self_pair = (path_a, path_b)
                self_body = body_a
                self_world_pos = ca.copy()

    static_ok = (min_ext >= float(static_clearance_m)) if math.isfinite(min_ext) else True
    self_ok = (min_self >= float(self_clearance_m)) if math.isfinite(min_self) else True
    return {
        'static_ok': bool(static_ok),
        'min_static_clearance_m': float(min_ext) if math.isfinite(min_ext) else 10.0,
        'closest_static_pair': ext_pair,
        'closest_static_body': ext_body,
        'closest_static_world_pos': ext_world_pos,
        'self_ok': bool(self_ok),
        'min_self_clearance_m': float(min_self) if math.isfinite(min_self) else 10.0,
        'closest_self_pair': self_pair,
        'closest_self_body': self_body,
        'closest_self_world_pos': self_world_pos,
    }


def _parse_target_proxy(proxy: Mapping[str, Any] | None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """将预测目标代理字典解析为 (center_w, R_w, dims_xyz)。"""
    if proxy is None:
        return None
    if not isinstance(proxy, Mapping):
        raise ValueError('predicted_target_proxy must be a mapping.')
    T_raw = proxy.get('world_pose_4x4')
    if T_raw is None:
        raise ValueError('predicted_target_proxy missing world_pose_4x4.')
    T = np.asarray(T_raw, dtype=np.float64).reshape(4, 4)
    if not np.isfinite(T).all():
        raise ValueError('predicted_target_proxy world_pose_4x4 contains non-finite values.')
    shape = str(proxy.get('shape', 'cuboid')).strip().lower()
    if shape == 'cuboid':
        sz = np.asarray(proxy['size_xyz'], dtype=np.float64).reshape(3)
        dims = np.maximum(sz, 0.008)
    elif shape == 'cylinder':
        sz = np.asarray(proxy['size_xyz'], dtype=np.float64).reshape(3)
        rad = float(proxy.get('radius_m', 0.5 * max(float(sz[0]), float(sz[1]))))
        d_c = max(0.008, 2.0 * rad)
        dims = np.array([d_c, d_c, max(0.008, float(sz[2]))], dtype=np.float64)
    else:
        raise ValueError(f'Unsupported predicted_target_proxy shape={shape!r}')
    if not np.isfinite(dims).all() or np.any(dims <= 0.0):
        raise ValueError(f'Invalid predicted_target_proxy dims={dims.tolist()}')
    return T[:3, 3].copy(), T[:3, :3].copy(), dims


def verify_pregrasp_trajectory(
    *,
    q_traj_rad: np.ndarray,
    base_pose_w: Sequence[float],
    pregrasp_opening_m: float,
    esdf_grid: UniformESDFGrid | None,
    static_fixture_shapes: Sequence[Mapping[str, Any]] = (),
    predicted_target_proxy: Mapping[str, Any] | None = None,
    q_start_expected_rad: np.ndarray | None = None,
    joint_names: Sequence[str] | None = None,
    bound_perception_record: Mapping[str, Any] | None = None,
    expected_map_version_hash: str | None = None,
    config: PregraspSafetyVerifierConfig | None = None,
) -> dict[str, Any]:
    """对预抓段机械臂轨迹执行独立多源安全核验，拦截未知边界误放并输出四类标准判定。"""
    cfg = config if config is not None else PregraspSafetyVerifierConfig()
    invalid_reasons: list[str] = []

    # --- 1) 前置契约与输入合法性检查 ---
    if joint_names is not None:
        if tuple(str(n) for n in joint_names) != tuple(ARM_CONTROL_CFG.joint_names):
            invalid_reasons.append(
                f'joint_names_mismatch(got={list(joint_names)},expected={list(ARM_CONTROL_CFG.joint_names)})'
            )

    try:
        bp = tuple(float(v) for v in base_pose_w)
        if len(bp) != 3 or not all(math.isfinite(v) for v in bp):
            invalid_reasons.append(f'invalid_base_pose_w({base_pose_w!r})')
            bp = (0.0, 0.0, 0.0)
    except (TypeError, ValueError):
        invalid_reasons.append(f'malformed_base_pose_w({base_pose_w!r})')
        bp = (0.0, 0.0, 0.0)

    q_arr: np.ndarray | None = None
    try:
        q_raw = np.asarray(q_traj_rad, dtype=np.float64)
        if q_raw.ndim != 2 or q_raw.shape[1] != 6 or q_raw.shape[0] < 2:
            invalid_reasons.append(f'invalid_q_traj_shape({q_raw.shape})')
        elif not np.isfinite(q_raw).all():
            invalid_reasons.append('q_traj_contains_nonfinite')
        else:
            q_arr = q_raw
    except (TypeError, ValueError):
        invalid_reasons.append('malformed_q_traj_rad')

    if q_start_expected_rad is not None and q_arr is not None:
        try:
            q_exp = np.asarray(q_start_expected_rad, dtype=np.float64).reshape(6)
            if not np.isfinite(q_exp).all():
                invalid_reasons.append('q_start_expected_nonfinite')
            else:
                dq0 = float(np.max(np.abs(q_arr[0] - q_exp)))
                if dq0 > float(cfg.start_tol_rad):
                    invalid_reasons.append(
                        f'trajectory_start_mismatch(max_diff_rad={dq0:.6f}>tol={cfg.start_tol_rad})'
                    )
        except (TypeError, ValueError):
            invalid_reasons.append('malformed_q_start_expected_rad')

    try:
        gap_m = float(pregrasp_opening_m)
        if (
            not math.isfinite(gap_m)
            or gap_m < PARALLEL_FINGER_MIN_GAP_M - 1e-6
            or gap_m > PARALLEL_FINGER_MAX_GAP_M + 1e-6
        ):
            invalid_reasons.append(f'invalid_pregrasp_opening_m({pregrasp_opening_m!r})')
    except (TypeError, ValueError):
        invalid_reasons.append(f'malformed_pregrasp_opening_m({pregrasp_opening_m!r})')
        gap_m = PARALLEL_FINGER_MAX_GAP_M

    # 校验 15H/16A 感知绑定（若提供）
    if bound_perception_record is not None:
        if not isinstance(bound_perception_record, Mapping):
            invalid_reasons.append('bound_perception_record_not_mapping')
        else:
            if not bool(bound_perception_record.get('eligible_for_candidate_generation', False)):
                invalid_reasons.append(
                    f"perception_gate_blocked({bound_perception_record.get('gate', {}).get('gate_reason', 'unknown')})"
                )
            if not bool(bound_perception_record.get('raw_frame_trusted', False)):
                invalid_reasons.append('perception_raw_frame_untrusted')

    # 校验目标代理（预抓阶段默认强制启用）
    target_proxy_parsed: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if predicted_target_proxy is None:
        if cfg.require_target_proxy:
            invalid_reasons.append('missing_required_predicted_target_proxy_for_pregrasp')
    else:
        try:
            target_proxy_parsed = _parse_target_proxy(predicted_target_proxy)
        except (KeyError, TypeError, ValueError) as exc:
            invalid_reasons.append(f'invalid_predicted_target_proxy({exc})')

    # 校验 ESDF 地图契约、版本哈希、坐标系与底盘站位一致性
    resolved_world_grid: UniformESDFGrid | None = None
    map_meta_summary: dict[str, Any] = {'present': False}
    if esdf_grid is None:
        invalid_reasons.append('missing_esdf_grid')
    else:
        if esdf_grid.units != CANONICAL_UNITS:
            invalid_reasons.append(f'invalid_esdf_units({esdf_grid.units!r})')
        if esdf_grid.axis_order != CANONICAL_AXIS_ORDER:
            invalid_reasons.append(f'invalid_esdf_axis_order({esdf_grid.axis_order!r})')
        if esdf_grid.sign_convention != CANONICAL_SIGN_CONVENTION:
            invalid_reasons.append(f'invalid_esdf_sign_convention({esdf_grid.sign_convention!r})')
        actual_hash = esdf_grid.map_version_hash()
        if expected_map_version_hash is not None and str(expected_map_version_hash) != actual_hash:
            invalid_reasons.append(
                f'esdf_map_version_hash_mismatch(expected={expected_map_version_hash},actual={actual_hash})'
            )
        try:
            # 复用 15D/15H 严格坐标系与站位一致性校验（拒绝陈旧 base_footprint 地图与不明坐标系！）
            _ = _resolve_esdf_grid_for_base_pose(esdf_grid, bp)
            resolved_world_grid = esdf_grid
        except ValueError as exc:
            invalid_reasons.append(f'esdf_frame_or_base_pose_mismatch({exc})')

        map_meta_summary = {
            'present': True,
            'name': esdf_grid.name,
            'backend_name': esdf_grid.backend_name,
            'backend_version': esdf_grid.backend_version,
            'frame_id': esdf_grid.frame_id,
            'units': esdf_grid.units,
            'voxel_size_m': esdf_grid.voxel_size_m,
            'shape_xyz': list(esdf_grid.shape_xyz),
            'map_version_hash': actual_hash,
            'robot_body_mask_applied': bool(esdf_grid.metadata.get('robot_body_mask_applied', False)),
        }

    # 校验静态固定结构无动态真值泄漏
    try:
        validator = UsdCollisionValidator.from_observed_scene(list(static_fixture_shapes), [])
    except ValueError as exc:
        invalid_reasons.append(f'static_fixture_gt_leak({exc})')
        validator = None

    if invalid_reasons or q_arr is None or resolved_world_grid is None or validator is None:
        return {
            'schema': 'exp16b_pregrasp_safety_verification_v1',
            'verified_scope': 'pregrasp_segment_only_offline_replay',
            'eligible_for_physical_submission': False,
            'overall_status': STATUS_INPUT_INVALID,
            'issue_categories': [STATUS_INPUT_INVALID],
            'allow_offline_pregrasp_pass': False,
            'input_invalid_reasons': invalid_reasons,
            'config': cfg.to_dict(),
            'map_meta': map_meta_summary,
            'first_conflict': None,
            'first_insufficient_evidence': None,
            'first_task_zone_insufficient_evidence': None,
        }

    # --- 2) 连续路径自适应几何细分、真实 FK 中点与扫掠包络构造 ---
    sph_model = get_cached_sphere_model(cfg.collision_sphere_buffer_m)
    cred_audit = audit_esdf_local_credibility(resolved_world_grid)
    lim_comfort = get_joint_limits_rad(cfg.limit_mode)
    lim_hw = get_joint_limits_rad('raw_hw_offline_diag_only')

    # 若地图本身已转换至 base_footprint 且已通过站位一致性校验，则球体直接变换到 base_footprint 查询；否则在 world 系查询
    grid_is_base_frame = resolved_world_grid.frame_id == 'base_footprint'
    if grid_is_base_frame:
        bx, by, byaw = bp
        cy, sy = math.cos(-byaw), math.sin(-byaw)
        R_bw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        t_bw = -R_bw @ np.array([bx, by, 0.0], dtype=np.float64)
    else:
        R_bw = None
        t_bw = None

    n_wp = int(len(q_arr))
    wp_spheres = [sph_model.compute_world_spheres(q_arr[i], bp, gap_m)[0] for i in range(n_wp)]

    # 收集细分后的连续样本：区分真实关节插值 FK 中点与线性球心弦中点的近似误差！
    samples: list[dict[str, Any]] = []
    raw_max_wp_sphere_disp_m = 0.0
    raw_max_wp_joint_step_rad = 0.0
    max_substep_sphere_disp_m = 0.0
    max_substep_joint_step_rad = 0.0
    max_linear_vs_fk_midpoint_err_m = 0.0
    max_arc_swept_pad_m = 0.0
    n_total_segments = n_wp - 1

    # 首航点样本
    samples.append({
        'sample_idx': 0,
        'seg_idx': 0,
        'wp_from': 0,
        'wp_to': 0,
        'alpha': 0.0,
        'is_waypoint': True,
        'waypoint_idx': 0,
        'q_rad': q_arr[0],
        'spheres_w': wp_spheres[0],
        'swept_pad_m': np.zeros((sph_model.num_spheres,), dtype=np.float64),
    })

    for seg_i in range(n_total_segments):
        qa = q_arr[seg_i]
        qb = q_arr[seg_i + 1]
        dq = float(np.max(np.abs(qb - qa)))
        raw_disp_vec = np.linalg.norm(wp_spheres[seg_i + 1][:, :3] - wp_spheres[seg_i][:, :3], axis=1)
        raw_disp = float(np.max(raw_disp_vec))
        raw_max_wp_joint_step_rad = max(raw_max_wp_joint_step_rad, dq)
        raw_max_wp_sphere_disp_m = max(raw_max_wp_sphere_disp_m, raw_disp)

        if cfg.enable_continuous_subdivision:
            n_sub = max(
                1,
                int(math.ceil(raw_disp / float(cfg.max_sphere_step_m))),
                int(math.ceil(dq / float(cfg.max_joint_step_rad))),
            )
        else:
            n_sub = 1

        prev_q = qa
        prev_sph = wp_spheres[seg_i]
        for sub_k in range(1, n_sub + 1):
            alpha = float(sub_k) / float(n_sub)
            is_wp_end = (sub_k == n_sub)
            q_cur = qb if is_wp_end else ((1.0 - alpha) * qa + alpha * qb)
            sph_cur = wp_spheres[seg_i + 1] if is_wp_end else sph_model.compute_world_spheres(q_cur, bp, gap_m)[0]

            step_disp_vec = np.linalg.norm(sph_cur[:, :3] - prev_sph[:, :3], axis=1)
            step_disp_max = float(np.max(step_disp_vec))
            step_dq = float(np.max(np.abs(q_cur - prev_q)))
            max_substep_sphere_disp_m = max(max_substep_sphere_disp_m, step_disp_max)
            max_substep_joint_step_rad = max(max_substep_joint_step_rad, step_dq)

            if cfg.apply_swept_half_step_pad:
                # 17A：中点球采用真实关节插值 FK(q_mid)，显式量化其与线性球心弦中点的弧偏近似误差，
                # 并以 max(||c_fk_mid - c_prev||, ||c_fk_mid - c_cur||) 作为覆盖两端点的保守扫掠膨胀；
                # 核验器内部将严格区分 r_raw 直接交叠（真实构型 q_mid）与 pad 膨胀包络风险！
                q_mid = 0.5 * (prev_q + q_cur)
                sph_fk_mid = sph_model.compute_world_spheres(q_mid, bp, gap_m)[0]
                linear_mid_xyz = 0.5 * (prev_sph[:, :3] + sph_cur[:, :3])
                arc_err_vec = np.linalg.norm(sph_fk_mid[:, :3] - linear_mid_xyz, axis=1)
                max_linear_vs_fk_midpoint_err_m = max(max_linear_vs_fk_midpoint_err_m, float(np.max(arc_err_vec)))
                d_to_prev = np.linalg.norm(sph_fk_mid[:, :3] - prev_sph[:, :3], axis=1)
                d_to_cur = np.linalg.norm(sph_fk_mid[:, :3] - sph_cur[:, :3], axis=1)
                pad_vec = np.maximum(d_to_prev, d_to_cur)
                max_arc_swept_pad_m = max(max_arc_swept_pad_m, float(np.max(pad_vec)))

                samples.append({
                    'sample_idx': len(samples),
                    'seg_idx': seg_i,
                    'wp_from': seg_i,
                    'wp_to': seg_i + 1,
                    'alpha': round(alpha - 0.5 / float(n_sub), 6),
                    'is_waypoint': False,
                    'waypoint_idx': None,
                    'q_rad': q_mid,
                    'spheres_w': sph_fk_mid,
                    'swept_pad_m': pad_vec,
                })
                if is_wp_end:
                    samples.append({
                        'sample_idx': len(samples),
                        'seg_idx': seg_i,
                        'wp_from': seg_i,
                        'wp_to': seg_i + 1,
                        'alpha': 1.0,
                        'is_waypoint': True,
                        'waypoint_idx': seg_i + 1,
                        'q_rad': q_cur,
                        'spheres_w': sph_cur,
                        'swept_pad_m': np.zeros((sph_model.num_spheres,), dtype=np.float64),
                    })
            else:
                samples.append({
                    'sample_idx': len(samples),
                    'seg_idx': seg_i,
                    'wp_from': seg_i,
                    'wp_to': seg_i + 1,
                    'alpha': round(alpha, 6),
                    'is_waypoint': is_wp_end,
                    'waypoint_idx': (seg_i + 1) if is_wp_end else None,
                    'q_rad': q_cur,
                    'spheres_w': sph_cur,
                    'swept_pad_m': np.zeros((sph_model.num_spheres,), dtype=np.float64),
                })

            prev_q = q_cur
            prev_sph = sph_cur

    # --- 3) 预构造静态结构 OBB 列表 ---
    static_boxes = []
    for s in validator.scene_shapes:
        wb = world_box(s, {})
        static_boxes.append((s['path'], wb, float(np.linalg.norm(wb[2]))))

    # --- 4) 分部位累计器 ---
    part_stats: dict[str, dict[str, Any]] = {}
    for pname in PART_NAMES:
        part_stats[pname] = {
            'n_checks_total': 0,
            'center_strict_observed': 0,
            'center_all_corners_credible': 0,
            'center_nearest_observed': 0,
            'center_unknown_in_bounds': 0,
            'center_out_of_bounds': 0,
            'center_min_observed_clearance_mm': None,
            'vol_known_free': 0,
            'vol_confirmed_collision': 0,
            'vol_direct_overlap': 0,
            'vol_direct_overlap_trusted_metric': 0,
            'vol_direct_overlap_untrusted_map_value': 0,
            'vol_swept_envelope_risk': 0,
            'vol_map_inconsistent': 0,
            'vol_unknown_in_bounds': 0,
            'vol_out_of_bounds': 0,
            'vol_min_free_clearance_mm': None,
            'vol_max_penetration_mm': None,
            'vol_max_voxel_center_inside_raw_sphere_mm': 0.0,
            'oob_links_seen': set(),
        }

    waypoint_center_totals = {
        'n_waypoints': n_wp,
        'n_total_sphere_checks': 0,
        'n_center_strict_observed': 0,
        'n_center_all_corners_credible': 0,
        'n_center_nearest_observed': 0,
        'n_center_unknown_in_bounds': 0,
        'n_center_out_of_bounds': 0,
        'by_part': {
            p: {
                'total': 0,
                'center_strict_observed': 0,
                'center_all_corners_credible': 0,
                'vol_known_free': 0,
                'vol_confirmed_collision': 0,
                'vol_map_inconsistent': 0,
                'vol_unknown_in_bounds': 0,
                'vol_out_of_bounds': 0,
            }
            for p in PART_NAMES
        },
        'final_pregrasp_waypoint': {},
    }

    conflicts_summary: dict[str, int] = {
        'joint_comfort_limit_violations': 0,
        'joint_hw_limit_violations': 0,
        'self_collision_violations': 0,
        'static_fixture_violations': 0,
        'base_static_fixture_violations': 0,
        'target_proxy_violations': 0,
        'esdf_confirmed_collision_samples': 0,
        'esdf_confirmed_collision_spheres': 0,
        'esdf_direct_overlap_trusted_metric_spheres': 0,
        'esdf_direct_overlap_untrusted_map_spheres': 0,
    }
    evidence_gaps_summary: dict[str, int] = {
        'samples_with_task_zone_unknown': 0,
        'samples_with_task_zone_map_inconsistency': 0,
        'samples_with_any_in_bounds_unknown': 0,
        'samples_with_any_map_inconsistency': 0,
        'samples_with_swept_envelope_only_risk': 0,
        'spheres_with_swept_envelope_only_risk': 0,
        'samples_with_mixed_trilinear_boundary': 0,
        'samples_with_oob_no_sensor': 0,
    }

    first_conflict: dict[str, Any] | None = None
    first_swept_risk: dict[str, Any] | None = None
    first_map_inconsistency: dict[str, Any] | None = None
    first_insufficient: dict[str, Any] | None = None
    first_task_zone_insufficient: dict[str, Any] | None = None
    all_conflict_categories: list[str] = []

    min_comfort_margin_deg = float('inf')
    min_hw_margin_deg = float('inf')
    min_static_clr_m = float('inf')
    min_self_clr_m = float('inf')
    min_target_proxy_clr_m = float('inf')
    closest_static_pair_overall = None
    closest_self_pair_overall = None

    part_indices = {
        pname: np.array([i for i, p in enumerate(sph_model.sphere_parts) if p == pname], dtype=np.int32)
        for pname in PART_NAMES
    }

    # --- 4b) 固定底盘 6 形状外部静态碰撞一次性检查（循环外，与机械臂构型严格独立，与自碰严格分离） ---
    base_static_check: dict[str, Any] | None = None
    if cfg.enable_fixed_base_static_check:
        from mobile_manipulator.planning.base_static_collision import check_fixed_base_external_static_only

        base_static_check = check_fixed_base_external_static_only(
            base_pose_w=bp,
            static_fixture_shapes=static_fixture_shapes,
            static_clearance_m=cfg.static_clearance_m,
            validator=validator,
        )
        if not base_static_check['base_external_ok']:
            conflicts_summary['base_static_fixture_violations'] = int(base_static_check['base_external_violation_count'])
            if 'base_static_fixture_collision' not in all_conflict_categories:
                all_conflict_categories.append('base_static_fixture_collision')
            if first_conflict is None:
                first_conflict = {
                    'category': 'base_static_fixture_collision',
                    'seg_idx': 0,
                    'waypoint_idx': 0,
                    'alpha': 0.0,
                    'part': 'base',
                    'link': 'base_footprint',
                    'world_pos_m': base_static_check.get('closest_base_external_world_pos'),
                    'evidence_source': f"base_static_fixture_obb:{base_static_check['closest_base_external_pair']}",
                    'clearance_mm': base_static_check['min_base_external_clearance_mm'],
                }

    # --- 5) 逐样本执行全部 7 项独立核验 ---
    for samp in samples:
        q = samp['q_rad']
        sph_w = samp['spheres_w']
        pad_m = samp['swept_pad_m']
        seg_i = int(samp['seg_idx'])
        alpha = float(samp['alpha'])
        wp_idx = samp['waypoint_idx']

        # (A) 关节软/硬限位
        c_marg = np.minimum(q - lim_comfort[:, 0], lim_comfort[:, 1] - q)
        h_marg = np.minimum(q - lim_hw[:, 0], lim_hw[:, 1] - q)
        min_comfort_margin_deg = min(min_comfort_margin_deg, float(np.rad2deg(np.min(c_marg))))
        min_hw_margin_deg = min(min_hw_margin_deg, float(np.rad2deg(np.min(h_marg))))

        c_viol = np.maximum(np.maximum(0.0, lim_comfort[:, 0] - q), np.maximum(0.0, q - lim_comfort[:, 1]))
        h_viol = np.maximum(np.maximum(0.0, lim_hw[:, 0] - q), np.maximum(0.0, q - lim_hw[:, 1]))
        if float(np.max(h_viol)) > float(cfg.limit_tol_rad):
            conflicts_summary['joint_hw_limit_violations'] += 1
            if 'joint_hw_limit_violation' not in all_conflict_categories:
                all_conflict_categories.append('joint_hw_limit_violation')
            if first_conflict is None:
                ji = int(np.argmax(h_viol))
                first_conflict = {
                    'category': 'joint_hw_limit_violation',
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': 'arm_links',
                    'link': ARM_CONTROL_CFG.joint_names[ji],
                    'world_pos_m': [round(float(v), 5) for v in sph_w[-1, :3]],
                    'evidence_source': 'urdf_hard_joint_limits',
                    'violation_deg': round(float(np.rad2deg(h_viol[ji])), 3),
                }
        if float(np.max(c_viol)) > float(cfg.limit_tol_rad):
            conflicts_summary['joint_comfort_limit_violations'] += 1
            if 'joint_comfort_limit_violation' not in all_conflict_categories:
                all_conflict_categories.append('joint_comfort_limit_violation')
            if first_conflict is None:
                ji = int(np.argmax(c_viol))
                first_conflict = {
                    'category': 'joint_comfort_limit_violation',
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': 'arm_links',
                    'link': ARM_CONTROL_CFG.joint_names[ji],
                    'world_pos_m': [round(float(v), 5) for v in sph_w[-1, :3]],
                    'evidence_source': f'joint_limits({cfg.limit_mode})',
                    'violation_deg': round(float(np.rad2deg(c_viol[ji])), 3),
                }

        # (B) 自碰撞与静态固定结构精确 OBB 核验
        ss = _check_static_and_self_single_config(
            validator,
            static_boxes,
            bp,
            q,
            gap_m,
            static_clearance_m=cfg.static_clearance_m,
            self_clearance_m=cfg.self_clearance_m,
        )
        if ss['min_static_clearance_m'] < min_static_clr_m:
            min_static_clr_m = ss['min_static_clearance_m']
            closest_static_pair_overall = ss['closest_static_pair']
        if ss['min_self_clearance_m'] < min_self_clr_m:
            min_self_clr_m = ss['min_self_clearance_m']
            closest_self_pair_overall = ss['closest_self_pair']

        if not ss['static_ok']:
            conflicts_summary['static_fixture_violations'] += 1
            if 'static_fixture_collision' not in all_conflict_categories:
                all_conflict_categories.append('static_fixture_collision')
            if first_conflict is None:
                bname = str(ss['closest_static_body'] or 'unknown')
                wpos = ss['closest_static_world_pos']
                first_conflict = {
                    'category': 'static_fixture_collision',
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': _link_to_part(bname),
                    'link': bname,
                    'world_pos_m': [round(float(v), 5) for v in wpos] if wpos is not None else None,
                    'evidence_source': f"static_fixture_obb:{ss['closest_static_pair']}",
                    'clearance_mm': round(float(ss['min_static_clearance_m']) * 1000.0, 3),
                }
        if not ss['self_ok']:
            conflicts_summary['self_collision_violations'] += 1
            if 'self_collision' not in all_conflict_categories:
                all_conflict_categories.append('self_collision')
            if first_conflict is None:
                bname = str(ss['closest_self_body'] or 'unknown')
                wpos = ss['closest_self_world_pos']
                first_conflict = {
                    'category': 'self_collision',
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': _link_to_part(bname),
                    'link': bname,
                    'world_pos_m': [round(float(v), 5) for v in wpos] if wpos is not None else None,
                    'evidence_source': f"robot_self_obb:{ss['closest_self_pair']}",
                    'clearance_mm': round(float(ss['min_self_clearance_m']) * 1000.0, 3),
                }

        # (C) 预测目标代理精确解析碰撞核验（预抓段启用）
        if target_proxy_parsed is not None:
            tc_w, tR_w, tdims = target_proxy_parsed
            rel_t = (sph_w[:, :3] - tc_w[None, :]) @ tR_w
            sd_t = exact_aabb_sdf(rel_t, (0.0, 0.0, 0.0), tdims) - (sph_w[:, 3] + pad_m)
            min_t_idx = int(np.argmin(sd_t))
            min_t_val = float(sd_t[min_t_idx])
            if min_t_val < min_target_proxy_clr_m:
                min_target_proxy_clr_m = min_t_val
            if min_t_val < float(cfg.target_proxy_clearance_m) - 1e-9:
                conflicts_summary['target_proxy_violations'] += 1
                if 'predicted_target_proxy_collision' not in all_conflict_categories:
                    all_conflict_categories.append('predicted_target_proxy_collision')
                if first_conflict is None:
                    first_conflict = {
                        'category': 'predicted_target_proxy_collision',
                        'seg_idx': seg_i,
                        'waypoint_idx': wp_idx,
                        'alpha': alpha,
                        'part': sph_model.sphere_parts[min_t_idx],
                        'link': sph_model.sphere_link_names[min_t_idx],
                        'sphere_idx': min_t_idx,
                        'world_pos_m': [round(float(v), 5) for v in sph_w[min_t_idx, :3]],
                        'evidence_source': 'predicted_target_proxy_obb',
                        'clearance_mm': round(min_t_val * 1000.0, 3),
                    }

        # (D) 三维 ESDF 球心 + 球体积/扫掠体积 + 局部几何可信度核验
        centers_q = (sph_w[:, :3] @ R_bw.T + t_bw[None, :]) if grid_is_base_frame else sph_w[:, :3]
        ev = evaluate_spheres_against_esdf_volume(
            resolved_world_grid,
            centers_q,
            sph_w[:, 3],
            swept_pad_m=pad_m,
            min_clearance_m=cfg.env_esdf_clearance_m,
            credibility_audit=cred_audit,
        )

        # 汇总直接几何交叠、膨胀包络风险、地图不一致与证据不足记录
        col_mask = ev['vol_direct_overlap']
        swp_mask = ev['vol_swept_envelope_risk']
        inc_mask = ev['vol_map_inconsistent']
        unk_mask = ev['vol_unknown_in_bounds']
        oob_mask = ev['vol_out_of_bounds']
        free_mask = ev['vol_known_free']
        pen_tr_mask = ev['vol_metric_penetration_trusted']

        if col_mask.any():
            conflicts_summary['esdf_confirmed_collision_samples'] += 1
            conflicts_summary['esdf_confirmed_collision_spheres'] += int(col_mask.sum())
            conflicts_summary['esdf_direct_overlap_trusted_metric_spheres'] += int((col_mask & pen_tr_mask).sum())
            conflicts_summary['esdf_direct_overlap_untrusted_map_spheres'] += int((col_mask & (~pen_tr_mask)).sum())
            if 'esdf_known_obstacle_collision' not in all_conflict_categories:
                all_conflict_categories.append('esdf_known_obstacle_collision')
            if first_conflict is None:
                c_idxs = np.nonzero(col_mask)[0]
                # 优先选具有可信度量穿透或最大几何中心侵入的球
                score_c = np.where(
                    np.isfinite(ev['vol_penetration_m'][c_idxs]),
                    ev['vol_penetration_m'][c_idxs],
                    ev['vol_voxel_center_inside_raw_sphere_m'][c_idxs],
                )
                worst_i = int(c_idxs[int(np.argmax(score_c))])
                p_val = float(ev['vol_penetration_m'][worst_i])
                raw_min_e = float(ev['vol_min_raw_esdf_m'][worst_i])
                first_conflict = {
                    'category': 'esdf_known_obstacle_collision',
                    'overlap_kind': 'direct_geometric_overlap',
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': sph_model.sphere_parts[worst_i],
                    'link': sph_model.sphere_link_names[worst_i],
                    'sphere_idx': worst_i,
                    'world_pos_m': [round(float(v), 5) for v in sph_w[worst_i, :3]],
                    'sphere_radius_mm': round(float(sph_w[worst_i, 3]) * 1000.0, 2),
                    'swept_pad_mm': round(float(pad_m[worst_i]) * 1000.0, 3),
                    'metric_penetration_trusted': bool(pen_tr_mask[worst_i]),
                    'penetration_mm': round(p_val * 1000.0, 3) if math.isfinite(p_val) else None,
                    'voxel_center_inside_raw_sphere_mm': round(float(ev['vol_voxel_center_inside_raw_sphere_m'][worst_i]) * 1000.0, 3),
                    'min_raw_esdf_in_sphere_mm': round(raw_min_e * 1000.0, 3) if math.isfinite(raw_min_e) else None,
                    'evidence_source': ev['collision_evidence_source'][worst_i] or 'esdf_direct_overlap',
                }

        if swp_mask.any():
            evidence_gaps_summary['samples_with_swept_envelope_only_risk'] += 1
            evidence_gaps_summary['spheres_with_swept_envelope_only_risk'] += int(swp_mask.sum())
            if first_swept_risk is None:
                si = int(np.nonzero(swp_mask)[0][0])
                first_swept_risk = {
                    'category': 'esdf_swept_envelope_only_risk',
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': sph_model.sphere_parts[si],
                    'link': sph_model.sphere_link_names[si],
                    'sphere_idx': si,
                    'world_pos_m': [round(float(v), 5) for v in sph_w[si, :3]],
                    'sphere_radius_mm': round(float(sph_w[si, 3]) * 1000.0, 2),
                    'swept_pad_mm': round(float(pad_m[si]) * 1000.0, 3),
                    'evidence_source': ev['swept_risk_evidence_source'][si] or 'esdf_swept_envelope',
                }

        if inc_mask.any():
            evidence_gaps_summary['samples_with_any_map_inconsistency'] += 1
            if first_map_inconsistency is None:
                ii = int(np.nonzero(inc_mask)[0][0])
                ub_i = float(ev['vol_conservative_nonpos_clearance_ub_m'][ii])
                first_map_inconsistency = {
                    'category': 'map_distance_inconsistency',
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': sph_model.sphere_parts[ii],
                    'link': sph_model.sphere_link_names[ii],
                    'sphere_idx': ii,
                    'world_pos_m': [round(float(v), 5) for v in sph_w[ii, :3]],
                    'n_inconsistent_voxels_in_sphere': int(ev['vol_n_inconsistent_voxels'][ii]),
                    'has_saturated_cap_voxel': bool(ev['vol_has_saturated_cap_voxel'][ii]),
                    'conservative_nonpos_clearance_ub_mm': round(ub_i * 1000.0, 3) if math.isfinite(ub_i) else None,
                    'evidence_source': ev['inconsistency_evidence_source'][ii] or 'map_distance_inconsistency',
                }

        if unk_mask.any():
            evidence_gaps_summary['samples_with_any_in_bounds_unknown'] += 1
        if (ev['center_in_bounds'] & ev['center_has_unknown_corner']).any():
            evidence_gaps_summary['samples_with_mixed_trilinear_boundary'] += 1
        if oob_mask.any():
            evidence_gaps_summary['samples_with_oob_no_sensor'] += 1

        # 优先定位任务区（fingers / wrist）首个缺证据球（含未知、地图不一致、包络风险与图外）
        tz_indices = np.concatenate([part_indices['fingers'], part_indices['wrist']])
        if inc_mask[tz_indices].any():
            evidence_gaps_summary['samples_with_task_zone_map_inconsistency'] += 1
        tz_in_gap_mask = unk_mask | inc_mask | swp_mask
        tz_gap = tz_indices[tz_in_gap_mask[tz_indices] | oob_mask[tz_indices]]
        if len(tz_gap) > 0:
            if (unk_mask[tz_indices] | oob_mask[tz_indices]).any():
                evidence_gaps_summary['samples_with_task_zone_unknown'] += 1
            if first_task_zone_insufficient is None:
                tz_in_unk = tz_indices[unk_mask[tz_indices]]
                tz_in_inc = tz_indices[inc_mask[tz_indices]]
                tz_in_swp = tz_indices[swp_mask[tz_indices]]
                if len(tz_in_unk) > 0:
                    pick = int(tz_in_unk[0])
                elif len(tz_in_inc) > 0:
                    pick = int(tz_in_inc[0])
                elif len(tz_in_swp) > 0:
                    pick = int(tz_in_swp[0])
                else:
                    pick = int(tz_gap[0])
                is_mix = bool(ev['center_in_bounds'][pick] and ev['center_has_unknown_corner'][pick])
                if is_mix:
                    src_label = 'mixed_trilinear_unknown_corner'
                elif bool(unk_mask[pick]):
                    src_label = 'unknown_voxels_in_sphere_volume'
                elif bool(inc_mask[pick]):
                    src_label = ev['inconsistency_evidence_source'][pick] or 'map_distance_inconsistency'
                elif bool(swp_mask[pick]):
                    src_label = ev['swept_risk_evidence_source'][pick] or 'esdf_swept_envelope_only_risk'
                else:
                    src_label = 'out_of_local_esdf_bounds'
                first_task_zone_insufficient = {
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': sph_model.sphere_parts[pick],
                    'link': sph_model.sphere_link_names[pick],
                    'sphere_idx': pick,
                    'world_pos_m': [round(float(v), 5) for v in sph_w[pick, :3]],
                    'sphere_radius_mm': round(float(sph_w[pick, 3]) * 1000.0, 2),
                    'swept_pad_mm': round(float(pad_m[pick]) * 1000.0, 3),
                    'evidence_source': src_label,
                    'n_unknown_voxels_in_sphere': int(ev['vol_n_unknown_voxels'][pick]),
                    'n_inconsistent_voxels_in_sphere': int(ev['vol_n_inconsistent_voxels'][pick]),
                    'out_of_bounds': bool(oob_mask[pick]),
                }

        if first_insufficient is None:
            in_gap_any_mask = unk_mask | inc_mask | swp_mask
            if cfg.outside_grid_policy == OUTSIDE_GRID_POLICY_REQUIRE_SENSOR:
                any_gap = np.nonzero(in_gap_any_mask | oob_mask)[0]
            else:
                any_gap_mask = in_gap_any_mask.copy()
                any_gap_mask[tz_indices] |= oob_mask[tz_indices]
                any_gap = np.nonzero(any_gap_mask)[0]
            if len(any_gap) > 0:
                in_unk_any = np.nonzero(unk_mask)[0]
                in_inc_any = np.nonzero(inc_mask)[0]
                in_swp_any = np.nonzero(swp_mask)[0]
                if len(in_unk_any) > 0:
                    pick = int(in_unk_any[0])
                elif len(in_inc_any) > 0:
                    pick = int(in_inc_any[0])
                elif len(in_swp_any) > 0:
                    pick = int(in_swp_any[0])
                else:
                    pick = int(any_gap[0])
                is_mix = bool(ev['center_in_bounds'][pick] and ev['center_has_unknown_corner'][pick])
                if is_mix:
                    src_label = 'mixed_trilinear_unknown_corner'
                elif bool(unk_mask[pick]):
                    src_label = 'unknown_voxels_in_sphere_volume'
                elif bool(inc_mask[pick]):
                    src_label = ev['inconsistency_evidence_source'][pick] or 'map_distance_inconsistency'
                elif bool(swp_mask[pick]):
                    src_label = ev['swept_risk_evidence_source'][pick] or 'esdf_swept_envelope_only_risk'
                else:
                    src_label = 'out_of_local_esdf_bounds_no_sensor'
                first_insufficient = {
                    'seg_idx': seg_i,
                    'waypoint_idx': wp_idx,
                    'alpha': alpha,
                    'part': sph_model.sphere_parts[pick],
                    'link': sph_model.sphere_link_names[pick],
                    'sphere_idx': pick,
                    'world_pos_m': [round(float(v), 5) for v in sph_w[pick, :3]],
                    'sphere_radius_mm': round(float(sph_w[pick, 3]) * 1000.0, 2),
                    'swept_pad_mm': round(float(pad_m[pick]) * 1000.0, 3),
                    'evidence_source': src_label,
                    'n_unknown_voxels_in_sphere': int(ev['vol_n_unknown_voxels'][pick]),
                    'n_inconsistent_voxels_in_sphere': int(ev['vol_n_inconsistent_voxels'][pick]),
                    'out_of_bounds': bool(oob_mask[pick]),
                }

        # 更新分部位统计（全细分连续样本）
        for pname, idxs in part_indices.items():
            ps = part_stats[pname]
            ps['n_checks_total'] += int(len(idxs))
            ps['center_strict_observed'] += int(ev['center_reliable'][idxs].sum())
            ps['center_all_corners_credible'] += int(ev['center_all_corners_credible'][idxs].sum())
            ps['center_nearest_observed'] += int(ev['center_nearest_observed'][idxs].sum())
            ps['center_unknown_in_bounds'] += int((ev['center_in_bounds'][idxs] & (~ev['center_reliable'][idxs])).sum())
            ps['center_out_of_bounds'] += int((~ev['center_in_bounds'][idxs]).sum())
            c_sub = ev['center_clearance_m'][idxs]
            c_fin = c_sub[np.isfinite(c_sub)]
            if len(c_fin):
                v_mm = float(np.min(c_fin)) * 1000.0
                if ps['center_min_observed_clearance_mm'] is None or v_mm < ps['center_min_observed_clearance_mm']:
                    ps['center_min_observed_clearance_mm'] = round(v_mm, 3)

            ps['vol_known_free'] += int(free_mask[idxs].sum())
            ps['vol_confirmed_collision'] += int(col_mask[idxs].sum())
            ps['vol_direct_overlap'] += int(col_mask[idxs].sum())
            ps['vol_direct_overlap_trusted_metric'] += int((col_mask[idxs] & pen_tr_mask[idxs]).sum())
            ps['vol_direct_overlap_untrusted_map_value'] += int((col_mask[idxs] & (~pen_tr_mask[idxs])).sum())
            ps['vol_swept_envelope_risk'] += int(swp_mask[idxs].sum())
            ps['vol_map_inconsistent'] += int(inc_mask[idxs].sum())
            ps['vol_unknown_in_bounds'] += int(unk_mask[idxs].sum())
            ps['vol_out_of_bounds'] += int(oob_mask[idxs].sum())
            vf_sub = ev['vol_min_free_clearance_m'][idxs]
            vf_fin = vf_sub[np.isfinite(vf_sub)]
            if len(vf_fin):
                v_mm = float(np.min(vf_fin)) * 1000.0
                if ps['vol_min_free_clearance_mm'] is None or v_mm < ps['vol_min_free_clearance_mm']:
                    ps['vol_min_free_clearance_mm'] = round(v_mm, 3)
            tr_col_sub = col_mask[idxs] & pen_tr_mask[idxs]
            if tr_col_sub.any():
                p_vals = ev['vol_penetration_m'][idxs][tr_col_sub]
                p_fin = p_vals[np.isfinite(p_vals)]
                if len(p_fin):
                    p_mm = float(np.max(p_fin)) * 1000.0
                    if ps['vol_max_penetration_mm'] is None or p_mm > ps['vol_max_penetration_mm']:
                        ps['vol_max_penetration_mm'] = round(p_mm, 3)
            if col_mask[idxs].any():
                c_in_mm = float(np.max(ev['vol_voxel_center_inside_raw_sphere_m'][idxs][col_mask[idxs]])) * 1000.0
                ps['vol_max_voxel_center_inside_raw_sphere_mm'] = round(
                    max(ps['vol_max_voxel_center_inside_raw_sphere_mm'], c_in_mm), 3
                )
            if oob_mask[idxs].any():
                for ii in idxs[oob_mask[idxs]]:
                    ps['oob_links_seen'].add(sph_model.sphere_link_names[int(ii)])

        # 同步维护纯离散航点口径（直接对比 15G-I Codex 分部位表！）
        if samp['is_waypoint']:
            waypoint_center_totals['n_total_sphere_checks'] += sph_model.num_spheres
            waypoint_center_totals['n_center_strict_observed'] += int(ev['center_reliable'].sum())
            waypoint_center_totals['n_center_all_corners_credible'] += int(ev['center_all_corners_credible'].sum())
            waypoint_center_totals['n_center_nearest_observed'] += int(ev['center_nearest_observed'].sum())
            waypoint_center_totals['n_center_unknown_in_bounds'] += int((ev['center_in_bounds'] & (~ev['center_reliable'])).sum())
            waypoint_center_totals['n_center_out_of_bounds'] += int((~ev['center_in_bounds']).sum())
            for pname, idxs in part_indices.items():
                bp_row = waypoint_center_totals['by_part'][pname]
                bp_row['total'] += int(len(idxs))
                bp_row['center_strict_observed'] += int(ev['center_reliable'][idxs].sum())
                bp_row['center_all_corners_credible'] += int(ev['center_all_corners_credible'][idxs].sum())
                bp_row['vol_known_free'] += int(free_mask[idxs].sum())
                bp_row['vol_confirmed_collision'] += int(col_mask[idxs].sum())
                bp_row['vol_map_inconsistent'] += int(inc_mask[idxs].sum())
                bp_row['vol_unknown_in_bounds'] += int(unk_mask[idxs].sum())
                bp_row['vol_out_of_bounds'] += int(oob_mask[idxs].sum())
            if wp_idx == n_wp - 1:
                final_wp = {}
                for pname, idxs in part_indices.items():
                    final_wp[pname] = {
                        'total_spheres': int(len(idxs)),
                        'center_strict_observed': int(ev['center_reliable'][idxs].sum()),
                        'center_all_corners_credible': int(ev['center_all_corners_credible'][idxs].sum()),
                        'vol_known_free': int(free_mask[idxs].sum()),
                        'vol_confirmed_collision': int(col_mask[idxs].sum()),
                        'vol_map_inconsistent': int(inc_mask[idxs].sum()),
                        'vol_unknown_in_bounds': int(unk_mask[idxs].sum()),
                        'vol_out_of_bounds': int(oob_mask[idxs].sum()),
                    }
                waypoint_center_totals['final_pregrasp_waypoint'] = final_wp

    # --- 6) 判定结果汇总（多项原因同时保留，不隐瞒缺证据、包络风险或地图不一致） ---
    has_conflict = (
        conflicts_summary['joint_comfort_limit_violations'] > 0
        or conflicts_summary['joint_hw_limit_violations'] > 0
        or conflicts_summary['self_collision_violations'] > 0
        or conflicts_summary['static_fixture_violations'] > 0
        or conflicts_summary['base_static_fixture_violations'] > 0
        or conflicts_summary['target_proxy_violations'] > 0
        or conflicts_summary['esdf_confirmed_collision_samples'] > 0
    )

    has_in_bounds_unknown = evidence_gaps_summary['samples_with_any_in_bounds_unknown'] > 0
    has_map_inconsistency = evidence_gaps_summary['samples_with_any_map_inconsistency'] > 0
    has_swept_envelope_risk = evidence_gaps_summary['samples_with_swept_envelope_only_risk'] > 0
    has_task_zone_oob = any(part_stats[p]['vol_out_of_bounds'] > 0 for p in TASK_ZONE_PARTS)
    has_rear_oob = any(part_stats[p]['vol_out_of_bounds'] > 0 for p in ('arm_links', 'base'))

    if cfg.outside_grid_policy == OUTSIDE_GRID_POLICY_REQUIRE_SENSOR:
        has_insufficient = bool(
            has_in_bounds_unknown
            or has_map_inconsistency
            or has_swept_envelope_risk
            or has_task_zone_oob
            or has_rear_oob
        )
    else:
        has_insufficient = bool(
            has_in_bounds_unknown
            or has_map_inconsistency
            or has_swept_envelope_risk
            or has_task_zone_oob
        )

    issue_categories: list[str] = []
    if has_conflict:
        issue_categories.append(STATUS_CONFIRMED_CONFLICT)
    if has_insufficient:
        issue_categories.append(STATUS_INSUFFICIENT_EVIDENCE)

    evidence_subcategories: list[str] = []
    if has_conflict:
        evidence_subcategories.append('direct_geometric_or_limit_conflict')
    if conflicts_summary['base_static_fixture_violations'] > 0:
        evidence_subcategories.append('base_static_fixture_obb_violation')
    if conflicts_summary['self_collision_violations'] > 0:
        evidence_subcategories.append('arm_self_collision_obb_violation')
    if has_swept_envelope_risk:
        evidence_subcategories.append('swept_envelope_only_risk')
    if has_map_inconsistency:
        evidence_subcategories.append('map_distance_inconsistency')
    if has_in_bounds_unknown:
        evidence_subcategories.append('in_bounds_unknown_voxels')
    if has_task_zone_oob:
        evidence_subcategories.append('task_zone_out_of_local_grid')
    if has_rear_oob:
        evidence_subcategories.append('rear_arm_or_base_out_of_local_grid')

    if has_conflict:
        overall_status = STATUS_CONFIRMED_CONFLICT
    elif has_insufficient:
        overall_status = STATUS_INSUFFICIENT_EVIDENCE
    else:
        overall_status = STATUS_LIMITED_OFFLINE_PASS

    # 整理分部位输出（set -> sorted list）
    part_stats_clean: dict[str, dict[str, Any]] = {}
    for pname, ps in part_stats.items():
        row = dict(ps)
        row['oob_links_seen'] = sorted(ps['oob_links_seen'])
        part_stats_clean[pname] = row

    outside_grid_evidence = {
        'outside_grid_policy': cfg.outside_grid_policy,
        'rear_parts_out_of_local_grid': bool(has_rear_oob),
        'task_zone_parts_out_of_local_grid': bool(has_task_zone_oob),
        'oob_links_by_part': {p: part_stats_clean[p]['oob_links_seen'] for p in PART_NAMES},
        'covered_by_independent_evidence': {
            'static_fixture_obb_verified': bool(conflicts_summary['static_fixture_violations'] == 0),
            'base_static_fixture_obb_verified': bool(
                base_static_check is not None
                and base_static_check['base_external_ok']
                and base_static_check['static_check_scope'] == 'fixed_base_known_static_fixtures_only'
            ),
            'base_static_check_scope': (
                base_static_check['static_check_scope'] if base_static_check is not None else 'disabled'
            ),
            'self_collision_obb_verified': bool(conflicts_summary['self_collision_violations'] == 0),
            'joint_limits_verified': bool(
                conflicts_summary['joint_comfort_limit_violations'] == 0
                and conflicts_summary['joint_hw_limit_violations'] == 0
            ),
        },
        'missing_evidence_outside_grid': (
            'Local ESDF grid does not cover rear arm links / base; dynamic unmodeled obstacles outside local grid have no wrist-camera sensor evidence.'
            if (has_rear_oob or has_task_zone_oob) else 'none_all_spheres_inside_local_grid'
        ),
    }

    return {
        'schema': 'exp17a_pregrasp_safety_verification_v2',
        'verified_scope': 'pregrasp_segment_only_offline_replay',
        'eligible_for_physical_submission': False,
        'overall_status': overall_status,
        'issue_categories': issue_categories,
        'evidence_subcategories': evidence_subcategories,
        'allow_offline_pregrasp_pass': bool(overall_status == STATUS_LIMITED_OFFLINE_PASS),
        'conflict_categories': all_conflict_categories,
        'input_invalid_reasons': [],
        'config': cfg.to_dict(),
        'map_meta': map_meta_summary,
        'map_credibility_audit': cred_audit['summary'],
        'trajectory_and_sampling': {
            'n_waypoints': n_wp,
            'n_segments': n_total_segments,
            'n_continuous_samples_checked': len(samples),
            'grid_voxel_size_mm': round(float(resolved_world_grid.voxel_size_m) * 1000.0, 3),
            'raw_max_waypoint_sphere_disp_mm': round(raw_max_wp_sphere_disp_m * 1000.0, 3),
            'raw_max_waypoint_joint_step_deg': round(float(np.rad2deg(raw_max_wp_joint_step_rad)), 3),
            'max_substep_sphere_disp_mm': round(max_substep_sphere_disp_m * 1000.0, 3),
            'max_substep_joint_step_deg': round(float(np.rad2deg(max_substep_joint_step_rad)), 3),
            'max_linear_vs_fk_midpoint_error_mm': round(max_linear_vs_fk_midpoint_err_m * 1000.0, 4),
            'max_swept_half_step_pad_mm': round(max_arc_swept_pad_m * 1000.0, 3) if cfg.apply_swept_half_step_pad else 0.0,
            'midpoint_kinematics_mode': 'exact_joint_interpolation_fk_with_arc_envelope_pad' if cfg.apply_swept_half_step_pad else 'substep_endpoints_only',
            'pregrasp_opening_mm': round(gap_m * 1000.0, 2),
            'target_proxy_enabled': bool(target_proxy_parsed is not None),
            'geometry_and_sampling_limitations': (
                'Robot links are approximated by inscribed sphere sets from offline USD collision OBBs '
                '(max corner undercut documented in xarm6_model fidelity_audit) plus exact OBB checks for '
                'static fixtures and self-collision; midpoint samples use exact joint-interpolation FK '
                '(quantifying chord-vs-arc deviation) and separate direct r_raw overlap from conservative '
                'swept-envelope padding; closed-loop controller tracking error and approach/close/extract phases are not verified.'
            ),
        },
        'clearances_and_margins': {
            'min_comfort_limit_margin_deg': round(min_comfort_margin_deg, 3),
            'min_hw_limit_margin_deg': round(min_hw_margin_deg, 3),
            'min_static_fixture_clearance_mm': round(min_static_clr_m * 1000.0, 3) if math.isfinite(min_static_clr_m) else None,
            'closest_static_pair': list(closest_static_pair_overall) if closest_static_pair_overall else None,
            'min_base_static_clearance_mm': (
                base_static_check['min_base_external_clearance_mm'] if base_static_check is not None else None
            ),
            'closest_base_static_pair': (
                base_static_check['closest_base_external_pair'] if base_static_check is not None else None
            ),
            'min_self_clearance_mm': round(min_self_clr_m * 1000.0, 3) if math.isfinite(min_self_clr_m) else None,
            'closest_self_pair': list(closest_self_pair_overall) if closest_self_pair_overall else None,
            'min_target_proxy_clearance_mm': round(min_target_proxy_clr_m * 1000.0, 3) if math.isfinite(min_target_proxy_clr_m) else None,
        },
        'conflicts_summary': conflicts_summary,
        'evidence_gaps_summary': evidence_gaps_summary,
        'by_part_continuous': part_stats_clean,
        'waypoint_only_comparison': waypoint_center_totals,
        'outside_grid_evidence': outside_grid_evidence,
        'base_static_external_check': base_static_check,
        'first_conflict': first_conflict,
        'first_swept_envelope_risk': first_swept_risk,
        'first_map_inconsistency': first_map_inconsistency,
        'first_insufficient_evidence': first_insufficient,
        'first_task_zone_insufficient_evidence': first_task_zone_insufficient,
    }


__all__ = [
    'ALL_VERIFIER_STATUSES',
    'OUTSIDE_GRID_POLICY_REQUIRE_SENSOR',
    'OUTSIDE_GRID_POLICY_STATIC_DECLARED',
    'PART_NAMES',
    'PregraspSafetyVerifierConfig',
    'RobotSphereKinematicsModel',
    'STATUS_CONFIRMED_CONFLICT',
    'STATUS_INPUT_INVALID',
    'STATUS_INSUFFICIENT_EVIDENCE',
    'STATUS_LIMITED_OFFLINE_PASS',
    'TASK_ZONE_PARTS',
    'audit_esdf_local_credibility',
    'evaluate_spheres_against_esdf_volume',
    'get_cached_sphere_model',
    'verify_pregrasp_trajectory',
    'verify_world_sphere_probes',
]

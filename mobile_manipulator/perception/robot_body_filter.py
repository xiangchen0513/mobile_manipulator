"""16A 相机视野内机器人本体过滤与深度一致性分层模块（纯 NumPy/SciPy，零真值泄漏）。

核心设计原则：
1. 深度语义显式核验：仅接受光轴 Z 深度（`optical_z_distance_to_image_plane`，对应
   `WristCameraConfig.depth_type = 'distance_to_image_plane'`，单位 m，近裁面 0.02 m），
   禁止将射线欧氏距离与光轴深度混用；
2. 单一几何真源与相机外壳防护：直接复用 `UsdCollisionValidator` 的冻结 USD 碰撞几何
   （`parallel_gripper_usd_colliders.json`）与 `UrdfArmChain(KINEMATICS_URDF)` 外参，
   明确区分碰撞近似 OBB 与可视模型；对包含相机原点的合并碰撞盒（`/World/Robot/xarm_link6/collisions`）
   自动跳过防全图误投，并记录在审计报告中；
3. 拍摄开度与时序同步防假定：严禁借用未来预抓开度冒充拍摄开度；无实测/指令开度时按
   合理开度范围扫描并仅做歧义标记，禁止无依据直接删点；自动核验 FK 与 `T_world_optical`
   同步误差，失配时默认禁止直接删点并输出歧义记录；
4. 深度一致性分层保护：只有实测深度与预测本体表面一致且证据充分时才排除该像素；
   明显位于本体前方的物体和碰撞盒透空区后方的真实环境一律保留；被排除像素、无深度与
   遮挡后方绝不写入已知空闲。
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np

from mobile_manipulator.contracts.gripper_geometry import (
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
)
from mobile_manipulator.kinematics.chain import UrdfArmChain
from mobile_manipulator.perception.segmenters.base import compute_array_sha256
from mobile_manipulator.project_paths import KINEMATICS_URDF
from mobile_manipulator.scene.usd_collision_validator import UsdCollisionValidator

SUPPORTED_DEPTH_CONVENTION = 'optical_z_distance_to_image_plane'
DEFAULT_CAMERA_NEAR_CLIP_M = 0.02

VALID_GRIPPER_OPENING_SOURCES: tuple[str, ...] = (
    'measured',
    'commanded',
    'inferred_script_reset',
    'estimated',
    'unknown',
)
FORBIDDEN_GRIPPER_OPENING_SOURCES: tuple[str, ...] = (
    'future_pregrasp',
    'pregrasp_target',
    'planned_pregrasp',
    'candidate_pregrasp',
)

WRIST_RIGID_BODIES: tuple[str, ...] = (
    'xarm_link6',
    'xarm_left_finger',
    'xarm_right_finger',
)


@dataclass(frozen=True)
class GripperCaptureState:
    """拍摄瞬间的夹爪开度状态与溯源声明（严禁使用未来预抓开度冒充）。"""

    source: str = 'unknown'
    opening_m: float | None = None
    opening_range_m: tuple[float, float] = (PARALLEL_FINGER_MIN_GAP_M, PARALLEL_FINGER_MAX_GAP_M)
    provenance: str = ''

    def __post_init__(self) -> None:
        src = str(self.source).strip().lower()
        if src in FORBIDDEN_GRIPPER_OPENING_SOURCES:
            raise ValueError(
                f'Forbidden gripper capture opening source {self.source!r}: '
                'future pregrasp opening must never be used as capture-time gripper state.'
            )
        if src not in VALID_GRIPPER_OPENING_SOURCES:
            raise ValueError(
                f'Unsupported gripper opening source {self.source!r}; '
                f'expected one of {VALID_GRIPPER_OPENING_SOURCES}.'
            )
        lo, hi = float(self.opening_range_m[0]), float(self.opening_range_m[1])
        if (
            not math.isfinite(lo)
            or not math.isfinite(hi)
            or lo < PARALLEL_FINGER_MIN_GAP_M - 1e-6
            or hi > PARALLEL_FINGER_MAX_GAP_M + 1e-6
            or lo > hi
        ):
            raise ValueError(
                f'Invalid opening_range_m={self.opening_range_m!r}; '
                f'must lie within [{PARALLEL_FINGER_MIN_GAP_M}, {PARALLEL_FINGER_MAX_GAP_M}] m.'
            )
        if src != 'unknown':
            if self.opening_m is None or not math.isfinite(float(self.opening_m)):
                raise ValueError(f'source={src!r} requires a finite opening_m.')
            val = float(self.opening_m)
            if val < PARALLEL_FINGER_MIN_GAP_M - 1e-6 or val > PARALLEL_FINGER_MAX_GAP_M + 1e-6:
                raise ValueError(
                    f'opening_m={val} out of parallel gripper physical range '
                    f'[{PARALLEL_FINGER_MIN_GAP_M}, {PARALLEL_FINGER_MAX_GAP_M}] m.'
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            'source': str(self.source).strip().lower(),
            'opening_m': round(float(self.opening_m), 6) if self.opening_m is not None else None,
            'opening_range_m': [round(float(self.opening_range_m[0]), 6), round(float(self.opening_range_m[1]), 6)],
            'provenance': str(self.provenance),
        }


@dataclass(frozen=True)
class RobotBodyFilterConfig:
    """机器人本体过滤配置（默认采取保守、零无依据删点策略）。"""

    depth_convention: str = SUPPORTED_DEPTH_CONVENTION
    near_clip_m: float = DEFAULT_CAMERA_NEAR_CLIP_M
    depth_min_m: float = 0.05
    depth_max_m: float = 2.50
    front_surface_tol_m: float = 0.010
    back_surface_tol_m: float = 0.012
    max_surface_thickness_m: float = 0.025
    max_sync_pos_err_m: float = 0.005
    max_sync_rot_err_deg: float = 0.50
    allow_inferred_opening_exclusion: bool = False
    allow_wrist_rigid_fallback_on_base_drift: bool = False
    opening_sweep_samples: int = 11
    target_conflict_reject_ratio: float = 0.25

    def to_dict(self) -> dict[str, Any]:
        return {
            'depth_convention': str(self.depth_convention),
            'near_clip_m': float(self.near_clip_m),
            'depth_min_m': float(self.depth_min_m),
            'depth_max_m': float(self.depth_max_m),
            'front_surface_tol_m': float(self.front_surface_tol_m),
            'back_surface_tol_m': float(self.back_surface_tol_m),
            'max_surface_thickness_m': float(self.max_surface_thickness_m),
            'max_sync_pos_err_m': float(self.max_sync_pos_err_m),
            'max_sync_rot_err_deg': float(self.max_sync_rot_err_deg),
            'allow_inferred_opening_exclusion': bool(self.allow_inferred_opening_exclusion),
            'allow_wrist_rigid_fallback_on_base_drift': bool(self.allow_wrist_rigid_fallback_on_base_drift),
            'opening_sweep_samples': int(self.opening_sweep_samples),
            'target_conflict_reject_ratio': float(self.target_conflict_reject_ratio),
        }


_CACHED_ROBOT_MODEL: tuple[UsdCollisionValidator, np.ndarray] | None = None


def get_cached_robot_geometry_and_camera_extrinsic() -> tuple[UsdCollisionValidator, np.ndarray]:
    """加载并缓存离线 USD 碰撞几何（零场景体）与 URDF 固连变换 `T_link6_color_optical`。"""
    global _CACHED_ROBOT_MODEL
    if _CACHED_ROBOT_MODEL is None:
        val = UsdCollisionValidator.from_offline_cache([])
        chain = UrdfArmChain(KINEMATICS_URDF)
        p_opt, r_opt = chain.fixed_transform('xarm_link6', 'xarm_camera_color_optical_frame')
        T_l6_opt = np.eye(4, dtype=np.float64)
        T_l6_opt[:3, :3] = r_opt.as_matrix()
        T_l6_opt[:3, 3] = np.asarray(p_opt, dtype=np.float64)
        _CACHED_ROBOT_MODEL = (val, T_l6_opt)
    return _CACHED_ROBOT_MODEL


def check_camera_kinematics_sync(
    *,
    base_pose_w: Sequence[float],
    q_arm_rad: np.ndarray,
    T_world_optical: np.ndarray,
    max_pos_err_m: float = 0.005,
    max_rot_err_deg: float = 0.50,
    T_link6_optical_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """核验 `(base_pose_w, q_arm_rad)` 的正运动学相机位姿与观测 `T_world_optical` 是否同步。"""
    val, T_l6_opt_default = get_cached_robot_geometry_and_camera_extrinsic()
    T_l6_opt = (
        np.asarray(T_link6_optical_override, dtype=np.float64)
        if T_link6_optical_override is not None
        else T_l6_opt_default
    )
    bp = tuple(float(v) for v in base_pose_w)
    q = np.asarray(q_arm_rad, dtype=np.float64).reshape(6)
    T_wo = np.asarray(T_world_optical, dtype=np.float64).reshape(4, 4)

    T_w_l6_fk = val.link6_world_pose(bp, q)
    T_wo_fk = T_w_l6_fk @ T_l6_opt

    dp_w = T_wo[:3, 3] - T_wo_fk[:3, 3]
    pos_err_m = float(np.linalg.norm(dp_w))
    xy_err_m = float(math.hypot(float(dp_w[0]), float(dp_w[1])))
    z_err_m = float(dp_w[2])

    R_rel = T_wo_fk[:3, :3].T @ T_wo[:3, :3]
    tr = float(np.clip(0.5 * (np.trace(R_rel) - 1.0), -1.0, 1.0))
    rot_err_deg = float(math.degrees(math.acos(tr)))

    T_w_l6_from_cam = T_wo @ np.linalg.inv(T_l6_opt)
    sync_ok = bool((pos_err_m <= float(max_pos_err_m)) and (rot_err_deg <= float(max_rot_err_deg)))
    return {
        'pose_sync_ok': sync_ok,
        'sync_pos_err_mm': round(pos_err_m * 1000.0, 3),
        'sync_xy_err_mm': round(xy_err_m * 1000.0, 3),
        'sync_z_err_mm': round(z_err_m * 1000.0, 3),
        'sync_delta_world_mm': [round(float(v) * 1000.0, 3) for v in dp_w],
        'sync_rot_err_deg': round(rot_err_deg, 4),
        'max_pos_err_mm': round(float(max_pos_err_m) * 1000.0, 3),
        'max_rot_err_deg': float(max_rot_err_deg),
        'T_world_link6_fk': T_w_l6_fk,
        'T_world_link6_from_cam': T_w_l6_from_cam,
        'T_link6_optical_urdf': T_l6_opt,
    }


def _collect_robot_obbs_in_optical(
    *,
    base_pose_w: tuple[float, float, float],
    q_arm_rad: np.ndarray,
    T_world_optical: np.ndarray,
    finger_gap_m: float,
    include_bodies: Sequence[str] | None = None,
    use_camera_rigid_wrist_frame: bool = False,
    T_link6_optical_override: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """构造指定构型下各机器人连杆 USD 碰撞 OBB 在相机光学系中的位姿与半长。"""
    val, T_l6_opt_default = get_cached_robot_geometry_and_camera_extrinsic()
    T_l6_opt = (
        np.asarray(T_link6_optical_override, dtype=np.float64)
        if T_link6_optical_override is not None
        else T_l6_opt_default
    )
    T_ow = np.linalg.inv(np.asarray(T_world_optical, dtype=np.float64))
    poses_w = val._robot_body_poses(base_pose_w, q_arm_rad, finger_gap_m=float(finger_gap_m))
    finger_offs = val._finger_offsets(float(finger_gap_m))
    T_opt_l6_rigid = np.linalg.inv(T_l6_opt)

    allowed = set(include_bodies) if include_bodies is not None else None
    boxes: list[dict[str, Any]] = []
    for path_r, body_r, grp_r, c_loc, h_loc, _ in val._robot_meta:
        if allowed is not None and body_r not in allowed:
            continue
        if use_camera_rigid_wrist_frame and body_r in WRIST_RIGID_BODIES:
            if body_r == 'xarm_link6':
                T_opt_body = T_opt_l6_rigid
            else:
                T_opt_body = T_opt_l6_rigid @ finger_offs[body_r]
            frame_src = 'camera_rigid_wrist_urdf'
        else:
            T_opt_body = T_ow @ poses_w[body_r]
            frame_src = 'fk_base_and_q'
        # 将 OBB 局部中心对齐到几何中心，使局部包围盒严格对称于 [-h_loc, +h_loc]
        T_opt_box = T_opt_body.copy()
        T_opt_box[:3, 3] = T_opt_body[:3, :3] @ c_loc + T_opt_body[:3, 3]
        boxes.append({
            'path': str(path_r),
            'body': str(body_r),
            'group': str(grp_r),
            'T_opt_box': T_opt_box,
            'half_extents': np.asarray(h_loc, dtype=np.float64).copy(),
            'frame_source': frame_src,
            'geometry_model_type': 'usd_collision_obb_approx',
        })
    return boxes


def raycast_obbs_optical(
    *,
    obbs: Sequence[Mapping[str, Any]],
    K: np.ndarray,
    image_hw: tuple[int, int],
    near_clip_m: float = DEFAULT_CAMERA_NEAR_CLIP_M,
    depth_max_m: float = 2.50,
    camera_inside_margin_m: float = 1e-4,
) -> dict[str, Any]:
    """对光学系下的一组 OBB 做精确光轴深度射线相交（自动跳过包含相机原点的外壳包围盒）。

    注意：像素射线方向为 `[(u - cx)/fx, (v - cy)/fy, 1.0]`，故交点参数 `t` 严格等于
    ROS 光学系 `+Z` 光轴深度（`distance_to_image_plane`，单位 m）。
    """
    H, W = int(image_hw[0]), int(image_hw[1])
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    fx, fy, cx, cy = float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])
    if fx <= 0.0 or fy <= 0.0:
        raise ValueError(f'Invalid focal lengths in K: fx={fx}, fy={fy}')

    pred_enter = np.full((H, W), np.inf, dtype=np.float64)
    pred_exit = np.full((H, W), np.nan, dtype=np.float64)
    pred_idx = np.full((H, W), -1, dtype=np.int32)

    signs = np.array(
        [[sx, sy, sz] for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )

    skipped_housing: list[dict[str, Any]] = []
    per_box_stats: list[dict[str, Any]] = []
    box_names: list[str] = []

    for idx, box in enumerate(obbs):
        T_ob = np.asarray(box['T_opt_box'], dtype=np.float64)
        h = np.asarray(box['half_extents'], dtype=np.float64).reshape(3)
        bpath = str(box.get('path', f'box_{idx}'))
        bbody = str(box.get('body', bpath))
        box_names.append(bbody)

        T_bo = np.linalg.inv(T_ob)
        o_box = T_bo[:3, 3]
        R_bo = T_bo[:3, :3]

        # 1) 相机外壳防全图误投：若相机光学中心位于该 OBB 内部（含近裁容差），直接跳过并记录
        cam_inside = bool(np.all(np.abs(o_box) <= (h + float(camera_inside_margin_m))))
        if cam_inside:
            skipped_housing.append({
                'path': bpath,
                'body': bbody,
                'reason': 'camera_origin_inside_obb_housing_box',
                'camera_origin_in_box_m': [round(float(v), 5) for v in o_box],
                'half_extents_m': [round(float(v), 5) for v in h],
                'geometry_model_type': str(box.get('geometry_model_type', 'usd_collision_obb_approx')),
            })
            per_box_stats.append({
                'path': bpath,
                'body': bbody,
                'skipped_camera_housing': True,
                'hit_pixels': 0,
                'z_c_range_m': None,
            })
            continue

        # 2) 8 角点视锥快速裁剪（计算可能命中的最小图像包围框，加速 20x 以上）
        corners_c = (signs * h[None, :]) @ T_ob[:3, :3].T + T_ob[:3, 3]
        z_min_c = float(corners_c[:, 2].min())
        z_max_c = float(corners_c[:, 2].max())
        if z_max_c <= float(near_clip_m) or z_min_c >= float(depth_max_m):
            per_box_stats.append({
                'path': bpath,
                'body': bbody,
                'skipped_camera_housing': False,
                'hit_pixels': 0,
                'z_c_range_m': [round(z_min_c, 5), round(z_max_c, 5)],
            })
            continue

        if z_min_c <= float(near_clip_m):
            # 盒体横跨近裁剪面，保守覆盖全图扫描（极少发生）
            u0, u1, v0, v1 = 0, W - 1, 0, H - 1
        else:
            us_c = fx * (corners_c[:, 0] / corners_c[:, 2]) + cx
            vs_c = fy * (corners_c[:, 1] / corners_c[:, 2]) + cy
            u0 = max(0, int(math.floor(float(us_c.min()))) - 2)
            u1 = min(W - 1, int(math.ceil(float(us_c.max()))) + 2)
            v0 = max(0, int(math.floor(float(vs_c.min()))) - 2)
            v1 = min(H - 1, int(math.ceil(float(vs_c.max()))) + 2)
            if u0 > u1 or v0 > v1:
                per_box_stats.append({
                    'path': bpath,
                    'body': bbody,
                    'skipped_camera_housing': False,
                    'hit_pixels': 0,
                    'z_c_range_m': [round(z_min_c, 5), round(z_max_c, 5)],
                })
                continue

        # 3) 在裁剪窗口内精确求解 Slab 射线-AABB 相交
        uu, vv = np.meshgrid(
            np.arange(u0, u1 + 1, dtype=np.float64),
            np.arange(v0, v1 + 1, dtype=np.float64),
        )
        dirs_c = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(uu)], axis=-1).reshape(-1, 3)
        dirs_b = dirs_c @ R_bo.T

        with np.errstate(divide='ignore', invalid='ignore'):
            inv_d = np.where(np.abs(dirs_b) > 1e-12, 1.0 / dirs_b, np.inf)
            t1 = (-h[None, :] - o_box[None, :]) * inv_d
            t2 = (+h[None, :] - o_box[None, :]) * inv_d
        parallel = np.abs(dirs_b) <= 1e-12
        inside_slab = (o_box[None, :] >= -h[None, :]) & (o_box[None, :] <= h[None, :])
        tmin_ax = np.where(parallel, np.where(inside_slab, -np.inf, np.inf), np.minimum(t1, t2))
        tmax_ax = np.where(parallel, np.where(inside_slab, np.inf, -np.inf), np.maximum(t1, t2))
        t_enter = np.max(tmin_ax, axis=1)
        t_exit = np.min(tmax_ax, axis=1)

        hit = (
            (t_exit >= np.maximum(t_enter, float(near_clip_m)))
            & (t_enter >= float(near_clip_m))
            & (t_enter <= float(depth_max_m))
        )
        n_hit = int(hit.sum())
        per_box_stats.append({
            'path': bpath,
            'body': bbody,
            'skipped_camera_housing': False,
            'hit_pixels': n_hit,
            'z_c_range_m': [round(z_min_c, 5), round(z_max_c, 5)],
            'pred_depth_range_m': (
                [round(float(t_enter[hit].min()), 5), round(float(t_enter[hit].max()), 5)]
                if n_hit > 0 else None
            ),
        })
        if n_hit == 0:
            continue

        sh_h, sh_w = uu.shape
        hit_2d = hit.reshape(sh_h, sh_w)
        te_2d = t_enter.reshape(sh_h, sh_w)
        tx_2d = t_exit.reshape(sh_h, sh_w)

        sub_enter = pred_enter[v0 : v1 + 1, u0 : u1 + 1]
        sub_exit = pred_exit[v0 : v1 + 1, u0 : u1 + 1]
        sub_idx = pred_idx[v0 : v1 + 1, u0 : u1 + 1]

        better = hit_2d & (te_2d < sub_enter)
        sub_enter[better] = te_2d[better]
        sub_exit[better] = tx_2d[better]
        sub_idx[better] = int(idx)

    projected = np.isfinite(pred_enter)
    pred_enter_out = np.where(projected, pred_enter, np.nan).astype(np.float32)
    pred_exit_out = np.where(projected, pred_exit, np.nan).astype(np.float32)
    return {
        'projected_mask': projected,
        'pred_depth_enter_m': pred_enter_out,
        'pred_depth_exit_m': pred_exit_out,
        'pred_box_index': pred_idx,
        'box_bodies': box_names,
        'per_box_stats': per_box_stats,
        'skipped_camera_housing_boxes': skipped_housing,
    }


def render_robot_and_world_boxes_synthetic_depth(
    *,
    base_pose_w: Sequence[float],
    q_arm_rad: np.ndarray,
    T_world_optical: np.ndarray,
    K: np.ndarray,
    image_hw: tuple[int, int] = (480, 640),
    finger_gap_m: float = PARALLEL_FINGER_MAX_GAP_M,
    world_boxes: Sequence[Mapping[str, Any]] = (),
    include_robot: bool = True,
    near_clip_m: float = DEFAULT_CAMERA_NEAR_CLIP_M,
    depth_max_m: float = 2.50,
) -> dict[str, Any]:
    """用统一精确光轴深度射线-OBB 渲染合成对照深度图（返回机器人/物体逐像素真值标签）。"""
    bp = tuple(float(v) for v in base_pose_w)
    q = np.asarray(q_arm_rad, dtype=np.float64).reshape(6)
    T_wo = np.asarray(T_world_optical, dtype=np.float64).reshape(4, 4)
    T_ow = np.linalg.inv(T_wo)

    obbs: list[dict[str, Any]] = []
    tags: list[str] = []
    if include_robot:
        r_obbs = _collect_robot_obbs_in_optical(
            base_pose_w=bp,
            q_arm_rad=q,
            T_world_optical=T_wo,
            finger_gap_m=float(finger_gap_m),
        )
        for b in r_obbs:
            obbs.append(b)
            tags.append('robot')
    for idx, wb in enumerate(world_boxes):
        c_w = np.asarray(wb['center_w'], dtype=np.float64).reshape(3)
        sz = np.asarray(wb['size_xyz'], dtype=np.float64).reshape(3)
        R_w = np.asarray(wb.get('R_w', np.eye(3)), dtype=np.float64).reshape(3, 3)
        T_wb = np.eye(4, dtype=np.float64)
        T_wb[:3, :3] = R_w
        T_wb[:3, 3] = c_w
        obbs.append({
            'path': str(wb.get('name', f'world_box_{idx}')),
            'body': str(wb.get('label', wb.get('name', f'world_box_{idx}'))),
            'group': 'synthetic_world',
            'T_opt_box': T_ow @ T_wb,
            'half_extents': 0.5 * sz,
            'geometry_model_type': 'analytical_box',
        })
        tags.append(str(wb.get('label', f'world_box_{idx}')))

    rc = raycast_obbs_optical(
        obbs=obbs,
        K=K,
        image_hw=image_hw,
        near_clip_m=near_clip_m,
        depth_max_m=depth_max_m,
    )
    hit = rc['projected_mask']
    depth_m = np.where(hit, rc['pred_depth_enter_m'], 0.0).astype(np.float32)
    bidx = rc['pred_box_index']
    gt_robot = np.zeros(image_hw, dtype=bool)
    label_masks: dict[str, np.ndarray] = {}
    for i, tg in enumerate(tags):
        m = bidx == i
        if tg == 'robot':
            gt_robot |= m
        else:
            label_masks[tg] = label_masks.get(tg, np.zeros(image_hw, dtype=bool)) | m

    return {
        'depth_m': depth_m,
        'valid_depth': hit.copy(),
        'gt_robot_mask': gt_robot,
        'gt_label_masks': label_masks,
        'skipped_camera_housing_boxes': rc['skipped_camera_housing_boxes'],
    }


def _classify_depth_consistency(
    *,
    depth_m: np.ndarray,
    eff_valid_depth: np.ndarray,
    proj_mask: np.ndarray,
    pred_enter_m: np.ndarray,
    pred_exit_m: np.ndarray,
    front_tol_m: float,
    back_tol_m: float,
    max_thickness_m: float,
) -> dict[str, np.ndarray]:
    """根据精确光轴深度区间区分本体表面一致、本体前方遮挡物与本体近似后方环境。"""
    H, W = depth_m.shape
    consistent = np.zeros((H, W), dtype=bool)
    in_front = np.zeros((H, W), dtype=bool)
    behind_kept = np.zeros((H, W), dtype=bool)
    no_depth = proj_mask & (~eff_valid_depth)

    overlap = proj_mask & eff_valid_depth
    if overlap.any():
        d_o = depth_m[overlap].astype(np.float64)
        te = pred_enter_m[overlap].astype(np.float64)
        tx = pred_exit_m[overlap].astype(np.float64)
        upper = np.minimum(tx + float(back_tol_m), te + float(max_thickness_m))
        lower = te - float(front_tol_m)

        m_front = d_o < lower
        m_match = (d_o >= lower) & (d_o <= upper)
        m_behind = d_o > upper

        ys, xs = np.nonzero(overlap)
        in_front[ys[m_front], xs[m_front]] = True
        consistent[ys[m_match], xs[m_match]] = True
        behind_kept[ys[m_behind], xs[m_behind]] = True

    return {
        'consistent': consistent,
        'in_front': in_front,
        'behind_kept': behind_kept,
        'no_depth': no_depth,
    }


def filter_robot_body_depth(
    *,
    depth_m: np.ndarray,
    valid_depth: np.ndarray,
    K: np.ndarray,
    T_world_optical: np.ndarray,
    base_pose_w: Sequence[float],
    q_arm_rad: np.ndarray,
    gripper_state: GripperCaptureState | None = None,
    pred_target_mask: np.ndarray | None = None,
    config: RobotBodyFilterConfig | None = None,
    T_link6_optical_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """对单帧 RGB-D 执行机器人本体投影、同步核验、深度一致性分层与目标冲突检查。

    关键安全不变量：
    - 仅当 `depth_convention == 'optical_z_distance_to_image_plane'` 且观测深度与预测本体表面一致、
      同时同步和开度证据充分时，才写入 `robot_confirmed_mask` 允许从环境深度排除；
    - 明显位于本体前方的物体像素保留在 `foreground_in_front_of_robot_mask` 且不排除；
    - 碰撞近似 OBB 后方的真实环境像素保留在 `behind_robot_approx_kept_mask` 且不排除；
    - 缺失实测开度或同步偏差时，相关像素写入 `robot_ambiguous_mask`，禁止无依据直接删点；
    - 与预测目标掩膜重叠时显式输出 `target_robot_conflict_mask` 并给出过滤后目标掩膜与冲突拒绝标志。
    """
    cfg = config if config is not None else RobotBodyFilterConfig()
    if str(cfg.depth_convention) != SUPPORTED_DEPTH_CONVENTION:
        raise ValueError(
            f'Unsupported depth_convention={cfg.depth_convention!r}; '
            f'only {SUPPORTED_DEPTH_CONVENTION!r} is supported.'
        )
    gstate = gripper_state if gripper_state is not None else GripperCaptureState(source='unknown', opening_m=None)

    d_arr = np.asarray(depth_m, dtype=np.float32)
    vd_arr = np.asarray(valid_depth, dtype=bool)
    if d_arr.ndim != 2 or vd_arr.shape != d_arr.shape:
        raise ValueError(f'depth_m shape {d_arr.shape} and valid_depth shape {vd_arr.shape} must match 2D.')
    H, W = int(d_arr.shape[0]), int(d_arr.shape[1])
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    T_wo = np.asarray(T_world_optical, dtype=np.float64).reshape(4, 4)
    bp = tuple(float(v) for v in base_pose_w)
    q_arr = np.asarray(q_arm_rad, dtype=np.float64).reshape(6)
    if not (np.isfinite(K_arr).all() and np.isfinite(T_wo).all() and np.isfinite(q_arr).all() and all(math.isfinite(v) for v in bp)):
        raise ValueError('Non-finite K, T_world_optical, base_pose_w, or q_arm_rad provided to filter_robot_body_depth.')

    eff_vd = vd_arr & np.isfinite(d_arr) & (d_arr >= float(cfg.depth_min_m)) & (d_arr <= float(cfg.depth_max_m))

    sync = check_camera_kinematics_sync(
        base_pose_w=bp,
        q_arm_rad=q_arr,
        T_world_optical=T_wo,
        max_pos_err_m=cfg.max_sync_pos_err_m,
        max_rot_err_deg=cfg.max_sync_rot_err_deg,
        T_link6_optical_override=T_link6_optical_override,
    )
    pose_sync_ok = bool(sync['pose_sync_ok'])

    gsrc = str(gstate.source).strip().lower()
    opening_confirmed_for_exclusion = (
        gsrc in ('measured', 'commanded')
        or (gsrc == 'inferred_script_reset' and bool(cfg.allow_inferred_opening_exclusion))
    )

    confirmed_obbs: list[dict[str, Any]] = []
    ambiguous_obbs: list[dict[str, Any]] = []
    exclusion_block_reasons: list[str] = []

    non_finger_bodies = ('base_footprint', 'xarm_link1', 'xarm_link2', 'xarm_link3', 'xarm_link4', 'xarm_link5', 'xarm_link6')
    finger_bodies = ('xarm_left_finger', 'xarm_right_finger')

    # 1) 非夹指连杆（底盘 + link1..6）
    if pose_sync_ok:
        confirmed_obbs.extend(_collect_robot_obbs_in_optical(
            base_pose_w=bp,
            q_arm_rad=q_arr,
            T_world_optical=T_wo,
            finger_gap_m=float(gstate.opening_m) if gstate.opening_m is not None else PARALLEL_FINGER_MAX_GAP_M,
            include_bodies=non_finger_bodies,
            use_camera_rigid_wrist_frame=False,
            T_link6_optical_override=T_link6_optical_override,
        ))
    else:
        exclusion_block_reasons.append(
            f'pose_sync_mismatch(pos={sync["sync_pos_err_mm"]}mm,rot={sync["sync_rot_err_deg"]}deg)'
        )
        ambiguous_obbs.extend(_collect_robot_obbs_in_optical(
            base_pose_w=bp,
            q_arm_rad=q_arr,
            T_world_optical=T_wo,
            finger_gap_m=float(gstate.opening_m) if gstate.opening_m is not None else PARALLEL_FINGER_MAX_GAP_M,
            include_bodies=non_finger_bodies,
            use_camera_rigid_wrist_frame=False,
            T_link6_optical_override=T_link6_optical_override,
        ))

    # 2) 左右平行夹指（取决于开度证据与同步策略）
    use_rigid_wrist_for_fingers = (not pose_sync_ok) and bool(cfg.allow_wrist_rigid_fallback_on_base_drift)
    if opening_confirmed_for_exclusion and gstate.opening_m is not None and (pose_sync_ok or use_rigid_wrist_for_fingers):
        confirmed_obbs.extend(_collect_robot_obbs_in_optical(
            base_pose_w=bp,
            q_arm_rad=q_arr,
            T_world_optical=T_wo,
            finger_gap_m=float(gstate.opening_m),
            include_bodies=finger_bodies,
            use_camera_rigid_wrist_frame=use_rigid_wrist_for_fingers,
            T_link6_optical_override=T_link6_optical_override,
        ))
    else:
        if not opening_confirmed_for_exclusion:
            exclusion_block_reasons.append(f'gripper_opening_unconfirmed(source={gsrc})')
        # 使用合理开度范围（或已知开度在未同步时的固连估计）生成歧义包络，禁止直接删点
        lo_g, hi_g = float(gstate.opening_range_m[0]), float(gstate.opening_range_m[1])
        if gstate.opening_m is not None and gsrc != 'unknown':
            sweep_gaps = np.unique(np.concatenate([
                np.linspace(lo_g, hi_g, max(2, int(cfg.opening_sweep_samples))),
                np.array([float(gstate.opening_m)], dtype=np.float64),
            ]))
        else:
            sweep_gaps = np.linspace(lo_g, hi_g, max(2, int(cfg.opening_sweep_samples)))
        # 注意：未同步时同时纳入 camera_rigid_wrist（相机实际固连看到的夹指位置）与 FK 位置作为歧义包络
        for gap_v in sweep_gaps:
            ambiguous_obbs.extend(_collect_robot_obbs_in_optical(
                base_pose_w=bp,
                q_arm_rad=q_arr,
                T_world_optical=T_wo,
                finger_gap_m=float(gap_v),
                include_bodies=finger_bodies,
                use_camera_rigid_wrist_frame=(not pose_sync_ok),
                T_link6_optical_override=T_link6_optical_override,
            ))

    rc_conf = raycast_obbs_optical(
        obbs=confirmed_obbs,
        K=K_arr,
        image_hw=(H, W),
        near_clip_m=cfg.near_clip_m,
        depth_max_m=cfg.depth_max_m,
    )
    rc_amb = raycast_obbs_optical(
        obbs=ambiguous_obbs,
        K=K_arr,
        image_hw=(H, W),
        near_clip_m=cfg.near_clip_m,
        depth_max_m=cfg.depth_max_m,
    )

    cls_conf = _classify_depth_consistency(
        depth_m=d_arr,
        eff_valid_depth=eff_vd,
        proj_mask=rc_conf['projected_mask'],
        pred_enter_m=rc_conf['pred_depth_enter_m'],
        pred_exit_m=rc_conf['pred_depth_exit_m'],
        front_tol_m=cfg.front_surface_tol_m,
        back_tol_m=cfg.back_surface_tol_m,
        max_thickness_m=cfg.max_surface_thickness_m,
    )
    cls_amb = _classify_depth_consistency(
        depth_m=d_arr,
        eff_valid_depth=eff_vd,
        proj_mask=rc_amb['projected_mask'],
        pred_enter_m=rc_amb['pred_depth_enter_m'],
        pred_exit_m=rc_amb['pred_depth_exit_m'],
        front_tol_m=cfg.front_surface_tol_m,
        back_tol_m=cfg.back_surface_tol_m,
        max_thickness_m=cfg.max_surface_thickness_m,
    )

    robot_confirmed_mask = cls_conf['consistent']
    robot_ambiguous_mask = cls_amb['consistent'] & (~robot_confirmed_mask)
    robot_projected_mask = rc_conf['projected_mask'] | rc_amb['projected_mask']
    foreground_in_front_mask = (cls_conf['in_front'] | cls_amb['in_front']) & (~robot_confirmed_mask) & (~robot_ambiguous_mask)
    behind_approx_kept_mask = (
        (cls_conf['behind_kept'] | cls_amb['behind_kept'])
        & (~robot_confirmed_mask)
        & (~robot_ambiguous_mask)
        & (~foreground_in_front_mask)
    )
    no_depth_in_proj_mask = robot_projected_mask & (~eff_vd)

    # 合并预测本体深度图（用于可视化与残差分析：优先确认模型，其次歧义模型）
    pred_depth_enter = np.where(
        rc_conf['projected_mask'],
        rc_conf['pred_depth_enter_m'],
        rc_amb['pred_depth_enter_m'],
    ).astype(np.float32)

    # 实测深度残差统计（分别统计确认区与歧义区）
    def _residual_stats(mask: np.ndarray, pred_d: np.ndarray) -> dict[str, Any]:
        m = mask & eff_vd & np.isfinite(pred_d)
        n = int(m.sum())
        if n == 0:
            return {'n_pixels': 0, 'min_mm': None, 'median_mm': None, 'mean_mm': None, 'max_mm': None, 'p95_abs_mm': None}
        diff_mm = (d_arr[m].astype(np.float64) - pred_d[m].astype(np.float64)) * 1000.0
        return {
            'n_pixels': n,
            'min_mm': round(float(diff_mm.min()), 3),
            'median_mm': round(float(np.median(diff_mm)), 3),
            'mean_mm': round(float(diff_mm.mean()), 3),
            'max_mm': round(float(diff_mm.max()), 3),
            'p95_abs_mm': round(float(np.percentile(np.abs(diff_mm), 95)), 3),
        }

    confirmed_res = _residual_stats(robot_confirmed_mask, rc_conf['pred_depth_enter_m'])
    ambiguous_res = _residual_stats(robot_ambiguous_mask, rc_amb['pred_depth_enter_m'])

    # 预测目标掩膜重叠与冲突检查
    target_conflict_mask = np.zeros((H, W), dtype=bool)
    target_confirmed_overlap = np.zeros((H, W), dtype=bool)
    target_ambiguous_overlap = np.zeros((H, W), dtype=bool)
    filtered_target_mask: np.ndarray | None = None
    target_valid_before = 0
    target_valid_after = 0
    target_conflict_ratio = 0.0
    target_conflict_reject = False

    if pred_target_mask is not None:
        tm = np.asarray(pred_target_mask, dtype=bool)
        if tm.shape != (H, W):
            raise ValueError(f'pred_target_mask shape {tm.shape} != depth shape {(H, W)}')
        tm_vd = tm & eff_vd
        target_valid_before = int(tm_vd.sum())
        target_confirmed_overlap = tm_vd & robot_confirmed_mask
        target_ambiguous_overlap = tm_vd & robot_ambiguous_mask
        target_conflict_mask = target_confirmed_overlap | target_ambiguous_overlap
        filtered_target_mask = tm & (~target_conflict_mask)
        target_valid_after = int((filtered_target_mask & eff_vd).sum())
        if target_valid_before > 0:
            target_conflict_ratio = float(target_conflict_mask.sum()) / float(target_valid_before)
            target_conflict_reject = bool(target_conflict_ratio >= float(cfg.target_conflict_reject_ratio))

    # 仅排除深度一致且证据充分的确认本体像素（不删除前方物体、后方背景与歧义像素）
    env_valid_after_robot_filter = eff_vd & (~robot_confirmed_mask)
    filtered_env_depth_m = np.where(env_valid_after_robot_filter, d_arr, 0.0).astype(np.float32)

    confirmed_sha = compute_array_sha256(robot_confirmed_mask)
    ambiguous_sha = compute_array_sha256(robot_ambiguous_mask)

    # 合并相机外壳跳过列表（按 path 去重）
    seen_skip: dict[str, dict[str, Any]] = {}
    for row in (*rc_conf['skipped_camera_housing_boxes'], *rc_amb['skipped_camera_housing_boxes']):
        seen_skip[row['path']] = row

    sync_summary = {
        k: v for k, v in sync.items()
        if not isinstance(v, np.ndarray)
    }

    summary = {
        'schema': 'exp16a_robot_body_filter_v1',
        'depth_convention': cfg.depth_convention,
        'geometry_model_note': (
            'Projected bodies use offline USD collision OBB approximations (parallel_gripper_usd_colliders.json), '
            'not high-poly visual meshes; depth-consistency gating prevents deleting real background seen through OBB corners.'
        ),
        'gripper_capture_state': gstate.to_dict(),
        'config': cfg.to_dict(),
        'pose_sync': sync_summary,
        'sync_fallback_mode': 'wrist_rigid_only' if use_rigid_wrist_for_fingers else 'none',
        'exclusion_block_reasons': exclusion_block_reasons,
        'skipped_camera_housing_boxes': list(seen_skip.values()),
        'n_valid_depth_pixels_before': int(eff_vd.sum()),
        'n_valid_depth_pixels_after': int(env_valid_after_robot_filter.sum()),
        'n_projected_pixels': int(robot_projected_mask.sum()),
        'n_confirmed_robot_pixels': int(robot_confirmed_mask.sum()),
        'n_ambiguous_robot_pixels': int(robot_ambiguous_mask.sum()),
        'n_foreground_in_front_kept_pixels': int(foreground_in_front_mask.sum()),
        'n_behind_approx_kept_pixels': int(behind_approx_kept_mask.sum()),
        'n_no_depth_in_proj_pixels': int(no_depth_in_proj_mask.sum()),
        'confirmed_depth_residual_mm': confirmed_res,
        'ambiguous_depth_residual_mm': ambiguous_res,
        'target_valid_depth_pixels_before': int(target_valid_before),
        'target_valid_depth_pixels_after': int(target_valid_after),
        'target_robot_confirmed_overlap_pixels': int(target_confirmed_overlap.sum()),
        'target_robot_ambiguous_overlap_pixels': int(target_ambiguous_overlap.sum()),
        'target_robot_conflict_pixels': int(target_conflict_mask.sum()),
        'target_robot_conflict_ratio': round(float(target_conflict_ratio), 5),
        'target_conflict_reject': bool(target_conflict_reject),
        'robot_filter_executed': True,
        'robot_mask_excluded_any': bool(robot_confirmed_mask.any()),
        'fingerprints': {
            'robot_confirmed_mask_sha256': confirmed_sha,
            'robot_ambiguous_mask_sha256': ambiguous_sha,
        },
        'confirmed_box_stats': rc_conf['per_box_stats'],
        'ambiguous_n_boxes_tested': len(ambiguous_obbs),
    }

    return {
        'summary': summary,
        'robot_projected_mask': robot_projected_mask,
        'robot_confirmed_mask': robot_confirmed_mask,
        'robot_ambiguous_mask': robot_ambiguous_mask,
        'foreground_in_front_of_robot_mask': foreground_in_front_mask,
        'behind_robot_approx_kept_mask': behind_approx_kept_mask,
        'no_depth_in_robot_proj_mask': no_depth_in_proj_mask,
        'target_robot_conflict_mask': target_conflict_mask,
        'filtered_target_mask': filtered_target_mask,
        'env_valid_depth_after_robot_filter': env_valid_after_robot_filter,
        'filtered_env_depth_m': filtered_env_depth_m,
        'pred_robot_depth_enter_m': pred_depth_enter,
        'confirmed_pred_depth_enter_m': rc_conf['pred_depth_enter_m'],
        'ambiguous_pred_depth_enter_m': rc_amb['pred_depth_enter_m'],
        'pose_sync_full': sync,
    }


__all__ = [
    'DEFAULT_CAMERA_NEAR_CLIP_M',
    'FORBIDDEN_GRIPPER_OPENING_SOURCES',
    'GripperCaptureState',
    'RobotBodyFilterConfig',
    'SUPPORTED_DEPTH_CONVENTION',
    'VALID_GRIPPER_OPENING_SOURCES',
    'WRIST_RIGID_BODIES',
    'check_camera_kinematics_sync',
    'filter_robot_body_depth',
    'get_cached_robot_geometry_and_camera_extrinsic',
    'raycast_obbs_optical',
    'render_robot_and_world_boxes_synthetic_depth',
]

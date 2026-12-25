"""纯在线观测保存与回放模块（物理隔离离线真值，严禁读取或导入 offline_gt / evaluation）。

说明：
- 本模块仅负责读取/保存 `online_meta.json` + `view_<i_name>.npz` 并构建在线 `MultiViewSceneFusion` 与
  `GraspObservationInput`；
- 离线真值加载（`OfflineGtCase` / `load_offline_gt_case`）与事后离线方法评测已物理迁移至
  `mobile_manipulator/evaluation/replay.py`。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any, Sequence

import numpy as np

from mobile_manipulator.grasping.interface import GraspObservationInput
from mobile_manipulator.perception.geometry_fit import fit_single_view_geometry
from mobile_manipulator.perception.multiview_fusion import MultiViewSceneFusion
from mobile_manipulator.perception.segmenter import SegmentationResult, target_class_to_shape_family
from mobile_manipulator.perception.task_frame import IdealSimBasePoseProvider, TaskFrame


REPLAY_SCHEMA_VERSION = 'obs_replay_v1'
CAMERA_FRAME_CONVENTION = 'ros_optical_x_right_y_down_z_forward'
DEPTH_UNIT = 'm'


@dataclass
class SavedViewFrame:
    """单个保存视角的纯在线传感器与机器人状态帧。"""
    view_index: int
    view_name: str
    rgb: np.ndarray                 # (H, W, 3) uint8
    depth_m: np.ndarray             # (H, W) float32, meters
    valid_depth: np.ndarray         # (H, W) bool
    K: np.ndarray                   # (3, 3) float64
    T_world_optical: np.ndarray     # (4, 4) float64
    target_mask: np.ndarray         # (H, W) bool
    obstacle_mask: np.ndarray       # (H, W) bool
    q_view_actual: np.ndarray       # (6,) float64
    base_pose_w: tuple[float, float, float]
    mask_source: str = 'oracle_instance_seg'
    depth_unit: str = DEPTH_UNIT
    camera_frame_convention: str = CAMERA_FRAME_CONVENTION

    def as_camera_frame(self) -> SimpleNamespace:
        return SimpleNamespace(
            rgb=self.rgb,
            depth_m=self.depth_m,
            valid_depth=self.valid_depth,
            K=self.K,
            T_world_optical=self.T_world_optical,
        )


@dataclass
class OnlineReplayCase:
    """严格仅含在线可观测信息的回放用例（不含动态三维真值或资产 ID）。"""
    case_id: str
    case_dir: Path
    scene_name: str
    scene_version: str
    seed: int
    target_class: str
    floor_z_m: float
    shelf_front_edge_x: float
    shelf_clearance_m: float
    retract_mode: str
    base_pose_w: tuple[float, float, float]
    q_home: np.ndarray
    q_start_canon: np.ndarray
    mask_source: str
    depth_unit: str
    camera_frame_convention: str
    static_fixture_shapes: list[dict[str, Any]]
    views: list[SavedViewFrame]
    extra_online_meta: dict[str, Any] = field(default_factory=dict)
    requested_n_views: int | None = None
    available_n_views: int = 0
    unverifiable_fields: list[str] = field(default_factory=list)


def save_online_observation_case(
    case_dir: Path | str,
    *,
    case_id: str,
    scene_name: str,
    scene_version: str,
    seed: int,
    target_class: str,
    floor_z_m: float,
    shelf_front_edge_x: float,
    shelf_clearance_m: float,
    retract_mode: str,
    base_pose_w: tuple[float, float, float],
    q_home: np.ndarray,
    q_start_canon: np.ndarray,
    static_fixture_shapes: list[dict[str, Any]],
    views_data: Sequence[dict[str, Any]],
    mask_source: str = 'oracle_instance_seg',
    extra_online_meta: dict[str, Any] | None = None,
) -> Path:
    """仅保存纯在线传感器与机器人观测输入（`online_meta.json` + `view_*.npz`）。"""
    cdir = Path(case_dir)
    cdir.mkdir(parents=True, exist_ok=True)

    for sh in static_fixture_shapes:
        p = str(sh.get('path', ''))
        if p.startswith('/World/Scene/Obj_') or p.startswith('/World/Scene/Obs_'):
            raise ValueError(f'Dynamic GT shape forbidden inside online static_fixture_shapes: {p}')

    view_entries: list[dict[str, Any]] = []
    for vi, vd in enumerate(views_data):
        vname = str(vd['view_name'])
        fn = f'view_{vi}_{vname}.npz'
        rgb = np.asarray(vd['rgb'], dtype=np.uint8)
        if rgb.ndim == 3 and rgb.shape[2] > 3:
            rgb = rgb[:, :, :3]
        depth_m = np.asarray(vd['depth_m'], dtype=np.float32)
        valid_depth = np.asarray(vd['valid_depth'], dtype=bool)
        t_mask = np.asarray(vd['target_mask'], dtype=bool)
        o_mask = np.asarray(vd['obstacle_mask'], dtype=bool)
        K = np.asarray(vd['K'], dtype=np.float64)
        T_w_opt = np.asarray(vd['T_world_optical'], dtype=np.float64)
        q_act = np.asarray(vd['q_view_actual'], dtype=np.float64)
        bp = np.asarray(vd.get('base_pose_w', base_pose_w), dtype=np.float64)

        np.savez_compressed(
            cdir / fn,
            rgb=rgb,
            depth_m=depth_m,
            valid_depth=valid_depth,
            K=K,
            T_world_optical=T_w_opt,
            target_mask=t_mask,
            obstacle_mask=o_mask,
            q_view_actual=q_act,
            base_pose_w=bp,
        )
        t_px = int(t_mask.sum())
        t_vd = int((t_mask & valid_depth).sum())
        view_entries.append(dict(
            view_index=vi,
            view_name=vname,
            file=fn,
            image_hw=[int(rgb.shape[0]), int(rgb.shape[1])],
            target_mask_pixels=t_px,
            target_valid_depth_pixels=t_vd,
            obstacle_mask_pixels=int(o_mask.sum()),
            q_view_actual=[round(float(x), 6) for x in q_act.tolist()],
            base_pose_w=[round(float(x), 6) for x in bp.tolist()],
            mask_source=str(vd.get('mask_source', mask_source)),
        ))

    online_meta = dict(
        schema_version=REPLAY_SCHEMA_VERSION,
        case_id=str(case_id),
        scene_name=str(scene_name),
        scene_version=str(scene_version),
        seed=int(seed),
        target_class=str(target_class),
        floor_z_m=float(floor_z_m),
        shelf_front_edge_x=float(shelf_front_edge_x),
        shelf_clearance_m=float(shelf_clearance_m),
        retract_mode=str(retract_mode),
        base_pose_w=[float(x) for x in base_pose_w],
        q_home=[float(x) for x in np.asarray(q_home, dtype=np.float64).tolist()],
        q_start_canon=[float(x) for x in np.asarray(q_start_canon, dtype=np.float64).tolist()],
        depth_unit=DEPTH_UNIT,
        camera_frame_convention=CAMERA_FRAME_CONVENTION,
        mask_source=str(mask_source),
        static_fixture_shapes=list(static_fixture_shapes),
        views=view_entries,
        extra_online_meta=dict(extra_online_meta or {}),
    )
    (cdir / 'online_meta.json').write_text(
        json.dumps(online_meta, indent=2, ensure_ascii=False) + '\n',
        encoding='utf-8',
    )
    return cdir


def load_online_observation_case(
    case_dir: Path | str,
    *,
    max_views: int | None = None,
    strict_view_count: bool = False,
) -> OnlineReplayCase:
    """仅加载在线合法输入（绝不读取 offline_gt_meta.json 或 offline_gt.npz）。

    严格校验：
    - `max_views`（若提供）必须为正整数（拒绝 bool、<=0 或非整数）；
    - 当 `strict_view_count=True` 且 `max_views > 可用视角数` 时直接报错；
    - 校验 `depth_unit == 'm'`、`camera_frame_convention == 'ros_optical_x_right_y_down_z_forward'`、
      视角索引严格连续递增（`0, 1, ...`）、每帧张量维度与有限数值，以及 `online_meta.json` 与 `.npz`
      内 `base_pose_w` 一致性；历史记录缺少可选字段时记录至 `unverifiable_fields`。
    """
    if max_views is not None:
        if type(max_views) is not int or max_views <= 0:
            raise ValueError(f'max_views must be a positive int (not bool), got {max_views!r}')

    cdir = Path(case_dir)
    meta_path = cdir / 'online_meta.json'
    if not meta_path.is_file():
        raise FileNotFoundError(f'Online replay metadata not found: {meta_path}')
    meta = json.loads(meta_path.read_text(encoding='utf-8'))
    if not isinstance(meta, dict):
        raise ValueError(f'online_meta.json root must be a dict in {cdir}')

    unverifiable: list[str] = []
    if 'depth_unit' in meta:
        depth_unit = str(meta['depth_unit'])
        if depth_unit != DEPTH_UNIT:
            raise ValueError(
                f'Unsupported depth_unit={depth_unit!r} in {meta_path}; expected {DEPTH_UNIT!r}.'
            )
    else:
        depth_unit = DEPTH_UNIT
        unverifiable.append('depth_unit_absent_assumed_m_legacy_compat')

    if 'camera_frame_convention' in meta:
        cam_conv = str(meta['camera_frame_convention'])
        if cam_conv != CAMERA_FRAME_CONVENTION:
            raise ValueError(
                f'Unsupported camera_frame_convention={cam_conv!r} in {meta_path}; '
                f'expected {CAMERA_FRAME_CONVENTION!r}.'
            )
    else:
        cam_conv = CAMERA_FRAME_CONVENTION
        unverifiable.append('camera_frame_convention_absent_assumed_ros_optical_legacy_compat')

    raw_views = meta.get('views')
    if not isinstance(raw_views, list) or len(raw_views) == 0:
        raise ValueError(f'online_meta.json has empty or invalid views list in {cdir}')
    available_n = len(raw_views)
    if strict_view_count and max_views is not None and available_n < max_views:
        raise ValueError(
            f'Requested n_views={max_views} for case {meta.get("case_id")!r}, '
            f'but only {available_n} view(s) are available in {cdir}.'
        )

    case_bp = tuple(float(x) for x in meta['base_pose_w'])
    if len(case_bp) != 3 or not all(np.isfinite(x) for x in case_bp):
        raise ValueError(f'Invalid case base_pose_w={case_bp!r} in {meta_path}')

    views: list[SavedViewFrame] = []
    entries = raw_views[:max_views] if max_views is not None else raw_views
    seen_names: set[str] = set()
    for pos, ve in enumerate(entries):
        v_idx = ve.get('view_index')
        if type(v_idx) is not int or v_idx != pos:
            raise ValueError(
                f'View order/index mismatch in {meta_path}: position {pos} has view_index={v_idx!r} '
                f'(expected contiguous 0..{len(entries) - 1}).'
            )
        v_name = str(ve['view_name'])
        if v_name in seen_names:
            raise ValueError(f'Duplicate view_name={v_name!r} in {meta_path}')
        seen_names.add(v_name)

        npz_path = cdir / ve['file']
        if not npz_path.is_file():
            raise FileNotFoundError(f'Missing view npz file: {npz_path}')
        with np.load(npz_path, allow_pickle=False) as data:
            bp_arr = np.asarray(data['base_pose_w'], dtype=np.float64).reshape(-1)
            if bp_arr.shape != (3,) or not np.isfinite(bp_arr).all():
                raise ValueError(f'Invalid base_pose_w in {npz_path}: {bp_arr!r}')
            bp = tuple(float(v) for v in bp_arr.tolist())
            if 'base_pose_w' in ve and ve['base_pose_w'] is not None:
                meta_bp = np.asarray(ve['base_pose_w'], dtype=np.float64).reshape(-1)
                if meta_bp.shape != (3,) or not np.allclose(meta_bp, bp_arr, rtol=0.0, atol=1e-4):
                    raise ValueError(
                        f'View {v_idx} ({v_name}) base_pose_w mismatch between online_meta.json '
                        f'({meta_bp.tolist()}) and {npz_path.name} ({bp_arr.tolist()}).'
                    )

            rgb = data['rgb'].astype(np.uint8)
            depth_m = data['depth_m'].astype(np.float32)
            valid_depth = data['valid_depth'].astype(bool)
            K = data['K'].astype(np.float64)
            T_w_opt = data['T_world_optical'].astype(np.float64)
            target_mask = data['target_mask'].astype(bool)
            obstacle_mask = data['obstacle_mask'].astype(bool)
            q_act = data['q_view_actual'].astype(np.float64)

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f'Invalid rgb shape {rgb.shape} in {npz_path}')
        hw = rgb.shape[:2]
        if (depth_m.shape != hw or valid_depth.shape != hw
                or target_mask.shape != hw or obstacle_mask.shape != hw):
            raise ValueError(
                f'Image/mask shape mismatch in {npz_path}: rgb={rgb.shape}, depth={depth_m.shape}, '
                f'valid={valid_depth.shape}, target={target_mask.shape}, obs={obstacle_mask.shape}'
            )
        if K.shape != (3, 3) or not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
            raise ValueError(f'Invalid intrinsics K in {npz_path}')
        if T_w_opt.shape != (4, 4) or not np.isfinite(T_w_opt).all():
            raise ValueError(f'Invalid T_world_optical in {npz_path}')
        if q_act.shape != (6,) or not np.isfinite(q_act).all():
            raise ValueError(f'Invalid q_view_actual in {npz_path}')

        views.append(SavedViewFrame(
            view_index=v_idx,
            view_name=v_name,
            rgb=rgb,
            depth_m=depth_m,
            valid_depth=valid_depth,
            K=K,
            T_world_optical=T_w_opt,
            target_mask=target_mask,
            obstacle_mask=obstacle_mask,
            q_view_actual=q_act,
            base_pose_w=bp,
            mask_source=str(ve.get('mask_source', meta['mask_source'])),
            depth_unit=depth_unit,
            camera_frame_convention=cam_conv,
        ))

    return OnlineReplayCase(
        case_id=str(meta['case_id']),
        case_dir=cdir,
        scene_name=str(meta['scene_name']),
        scene_version=str(meta['scene_version']),
        seed=int(meta['seed']),
        target_class=str(meta['target_class']),
        floor_z_m=float(meta['floor_z_m']),
        shelf_front_edge_x=float(meta['shelf_front_edge_x']),
        shelf_clearance_m=float(meta['shelf_clearance_m']),
        retract_mode=str(meta['retract_mode']),
        base_pose_w=case_bp,
        q_home=np.asarray(meta['q_home'], dtype=np.float64),
        q_start_canon=np.asarray(meta['q_start_canon'], dtype=np.float64),
        mask_source=str(meta['mask_source']),
        depth_unit=depth_unit,
        camera_frame_convention=cam_conv,
        static_fixture_shapes=list(meta['static_fixture_shapes']),
        views=views,
        extra_online_meta=dict(meta.get('extra_online_meta', {})),
        requested_n_views=max_views,
        available_n_views=available_n,
        unverifiable_fields=unverifiable,
    )


def build_fusion_and_obs_from_replay(
    case: OnlineReplayCase,
    *,
    rm4d: Any = None,
    min_target_pixels: int = 80,
) -> dict[str, Any]:
    """在纯 CPU 上从已保存在线观测重放多视角融合、障碍体聚类、几何拟合与统一 GraspObservationInput。"""
    t0 = time.perf_counter()
    pp = IdealSimBasePoseProvider(static_base_pose_world=case.base_pose_w, task_frame=TaskFrame.identity())
    fus = MultiViewSceneFusion(
        pose_provider=pp,
        static_fixture_shapes=case.static_fixture_shapes,
        rm4d=rm4d,
        floor_z_m=case.floor_z_m,
        shelf_clearance_m=case.shelf_clearance_m,
        shelf_front_edge_x=case.shelf_front_edge_x,
    )
    view_summaries = []
    cam_poses_w: list[np.ndarray] = []
    for vf in case.views:
        t_px = int(vf.target_mask.sum())
        found = bool(t_px >= int(min_target_pixels))
        sres = SegmentationResult(
            target_mask=vf.target_mask,
            obstacle_mask=vf.obstacle_mask,
            target_confidence=1.0 if found else 0.0,
            target_found=found,
            segmentation_metadata=dict(
                mask_source=vf.mask_source,
                raw_target_pixels=t_px,
                view_name=vf.view_name,
            ),
        )
        upd = fus.update(vf.as_camera_frame(), sres)
        cam_poses_w.append(vf.T_world_optical.copy())
        view_summaries.append(dict(
            view_index=vf.view_index,
            view_name=vf.view_name,
            target_mask_pixels=t_px,
            obstacle_mask_pixels=int(vf.obstacle_mask.sum()),
            target_found=upd.latest_target_found,
            voxel_coverage_gain=upd.voxel_coverage_gain,
            update_ms=upd.update_ms,
        ))

    online_validator, obs_shapes, obs_pts_w = fus.build_online_validator()
    t_pts_w = fus.task_frame.task_to_world_points(fus.fused_target_points_task)
    cam_list = fus.view_target_camera_positions_task or fus.view_camera_positions_task
    mean_cam = np.mean(np.stack(cam_list, axis=0), axis=0) if cam_list else np.array([0.6, 0.0, 0.7])
    t_fit0 = time.perf_counter()
    est = fit_single_view_geometry(
        t_pts_w,
        mean_cam,
        table_height_m=case.floor_z_m,
        shape_family_hint=target_class_to_shape_family(case.target_class),
    )
    fit_ms = round((time.perf_counter() - t_fit0) * 1000.0, 2)
    fusion_total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    obs = GraspObservationInput(
        target_points_w=t_pts_w,
        obstacle_points_w=obs_pts_w,
        base_pose_w=case.base_pose_w,
        camera_poses_w=tuple(cam_poses_w),
        floor_z_m=case.floor_z_m,
        shelf_front_edge_x=case.shelf_front_edge_x,
        shelf_clearance_m=case.shelf_clearance_m,
        retract_mode=case.retract_mode,
        target_class=case.target_class,
        est_geometry=est,
        local_grid=fus.local_grid,
        view_frames_history=tuple(fus.view_frames_history),
        task_frame=fus.task_frame,
        T_world_camera_latest=(cam_poses_w[-1] if cam_poses_w else None),
    )
    return dict(
        fusion=fus,
        obs=obs,
        online_validator=online_validator,
        obs_shapes=obs_shapes,
        est=est,
        view_summaries=view_summaries,
        timings_ms=dict(fit_ms=fit_ms, fusion_total_ms=fusion_total_ms),
    )


__all__ = [
    'CAMERA_FRAME_CONVENTION',
    'DEPTH_UNIT',
    'OnlineReplayCase',
    'REPLAY_SCHEMA_VERSION',
    'SavedViewFrame',
    'build_fusion_and_obs_from_replay',
    'load_online_observation_case',
    'save_online_observation_case',
]

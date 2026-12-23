"""官方 ETHZ-ASL VGN（CoRL 2020）预训练模型纯在线推理与平台适配器。

设计原则：
1. 严禁修改 `third_party/vgn/` 上游源码；仅以只读方式导入 `vgn.networks` / `vgn.detection` / `vgn.grasp`
   （无 ROS 环境时仅在内存中注入 `vgn.vis` 空桩，不触碰磁盘上游文件）；
2. 严禁读取动态物体三维真值、资产 ID 或真值包围盒：
   - TSDF 30×30×30 cm 局部体素框仅以在线观测目标点云水平中心 + 已知静态支撑面高度 `floor_z_m - 0.05` 锚定
     （严格对齐 VGN 原论文 `simulation.py` 中 `table_height = finger_depth = 0.05 m`）；
   - 目标关联仅使用在线观测 `target_points_w` 与 `obstacle_points_w`；
3. 严格区分三层输出以便归因：
   - Stage 1a: VGN 原始全场景检测输出（按模型原生质量分降序，去除原仓 `VGN.__call__` 的随机打乱）；
   - Stage 1b: 纯在线目标点云关联后的目标候选；
   - Stage 2+: 经由统一 `GripperFrameAdapter`（已按 `vis.py`/`hand.urdf` 实测核验的 `vgn_giga_panda`
     指根 `+38 mm` 映射）接入平台统一碰撞审计与规划器。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import sys
import time
import types
from typing import Any, Sequence

import numpy as np
from scipy.spatial.transform import Rotation

from mobile_manipulator.grasping.interface import (
    GraspCandidateProposal,
    GraspObservationInput,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT


THIRD_PARTY_VGN_SRC = (MOBILE_MANIPULATOR_ROOT / 'third_party' / 'vgn' / 'src').resolve()
DEFAULT_VGN_WEIGHTS_PATH = (
    MOBILE_MANIPULATOR_ROOT / 'generated' / 'weights' / 'vgn' / 'data' / 'models' / 'vgn_conv.pth'
)


def import_project_local_vgn():
    """从项目内 `third_party/vgn/src` 导入官方 VGN 核心模块（零 ROS 依赖，不改动上游源码）。"""
    src_str = str(THIRD_PARTY_VGN_SRC)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)
    # 若环境无 ROS，提前注入轻量 vgn.vis 空桩避免 vgn/detection.py L7 `from vgn import vis` 触发 rospy 导入失败
    if 'vgn.vis' not in sys.modules:
        try:
            import rospy  # noqa: F401
        except ImportError:
            stub = types.ModuleType('vgn.vis')
            stub.draw_quality = lambda *args, **kwargs: None
            sys.modules['vgn.vis'] = stub

    import vgn
    from vgn import detection as vgn_detection
    from vgn import grasp as vgn_grasp
    from vgn import networks as vgn_networks

    vgn_file = Path(vgn.__file__).resolve()
    if not vgn_file.is_relative_to(THIRD_PARTY_VGN_SRC):
        raise RuntimeError(f'VGN imported from outside third_party/vgn: {vgn_file}')
    return vgn_file, vgn_networks, vgn_detection, vgn_grasp


from mobile_manipulator.perception.tsdf import NumpyUniformTSDFVolume, build_tsdf_from_saved_views


@dataclass
class VGNInferenceReport:
    """严格分层的 VGN 推理与目标关联输出（保留原始全场景预测与过滤后预测）。"""
    vgn_source_path: str
    weights_path: str
    device: str
    qual_threshold: float
    max_width_m: float
    tsdf_meta: dict[str, Any]
    qual_vol_max: float
    qual_vol_p99: float
    n_raw_grasps: int
    n_target_associated: int
    n_rejected_non_target: int
    raw_proposals_world: list[GraspCandidateProposal]
    target_proposals_world: list[GraspCandidateProposal]
    timings_ms: dict[str, float] = field(default_factory=dict)
    raw_preview_top5: list[dict[str, Any]] = field(default_factory=list)


class VGNPretrainedGraspGenerator:
    """基于官方预训练权重 `vgn_conv.pth` 的 VGN 6-DoF 抓取候选生成器。"""

    name = 'vgn_pretrained'

    def __init__(
        self,
        weights_path: Path | str = DEFAULT_VGN_WEIGHTS_PATH,
        *,
        device: str = 'auto',
        qual_threshold: float = 0.90,
        min_width_m: float = 0.010,
        max_width_m: float = 0.070,  # VGN 原仓默认 max_width=9.33 voxels * 0.0075 = 0.070 m
        nms_filter_size: int = 4,
        gaussian_filter_sigma: float = 1.0,
        use_open3d_if_available: bool = True,
    ):
        import torch

        self.vgn_src_file, self._vgn_networks, self._vgn_detection, self._vgn_grasp = import_project_local_vgn()
        self.weights_path = Path(weights_path).resolve()
        if not self.weights_path.exists():
            raise FileNotFoundError(f'VGN pretrained weights not found: {self.weights_path}')

        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.net = self._vgn_networks.load_network(self.weights_path, self.device)
        self.net.eval()

        self.qual_threshold = float(qual_threshold)
        self.min_width_m = float(min_width_m)
        self.max_width_m = float(max_width_m)
        self.nms_filter_size = int(nms_filter_size)
        self.gaussian_filter_sigma = float(gaussian_filter_sigma)
        self.use_open3d_if_available = bool(use_open3d_if_available)

    def infer_from_saved_views(
        self,
        views: Sequence[Any],
        obs: GraspObservationInput,
        *,
        qual_threshold: float | None = None,
        max_width_m: float | None = None,
        min_target_corridor_pts: int = 5,
        max_target_dist_m: float = 0.035,
    ) -> VGNInferenceReport:
        """在给定离线回放视角与在线点云上执行完整 VGN 原仓前向推理 + 纯在线目标关联。"""
        q_th = self.qual_threshold if qual_threshold is None else float(qual_threshold)
        w_max = self.max_width_m if max_width_m is None else float(max_width_m)

        tsdf_grid, origin_w, tsdf_meta = build_tsdf_from_saved_views(
            views,
            obs.target_points_w,
            obs.floor_z_m,
            tsdf_size_m=0.30,
            resolution=40,
            table_height_in_tsdf_m=0.05,
            use_open3d_if_available=self.use_open3d_if_available,
        )
        voxel_size = 0.30 / 40.0

        t_inf0 = time.perf_counter()
        qual_vol_raw, rot_vol_raw, width_vol_raw = self._vgn_detection.predict(tsdf_grid, self.net, self.device)
        qual_vol_proc, rot_vol_proc, width_vol_proc = self._vgn_detection.process(
            tsdf_grid,
            qual_vol_raw.copy(),
            rot_vol_raw,
            width_vol_raw,
            gaussian_filter_sigma=self.gaussian_filter_sigma,
            min_width=self.min_width_m / voxel_size,
            max_width=w_max / voxel_size,
        )
        grasps_vox, scores_list = self._vgn_detection.select(
            qual_vol_proc.copy(),
            rot_vol_proc,
            width_vol_proc,
            threshold=q_th,
            max_filter_size=self.nms_filter_size,
        )
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        # 保留模型原生质量分降序（不做 VGN.__call__ 的随机打乱）
        order = np.argsort(-np.asarray(scores_list, dtype=np.float64)) if scores_list else np.array([], dtype=np.int64)

        t_pts = np.asarray(obs.target_points_w, dtype=np.float64).reshape(-1, 3) if obs.target_points_w is not None else np.empty((0, 3))
        o_pts = np.asarray(obs.obstacle_points_w, dtype=np.float64).reshape(-1, 3) if obs.obstacle_points_w is not None else np.empty((0, 3))

        raw_props: list[GraspCandidateProposal] = []
        target_props: list[GraspCandidateProposal] = []
        preview_top5: list[dict[str, Any]] = []

        t_assoc0 = time.perf_counter()
        for rank_idx, orig_i in enumerate(order):
            g_m = self._vgn_grasp.from_voxel_coordinates(grasps_vox[int(orig_i)], voxel_size)
            score = float(scores_list[int(orig_i)])
            p_tsdf = np.asarray(g_m.pose.translation, dtype=np.float64)
            p_vgn_w = origin_w + p_tsdf  # TSDF 轴与世界轴平行
            R_w = np.asarray(g_m.pose.rotation.as_matrix(), dtype=np.float64)
            app_w = R_w[:, 2] / max(float(np.linalg.norm(R_w[:, 2])), 1e-9)
            cls_w = R_w[:, 1] / max(float(np.linalg.norm(R_w[:, 1])), 1e-9)
            width_m = float(g_m.width)

            # 计算与纯在线目标点云 / 障碍点云的关联度（不触碰真值！）
            # VGN 指根位于 p_vgn_w，指面覆盖 z_vgn ∈ [0, +0.050] m，夹持中心位于 z_vgn = +0.038 m
            gc_est_w = p_vgn_w + 0.038 * app_w
            t_corr_hits = 0
            o_corr_hits = 0
            min_t_dist = 10.0
            min_o_dist = 10.0

            if len(t_pts) > 0:
                rel_t = (t_pts - p_vgn_w[None, :]) @ R_w
                in_t = (
                    (rel_t[:, 2] >= -0.005) & (rel_t[:, 2] <= 0.058)
                    & (np.abs(rel_t[:, 0]) <= 0.022)
                    & (np.abs(rel_t[:, 1]) <= max(0.5 * width_m + 0.014, 0.025))
                )
                t_corr_hits = int(in_t.sum())
                min_t_dist = float(np.min(np.linalg.norm(t_pts - gc_est_w[None, :], axis=1)))
            if len(o_pts) > 0:
                rel_o = (o_pts - p_vgn_w[None, :]) @ R_w
                in_o = (
                    (rel_o[:, 2] >= -0.005) & (rel_o[:, 2] <= 0.058)
                    & (np.abs(rel_o[:, 0]) <= 0.022)
                    & (np.abs(rel_o[:, 1]) <= max(0.5 * width_m + 0.014, 0.025))
                )
                o_corr_hits = int(in_o.sum())
                min_o_dist = float(np.min(np.linalg.norm(o_pts - gc_est_w[None, :], axis=1)))

            is_target_assoc = bool(
                t_corr_hits >= int(min_target_corridor_pts)
                and min_t_dist <= float(max_target_dist_m)
                and o_corr_hits < t_corr_hits
            )

            pitch_deg = math.degrees(math.acos(float(np.clip(-app_w[2], -1.0, 1.0))))
            az_deg = math.degrees(math.atan2(float(app_w[1]), float(app_w[0])))

            prop = GraspCandidateProposal(
                candidate_id=f'vgn_{rank_idx:04d}',
                source_method='vgn_pretrained',
                grasp_center=(float(p_vgn_w[0]), float(p_vgn_w[1]), float(p_vgn_w[2])),
                approach_dir=(float(app_w[0]), float(app_w[1]), float(app_w[2])),
                closing_dir=(float(cls_w[0]), float(cls_w[1]), float(cls_w[2])),
                rotation_matrix_3x3=tuple(tuple(float(v) for v in row) for row in R_w),
                predicted_width_m=width_m,
                raw_quality_score=score,
                frame_id='world',
                units='m',
                gripper_convention='vgn_giga_panda',
                metadata=dict(
                    vgn_raw_rank=int(rank_idx + 1),
                    vgn_score=round(score, 5),
                    vgn_finger_base_w=[round(float(x), 5) for x in p_vgn_w],
                    vgn_est_grasp_center_w=[round(float(x), 5) for x in gc_est_w],
                    pitch_deg=round(pitch_deg, 1),
                    azimuth_deg=round(az_deg, 1),
                    target_corridor_pts=t_corr_hits,
                    obstacle_corridor_pts=o_corr_hits,
                    min_target_dist_mm=round(min_t_dist * 1000.0, 2),
                    min_obstacle_dist_mm=round(min_o_dist * 1000.0, 2),
                    target_associated=is_target_assoc,
                    grasp_mode='vgn_learned_6dof',
                ),
            )
            raw_props.append(prop)
            if is_target_assoc:
                target_props.append(prop)
            if len(preview_top5) < 5:
                preview_top5.append(dict(
                    cid=prop.candidate_id,
                    score=round(score, 4),
                    width_mm=round(width_m * 1000.0, 1),
                    pitch_deg=round(pitch_deg, 1),
                    az_deg=round(az_deg, 1),
                    gc_est_w=[round(float(x), 4) for x in gc_est_w],
                    target_associated=is_target_assoc,
                    t_pts=t_corr_hits,
                    o_pts=o_corr_hits,
                    t_dist_mm=round(min_t_dist * 1000.0, 1),
                ))

        assoc_ms = (time.perf_counter() - t_assoc0) * 1000.0

        return VGNInferenceReport(
            vgn_source_path=str(self.vgn_src_file),
            weights_path=str(self.weights_path),
            device=str(self.device),
            qual_threshold=q_th,
            max_width_m=w_max,
            tsdf_meta=tsdf_meta,
            qual_vol_max=round(float(qual_vol_proc.max()), 5),
            qual_vol_p99=round(float(np.percentile(qual_vol_proc, 99.0)), 5),
            n_raw_grasps=len(raw_props),
            n_target_associated=len(target_props),
            n_rejected_non_target=len(raw_props) - len(target_props),
            raw_proposals_world=raw_props,
            target_proposals_world=target_props,
            timings_ms=dict(
                tsdf_ms=float(tsdf_meta['tsdf_build_ms']),
                vgn_infer_ms=round(inf_ms, 2),
                target_assoc_ms=round(assoc_ms, 2),
                total_gen_ms=round(float(tsdf_meta['tsdf_build_ms']) + inf_ms + assoc_ms, 2),
            ),
            raw_preview_top5=preview_top5,
        )


class VGNProtocolGenerator:
    """将 VGNPretrainedGraspGenerator 适配为标准 GraspGeneratorProtocol.generate(obs) -> list[GraspCandidateProposal]。"""

    name = 'vgn_pretrained'

    def __init__(
        self,
        *,
        target_associated_only: bool = True,
        **vgn_kwargs: Any,
    ):
        self.generator = VGNPretrainedGraspGenerator(**vgn_kwargs)
        self.target_associated_only = bool(target_associated_only)
        self.last_report: VGNInferenceReport | None = None

    def generate(self, obs: GraspObservationInput) -> list[GraspCandidateProposal]:
        from types import SimpleNamespace

        views = []
        if obs.view_frames_history:
            for idx, vf in enumerate(obs.view_frames_history):
                if isinstance(vf, dict):
                    T_w_opt = (
                        obs.camera_poses_w[idx]
                        if idx < len(obs.camera_poses_w)
                        else vf.get('T_world_optical', vf.get('T_task_optical'))
                    )
                    views.append(SimpleNamespace(
                        depth_m=vf['depth_m'],
                        valid_depth=vf['valid_depth'],
                        K=vf['K'],
                        T_world_optical=T_w_opt,
                    ))
                else:
                    views.append(vf)
        if not views:
            raise ValueError(
                "VGNProtocolGenerator requires multi-view RGB-D depth/K/T_world_optical in obs.view_frames_history."
            )
        rep = self.generator.infer_from_saved_views(views, obs)
        self.last_report = rep
        return list(rep.target_proposals_world if self.target_associated_only else rep.raw_proposals_world)

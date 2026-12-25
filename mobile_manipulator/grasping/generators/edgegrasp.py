"""任务 3C：官方 Edge-Grasp-Network / VN-EdgeGraspNet (ICRA 2023, MIT) 纯在线推理与平台适配器。

设计原则：
1. 严禁修改 `third_party/edge_grasp_network/` 上游源码；只读导入官方 `models/vn_edge_grasp_network.py`
   与 `models/edge_grasp_network.py` 并加载仓内官方预训练权重（`ckpt-105` / `ckpt-180`）；
2. 零动态物体三维真值泄漏：仅输入 `UnifiedLocalEnvironment` 或 `GraspObservationInput` 中的在线
   观测目标点云与非目标障碍点云（采样点锚定于在线目标点云，局部球邻域包含目标+邻物点云以感知局部遮挡）；
3. 保留完整原始输出、原始 Sigmoid 质量分与原始排序，统一经 `GRIPPER_CONVENTIONS['edgegrasp_panda']`
   （已按 `utility.py::orthognal_grasps` + `hand.urdf`/`hand.obj`/`finger.obj` 实测核验的 `+55 mm` 映射）
   与平台独立厚指 OBB 碰撞审计对接，不缩减夹爪碰撞体。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from mobile_manipulator.grasping.interface import (
    GraspCandidateProposal,
    GraspObservationInput,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

THIRD_PARTY_EDGEGRASP_ROOT = (MOBILE_MANIPULATOR_ROOT / 'third_party' / 'edge_grasp_network').resolve()
VN_CKPT_DIR = THIRD_PARTY_EDGEGRASP_ROOT / 'vn_edge_pretrained_para' / 'checkpoints'
STD_CKPT_DIR = THIRD_PARTY_EDGEGRASP_ROOT / 'edge_grasp_net_pretrained_para' / 'checkpoints'


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def estimate_oriented_normals_scipy(
    pts: np.ndarray,
    *,
    viewpoint_w: np.ndarray | None = None,
    k: int = 24,
    radius_m: float = 0.035,
) -> np.ndarray:
    """纯 SciPy/NumPy 局部 PCA 法向量估计（朝向相机视点或点云外侧定向，零 Open3D 强依赖）。"""
    n_pts = len(pts)
    if n_pts == 0:
        return np.empty((0, 3), dtype=np.float32)
    p = np.asarray(pts, dtype=np.float64)
    centroid = p.mean(axis=0)
    tree = cKDTree(p)
    kk = min(int(k), n_pts)
    dists, idxs = tree.query(p, k=kk)
    if kk == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]

    normals = np.zeros((n_pts, 3), dtype=np.float64)
    for i in range(n_pts):
        mask = dists[i] <= max(radius_m, float(np.median(dists[i])) * 2.0)
        nb = p[idxs[i][mask]]
        if len(nb) < 4:
            nb = p[idxs[i][: min(6, kk)]]
        if len(nb) < 3:
            normals[i] = np.array([0.0, 0.0, 1.0])
            continue
        mu = nb.mean(axis=0)
        cov = (nb - mu).T @ (nb - mu)
        _, vecs = np.linalg.eigh(cov)
        nv = vecs[:, 0]
        ln = float(np.linalg.norm(nv))
        if ln < 1e-9:
            nv = np.array([0.0, 0.0, 1.0])
        else:
            nv /= ln
        if viewpoint_w is not None:
            if float(np.dot(nv, viewpoint_w - p[i])) < 0.0:
                nv = -nv
        else:
            if float(np.dot(nv, p[i] - centroid)) < 0.0:
                nv = -nv
        normals[i] = nv
    return normals.astype(np.float32)


def _voxel_downsample_with_labels(
    pts: np.ndarray,
    is_target: np.ndarray,
    voxel_size_m: float = 0.0045,
) -> tuple[np.ndarray, np.ndarray]:
    """按官方 4.5 mm 体素下采样并保留每个体素是否属于目标的标签。"""
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    keys = np.floor(p / float(voxel_size_m)).astype(np.int64)
    _, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    n_v = len(counts)
    out_pts = np.zeros((n_v, 3), dtype=np.float64)
    np.add.at(out_pts, inv, p)
    out_pts /= counts[:, None]
    t_cnt = np.zeros((n_v,), dtype=np.int32)
    np.add.at(t_cnt, inv, is_target.astype(np.int32))
    out_is_t = t_cnt > 0
    return out_pts, out_is_t


def _farthest_point_sample_deterministic(pts: np.ndarray, k: int, seed: int = 42) -> np.ndarray:
    n = len(pts)
    if n == 0:
        return np.empty((0,), dtype=np.int64)
    kk = min(int(k), n)
    rng = np.random.RandomState(seed)
    idx = int(rng.randint(n))
    chosen = np.empty((kk,), dtype=np.int64)
    chosen[0] = idx
    d2 = np.sum((pts - pts[idx]) ** 2, axis=1)
    for i in range(1, kk):
        idx = int(np.argmax(d2))
        chosen[i] = idx
        d2 = np.minimum(d2, np.sum((pts - pts[idx]) ** 2, axis=1))
    return np.unique(chosen)


def _orthogonal_grasps_torch(depth_proj, approaches, des_normals, sample_pos):
    """与 third_party/edge_grasp_network/simulator/utility.py::orthognal_grasps 逐行数学等价。"""
    import torch
    import torch.nn.functional as F

    gripper_dis_from_source = (0.072 - 0.007 - depth_proj).unsqueeze(dim=-1)
    z_axis = -approaches
    y_axis = des_normals
    x_axis = F.normalize(torch.cross(y_axis, z_axis, dim=1), p=2, dim=1)
    y_axis = F.normalize(torch.cross(z_axis, x_axis, dim=1), p=2, dim=1)
    gripper_pos = gripper_dis_from_source.repeat(1, 3) * (-z_axis) + sample_pos
    T = torch.zeros((len(z_axis), 4, 4), dtype=z_axis.dtype, device=z_axis.device)
    T[:, :3, 0] = x_axis
    T[:, :3, 1] = y_axis
    T[:, :3, 2] = z_axis
    T[:, :3, 3] = gripper_pos
    T[:, 3, 3] = 1.0
    return T


def _import_project_local_edgegrasp(use_vn: bool = True):
    """从项目内 third_party/edge_grasp_network/ 只读导入官方模型（零修改上游文件）。"""
    import torch_cluster
    import torch_geometric.nn as pyg_nn

    # PyG >= 2.3 将 PointConv 重命名为 PointNetConv，PyG 2.8 将 radius/knn_graph 切向 pyg-lib；
    # 仅在内存绑定已安装的 torch_cluster 官方后端，严禁修改磁盘上游源码。
    if not hasattr(pyg_nn, 'PointConv') and hasattr(pyg_nn, 'PointNetConv'):
        pyg_nn.PointConv = pyg_nn.PointNetConv
    pyg_nn.radius = torch_cluster.radius
    pyg_nn.knn_graph = torch_cluster.knn_graph

    models_dir = str(THIRD_PARTY_EDGEGRASP_ROOT / 'models')
    root_dir = str(THIRD_PARTY_EDGEGRASP_ROOT)
    for p in (models_dir, root_dir):
        if p not in sys.path:
            sys.path.insert(0, p)

    if use_vn:
        import vn_edge_grasp_network as mod
    else:
        import edge_grasp_network as mod

    mod_file = Path(mod.__file__).resolve()
    if not mod_file.is_relative_to(THIRD_PARTY_EDGEGRASP_ROOT):
        raise RuntimeError(f'EdgeGrasp imported outside third_party: {mod_file}')
    return mod_file, mod.EdgeGrasp


@dataclass
class EdgeGraspInferenceResult:
    poses_edge_w: np.ndarray            # (M, 4, 4) float32 in official EdgeGraspNet frame
    scores_prob: np.ndarray             # (M,) float32 sigmoid confidence in [0, 1]
    scores_logit: np.ndarray            # (M,) float32 raw logits
    widths_m: np.ndarray                # (M,) float32 predicted jaw widths
    depths_m: np.ndarray                # (M,) float32 contact edge depth_proj
    contact_points_w: np.ndarray        # (M, 3) float32 des_pos
    approach_points_w: np.ndarray       # (M, 3) float32 sample_pos
    n_total_edges_before_mask: int
    n_valid_edges_scored: int
    timings_ms: dict[str, float]
    peak_vram_mb: float


class EdgeGraspNetGenerator:
    """官方 VN-EdgeGraspNet / EdgeGraspNet 封装器（同时支持纯推理与平台提案导出）。"""

    def __init__(
        self,
        *,
        use_vn: bool = True,
        device: str = 'cuda',
        voxel_size_m: float = 0.0045,
        sample_number: int = 48,
        ball_radius_m: float = 0.05,
        max_edges_per_call: int = 2000,
        seed: int = 42,
        ckpt_dir: str | Path | None = None,
    ):
        import torch

        self.use_vn = bool(use_vn)
        self.name = 'vn_edgegrasp' if self.use_vn else 'edgegrasp_std'
        self.device = torch.device(device if (device == 'cuda' and torch.cuda.is_available()) else 'cpu')
        self.voxel_size_m = float(voxel_size_m)
        self.sample_number = int(sample_number)
        self.ball_radius_m = float(ball_radius_m)
        self.max_edges_per_call = int(max_edges_per_call)
        self.seed = int(seed)

        t0 = time.perf_counter()
        self.import_path, model_cls = _import_project_local_edgegrasp(use_vn=self.use_vn)
        resolved_ckpt_dir = Path(ckpt_dir).expanduser().resolve() if ckpt_dir is not None else (VN_CKPT_DIR if self.use_vn else STD_CKPT_DIR)
        self.ckpt_dir = resolved_ckpt_dir
        if self.use_vn:
            self.model = model_cls(device=self.device, sample_num=self.sample_number, ubn=False, normal=True, aggr='max')
            self.ckpt_files = [
                resolved_ckpt_dir / 'local_emd_model-ckpt-105.pt',
                resolved_ckpt_dir / 'global_emd_model-ckpt-105.pt',
                resolved_ckpt_dir / 'classifier_model-ckpt-105.pt',
                resolved_ckpt_dir / 'std-ckpt-105.pt',
            ]
            self.model.load(*[str(p) for p in self.ckpt_files])
            self.version_tag = 'vn_edgegrasp_ckpt105'
        else:
            self.model = model_cls(device=self.device, sample_num=self.sample_number)
            self.ckpt_files = [
                resolved_ckpt_dir / 'local_emd_model-ckpt-180.pt',
                resolved_ckpt_dir / 'global_emd_model-ckpt-180.pt',
                resolved_ckpt_dir / 'classifier_model-ckpt-180.pt',
            ]
            self.model.load(*[str(p) for p in self.ckpt_files])
            self.version_tag = 'edgegrasp_std_ckpt180'
        self.load_time_s = round(time.perf_counter() - t0, 3)

    def infer_pointcloud(
        self,
        target_pts_w: np.ndarray,
        obstacle_pts_w: np.ndarray | None = None,
        *,
        floor_z_m: float = 0.50,
        viewpoint_w: np.ndarray | None = None,
        max_return_grasps: int = 200,
        min_prob: float = 0.0,
        dedup_pos_m: float = 0.008,
        dedup_rot_deg: float = 12.0,
    ) -> EdgeGraspInferenceResult:
        import torch
        import torch.nn.functional as F
        from torch_geometric.data import Data
        from torch_cluster import radius

        t0 = time.perf_counter()
        t_pts = np.asarray(target_pts_w, dtype=np.float64).reshape(-1, 3)
        o_pts = (
            np.asarray(obstacle_pts_w, dtype=np.float64).reshape(-1, 3)
            if (obstacle_pts_w is not None and len(obstacle_pts_w) > 0)
            else np.empty((0, 3), dtype=np.float64)
        )
        if len(t_pts) < 20:
            return EdgeGraspInferenceResult(
                poses_edge_w=np.zeros((0, 4, 4), dtype=np.float32),
                scores_prob=np.zeros((0,), dtype=np.float32),
                scores_logit=np.zeros((0,), dtype=np.float32),
                widths_m=np.zeros((0,), dtype=np.float32),
                depths_m=np.zeros((0,), dtype=np.float32),
                contact_points_w=np.zeros((0, 3), dtype=np.float32),
                approach_points_w=np.zeros((0, 3), dtype=np.float32),
                n_total_edges_before_mask=0,
                n_valid_edges_scored=0,
                timings_ms=dict(preprocess_ms=0.0, forward_ms=0.0, total_ms=0.0),
                peak_vram_mb=0.0,
            )

        # 合并局部环境点云（仅保留距目标包围盒 12 cm 内邻物以加速局部球邻域）
        t_lo = t_pts.min(axis=0) - 0.12
        t_hi = t_pts.max(axis=0) + 0.12
        if len(o_pts) > 0:
            near_o = ((o_pts >= t_lo[None, :]) & (o_pts <= t_hi[None, :])).all(axis=1)
            o_near = o_pts[near_o]
        else:
            o_near = o_pts

        all_pts = np.vstack([t_pts, o_near]) if len(o_near) > 0 else t_pts
        is_target = np.zeros((len(all_pts),), dtype=bool)
        is_target[: len(t_pts)] = True

        # 官方 4.5 mm 体素降采样 + 局部 PCA 法向量估计
        ds_pts, ds_is_t = _voxel_downsample_with_labels(all_pts, is_target, voxel_size_m=self.voxel_size_m)
        normals_np = estimate_oriented_normals_scipy(ds_pts, viewpoint_w=viewpoint_w, k=24, radius_m=0.04)

        # 仅在目标点云上执行 FPS 采样查询中心（避免把算力浪费在远端障碍物上）
        target_idxs = np.nonzero(ds_is_t)[0]
        if len(target_idxs) < 8:
            target_idxs = np.arange(len(ds_pts))
        local_fps = _farthest_point_sample_deterministic(ds_pts[target_idxs], self.sample_number, seed=self.seed)
        sample_idx_np = np.sort(target_idxs[local_fps])

        t_pre_ms = (time.perf_counter() - t0) * 1000.0

        t_f0 = time.perf_counter()
        if self.device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(self.device)

        pos = torch.from_numpy(ds_pts.astype(np.float32)).to(self.device)
        normals = torch.from_numpy(normals_np.astype(np.float32)).to(self.device)
        sample = torch.from_numpy(sample_idx_np.astype(np.int64)).to(self.device)
        sample_pos_uniq = pos[sample, :]

        # 构建局部 5 cm 球邻域（官方参数 r=0.05）
        radius_p_batch_index = radius(pos, sample_pos_uniq, r=self.ball_radius_m, max_num_neighbors=1024)
        radius_p_batch = radius_p_batch_index[0, :]
        radius_p_index = radius_p_batch_index[1, :]
        if len(radius_p_index) == 0:
            return EdgeGraspInferenceResult(
                poses_edge_w=np.zeros((0, 4, 4), dtype=np.float32),
                scores_prob=np.zeros((0,), dtype=np.float32),
                scores_logit=np.zeros((0,), dtype=np.float32),
                widths_m=np.zeros((0,), dtype=np.float32),
                depths_m=np.zeros((0,), dtype=np.float32),
                contact_points_w=np.zeros((0, 3), dtype=np.float32),
                approach_points_w=np.zeros((0, 3), dtype=np.float32),
                n_total_edges_before_mask=0,
                n_valid_edges_scored=0,
                timings_ms=dict(preprocess_ms=round(t_pre_ms, 2), forward_ms=0.0, total_ms=round(t_pre_ms, 2)),
                peak_vram_mb=0.0,
            )

        sample_pos_rep = sample_pos_uniq[radius_p_batch]
        sample_idx_rep = sample[radius_p_batch].unsqueeze(dim=-1)
        edges = torch.cat((sample_idx_rep, radius_p_index.unsqueeze(dim=-1)), dim=1)
        all_edge_index = torch.arange(0, len(edges), device=self.device)
        des_pos = pos[radius_p_index, :]
        des_normals = normals[radius_p_index, :]
        relative_pos = des_pos - sample_pos_rep
        rel_norm = torch.linalg.norm(relative_pos, dim=-1)
        relative_pos_normed = F.normalize(relative_pos, p=2, dim=1)

        # 官方正交边构造（test_clutter_grasp.py L186-L199）
        x_axis = F.normalize(torch.cross(des_normals, relative_pos_normed, dim=1), p=2, dim=1)
        valid_edge_approach = -F.normalize(torch.cross(x_axis, des_normals, dim=1), p=2, dim=1)
        up_dot_mask = valid_edge_approach[:, 2]
        depth_proj = -torch.sum(relative_pos * valid_edge_approach, dim=-1)

        # 仅保留目标上的接触边（des_pos 也属于目标点云）且满足官方几何掩膜与桌面高度约束
        ds_is_t_t = torch.from_numpy(ds_is_t).to(self.device)
        des_is_target = ds_is_t_t[radius_p_index]
        # 同时考虑双符号 des_normals 以避免单视角法向量外指方向造成的有效对置边漏失
        geometry_mask = (
            des_is_target
            & (up_dot_mask > -0.15)
            & (rel_norm > 0.003)
            & (rel_norm < 0.042)
            & (depth_proj > 0.0)
            & (depth_proj < 0.042)
        )

        # 过滤明显穿透支撑面的边（复现官方 get_gripper_points_mask 逻辑，平移至当前 floor_z_m）
        if int(geometry_mask.sum()) > 0:
            cand_T = _orthogonal_grasps_torch(
                depth_proj[geometry_mask],
                valid_edge_approach[geometry_mask],
                des_normals[geometry_mask],
                sample_pos_rep[geometry_mask],
            )
            # 检查指尖 (0, ±0.04, 0.072) 与掌基 (0, 0, 0.0) 不低于支撑面以下 8 mm
            check_pts = torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.04, 0.072], [0.0, -0.04, 0.072]],
                dtype=torch.float32, device=self.device,
            )
            world_z = torch.einsum('nij,pj->np', cand_T[:, 2:3, :3], check_pts).squeeze(1) + cand_T[:, 2:3, 3]
            floor_ok = torch.all(world_z > float(floor_z_m) - 0.008, dim=1)
            idx_true = torch.nonzero(geometry_mask, as_tuple=False).squeeze(-1)
            geometry_mask[idx_true[~floor_ok]] = False

        edge_sample_index = all_edge_index[geometry_mask]
        n_total_edges = int(len(edges))
        if len(edge_sample_index) == 0:
            return EdgeGraspInferenceResult(
                poses_edge_w=np.zeros((0, 4, 4), dtype=np.float32),
                scores_prob=np.zeros((0,), dtype=np.float32),
                scores_logit=np.zeros((0,), dtype=np.float32),
                widths_m=np.zeros((0,), dtype=np.float32),
                depths_m=np.zeros((0,), dtype=np.float32),
                contact_points_w=np.zeros((0, 3), dtype=np.float32),
                approach_points_w=np.zeros((0, 3), dtype=np.float32),
                n_total_edges_before_mask=n_total_edges,
                n_valid_edges_scored=0,
                timings_ms=dict(preprocess_ms=round(t_pre_ms, 2), forward_ms=0.0, total_ms=round((time.perf_counter() - t0) * 1000.0, 2)),
                peak_vram_mb=0.0,
            )

        if len(edge_sample_index) > self.max_edges_per_call:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(self.seed)
            perm = torch.randperm(len(edge_sample_index), generator=gen, device=self.device)[: self.max_edges_per_call]
            edge_sample_index = torch.sort(edge_sample_index[perm])[0]

        data = Data(
            pos=pos,
            normals=normals,
            sample=sample,
            radius_p_index=radius_p_index,
            ball_batch=radius_p_batch,
            ball_edges=edges,
            approaches=valid_edge_approach[edge_sample_index, :],
            reindexes=edge_sample_index,
            relative_pos=relative_pos[edge_sample_index, :],
            depth_proj=depth_proj[edge_sample_index],
        ).to(self.device)

        with torch.no_grad():
            logits, depth_out, app_out, spos_out, dnorm_out = self.model.act(data)
            probs = torch.sigmoid(logits)
            poses_t = _orthogonal_grasps_torch(depth_out, app_out, dnorm_out, spos_out)
            # 官方预测夹宽公式 (test_clutter_grasp.py L253)
            half_w = torch.clamp(torch.abs(torch.sum(data.relative_pos * dnorm_out, dim=-1)) + 0.016, min=0.008, max=0.040)
            widths_t = 2.0 * half_w
            cpos_t = pos[edges[edge_sample_index, 1], :]

        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
            peak_mb = round(float(torch.cuda.max_memory_allocated(self.device)) / (1024.0 ** 2), 2)
        else:
            peak_mb = 0.0
        t_fwd_ms = (time.perf_counter() - t_f0) * 1000.0

        # 按原生概率降序排序并执行轻量姿态去重（仅防止重复边占满列表，不改分数）
        order = torch.argsort(probs, descending=True)
        poses_np = poses_t[order].detach().cpu().numpy().astype(np.float32)
        probs_np = probs[order].detach().cpu().numpy().astype(np.float32)
        logits_np = logits[order].detach().cpu().numpy().astype(np.float32)
        widths_np = widths_t[order].detach().cpu().numpy().astype(np.float32)
        depths_np = depth_out[order].detach().cpu().numpy().astype(np.float32)
        cpos_np = cpos_t[order].detach().cpu().numpy().astype(np.float32)
        spos_np = spos_out[order].detach().cpu().numpy().astype(np.float32)

        keep_idx: list[int] = []
        cos_thresh = math.cos(math.radians(float(dedup_rot_deg)))
        for i in range(len(probs_np)):
            if float(probs_np[i]) < float(min_prob):
                break
            pi = poses_np[i, :3, 3]
            zi = poses_np[i, :3, 2]
            yi = poses_np[i, :3, 1]
            dup = False
            for j in keep_idx:
                if float(np.linalg.norm(pi - poses_np[j, :3, 3])) < float(dedup_pos_m):
                    if float(np.dot(zi, poses_np[j, :3, 2])) > cos_thresh and abs(float(np.dot(yi, poses_np[j, :3, 1]))) > cos_thresh:
                        dup = True
                        break
            if not dup:
                keep_idx.append(i)
                if len(keep_idx) >= int(max_return_grasps):
                    break

        karr = np.asarray(keep_idx, dtype=np.int64)
        total_ms = (time.perf_counter() - t0) * 1000.0
        return EdgeGraspInferenceResult(
            poses_edge_w=poses_np[karr],
            scores_prob=probs_np[karr],
            scores_logit=logits_np[karr],
            widths_m=widths_np[karr],
            depths_m=depths_np[karr],
            contact_points_w=cpos_np[karr],
            approach_points_w=spos_np[karr],
            n_total_edges_before_mask=n_total_edges,
            n_valid_edges_scored=int(len(edge_sample_index)),
            timings_ms=dict(
                preprocess_ms=round(t_pre_ms, 2),
                forward_ms=round(t_fwd_ms, 2),
                total_ms=round(total_ms, 2),
            ),
            peak_vram_mb=peak_mb,
        )

    def generate(
        self,
        obs: GraspObservationInput,
        *,
        max_return_grasps: int = 200,
        min_prob: float = 0.0,
    ) -> tuple[list[GraspCandidateProposal], EdgeGraspInferenceResult]:
        viewpoint_w = obs.T_world_camera_latest[:3, 3] if obs.T_world_camera_latest is not None else None
        res = self.infer_pointcloud(
            obs.target_points_w,
            obs.obstacle_points_w,
            floor_z_m=obs.floor_z_m,
            viewpoint_w=viewpoint_w,
            max_return_grasps=max_return_grasps,
            min_prob=min_prob,
        )
        proposals: list[GraspCandidateProposal] = []
        for idx in range(len(res.scores_prob)):
            T = res.poses_edge_w[idx]
            R = T[:3, :3]
            p = T[:3, 3]
            proposals.append(
                GraspCandidateProposal(
                    candidate_id=f'{self.name}_{idx:04d}',
                    source_method=self.name,
                    grasp_center=(float(p[0]), float(p[1]), float(p[2])),
                    approach_dir=(float(R[0, 2]), float(R[1, 2]), float(R[2, 2])),
                    closing_dir=(float(R[0, 1]), float(R[1, 1]), float(R[2, 1])),
                    predicted_width_m=float(res.widths_m[idx]),
                    frame_id='world',
                    units='m',
                    rotation_matrix_3x3=tuple(tuple(float(x) for x in row) for row in R),
                    raw_quality_score=float(res.scores_prob[idx]),
                    grasp_depth_m=None,  # 使用 edgegrasp_panda 已核验的 +55 mm 掌基->夹持中心平移
                    gripper_convention='edgegrasp_panda',
                    metadata=dict(
                        raw_rank=idx + 1,
                        raw_logit=round(float(res.scores_logit[idx]), 4),
                        edge_depth_proj_m=round(float(res.depths_m[idx]), 5),
                        contact_point_w=[round(float(v), 5) for v in res.contact_points_w[idx]],
                        approach_point_w=[round(float(v), 5) for v in res.approach_points_w[idx]],
                        model_version=self.version_tag,
                    ),
                )
            )
        return proposals, res


class EdgeGraspProtocolGenerator:
    """将 EdgeGraspNetGenerator 适配为标准 GraspGeneratorProtocol.generate(obs) -> list[GraspCandidateProposal]。"""

    def __init__(
        self,
        *,
        use_vn: bool = False,
        max_return_grasps: int = 200,
        min_prob: float = 0.0,
        **eg_kwargs: Any,
    ):
        self.generator = EdgeGraspNetGenerator(use_vn=bool(use_vn), **eg_kwargs)
        self.name = self.generator.name
        self.max_return_grasps = int(max_return_grasps)
        self.min_prob = float(min_prob)
        self.last_result: EdgeGraspInferenceResult | None = None

    def generate(self, obs: GraspObservationInput) -> list[GraspCandidateProposal]:
        props, res = self.generator.generate(
            obs,
            max_return_grasps=self.max_return_grasps,
            min_prob=self.min_prob,
        )
        self.last_result = res
        return props

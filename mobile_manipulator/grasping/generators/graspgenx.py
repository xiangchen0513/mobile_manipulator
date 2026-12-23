"""任务 3B.3 + 3B.4：官方 NVlabs/GraspGenX 自定义冻结平行夹爪适配与纯在线推理封装。

严格设计约束：
1. 严禁修改 `third_party/GraspGenX/` 上游源码，也严禁修改冻结 `parallel_gripper.usda` /
   `parallel_gripper_usd_colliders.json` 或缩小碰撞体；
2. 完全基于 `parallel_gripper_usd_colliders.json` 构造自定义夹爪描述 `xarm_parallel_frozen`：
   - GraspGen-X 规范坐标系：`+Z = approach`, `+X = closing`, `+Y = -X_xarm` (指垫宽 32.0 mm)；
   - 原点 `z = 0` 与本平台 `xarm_link6` 法兰原点 1:1 重合；
   - 掌前平面 `z = 103.15 mm`，指尖 `z = 161.97 mm`，可用夹持腔 `z ∈ [103.15, 161.97] mm`（深 58.82 mm）；
   - 物理全开内扫掠体 `extents_open = [0.088, 0.032, 0.05882]`, `offset_open = [0.0, 0.0, 0.13256]`；
   - 物理半开内扫掠体 `extents_mid  = [0.045, 0.032, 0.05882]`, `offset_mid  = [0.0, 0.0, 0.13256]`；
   - 外部厚指（31.93 mm）与 D435 支架包络继续由平台独立 15 轴 OBB 碰撞审计严格把关。
3. 显式分离三种官方推理模式并保留原始分数、原始排序与候选来源标签 (`diff` vs `obb`)：
   - `graspgenx_moe`（官方默认 GraspMoE：diffusion + sparse OBB，均由判别器统一打分）；
   - `graspgenx_diff`（纯扩散生成 + 判别器打分）；
   - `graspgenx_moe_dense_side`（可选对照：启用官方 `obb_density='dense-topandside'` 检查货架侧抓补充效果）。
4. 严格零在线三维真值泄漏、首轮不启用 RM4D 预筛、不调整网络打分、不人为统一加深插入深度。
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from mobile_manipulator.contracts.gripper_geometry import (
    DEFAULT_TCP_OFFSET_Z_M,
    FINGER_HALF_X_M,
    FINGER_HALF_Y_M,
    FINGER_HALF_Z_M,
    FINGER_TIP_Z_M,
    LINK6_COLLIDER_LOCAL_MAX,
    LINK6_COLLIDER_LOCAL_MIN,
    PALM_FRONT_Z_M,
    PARALLEL_FINGER_CENTER_Z_M,
    PARALLEL_FINGER_MAX_GAP_M,
    PARALLEL_FINGER_MIN_GAP_M,
    PARALLEL_FINGER_Q_MAX_M,
    USABLE_FINGER_DEPTH_M as USABLE_CAVITY_DEPTH_M,
)
from mobile_manipulator.grasping.interface import (
    GraspCandidateProposal,
    GraspObservationInput,
)
from mobile_manipulator.project_paths import MOBILE_MANIPULATOR_ROOT

THIRD_PARTY_GRASPGENX_ROOT = (MOBILE_MANIPULATOR_ROOT / 'third_party' / 'GraspGenX').resolve()
DEFAULT_CKPT_DIR = MOBILE_MANIPULATOR_ROOT / 'generated' / 'weights' / 'graspgenx' / 'graspgenx_checkpoints'
DEFAULT_GRIPPER_DIR = MOBILE_MANIPULATOR_ROOT / 'generated' / 'weights' / 'graspgenx' / 'gripper_descriptions'
CUSTOM_GRIPPER_DIR = MOBILE_MANIPULATOR_ROOT / 'generated' / 'weights' / 'graspgenx' / 'custom_grippers'

# 精确冻结几何常数统一来自 contracts.gripper_geometry
CAVITY_CENTER_Z_M = float(0.5 * (PALM_FRONT_Z_M + FINGER_TIP_Z_M))  # 0.132556 m
OPEN_GAP_M = float(PARALLEL_FINGER_MAX_GAP_M)                       # 0.088000 m
MID_GAP_M = float(PARALLEL_FINGER_MIN_GAP_M + PARALLEL_FINGER_Q_MAX_M)  # 0.045000 m

XARM_FROZEN_SWEEP_PARAMS: dict[str, Any] = dict(
    name='xarm_parallel_frozen',
    gripper_type=0,  # parallel_2f
    extents_open=[round(OPEN_GAP_M, 5), round(2.0 * FINGER_HALF_X_M, 5), round(USABLE_CAVITY_DEPTH_M, 5)],
    offset_open=[0.0, 0.0, round(CAVITY_CENTER_Z_M, 5)],
    extents_mid=[round(MID_GAP_M, 5), round(2.0 * FINGER_HALF_X_M, 5), round(USABLE_CAVITY_DEPTH_M, 5)],
    offset_mid=[0.0, 0.0, round(CAVITY_CENTER_Z_M, 5)],
    # fingertip_depth 仅用于 OBB 分支基准平移；取 0.150 m（距指尖 12 mm，与官方 parallel_2f 夹爪一致）
    fingertip_depth=0.150,
    # 完整外部碰撞包络（在 GraspGen-X 坐标系：+X=closing=+Y_xarm, +Y=-X_xarm, +Z=+Z_xarm）
    outer_bbox_min=[
        round(-(0.5 * OPEN_GAP_M + 2.0 * FINGER_HALF_Y_M), 5),
        round(-float(LINK6_COLLIDER_LOCAL_MAX[0]), 5),
        round(float(LINK6_COLLIDER_LOCAL_MIN[2]), 5),
    ],
    outer_bbox_max=[
        round(+(0.5 * OPEN_GAP_M + 2.0 * FINGER_HALF_Y_M), 5),
        round(-float(LINK6_COLLIDER_LOCAL_MIN[0]), 5),
        round(FINGER_TIP_Z_M, 5),
    ],
)


def export_custom_xarm_gripper_description(out_root: Path | None = None) -> Path:
    """从冻结 USD 碰撞体精确导出 GraspGen-X 规范自定义夹爪描述目录（含 config.json 与真实尺寸碰撞网格）。"""
    import trimesh

    base_dir = (out_root if out_root is not None else CUSTOM_GRIPPER_DIR) / XARM_FROZEN_SWEEP_PARAMS['name']
    base_dir.mkdir(parents=True, exist_ok=True)

    cfg = {
        'name': XARM_FROZEN_SWEEP_PARAMS['name'],
        'type': 'parallel_2f',
        'symmetric': False,  # 因 D435 腕部相机支架在 -Y_ggx (+X_xarm) 侧不对称
        'open': {'xarm_left_finger_joint': 0.043, 'xarm_right_finger_joint': 0.043},
        'close': {'xarm_left_finger_joint': 0.0, 'xarm_right_finger_joint': 0.0},
        'fingertip': [0.0, 0.0, XARM_FROZEN_SWEEP_PARAMS['fingertip_depth']],
        'standoff': [0.0, 0.020],
        'sweep_volume': {
            'extents': XARM_FROZEN_SWEEP_PARAMS['extents_open'],
            'offset': XARM_FROZEN_SWEEP_PARAMS['offset_open'],
            'extents2': XARM_FROZEN_SWEEP_PARAMS['extents_mid'],
            'offset2': XARM_FROZEN_SWEEP_PARAMS['offset_mid'],
        },
        'bbox': [XARM_FROZEN_SWEEP_PARAMS['outer_bbox_min'], XARM_FROZEN_SWEEP_PARAMS['outer_bbox_max']],
        'links': ['xarm_link6', 'xarm_left_finger', 'xarm_right_finger'],
        'source_colliders': 'mobile_manipulator/assets/parallel_gripper_usd_colliders.json',
        'axis_mapping_to_xarm_link6': {
            'x_ggx': '+y_xarm (closing)',
            'y_ggx': '-x_xarm (pad_width; D435 camera on -y_ggx)',
            'z_ggx': '+z_xarm (approach)',
            'origin': 'identical to xarm_link6 flange origin (0, 0, 0)',
        },
    }
    (base_dir / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf-8')

    # 按真实冻结碰撞体（掌部+D435 盒 + 全开左右 31.93 mm 厚指盒）构造 coll_mesh.obj / vis_mesh.obj
    # 坐标映射: x_ggx = y_xarm, y_ggx = -x_xarm, z_ggx = z_xarm
    palm_min_xarm = np.asarray(LINK6_COLLIDER_LOCAL_MIN, dtype=np.float64)
    palm_max_xarm = np.asarray(LINK6_COLLIDER_LOCAL_MAX, dtype=np.float64)
    palm_ext_ggx = [
        float(palm_max_xarm[1] - palm_min_xarm[1]),
        float(palm_max_xarm[0] - palm_min_xarm[0]),
        float(palm_max_xarm[2] - palm_min_xarm[2]),
    ]
    palm_ctr_ggx = [
        0.5 * float(palm_min_xarm[1] + palm_max_xarm[1]),
        -0.5 * float(palm_min_xarm[0] + palm_max_xarm[0]),
        0.5 * float(palm_min_xarm[2] + palm_max_xarm[2]),
    ]
    m_palm = trimesh.creation.box(extents=palm_ext_ggx)
    m_palm.apply_translation(palm_ctr_ggx)

    f_ext_ggx = [2.0 * FINGER_HALF_Y_M, 2.0 * FINGER_HALF_X_M, 2.0 * FINGER_HALF_Z_M]
    x_f_open = 0.5 * OPEN_GAP_M + FINGER_HALF_Y_M
    m_fl = trimesh.creation.box(extents=f_ext_ggx)
    m_fl.apply_translation([+x_f_open, 0.0, PARALLEL_FINGER_CENTER_Z_M])
    m_fr = trimesh.creation.box(extents=f_ext_ggx)
    m_fr.apply_translation([-x_f_open, 0.0, PARALLEL_FINGER_CENTER_Z_M])

    combined = trimesh.util.concatenate([m_palm, m_fl, m_fr])
    combined.export(str(base_dir / 'coll_mesh.obj'))
    combined.export(str(base_dir / 'vis_mesh.obj'))
    return base_dir


def estimate_online_cavity_width_m(
    T_world_ggx: np.ndarray,
    target_pts_w: np.ndarray,
    *,
    default_width_m: float = 0.065,
) -> tuple[float, int]:
    """仅利用在线目标点云测量落入夹持内腔沿闭合轴 (+X_ggx) 的实际跨宽（零真值、不修改抓姿位姿）。"""
    if target_pts_w is None or len(target_pts_w) == 0:
        return float(default_width_m), 0
    R = np.asarray(T_world_ggx[:3, :3], dtype=np.float64)
    p = np.asarray(T_world_ggx[:3, 3], dtype=np.float64)
    local = (np.asarray(target_pts_w, dtype=np.float64) - p[None, :]) @ R
    in_cav = (
        (np.abs(local[:, 0]) <= 0.5 * OPEN_GAP_M + 0.004)
        & (np.abs(local[:, 1]) <= FINGER_HALF_X_M + 0.002)
        & (local[:, 2] >= PALM_FRONT_Z_M - 0.002)
        & (local[:, 2] <= FINGER_TIP_Z_M + 0.002)
    )
    pts_c = local[in_cav]
    if len(pts_c) < 4:
        return float(default_width_m), int(len(pts_c))
    span_x = float(np.percentile(pts_c[:, 0], 98) - np.percentile(pts_c[:, 0], 2))
    # 防止薄壁（如 5 mm 杯沿）或局部单侧点云导致过小宽度，同时保留超宽（>80 mm）以便 L1 真实拦截
    width_m = float(np.clip(span_x + 0.004, 0.012, 0.120))
    return width_m, int(len(pts_c))


@dataclass
class GraspGenXInferenceResult:
    mode: str
    grasps_ggx_w: np.ndarray        # (M, 4, 4) float32 in GraspGen-X flange frame
    scores: np.ndarray              # (M,) float32 discriminator scores (descending)
    branch_tags: list[str]          # 'diff' | 'obb' per grasp
    n_diff: int
    n_obb: int
    skipped_obb: bool
    infer_ms: float
    peak_vram_mb: float


class GraspGenXGenerator:
    """官方 GraspGen-X 纯在线 6-DoF 抓取生成器封装（绑定冻结 xarm_parallel_frozen 夹爪）。"""

    def __init__(
        self,
        *,
        ckpt_dir: Path | None = None,
        gripper_dir: Path | None = None,
        num_grasps: int = 200,
        seed: int = 42,
    ):
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else DEFAULT_CKPT_DIR
        self.gripper_dir = Path(gripper_dir) if gripper_dir is not None else DEFAULT_GRIPPER_DIR
        os.environ['GRASPGENX_CHECKPOINT_DIR'] = str(self.ckpt_dir)
        os.environ['GRASPGENX_GRIPPER_CFG_DIR'] = str(self.gripper_dir)

        import torch
        import graspgenx
        from graspgenx import get_checkpoints_version_dir
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.utils.checkpoint_io import load_model_cfg

        ggx_file = Path(graspgenx.__file__).resolve()
        if not ggx_file.is_relative_to(THIRD_PARTY_GRASPGENX_ROOT):
            raise RuntimeError(f'GraspGenX imported outside third_party: {ggx_file}')
        self.import_path = ggx_file
        self.num_grasps = int(num_grasps)
        self.seed = int(seed)

        # 导出自定义夹爪描述到磁盘备查，并通过官方原生 from_sweep_volume 接口载入
        self.custom_gripper_dir = export_custom_xarm_gripper_description()

        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        ver_dir = get_checkpoints_version_dir()
        cfg = load_model_cfg(str(ver_dir / 'gen'), str(ver_dir / 'dis'))
        self.sampler = GraspGenXSampler.from_sweep_volume(
            cfg,
            dict(
                extents_open=XARM_FROZEN_SWEEP_PARAMS['extents_open'],
                offset_open=XARM_FROZEN_SWEEP_PARAMS['offset_open'],
                extents_mid=XARM_FROZEN_SWEEP_PARAMS['extents_mid'],
                offset_mid=XARM_FROZEN_SWEEP_PARAMS['offset_mid'],
                gripper_type=XARM_FROZEN_SWEEP_PARAMS['gripper_type'],
                fingertip_depth=XARM_FROZEN_SWEEP_PARAMS['fingertip_depth'],
            ),
            use_fast_inference=False,
        )
        torch.cuda.synchronize()
        self.load_time_s = round(time.perf_counter() - t0, 3)
        self.load_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        self.version_tag = 'graspgenx_release_gen736_dis1056'

    def infer_pointcloud(
        self,
        target_pts_w: np.ndarray,
        *,
        mode: str = 'graspmoe',
        num_grasps: int | None = None,
        obb_density: str = 'sparse',
    ) -> GraspGenXInferenceResult:
        """运行官方 GraspGen-X 推理，严格保留全部原始候选与分支标签（不截断、不改分）。"""
        import torch
        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.samplers.graspmoe import run_graspmoe

        n_g = int(num_grasps if num_grasps is not None else self.num_grasps)
        pc = np.asarray(target_pts_w, dtype=np.float32).reshape(-1, 3)
        if len(pc) < 20:
            return GraspGenXInferenceResult(
                mode=mode,
                grasps_ggx_w=np.zeros((0, 4, 4), dtype=np.float32),
                scores=np.zeros((0,), dtype=np.float32),
                branch_tags=[],
                n_diff=0, n_obb=0, skipped_obb=True,
                infer_ms=0.0, peak_vram_mb=0.0,
            )

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if mode in ('graspmoe', 'graspmoe_dense_side'):
            dens = 'dense-topandside' if mode == 'graspmoe_dense_side' else str(obb_density)
            moe = run_graspmoe(
                pc,
                self.sampler,
                grasp_threshold=-1.0,
                num_grasps=n_g,
                topk_num_grasps=-1,
                obb_density=dens,
                obb_mode='pca',
                skip_obb_rule='never',
            )
            g_d, s_d = moe['grasps_diff'], moe['scores_diff']
            g_o, s_o = moe['grasps_obb'], moe['scores_obb']
            grasps = np.concatenate([g_d, g_o], axis=0) if (len(g_d) + len(g_o)) > 0 else np.zeros((0, 4, 4), dtype=np.float32)
            scores = np.concatenate([s_d, s_o], axis=0) if (len(s_d) + len(s_o)) > 0 else np.zeros((0,), dtype=np.float32)
            tags = ['diff'] * len(g_d) + ['obb'] * len(g_o)
            n_diff, n_obb, skipped_obb = int(len(g_d)), int(len(g_o)), bool(moe['skipped_obb'])
        elif mode == 'diffusion':
            g_t, s_t = GraspGenXSampler.run_inference(
                pc,
                self.sampler,
                grasp_threshold=-1.0,
                num_grasps=n_g,
                topk_num_grasps=n_g,
                remove_outliers=True,
            )
            if len(g_t) > 0:
                grasps = g_t.detach().cpu().numpy().astype(np.float32)
                scores = s_t.detach().cpu().numpy().astype(np.float32)
                grasps[:, 3, 3] = 1.0
            else:
                grasps = np.zeros((0, 4, 4), dtype=np.float32)
                scores = np.zeros((0,), dtype=np.float32)
            tags = ['diff'] * len(grasps)
            n_diff, n_obb, skipped_obb = int(len(grasps)), 0, True
        else:
            raise ValueError(f'Unsupported GraspGenX mode={mode!r}')

        torch.cuda.synchronize()
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)

        # 按判别器原生分数降序排列（同时同步排列 tags，绝不修改原始分值）
        if len(scores) > 0:
            order = np.argsort(-scores)
            grasps = grasps[order]
            scores = scores[order]
            tags = [tags[int(i)] for i in order]

        return GraspGenXInferenceResult(
            mode=mode,
            grasps_ggx_w=grasps,
            scores=scores,
            branch_tags=tags,
            n_diff=n_diff,
            n_obb=n_obb,
            skipped_obb=skipped_obb,
            infer_ms=infer_ms,
            peak_vram_mb=peak_mb,
        )

    def proposals_from_result(
        self,
        res: GraspGenXInferenceResult,
        obs: GraspObservationInput,
        *,
        method_label: str | None = None,
        branch_filter: str | None = None,
    ) -> list[GraspCandidateProposal]:
        """将官方 GraspGen-X 输出无损转换为平台通用 `GraspCandidateProposal`（保留原始排序与来源）。"""
        mlab = method_label or f'graspgenx_{res.mode}'
        proposals: list[GraspCandidateProposal] = []
        rank_counter = 0
        for idx in range(len(res.scores)):
            tag = res.branch_tags[idx]
            if branch_filter is not None and tag != branch_filter:
                continue
            rank_counter += 1
            T = res.grasps_ggx_w[idx]
            R = T[:3, :3]
            p = T[:3, 3]
            width_m, cav_pts = estimate_online_cavity_width_m(T, obs.target_points_w)
            proposals.append(
                GraspCandidateProposal(
                    candidate_id=f'{mlab}_{tag}_{idx:04d}',
                    source_method=mlab,
                    grasp_center=(float(p[0]), float(p[1]), float(p[2])),
                    approach_dir=(float(R[0, 2]), float(R[1, 2]), float(R[2, 2])),
                    closing_dir=(float(R[0, 0]), float(R[1, 0]), float(R[2, 0])),
                    predicted_width_m=width_m,
                    frame_id='world',
                    units='m',
                    rotation_matrix_3x3=tuple(tuple(float(x) for x in row) for row in R),
                    raw_quality_score=float(res.scores[idx]),
                    grasp_depth_m=DEFAULT_TCP_OFFSET_Z_M,
                    tcp_offset_z_m=DEFAULT_TCP_OFFSET_Z_M,  # 精确锁定原法兰原点，不人为改动插入深度！
                    gripper_convention='graspgenx_xarm_parallel',
                    metadata=dict(
                        raw_rank=rank_counter,
                        global_moe_rank=idx + 1,
                        source_subbranch=tag,
                        online_cavity_target_points=cav_pts,
                        model_version=self.version_tag,
                        custom_gripper=XARM_FROZEN_SWEEP_PARAMS['name'],
                    ),
                )
            )
        return proposals


class GraspGenXProtocolGenerator:
    """将 GraspGenXGenerator 适配为标准 GraspGeneratorProtocol.generate(obs) -> list[GraspCandidateProposal]。"""

    def __init__(
        self,
        *,
        mode: str = 'graspmoe',
        method_label: str | None = None,
        obb_density: str = 'sparse',
        branch_filter: str | None = None,
        **ggx_kwargs: Any,
    ):
        self.generator = GraspGenXGenerator(**ggx_kwargs)
        self.mode = str(mode)
        self.obb_density = str(obb_density)
        self.branch_filter = branch_filter
        self.name = method_label or (
            'graspgenx_diff' if self.mode == 'diffusion'
            else ('graspgenx_moe_dense_side' if self.mode == 'graspmoe_dense_side' else 'graspgenx_moe')
        )
        self.last_result: GraspGenXInferenceResult | None = None

    def generate(self, obs: GraspObservationInput) -> list[GraspCandidateProposal]:
        res = self.generator.infer_pointcloud(
            obs.target_points_w,
            mode=self.mode,
            obb_density=self.obb_density,
        )
        self.last_result = res
        return self.generator.proposals_from_result(
            res,
            obs,
            method_label=self.name,
            branch_filter=self.branch_filter,
        )

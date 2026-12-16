"""M2B-2 参数化传感器深度噪声与 2D 实例掩膜退化模块（纯 CPU NumPy/SciPy，可复现多种子）。

说明：
- 在尚未引入实车 D435i 实测标定分布前，本模块明确定义为**参数化传感器噪声与掩膜退化实验**，
  用于系统解耦并定量评估深度误差（N1）、分割掩膜退化（N2）与联合退化（N3）对单帧几何拟合、
  候选生成、在线规划及物理抓取成功率的影响。
- 四组标准对照：
    N0 (clean)      : 理想掩膜 + 理想深度
    N1 (depth_only) : 理想掩膜 + 参数化深度噪声（轻/中/重）
    N2 (mask_only)  : 退化掩膜 + 理想深度（轻/中/重）
    N3 (joint)      : 退化掩膜 + 参数化深度噪声（轻/中/重）
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion, gaussian_filter, sobel


@dataclass(frozen=True)
class DepthDegradationCfg:
    """参数化双目/结构光 RGB-D 深度退化配置（所有长度单位 m）。"""
    enabled: bool = False
    sigma_base_m: float = 0.0           # 基础逐像素高斯噪声
    sigma_quad_m_per_m2: float = 0.0    # 距离平方相关噪声系数 sigma(z) = sigma_base + sigma_quad * z^2
    frame_bias_std_m: float = 0.0       # 单帧系统深度偏置标准差（模拟视差/手眼漂移）
    smooth_wave_std_m: float = 0.0      # 空间低频波纹误差标准差
    edge_grad_thresh_m: float = 0.025   # 深度不连续边缘梯度阈值
    edge_band_px: int = 0               # 深度边缘影响带宽（像素）
    edge_dropout_prob: float = 0.0      # 边缘深度空洞概率
    edge_flying_prob: float = 0.0       # 边缘飞点（前景/背景深度混合插值）概率
    interior_dropout_prob: float = 0.0  # 内部随机深度缺失比例
    num_hole_patches: int = 0           # 模拟反光/遮挡局部空洞斑块数
    hole_radius_px: tuple[int, int] = (4, 10)


@dataclass(frozen=True)
class MaskDegradationCfg:
    """参数化 2D 实例分割掩膜退化配置（模拟轻量分割模型的边界毛刺、渗漏与局部漏检）。"""
    enabled: bool = False
    morph_radius_range_px: tuple[int, int] = (0, 0)  # 随机边界腐蚀或膨胀半径范围（像素）
    boundary_bleed_px: int = 0                       # 边界向邻近背景/遮挡物渗漏宽度
    boundary_bleed_prob: float = 0.0                 # 渗漏发生概率
    chunk_dropout_prob: float = 0.0                  # 目标掩膜局部边角缺失概率
    chunk_area_frac_range: tuple[float, float] = (0.0, 0.0)  # 缺失块面积相对目标像素比例
    salt_noise_prob: float = 0.0                     # 掩膜边缘随机零散噪点比例
    obs_morph_radius_px: int = 0                     # 障碍物掩膜同步形态学扰动半径
    obs_dropout_prob: float = 0.0                    # 障碍物掩膜局部漏检概率


@dataclass(frozen=True)
class SensorDegradationSpec:
    condition_id: str          # e.g. 'N0_clean', 'N1_mild', 'N2_moderate', 'N3_hard'
    group: str                 # 'N0_clean' | 'N1_depth_only' | 'N2_mask_only' | 'N3_joint'
    severity: str              # 'clean' | 'mild' | 'moderate' | 'hard'
    depth_cfg: DepthDegradationCfg
    mask_cfg: MaskDegradationCfg


DEPTH_PRESETS: dict[str, DepthDegradationCfg] = {
    'clean': DepthDegradationCfg(enabled=False),
    'mild': DepthDegradationCfg(
        enabled=True,
        sigma_base_m=0.0010,
        sigma_quad_m_per_m2=0.0020,   # ~2.0 mm @ 0.7 m
        frame_bias_std_m=0.0015,
        smooth_wave_std_m=0.0010,
        edge_band_px=1,
        edge_dropout_prob=0.10,
        edge_flying_prob=0.05,
        interior_dropout_prob=0.02,
        num_hole_patches=1,
        hole_radius_px=(4, 8),
    ),
    'moderate': DepthDegradationCfg(
        enabled=True,
        sigma_base_m=0.0020,
        sigma_quad_m_per_m2=0.0050,   # ~4.5 mm @ 0.7 m
        frame_bias_std_m=0.0040,
        smooth_wave_std_m=0.0025,
        edge_band_px=2,
        edge_dropout_prob=0.25,
        edge_flying_prob=0.15,
        interior_dropout_prob=0.06,
        num_hole_patches=3,
        hole_radius_px=(6, 14),
    ),
    'hard': DepthDegradationCfg(
        enabled=True,
        sigma_base_m=0.0035,
        sigma_quad_m_per_m2=0.0100,   # ~8.4 mm @ 0.7 m
        frame_bias_std_m=0.0080,
        smooth_wave_std_m=0.0050,
        edge_band_px=3,
        edge_dropout_prob=0.45,
        edge_flying_prob=0.30,
        interior_dropout_prob=0.12,
        num_hole_patches=5,
        hole_radius_px=(8, 20),
    ),
}

MASK_PRESETS: dict[str, MaskDegradationCfg] = {
    'clean': MaskDegradationCfg(enabled=False),
    'mild': MaskDegradationCfg(
        enabled=True,
        morph_radius_range_px=(1, 2),
        boundary_bleed_px=1,
        boundary_bleed_prob=0.30,
        chunk_dropout_prob=0.25,
        chunk_area_frac_range=(0.03, 0.08),
        salt_noise_prob=0.005,
        obs_morph_radius_px=1,
        obs_dropout_prob=0.10,
    ),
    'moderate': MaskDegradationCfg(
        enabled=True,
        morph_radius_range_px=(2, 4),
        boundary_bleed_px=3,
        boundary_bleed_prob=0.65,
        chunk_dropout_prob=0.60,
        chunk_area_frac_range=(0.10, 0.22),
        salt_noise_prob=0.015,
        obs_morph_radius_px=2,
        obs_dropout_prob=0.25,
    ),
    'hard': MaskDegradationCfg(
        enabled=True,
        morph_radius_range_px=(4, 7),
        boundary_bleed_px=6,
        boundary_bleed_prob=0.90,
        chunk_dropout_prob=0.85,
        chunk_area_frac_range=(0.20, 0.38),
        salt_noise_prob=0.030,
        obs_morph_radius_px=4,
        obs_dropout_prob=0.45,
    ),
}


def get_degradation_spec(condition_id: str) -> SensorDegradationSpec:
    if condition_id == 'N0_clean':
        return SensorDegradationSpec(
            condition_id='N0_clean', group='N0_clean', severity='clean',
            depth_cfg=DEPTH_PRESETS['clean'], mask_cfg=MASK_PRESETS['clean'],
        )
    parts = condition_id.split('_', 1)
    if len(parts) != 2 or parts[0] not in ('N1', 'N2', 'N3') or parts[1] not in ('mild', 'moderate', 'hard'):
        raise ValueError(f'Unknown degradation condition {condition_id!r}')
    grp_tok, sev = parts
    if grp_tok == 'N1':
        return SensorDegradationSpec(
            condition_id=condition_id, group='N1_depth_only', severity=sev,
            depth_cfg=DEPTH_PRESETS[sev], mask_cfg=MASK_PRESETS['clean'],
        )
    if grp_tok == 'N2':
        return SensorDegradationSpec(
            condition_id=condition_id, group='N2_mask_only', severity=sev,
            depth_cfg=DEPTH_PRESETS['clean'], mask_cfg=MASK_PRESETS[sev],
        )
    return SensorDegradationSpec(
        condition_id=condition_id, group='N3_joint', severity=sev,
        depth_cfg=DEPTH_PRESETS[sev], mask_cfg=MASK_PRESETS[sev],
    )


ALL_M2B2_CONDITIONS: tuple[str, ...] = (
    'N0_clean',
    'N1_mild', 'N1_moderate', 'N1_hard',
    'N2_mild', 'N2_moderate', 'N2_hard',
    'N3_mild', 'N3_moderate', 'N3_hard',
)


def _disk_struct(radius: int) -> np.ndarray:
    r = max(1, int(radius))
    yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
    return (xx * xx + yy * yy) <= r * r


def _derive_seed(base_seed: int, salt: str) -> int:
    h = hashlib.blake2b(f'{int(base_seed)}::{salt}'.encode('utf-8'), digest_size=8).digest()
    return int.from_bytes(h, 'little')


def degrade_depth_map(
    depth_m: np.ndarray,
    valid_depth: np.ndarray,
    cfg: DepthDegradationCfg,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """对单帧渲染深度图注入参数化退化（距离相关噪声 + 系统偏置 + 低频波纹 + 边缘飞点/空洞 + 局部斑块缺失）。"""
    d_in = np.asarray(depth_m, dtype=np.float64)
    v_in = np.asarray(valid_depth, dtype=bool) & np.isfinite(d_in) & (d_in > 0.02)
    if not cfg.enabled:
        return d_in.astype(np.float32), v_in.copy(), dict(
            depth_degraded=False,
            frame_bias_mm=0.0,
            valid_drop_ratio=0.0,
            flying_pixel_ratio=0.0,
        )

    H, W = d_in.shape
    d_out = d_in.copy()
    v_out = v_in.copy()

    # 1) 深度不连续边缘检测（在未加噪原深度上提取真实轮廓边界）
    d_fill = np.where(v_in, d_in, float(np.median(d_in[v_in])) if v_in.any() else 1.0)
    gx = sobel(d_fill, axis=1) * 0.25
    gy = sobel(d_fill, axis=0) * 0.25
    grad_mag = np.hypot(gx, gy)
    edge_core = v_in & (grad_mag >= cfg.edge_grad_thresh_m)
    edge_band = binary_dilation(edge_core, structure=_disk_struct(cfg.edge_band_px)) if (cfg.edge_band_px > 0 and edge_core.any()) else edge_core

    # 2) 边缘飞点（将边缘深度混合至 3x3 邻域较远/较近深度之间，模拟双目匹配错误）
    flying_mask = np.zeros((H, W), dtype=bool)
    if cfg.edge_flying_prob > 0.0 and edge_band.any():
        flying_mask = edge_band & (rng.random((H, W)) < cfg.edge_flying_prob)
        if flying_mask.any():
            # 局部高斯模糊深度代表前后景混合值，并施加随机方向外推偏移
            d_blur = gaussian_filter(d_fill, sigma=max(1.5, float(cfg.edge_band_px)))
            alpha = rng.uniform(0.35, 0.95, size=(H, W))
            fly_jitter = rng.normal(0.0, 0.018, size=(H, W))
            d_fly = np.clip((1.0 - alpha) * d_in + alpha * d_blur + fly_jitter, 0.08, 3.0)
            d_out[flying_mask] = d_fly[flying_mask]

    # 3) 距离平方相关逐像素噪声 + 低频波纹 + 单帧系统深度偏置
    sigma_map = cfg.sigma_base_m + cfg.sigma_quad_m_per_m2 * (np.clip(d_out, 0.05, 3.0) ** 2)
    pix_noise = rng.normal(0.0, 1.0, size=(H, W)) * sigma_map
    wave = gaussian_filter(rng.normal(0.0, 1.0, size=(H, W)), sigma=12.0)
    wave_std = float(wave.std())
    if wave_std > 1e-9:
        wave = wave * (cfg.smooth_wave_std_m / wave_std)
    frame_bias = float(np.clip(rng.normal(0.0, cfg.frame_bias_std_m), -2.5 * cfg.frame_bias_std_m, 2.5 * cfg.frame_bias_std_m))
    d_out[v_out] = np.clip(d_out[v_out] + pix_noise[v_out] + wave[v_out] + frame_bias, 0.05, 5.0)

    # 4) 边缘深度空洞 + 内部随机缺失 + 局部反光空洞斑块
    drop_mask = np.zeros((H, W), dtype=bool)
    if cfg.edge_dropout_prob > 0.0 and edge_band.any():
        drop_mask |= edge_band & (~flying_mask) & (rng.random((H, W)) < cfg.edge_dropout_prob)
    if cfg.interior_dropout_prob > 0.0:
        drop_mask |= v_out & (rng.random((H, W)) < cfg.interior_dropout_prob)
    if cfg.num_hole_patches > 0 and v_out.any():
        ys, xs = np.nonzero(v_out)
        r_lo, r_hi = cfg.hole_radius_px
        yy, xx = np.ogrid[:H, :W]
        for _ in range(cfg.num_hole_patches):
            pick = int(rng.integers(0, len(ys)))
            cy, cx = int(ys[pick]), int(xs[pick])
            rad = int(rng.integers(r_lo, max(r_lo + 1, r_hi + 1)))
            drop_mask |= ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad * rad

    v_out &= ~drop_mask
    d_out[~v_out] = np.nan

    n_vin = max(1, int(v_in.sum()))
    meta = dict(
        depth_degraded=True,
        frame_bias_mm=round(frame_bias * 1000.0, 2),
        valid_drop_ratio=round(float((v_in & (~v_out)).sum()) / n_vin, 4),
        flying_pixel_ratio=round(float((flying_mask & v_out).sum()) / n_vin, 4),
    )
    return d_out.astype(np.float32), v_out, meta


def _apply_morph_jitter(mask: np.ndarray, rad: int, rng: np.random.Generator) -> np.ndarray:
    if rad <= 0 or not mask.any():
        return mask.copy()
    st = _disk_struct(rad)
    if rng.random() < 0.5:
        out = binary_erosion(mask, structure=st)
        return out if out.sum() >= 15 else mask.copy()
    return binary_dilation(mask, structure=st)


def _apply_boundary_bleed_and_chunk(
    mask: np.ndarray,
    cfg: MaskDegradationCfg,
    *,
    rng: np.random.Generator,
) -> np.ndarray:
    H, W = mask.shape
    out = mask.copy()
    if not out.any():
        return out

    # 1) 整体边界腐蚀或膨胀（模拟分割轮廓偏大/偏小）
    r_lo, r_hi = cfg.morph_radius_range_px
    if r_hi > 0:
        rad = int(rng.integers(r_lo, max(r_lo + 1, r_hi + 1)))
        out = _apply_morph_jitter(out, rad, rng)

    # 2) 单侧方向性边界渗漏（模拟目标掩膜向背景/邻近遮挡物单侧溢出）
    if cfg.boundary_bleed_px > 0 and rng.random() < cfg.boundary_bleed_prob and out.any():
        dil = binary_dilation(out, structure=_disk_struct(cfg.boundary_bleed_px))
        ring = dil & (~out)
        if ring.any():
            ys, xs = np.nonzero(out)
            cy, cx = float(ys.mean()), float(xs.mean())
            theta = float(rng.uniform(0.0, 2.0 * np.pi))
            yy, xx = np.ogrid[:H, :W]
            half_plane = ((xx - cx) * np.cos(theta) + (yy - cy) * np.sin(theta)) >= 0.0
            out |= ring & half_plane

    # 3) 局部边角缺失块（模拟遮挡交界或反光处漏分割）
    if cfg.chunk_dropout_prob > 0.0 and rng.random() < cfg.chunk_dropout_prob and out.any():
        border = out & (~binary_erosion(out, structure=_disk_struct(2)))
        bys, bxs = np.nonzero(border) if border.any() else np.nonzero(out)
        pick = int(rng.integers(0, len(bys)))
        cy, cx = int(bys[pick]), int(bxs[pick])
        frac = float(rng.uniform(cfg.chunk_area_frac_range[0], cfg.chunk_area_frac_range[1]))
        # 圆形吃角在边界附近约有一半落在掩膜内，因此半径按 2 * frac * area 计算
        area = float(out.sum())
        rad = max(4, int(round(np.sqrt(max(1.0, 2.0 * frac * area / np.pi)))))
        yy, xx = np.ogrid[:H, :W]
        bite = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad * rad
        candidate = out & (~bite)
        if candidate.sum() >= 10:
            out = candidate

    # 4) 边界周边零散毛刺噪点
    if cfg.salt_noise_prob > 0.0 and out.any():
        band = binary_dilation(out, structure=_disk_struct(3)) ^ binary_erosion(out, structure=_disk_struct(2))
        flip = band & (rng.random((H, W)) < cfg.salt_noise_prob)
        out = out ^ flip
    return out


def degrade_instance_masks(
    target_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    cfg: MaskDegradationCfg,
    *,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """对 2D 目标与障碍物实例掩膜注入参数化分割退化（保证两者最终互斥）。"""
    t_in = np.asarray(target_mask, dtype=bool)
    o_in = np.asarray(obstacle_mask, dtype=bool)
    if not cfg.enabled:
        return t_in.copy(), o_in.copy(), dict(
            mask_degraded=False,
            target_iou=1.0,
            target_precision=1.0,
            target_recall=1.0,
            obstacle_iou=1.0 if o_in.any() else None,
        )

    t_out = _apply_boundary_bleed_and_chunk(t_in, cfg, rng=rng)

    o_out = o_in.copy()
    if o_in.any():
        if cfg.obs_morph_radius_px > 0:
            o_out = _apply_morph_jitter(o_out, cfg.obs_morph_radius_px, rng)
        if cfg.obs_dropout_prob > 0.0 and rng.random() < cfg.obs_dropout_prob:
            # 障碍掩膜局部缺失一块（模拟障碍物漏检部分区域，可能诱发真实碰撞风险！）
            ys, xs = np.nonzero(o_out)
            if len(ys) > 30:
                pick = int(rng.integers(0, len(ys)))
                cy, cx = int(ys[pick]), int(xs[pick])
                rad = max(8, int(round(np.sqrt(0.25 * len(ys) / np.pi))))
                H, W = o_out.shape
                yy, xx = np.ogrid[:H, :W]
                o_out &= ~(((yy - cy) ** 2 + (xx - cx) ** 2) <= rad * rad)
    # 保持目标与障碍掩膜互斥（以目标掩膜渗漏后覆盖为优先，真实模拟边界串色/渗漏污染目标点云）
    o_out &= ~t_out

    inter = int((t_in & t_out).sum())
    union = int((t_in | t_out).sum())
    t_iou = float(inter) / max(1, union)
    t_prec = float(inter) / max(1, int(t_out.sum()))
    t_rec = float(inter) / max(1, int(t_in.sum()))
    o_iou = None
    if o_in.any() or o_out.any():
        o_iou = round(float((o_in & o_out).sum()) / max(1, int((o_in | o_out).sum())), 4)

    return t_out, o_out, dict(
        mask_degraded=True,
        target_iou=round(t_iou, 4),
        target_precision=round(t_prec, 4),
        target_recall=round(t_rec, 4),
        obstacle_iou=o_iou,
    )


def apply_sensor_degradation(
    frame,
    target_mask: np.ndarray,
    obstacle_mask: np.ndarray,
    *,
    condition_id: str,
    seed: int,
    trial_name: str = '',
) -> tuple[SimpleNamespace, np.ndarray, np.ndarray, dict]:
    """统一入口：给定 condition_id 与 (seed, trial_name) 生成可严格复现的退化帧与掩膜。

    注意：深度退化与掩膜退化使用独立的子种子流（depth / mask），
    确保 N1（仅深度）、N2（仅掩膜）与 N3（联合）在同一 (severity, seed, trial_name) 下
    使用完全一致的深度噪声实现与完全一致的掩膜退化实现（严格配对对照！）。
    """
    spec = get_degradation_spec(condition_id)
    rng_d = np.random.default_rng(_derive_seed(seed, f'depth::{spec.severity}::{trial_name}'))
    rng_m = np.random.default_rng(_derive_seed(seed, f'mask::{spec.severity}::{trial_name}'))

    d_new, v_new, d_meta = degrade_depth_map(frame.depth_m, frame.valid_depth, spec.depth_cfg, rng=rng_d)
    t_new, o_new, m_meta = degrade_instance_masks(target_mask, obstacle_mask, spec.mask_cfg, rng=rng_m)

    deg_frame = SimpleNamespace(
        rgb=getattr(frame, 'rgb', None),
        depth_m=d_new,
        valid_depth=v_new,
        K=frame.K,
        T_world_optical=frame.T_world_optical,
    )
    meta = dict(
        condition_id=spec.condition_id,
        group=spec.group,
        severity=spec.severity,
        seed=int(seed),
        **d_meta,
        **m_meta,
    )
    return deg_frame, t_new, o_new, meta

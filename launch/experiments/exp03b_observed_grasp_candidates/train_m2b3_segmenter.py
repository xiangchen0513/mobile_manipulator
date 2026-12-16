"""M2B-3 轻量 PyTorch 语义分割模型训练脚本（严格仅使用独立合成数据集，严禁触碰 M2B-1 17 帧缓存）。

特点：
1. 纯 PyTorch + torchvision（零 ultralytics 依赖、零外网下载依赖）；
2. 默认训练超轻量深度可分离 LiteSegUNet（~134K 参数，CPU 推理 ~19 ms/帧），亦支持 lraspp_mobilenet_v3_large；
3. 组合类别加权交叉熵 + Soft Multi-Class Foreground Dice 损失，解决前景物体像素占比小（2%~10%）的问题；
4. 在线空间与光度增强（随机翻转、仿射缩放旋转平移、亮度/对比度/饱和度/色调抖动、高斯噪点与随机遮挡块）；
5. 严格按场景分层划分 Train/Val，按验证集前景 mIoU 保存最优权重并输出 CPU/CUDA 推理基准。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.perception.segmenter import (
    SEMANTIC_CLASS_NAMES,
    SemanticSegmenter,
    build_segmentation_model,
)

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)


def _rgb_to_hsv_t(x: torch.Tensor) -> torch.Tensor:
    # x: (3, H, W) in [0, 1]
    cmax, cmax_idx = x.max(dim=0)
    cmin = x.min(dim=0).values
    delta = cmax - cmin
    h = torch.zeros_like(cmax)
    nz = delta > 1e-6
    r, g, b = x[0], x[1], x[2]
    m0 = nz & (cmax_idx == 0)
    m1 = nz & (cmax_idx == 1)
    m2 = nz & (cmax_idx == 2)
    h[m0] = (((g[m0] - b[m0]) / delta[m0]) % 6.0) / 6.0
    h[m1] = (((b[m1] - r[m1]) / delta[m1]) + 2.0) / 6.0
    h[m2] = (((r[m2] - g[m2]) / delta[m2]) + 4.0) / 6.0
    s = torch.where(cmax > 1e-6, delta / cmax.clamp_min(1e-6), torch.zeros_like(cmax))
    v = cmax
    return torch.stack([h, s, v], dim=0)


def _hsv_to_rgb_t(hsv: torch.Tensor) -> torch.Tensor:
    h, s, v = hsv[0] * 6.0, hsv[1], hsv[2]
    i = torch.floor(h).long() % 6
    f = h - torch.floor(h)
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    r = torch.where(i == 0, v, torch.where(i == 1, q, torch.where(i == 2, p, torch.where(i == 3, p, torch.where(i == 4, t, v)))))
    g = torch.where(i == 0, t, torch.where(i == 1, v, torch.where(i == 2, v, torch.where(i == 3, q, torch.where(i == 4, p, p)))))
    b = torch.where(i == 0, p, torch.where(i == 1, p, torch.where(i == 2, t, torch.where(i == 3, v, torch.where(i == 4, v, q)))))
    return torch.stack([r, g, b], dim=0).clamp(0.0, 1.0)


def _augment_batch_gpu(
    imgs: torch.Tensor,
    masks: torch.Tensor,
    rng: np.random.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """在 GPU 上向量化执行批级几何与光度增强（将训练耗时从数分钟压至 ~30 秒）。"""
    B, _, H, W = imgs.shape
    device = imgs.device
    out_img = imgs.clone()
    out_msk = masks.unsqueeze(1).float()

    # 1) 逐样本随机水平翻转
    flip_mask = torch.from_numpy(rng.random(B) < 0.5).to(device)
    if flip_mask.any():
        out_img[flip_mask] = torch.flip(out_img[flip_mask], dims=[3])
        out_msk[flip_mask] = torch.flip(out_msk[flip_mask], dims=[3])

    # 2) 逐样本随机仿射（缩放 + 平移 + 旋转）
    thetas = np.zeros((B, 2, 3), dtype=np.float32)
    for b in range(B):
        if rng.random() < 0.80:
            ang = math.radians(float(rng.uniform(-10.0, 10.0)))
            sc = float(rng.uniform(0.86, 1.16))
            tx = float(rng.uniform(-0.08, 0.08))
            ty = float(rng.uniform(-0.08, 0.08))
            ca, sa = math.cos(ang) / sc, math.sin(ang) / sc
            thetas[b] = [[ca, -sa, tx], [sa, ca, ty]]
        else:
            thetas[b] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    theta_t = torch.from_numpy(thetas).to(device)
    grid = F.affine_grid(theta_t, size=(B, 3, H, W), align_corners=False)
    out_img = F.grid_sample(out_img, grid, mode='bilinear', padding_mode='border', align_corners=False)
    out_msk = F.grid_sample(out_msk, grid, mode='nearest', padding_mode='zeros', align_corners=False)

    # 3) 光度与色彩抖动（亮度、对比度、饱和度、逐通道轻度色偏与高斯噪声）
    b_gain = torch.from_numpy(rng.uniform(0.76, 1.24, size=(B, 1, 1, 1)).astype(np.float32)).to(device)
    c_gain = torch.from_numpy(rng.uniform(0.78, 1.22, size=(B, 1, 1, 1)).astype(np.float32)).to(device)
    ch_gain = torch.from_numpy(rng.uniform(0.90, 1.10, size=(B, 3, 1, 1)).astype(np.float32)).to(device)
    mean_c = out_img.mean(dim=(2, 3), keepdim=True)
    out_img = (((out_img - mean_c) * c_gain + mean_c) * b_gain * ch_gain).clamp(0.0, 1.0)

    # 饱和度缩放
    sat = torch.from_numpy(rng.uniform(0.72, 1.28, size=(B, 1, 1, 1)).astype(np.float32)).to(device)
    gray = 0.299 * out_img[:, 0:1] + 0.587 * out_img[:, 1:2] + 0.114 * out_img[:, 2:3]
    out_img = (gray + (out_img - gray) * sat).clamp(0.0, 1.0)

    # 轻度高斯传感器噪点
    if rng.random() < 0.70:
        sigma = float(rng.uniform(0.005, 0.022))
        out_img = (out_img + torch.randn_like(out_img) * sigma).clamp(0.0, 1.0)

    # 4) 轻度随机遮挡擦除（模拟意外局部遮挡）
    for b in range(B):
        if rng.random() < 0.22:
            rh = int(rng.integers(14, max(16, H // 5)))
            rw = int(rng.integers(14, max(16, W // 5)))
            y0 = int(rng.integers(0, H - rh))
            x0 = int(rng.integers(0, W - rw))
            out_img[b, :, y0:y0 + rh, x0:x0 + rw] = float(rng.uniform(0.15, 0.85))
            out_msk[b, :, y0:y0 + rh, x0:x0 + rw] = 0.0

    return out_img, out_msk.squeeze(1).long()


class SynthSegDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        samples: list[dict],
        *,
        input_hw: tuple[int, int] = (240, 320),
    ):
        self.data_dir = Path(data_dir)
        self.samples = list(samples)
        self.input_hw = tuple(input_hw)
        # 预缩放到目标分辨率并缓存到内存（180 帧 < 50 MB）
        self.imgs: list[torch.Tensor] = []
        self.masks: list[torch.Tensor] = []
        for s in self.samples:
            z = np.load(self.data_dir / s['file'])
            rgb, seg = z['rgb'], z['semantic_mask']
            img = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float() / 255.0
            msk = torch.from_numpy(np.ascontiguousarray(seg)).long().unsqueeze(0)
            if tuple(img.shape[-2:]) != self.input_hw:
                img = F.interpolate(img.unsqueeze(0), size=self.input_hw, mode='bilinear', align_corners=False)[0]
                msk = F.interpolate(msk.float().unsqueeze(0), size=self.input_hw, mode='nearest')[0].long()
            self.imgs.append(img)
            self.masks.append(msk.squeeze(0))
        self.raw_sample_rgb = np.load(self.data_dir / self.samples[0]['file'])['rgb']

    def __len__(self) -> int:
        return len(self.imgs)

    def __getitem__(self, idx: int):
        return self.imgs[idx], self.masks[idx]


def soft_foreground_dice_loss(logits: torch.Tensor, targets: torch.Tensor, num_classes: int, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    onehot = F.one_hot(targets, num_classes=num_classes).permute(0, 3, 1, 2).float()
    # 仅在前景类（1..C-1）上计算 Dice，防止背景类主导梯度
    p_fg = probs[:, 1:]
    t_fg = onehot[:, 1:]
    dims = (0, 2, 3)
    inter = (p_fg * t_fg).sum(dim=dims)
    denom = p_fg.sum(dim=dims) + t_fg.sum(dim=dims)
    valid = t_fg.sum(dim=dims) > 0
    if not valid.any():
        return logits.new_tensor(0.0)
    dice = (2.0 * inter[valid] + eps) / (denom[valid] + eps)
    return 1.0 - dice.mean()


def compute_confusion_ious(pred: np.ndarray, gt: np.ndarray, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    inter = np.zeros(num_classes, dtype=np.int64)
    union = np.zeros(num_classes, dtype=np.int64)
    for c in range(num_classes):
        p_c = pred == c
        g_c = gt == c
        inter[c] = int((p_c & g_c).sum())
        union[c] = int((p_c | g_c).sum())
    return inter, union


def main():
    parser = argparse.ArgumentParser(description='Train lightweight PyTorch semantic segmenter for M2B-3')
    parser.add_argument(
        '--data-dir', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_synth_dataset',
    )
    parser.add_argument(
        '--out-dir', type=Path,
        default=ROOT / 'generated/experiments/exp03b_observed_grasp_candidates/m2b3_checkpoints',
    )
    parser.add_argument('--arch', choices=('lite_unet', 'lraspp_mobilenet_v3_large'), default='lite_unet')
    parser.add_argument('--base-channels', type=int, default=32)
    parser.add_argument('--epochs', type=int, default=120)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--lr', type=float, default=3.0e-3)
    parser.add_argument('--val-ratio', type=float, default=0.16)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    manifest = json.loads((args.data_dir / 'manifest.json').read_text(encoding='utf-8'))
    samples = list(manifest['samples'])
    if len(samples) < 20:
        raise RuntimeError(f'Too few synthetic samples ({len(samples)}) in {args.data_dir}')

    # 按场景分层划分训练集与验证集
    rng = np.random.default_rng(int(args.seed))
    train_samples, val_samples = [], []
    for sc in sorted({s['scene'] for s in samples}):
        sub = [s for s in samples if s['scene'] == sc]
        perm = rng.permutation(len(sub))
        n_val = max(2, int(round(len(sub) * float(args.val_ratio))))
        val_idx = set(perm[:n_val].tolist())
        for idx, item in enumerate(sub):
            (val_samples if idx in val_idx else train_samples).append(item)

    input_hw = (240, 320)
    num_classes = len(SEMANTIC_CLASS_NAMES)
    ds_train = SynthSegDataset(args.data_dir, train_samples, input_hw=input_hw)
    ds_val = SynthSegDataset(args.data_dir, val_samples, input_hw=input_hw)
    dl_train = DataLoader(ds_train, batch_size=int(args.batch_size), shuffle=True, drop_last=False)
    dl_val = DataLoader(ds_val, batch_size=int(args.batch_size), shuffle=False)

    model = build_segmentation_model(args.arch, num_classes=num_classes, base_channels=int(args.base_channels)).to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    # 均衡类别权重：背景保持 1.0，前景适度加权 1.8，并配合 Soft Foreground Dice 避免木色桌板误检为纸盒
    cls_weights = torch.tensor([1.0, 1.8, 1.8, 1.8, 1.8], dtype=torch.float32, device=device)
    ce_loss_fn = nn.CrossEntropyLoss(weight=cls_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(args.epochs), eta_min=1e-5)
    mean_d = IMAGENET_MEAN.to(device).unsqueeze(0)
    std_d = IMAGENET_STD.to(device).unsqueeze(0)
    aug_rng = np.random.default_rng(int(args.seed) + 999)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.out_dir / f'best_{args.arch}.pt'
    print(
        f'[M2B-3 TRAIN] arch={args.arch} ({n_params:,} params) | device={device} | '
        f'train={len(train_samples)}, val={len(val_samples)} | epochs={args.epochs}',
        flush=True,
    )

    t0 = time.perf_counter()
    best_fg_miou = -1.0
    best_per_class = {}
    history = []

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        tr_loss = 0.0
        n_batches = 0
        for imgs, masks in dl_train:
            imgs = imgs.to(device)
            masks = masks.to(device)
            imgs, masks = _augment_batch_gpu(imgs, masks, aug_rng)
            imgs = (imgs - mean_d) / std_d
            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            loss = ce_loss_fn(logits, masks) + 1.0 * soft_foreground_dice_loss(logits, masks, num_classes)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        model.eval()
        tot_inter = np.zeros(num_classes, dtype=np.int64)
        tot_union = np.zeros(num_classes, dtype=np.int64)
        val_loss = 0.0
        n_vb = 0
        with torch.inference_mode():
            for imgs, masks in dl_val:
                imgs = (imgs.to(device) - mean_d) / std_d
                masks = masks.to(device)
                logits = model(imgs)
                loss = ce_loss_fn(logits, masks) + 1.0 * soft_foreground_dice_loss(logits, masks, num_classes)
                val_loss += float(loss.item())
                n_vb += 1
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                gts = masks.cpu().numpy()
                i_c, u_c = compute_confusion_ious(preds, gts, num_classes)
                tot_inter += i_c
                tot_union += u_c

        per_cls = {}
        fg_ious = []
        for c, cname in enumerate(SEMANTIC_CLASS_NAMES):
            iou = float(tot_inter[c]) / max(1, int(tot_union[c]))
            per_cls[cname] = round(iou, 4)
            if c > 0 and tot_union[c] > 0:
                fg_ious.append(iou)
        fg_miou = float(np.mean(fg_ious)) if fg_ious else 0.0
        history.append(dict(epoch=epoch, train_loss=round(tr_loss / max(1, n_batches), 4),
                            val_loss=round(val_loss / max(1, n_vb), 4), val_fg_miou=round(fg_miou, 4)))

        if fg_miou > best_fg_miou:
            best_fg_miou = fg_miou
            best_per_class = dict(per_cls)
            torch.save(dict(
                arch=args.arch,
                base_channels=int(args.base_channels),
                input_hw=list(input_hw),
                class_names=list(SEMANTIC_CLASS_NAMES),
                state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                best_val_fg_miou=round(best_fg_miou, 4),
                best_val_per_class_iou=best_per_class,
                train_samples=len(train_samples),
                val_samples=len(val_samples),
                epoch=epoch,
                seed=int(args.seed),
            ), str(best_ckpt_path))

        if epoch == 1 or epoch % 15 == 0 or epoch == int(args.epochs):
            print(
                f'  epoch {epoch:3d}/{args.epochs} | tr_loss={tr_loss/max(1,n_batches):.4f} | '
                f'val_loss={val_loss/max(1,n_vb):.4f} | val_fg_mIoU={fg_miou:.4f} | best={best_fg_miou:.4f} | {per_cls}',
                flush=True,
            )

    train_s = time.perf_counter() - t0

    # 端到端 CPU 推理延迟基准（完整含预处理 + 模型前向 + 上采样 + 后处理掩膜提取）
    seg_cpu = SemanticSegmenter(best_ckpt_path, device='cpu')
    sample_rgb = ds_val.raw_sample_rgb
    _ = seg_cpu.predict(rgb=sample_rgb, target_class='bottle')  # warmup
    cpu_times = []
    for _ in range(25):
        r = seg_cpu.predict(rgb=sample_rgb, target_class='bottle')
        cpu_times.append(r.segmentation_metadata['inference_ms'])

    summary = dict(
        arch=args.arch,
        num_parameters=n_params,
        checkpoint_path=str(best_ckpt_path),
        train_samples=len(train_samples),
        val_samples=len(val_samples),
        epochs=int(args.epochs),
        train_wall_s=round(train_s, 2),
        best_val_fg_miou=round(best_fg_miou, 4),
        best_val_per_class_iou=best_per_class,
        cpu_e2e_predict_mean_ms=round(float(np.mean(cpu_times)), 2),
        cpu_e2e_predict_p95_ms=round(float(np.percentile(cpu_times, 95)), 2),
        history_tail=history[-5:],
    )
    (args.out_dir / f'train_summary_{args.arch}.json').write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8',
    )
    print(f'[M2B-3 TRAIN DONE] {json.dumps(summary, ensure_ascii=False)}', flush=True)


if __name__ == '__main__':
    main()

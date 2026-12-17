"""第三章轻量离线可行性试验：精确规划前（Pre-Plan）学习型抓取候选可行性排序对比。

核心原则（严格防泄漏与科研规范）：
1. 监督目标：给定当前观测与候选，现有规划器能否在固定预算内找到满足 L2–L4 的路径
   （y = int(planning_feasible) ∈ {0, 1}）；全部未执行样本物理成败标签严格保持 None；
2. 特征严格隔离：
   - 严禁使用任何规划后特征（ik_feasible, flipped_180, min_joint_margin_deg, sigma_min_6d,
     online_pregrasp_clearance_m, online_approach_clearance_m, online_score, rank, post_plan_rank）；
   - 在 historical_safe 模式下（M2D 历史 1,542 条记录），额外剔除历史管线中在 ik_feasible=True 后
     经 actual_flip 覆写的 palm_* 与 contact_left/right_vis 字段，确保 100% 零规划后信息泄漏；
   - 在 pre_plan_snapshot 模式下（M2D.5+ 含独立规划前快照），仅读取冻结于 planner.plan() 之前的
     rec['pre_plan_features'] 并逐条通过 validate_pre_plan_features() 校验；
3. 按场景家族（category）做 Leave-One-Category-Out (LOCO) 严格分组交叉验证，防止同场景不同策略或
   同场景候选跨训练/测试集泄漏，并同时报告全量查询与去重状态查询结果；
4. 公平对比五类排序器：Random、RM4D、人工 fast_score、L2 逻辑回归、轻量 2 层 MLP（纯 NumPy/SciPy，
   零额外依赖，确定性可复现）。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.tasks.grasp_executor_6dof import (
    POST_PLAN_ONLY_FEATURE_KEY_SET,
    PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET,
    validate_pre_plan_features,
)

# 历史 M2D 归档中在 ik_feasible=True 后会被 pv_by_flip[actual_flip] 覆写的字段（historical_safe 模式必须排除）
HISTORICAL_FLIP_OVERWRITTEN_KEYS: frozenset[str] = frozenset({
    'palm_clear_deterministic',
    'palm_vs_est_target_gap_m',
    'palm_obs_target_hits',
    'palm_known_free_ratio',
    'palm_known_occupied_target_ratio',
    'palm_known_occupied_obs_ratio',
    'palm_unknown_ratio',
    'contact_left_vis',
    'contact_right_vis',
})

# 严格 100% 规划前且翻转不变的原始特征（不含 fast_score / pre_plan_rank，供学习模型独立从原始几何/运动学/可见性学习）
HISTORICAL_SAFE_RAW_PREPLAN_KEYS: tuple[str, ...] = (
    'pitch_deg',
    'azimuth_deg',
    'roll_deg',
    'grasp_z_m',
    'est_grasp_width_m',
    'est_local_span_width_m',
    'est_local_sym_width_m',
    'est_full_3d_proj_width_m',
    'pregrasp_opening_m',
    'tcp_offset_z_m',
    'rm4d_score',
    'corridor_known_free_ratio',
    'corridor_known_occupied_obs_ratio',
    'corridor_unknown_ratio',
    'contact_bilateral_vis',
    'obs_valid_points',
    'obs_visible_face_count',
    'obs_arc_span_deg',
    'obs_fit_residual_mm',
    'obs_inlier_ratio',
    'obs_bottom_visible_ratio',
    'obs_geometry_uncertain',
    'obs_center_uncertainty_m',
    'obs_width_uncertainty_m',
    'seg_target_confidence',
    'mv_num_views',
    'mv_num_target_views',
    'mv_target_center_dispersion_mm',
    'mv_local_unknown_ratio',
    'mv_local_known_free_ratio',
    'mv_local_occ_obs_ratio',
    'mv_voxel_coverage_gain',
    'rel_target_dx_m',
    'rel_target_dy_m',
    'rel_target_dist_m',
    'grasp_rel_base_dx_m',
    'grasp_rel_base_dy_m',
    'grasp_rel_base_dist_m',
    'target_est_height_m',
    'target_est_width_min_m',
    'target_est_aspect_ratio',
)

# 新版 M2D.5+ 独立冻结 pre_plan_features 快照模式（未受规划后 flipped_180 覆写，可安全包含规划前掌部与顶板净空特征）
SNAPSHOT_RAW_PREPLAN_KEYS: tuple[str, ...] = (
    *HISTORICAL_SAFE_RAW_PREPLAN_KEYS,
    'ceiling_headroom_m',
    'pre_plan_both_flips_clear',
    'palm_clear_deterministic',
    'palm_vs_est_target_gap_m',
    'palm_obs_target_hits',
    'palm_known_free_ratio',
    'palm_known_occupied_target_ratio',
    'palm_known_occupied_obs_ratio',
    'palm_unknown_ratio',
    'contact_left_vis',
    'contact_right_vis',
)

DEFAULT_HISTORICAL_POSTFIX_DIRS: tuple[str, ...] = (
    'generated/experiments/exp03d_mobile_joint_greedy/20261216_170843_m2d1_verify_exp03c_shelf35',
    'generated/experiments/exp03d_mobile_joint_greedy/20261216_172010_m2d1_verify_exp03c_shelf30',
    'generated/experiments/exp03d_mobile_joint_greedy/20261216_173904_m2d2_baselines_exp03c_shelf35_oracle',
    'generated/experiments/exp03d_mobile_joint_greedy/20261216_182111_m2d3_action_order_exp03c_shelf35_oracle',
)

# 仅随候选姿态变化的紧凑候选级规划前特征（剔除同查询内 16 候选完全相同的场景/物体常量，防止按场景家族 LOCO 过拟合）
COMPACT_CANDIDATE_PREPLAN_KEYS: tuple[str, ...] = (
    'rm4d_score',
    'pitch_deg',
    'azimuth_deg',
    'roll_deg',
    'grasp_z_m',
    'est_grasp_width_m',
    'pregrasp_opening_m',
    'tcp_offset_z_m',
    'corridor_known_free_ratio',
    'corridor_known_occupied_obs_ratio',
    'corridor_unknown_ratio',
    'contact_bilateral_vis',
    'grasp_rel_base_dx_m',
    'grasp_rel_base_dy_m',
    'grasp_rel_base_dist_m',
)

COMPACT_SNAPSHOT_CANDIDATE_KEYS: tuple[str, ...] = (
    *COMPACT_CANDIDATE_PREPLAN_KEYS,
    'ceiling_headroom_m',
    'pre_plan_both_flips_clear',
    'palm_vs_est_target_gap_m',
    'palm_known_free_ratio',
    'palm_known_occupied_obs_ratio',
    'palm_unknown_ratio',
)

# 编译期防泄漏断言
assert frozenset(HISTORICAL_SAFE_RAW_PREPLAN_KEYS).isdisjoint(POST_PLAN_ONLY_FEATURE_KEY_SET)
assert frozenset(HISTORICAL_SAFE_RAW_PREPLAN_KEYS).isdisjoint(HISTORICAL_FLIP_OVERWRITTEN_KEYS)
assert frozenset(COMPACT_CANDIDATE_PREPLAN_KEYS).isdisjoint(POST_PLAN_ONLY_FEATURE_KEY_SET)
assert frozenset(COMPACT_CANDIDATE_PREPLAN_KEYS).isdisjoint(HISTORICAL_FLIP_OVERWRITTEN_KEYS)
assert frozenset(SNAPSHOT_RAW_PREPLAN_KEYS).isdisjoint(POST_PLAN_ONLY_FEATURE_KEY_SET)
assert frozenset(SNAPSHOT_RAW_PREPLAN_KEYS).issubset(PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET)
assert frozenset(COMPACT_SNAPSHOT_CANDIDATE_KEYS).issubset(PRE_PLAN_CANDIDATE_FEATURE_WHITELIST_SET)


def _load_queries(paths: list[Path], *, mode: str, include_unbudgeted: bool = False) -> tuple[list[dict], dict]:
    """加载 JSONL 候选记录并按单次规划查询分组（同时严格校验零泄漏与未执行空标签）。"""
    queries: list[dict] = []
    total_recs = 0
    stage_counts: dict[str, int] = {}
    unexec_null_ok = True

    for p in paths:
        fp = p / 'exploratory_ch3_dataset.jsonl' if p.is_dir() else p
        if not fp.exists():
            raise FileNotFoundError(f'Dataset file not found: {fp}')
        rows = [json.loads(line) for line in fp.open('r', encoding='utf-8') if line.strip()]
        if not rows:
            continue

        # 按单次规划调用切分查询组
        grouped: list[list[dict]] = []
        if mode == 'pre_plan_snapshot' and rows[0].get('record_uid'):
            by_qkey: dict[tuple, list[dict]] = {}
            q_order: list[tuple] = []
            for r in rows:
                meta = r.get('experiment_metadata', {})
                if (not include_unbudgeted) and (meta.get('in_online_plan_budget') is False):
                    continue
                qk = (meta.get('run_id'), meta.get('episode_index'), meta.get('decision_step'), meta.get('policy_name'), meta.get('scenario_id'))
                if qk not in by_qkey:
                    by_qkey[qk] = []
                    q_order.append(qk)
                by_qkey[qk].append(r)
            grouped = [by_qkey[qk] for qk in q_order]
        else:
            cur: list[dict] = []
            for r in rows:
                rk = r.get('features', {}).get('rank')
                if rk == 1 and cur:
                    grouped.append(cur)
                    cur = []
                cur.append(r)
            if cur:
                grouped.append(cur)

        for qi, grp in enumerate(grouped):
            if not grp:
                continue
            cleaned_recs = []
            for r in grp:
                total_recs += 1
                if not r.get('executed'):
                    if r.get('physical_grasp_success') is not None or r.get('physical_collision') is not None:
                        unexec_null_ok = False
                st = 'FEASIBLE' if r.get('planning_feasible') else str(r.get('planning_failure_stage') or r.get('failure_stage'))
                stage_counts[st] = stage_counts.get(st, 0) + 1
                if mode == 'pre_plan_snapshot':
                    pf = r.get('pre_plan_features')
                    if pf is None:
                        raise ValueError(f'Record missing pre_plan_features in pre_plan_snapshot mode: {r.get("candidate_id")}')
                    validate_pre_plan_features(pf)
                    feat_src = pf
                else:
                    feat_src = r['features']
                cleaned_recs.append(dict(
                    feat_src=feat_src,
                    y=int(bool(r.get('planning_feasible'))),
                    fast_score=float(feat_src['fast_score']),
                    rm4d_score=float(feat_src['rm4d_score']),
                    pre_plan_rank=int(feat_src.get('pre_plan_rank', 99)),
                    in_budget=bool(r.get('experiment_metadata', {}).get('in_online_plan_budget', True)),
                    meta=r.get('experiment_metadata', {}),
                ))
            meta0 = cleaned_recs[0]['meta']
            bp = meta0.get('base_pose_task', [0.0, 0.0, 0.0])
            dedup_sig = (
                meta0.get('scenario_id'),
                meta0.get('segmenter'),
                round(float(bp[0]) / 0.02) if len(bp) >= 1 else 0,
                round(float(bp[1]) / 0.02) if len(bp) >= 2 else 0,
                round(float(bp[2]) / 0.08) if len(bp) >= 3 else 0,
                len(cleaned_recs),
                round(cleaned_recs[0]['fast_score'], 2),
                sum(x['y'] for x in cleaned_recs),
            )
            queries.append(dict(
                query_id=f'{fp.parent.name}_q{qi:03d}',
                scenario_id=str(meta0.get('scenario_id', 'unknown')),
                category=str(meta0.get('category', 'unknown')),
                policy_name=str(meta0.get('policy_name', 'unknown')),
                dedup_sig=dedup_sig,
                n_cands=len(cleaned_recs),
                n_feas=sum(x['y'] for x in cleaned_recs),
                items=cleaned_recs,
            ))

    audit = dict(
        mode=mode,
        include_unbudgeted=include_unbudgeted,
        total_queries=len(queries),
        feasible_queries=sum(1 for q in queries if q['n_feas'] > 0),
        mixed_queries=sum(1 for q in queries if 0 < q['n_feas'] < q['n_cands']),
        total_candidates=total_recs,
        feasible_candidates=stage_counts.get('FEASIBLE', 0),
        stage_counts=stage_counts,
        unexecuted_null_verified=unexec_null_ok,
        categories=sorted(set(q['category'] for q in queries)),
        scenarios=sorted(set(q['scenario_id'] for q in queries)),
    )
    return queries, audit


def _extract_feature_matrix(items: list[dict], keys: tuple[str, ...], *, include_fast_score: bool = False) -> np.ndarray:
    """将严格规划前特征转换为浮点矩阵（含 obs_arc_span_deg 缺失指示与三角角度编码）。"""
    cols: list[list[float]] = []
    use_keys = (*keys, 'fast_score') if include_fast_score else keys
    for it in items:
        f = it['feat_src']
        row: list[float] = []
        for k in use_keys:
            v = f.get(k)
            if k == 'obs_arc_span_deg':
                row.append(0.0 if v is None else float(v))
                row.append(1.0 if v is None else 0.0)  # 区分长方体无圆弧 vs 圆柱小圆弧
            elif k == 'azimuth_deg':
                rad = math.radians(0.0 if v is None else float(v))
                row.append(math.sin(rad))
                row.append(math.cos(rad))
                row.append(abs(0.0 if v is None else float(v)))
            else:
                row.append(0.0 if v is None else float(v))
        cols.append(row)
    return np.asarray(cols, dtype=np.float64)


def _standardize(X_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu = X_tr.mean(axis=0)
    sd = X_tr.std(axis=0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return (X_tr - mu) / sd, (X_te - mu) / sd


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def fit_predict_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, *, l2: float = 2.0) -> np.ndarray:
    """精确 L2 正则化逻辑回归（平衡正负样本权重，L-BFGS-B 凸优化）。"""
    Xtr, Xte = _standardize(X_tr, X_te)
    n, d = Xtr.shape
    pos = max(1.0, float(y_tr.sum()))
    neg = max(1.0, float(n - y_tr.sum()))
    w_sample = np.where(y_tr > 0.5, 0.5 * n / pos, 0.5 * n / neg)

    def _loss_and_grad(params: np.ndarray):
        w = params[:d]
        b = params[d]
        z = Xtr @ w + b
        p = _sigmoid(z)
        eps = 1e-12
        bce = -np.mean(w_sample * (y_tr * np.log(p + eps) + (1.0 - y_tr) * np.log(1.0 - p + eps)))
        loss = bce + 0.5 * l2 * float(np.dot(w, w)) / n
        diff = (w_sample * (p - y_tr)) / n
        gw = Xtr.T @ diff + (l2 / n) * w
        gb = float(np.sum(diff))
        return loss, np.concatenate([gw, [gb]])

    res = minimize(_loss_and_grad, np.zeros(d + 1, dtype=np.float64), jac=True, method='L-BFGS-B')
    w_opt = res.x[:d]
    b_opt = res.x[d]
    return _sigmoid(Xte @ w_opt + b_opt)


def fit_predict_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    hidden: tuple[int, int] = (48, 24),
    lr: float = 4e-3,
    weight_decay: float = 1e-2,
    epochs: int = 240,
    seeds: tuple[int, ...] = (11, 22, 33),
) -> np.ndarray:
    """轻量 2 层 MLP（纯 NumPy AdamW + 平衡交叉熵 + 多随机种子均值集成，确定性可复现）。"""
    Xtr, Xte = _standardize(X_tr, X_te)
    n, d = Xtr.shape
    h1, h2 = hidden
    pos = max(1.0, float(y_tr.sum()))
    neg = max(1.0, float(n - y_tr.sum()))
    w_sample = np.where(y_tr > 0.5, 0.5 * n / pos, 0.5 * n / neg).reshape(-1, 1)
    y_col = y_tr.reshape(-1, 1)

    preds = np.zeros(len(Xte), dtype=np.float64)
    for seed in seeds:
        rng = np.random.default_rng(seed)
        W1 = rng.normal(0.0, math.sqrt(2.0 / d), size=(d, h1))
        b1 = np.zeros((1, h1), dtype=np.float64)
        W2 = rng.normal(0.0, math.sqrt(2.0 / h1), size=(h1, h2))
        b2 = np.zeros((1, h2), dtype=np.float64)
        W3 = rng.normal(0.0, math.sqrt(1.0 / h2), size=(h2, 1))
        b3 = np.zeros((1, 1), dtype=np.float64)

        params = [W1, b1, W2, b2, W3, b3]
        ms = [np.zeros_like(p) for p in params]
        vs = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for ep in range(1, epochs + 1):
            z1 = Xtr @ params[0] + params[1]
            a1 = np.maximum(0.0, z1)
            z2 = a1 @ params[2] + params[3]
            a2 = np.maximum(0.0, z2)
            logits = a2 @ params[4] + params[5]
            p = _sigmoid(logits)

            dz3 = (w_sample * (p - y_col)) / n
            gW3 = a2.T @ dz3 + weight_decay * params[4]
            gb3 = np.sum(dz3, axis=0, keepdims=True)
            da2 = dz3 @ params[4].T
            dz2 = da2 * (z2 > 0.0)
            gW2 = a1.T @ dz2 + weight_decay * params[2]
            gb2 = np.sum(dz2, axis=0, keepdims=True)
            da1 = dz2 @ params[2].T
            dz1 = da1 * (z1 > 0.0)
            gW1 = Xtr.T @ dz1 + weight_decay * params[0]
            gb1 = np.sum(dz1, axis=0, keepdims=True)

            grads = [gW1, gb1, gW2, gb2, gW3, gb3]
            bc1 = 1.0 - beta1 ** ep
            bc2 = 1.0 - beta2 ** ep
            for i in range(len(params)):
                ms[i] = beta1 * ms[i] + (1.0 - beta1) * grads[i]
                vs[i] = beta2 * vs[i] + (1.0 - beta2) * (grads[i] ** 2)
                m_hat = ms[i] / bc1
                v_hat = vs[i] / bc2
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + eps)

        a1_te = np.maximum(0.0, Xte @ params[0] + params[1])
        a2_te = np.maximum(0.0, a1_te @ params[2] + params[3])
        preds += _sigmoid((a2_te @ params[4] + params[5]).ravel())

    return preds / len(seeds)


def _build_within_query_pairs(queries_tr: list[dict], X_tr_std: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """为查询内成对排序损失构造 (pos_idx, neg_idx) 对（仅同查询内正负候选配对，消除跨场景基线率偏差）。"""
    pos_list: list[int] = []
    neg_list: list[int] = []
    offset = 0
    for q in queries_tr:
        m = q['n_cands']
        ys = [it['y'] for it in q['items']]
        p_idx = [offset + i for i, y in enumerate(ys) if y == 1]
        n_idx = [offset + i for i, y in enumerate(ys) if y == 0]
        for pi in p_idx:
            for ni in n_idx:
                pos_list.append(pi)
                neg_list.append(ni)
        offset += m
    return np.asarray(pos_list, dtype=np.int64), np.asarray(neg_list, dtype=np.int64)


def fit_predict_pairwise_linear(
    queries_tr: list[dict],
    X_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    l2: float = 5.0,
) -> np.ndarray:
    """查询内成对排序线性模型（RankNet Linear, L-BFGS-B 凸优化）。"""
    Xtr, Xte = _standardize(X_tr, X_te)
    p_idx, n_idx = _build_within_query_pairs(queries_tr, Xtr)
    if len(p_idx) == 0:
        return np.zeros(len(Xte), dtype=np.float64)
    D_diff = Xtr[p_idx] - Xtr[n_idx]
    n_pairs, d = D_diff.shape

    def _loss_and_grad(w: np.ndarray):
        z = D_diff @ w
        p = _sigmoid(z)
        eps = 1e-12
        loss = -float(np.mean(np.log(p + eps))) + 0.5 * l2 * float(np.dot(w, w)) / n_pairs
        grad = (D_diff.T @ (p - 1.0)) / n_pairs + (l2 / n_pairs) * w
        return loss, grad

    res = minimize(_loss_and_grad, np.zeros(d, dtype=np.float64), jac=True, method='L-BFGS-B')
    return _sigmoid(Xte @ res.x)


def fit_predict_pairwise_mlp(
    queries_tr: list[dict],
    X_tr: np.ndarray,
    X_te: np.ndarray,
    *,
    hidden: int = 24,
    lr: float = 4e-3,
    weight_decay: float = 3e-2,
    epochs: int = 180,
    seeds: tuple[int, ...] = (11, 22, 33),
) -> np.ndarray:
    """查询内成对排序轻量 1 隐层 MLP（RankNet MLP, 强正则防小样本场景家族过拟合）。"""
    Xtr, Xte = _standardize(X_tr, X_te)
    p_idx, n_idx = _build_within_query_pairs(queries_tr, Xtr)
    if len(p_idx) == 0:
        return np.zeros(len(Xte), dtype=np.float64)
    n_pairs = len(p_idx)
    d = Xtr.shape[1]
    preds = np.zeros(len(Xte), dtype=np.float64)

    for seed in seeds:
        rng = np.random.default_rng(seed)
        W1 = rng.normal(0.0, math.sqrt(2.0 / d), size=(d, hidden))
        b1 = np.zeros((1, hidden), dtype=np.float64)
        W2 = rng.normal(0.0, math.sqrt(1.0 / hidden), size=(hidden, 1))
        params = [W1, b1, W2]
        ms = [np.zeros_like(p) for p in params]
        vs = [np.zeros_like(p) for p in params]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for ep in range(1, epochs + 1):
            z1 = Xtr @ params[0] + params[1]
            a1 = np.maximum(0.0, z1)
            s = (a1 @ params[2]).ravel()
            diff_s = s[p_idx] - s[n_idx]
            p = _sigmoid(diff_s)
            g_pair = (p - 1.0) / n_pairs
            ds = np.zeros_like(s)
            np.add.at(ds, p_idx, g_pair)
            np.add.at(ds, n_idx, -g_pair)
            ds_col = ds.reshape(-1, 1)

            gW2 = a1.T @ ds_col + weight_decay * params[2]
            da1 = ds_col @ params[2].T
            dz1 = da1 * (z1 > 0.0)
            gW1 = Xtr.T @ dz1 + weight_decay * params[0]
            gb1 = np.sum(dz1, axis=0, keepdims=True)

            grads = [gW1, gb1, gW2]
            bc1 = 1.0 - beta1 ** ep
            bc2 = 1.0 - beta2 ** ep
            for i in range(len(params)):
                ms[i] = beta1 * ms[i] + (1.0 - beta1) * grads[i]
                vs[i] = beta2 * vs[i] + (1.0 - beta2) * (grads[i] ** 2)
                params[i] -= lr * (ms[i] / bc1) / (np.sqrt(vs[i] / bc2) + eps)

        a1_te = np.maximum(0.0, Xte @ params[0] + params[1])
        preds += _sigmoid((a1_te @ params[2]).ravel())

    return preds / len(seeds)


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s, kind='mergesort')
    s_sorted = s[order]
    y_sorted = y[order]
    # 处理并列分数：平均秩
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    sum_pos_ranks = float(ranks[y_sorted == 1].sum())
    return float((sum_pos_ranks - 0.5 * n_pos * (n_pos + 1)) / (n_pos * n_neg))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    n_pos = int(y.sum())
    if n_pos == 0:
        return float('nan')
    order = np.argsort(-s, kind='mergesort')
    y_desc = y[order]
    tp = np.cumsum(y_desc)
    prec = tp / np.arange(1, len(y_desc) + 1, dtype=np.float64)
    return float(prec[y_desc == 1].sum() / n_pos)


def _evaluate_ranking(
    queries: list[dict],
    scores_by_q: list[np.ndarray],
    *,
    ks: tuple[int, ...] = (1, 2, 3, 5, 8, 10),
    ms_per_plan: float = 100.0,
) -> dict:
    all_y = np.concatenate([np.array([x['y'] for x in q['items']], dtype=np.int32) for q in queries])
    all_s = np.concatenate(scores_by_q)

    any_hits = {k: [] for k in ks}
    recall_at_5 = []
    first_plans = []
    mrrs = []
    in_budget_vs_unb_found = 0
    for q, sc in zip(queries, scores_by_q):
        if q['n_feas'] <= 0:
            continue
        ys = np.array([x['y'] for x in q['items']], dtype=np.int32)
        order = np.argsort(-sc, kind='mergesort')
        y_ord = ys[order]
        first_pos = int(np.nonzero(y_ord == 1)[0][0]) + 1
        first_plans.append(first_pos)
        mrrs.append(1.0 / first_pos)
        for k in ks:
            any_hits[k].append(1.0 if y_ord[:k].sum() > 0 else 0.0)
        recall_at_5.append(float(y_ord[:5].sum()) / float(q['n_feas']))
        if q['items'][int(order[0])].get('in_budget') is False and y_ord[0] == 1:
            in_budget_vs_unb_found += 1

    out = dict(
        n_queries_eval=len(first_plans),
        n_candidates_eval=int(len(all_y)),
        roc_auc=round(_roc_auc(all_y, all_s), 4),
        pr_auc=round(_pr_auc(all_y, all_s), 4),
        mean_plans_to_first_feasible=round(float(np.mean(first_plans)), 3) if first_plans else None,
        median_plans_to_first_feasible=round(float(np.median(first_plans)), 2) if first_plans else None,
        est_ms_to_first_feasible=round(float(np.mean(first_plans)) * ms_per_plan, 1) if first_plans else None,
        mrr=round(float(np.mean(mrrs)), 4) if mrrs else None,
        feasible_recall_at_5=round(float(np.mean(recall_at_5)), 4) if recall_at_5 else None,
        top1_unbudgeted_feasible_hits=in_budget_vs_unb_found,
    )
    for k in ks:
        out[f'any_feas_at_{k}'] = round(float(np.mean(any_hits[k])), 4) if any_hits[k] else None
    return out


def _evaluate_random_baseline(queries: list[dict], *, ks: tuple[int, ...] = (1, 2, 3, 5, 8, 10), n_mc: int = 200) -> dict:
    rng = np.random.default_rng(2026)
    any_hits = {k: [] for k in ks}
    recall_at_5 = []
    first_plans = []
    mrrs = []
    for q in queries:
        if q['n_feas'] <= 0:
            continue
        ys = np.array([x['y'] for x in q['items']], dtype=np.int32)
        for _ in range(n_mc):
            perm = rng.permutation(len(ys))
            y_ord = ys[perm]
            fp = int(np.nonzero(y_ord == 1)[0][0]) + 1
            first_plans.append(fp)
            mrrs.append(1.0 / fp)
            for k in ks:
                any_hits[k].append(1.0 if y_ord[:k].sum() > 0 else 0.0)
            recall_at_5.append(float(y_ord[:5].sum()) / float(q['n_feas']))
    n_eval = sum(1 for q in queries if q['n_feas'] > 0)
    out = dict(
        n_queries_eval=n_eval,
        n_candidates_eval=sum(q['n_cands'] for q in queries),
        roc_auc=0.5,
        pr_auc=round(sum(q['n_feas'] for q in queries) / max(1, sum(q['n_cands'] for q in queries)), 4),
        mean_plans_to_first_feasible=round(float(np.mean(first_plans)), 3) if first_plans else None,
        median_plans_to_first_feasible=round(float(np.median(first_plans)), 2) if first_plans else None,
        est_ms_to_first_feasible=round(float(np.mean(first_plans)) * 100.0, 1) if first_plans else None,
        mrr=round(float(np.mean(mrrs)), 4) if mrrs else None,
        feasible_recall_at_5=round(float(np.mean(recall_at_5)), 4) if recall_at_5 else None,
        top1_unbudgeted_feasible_hits=0,
    )
    for k in ks:
        out[f'any_feas_at_{k}'] = round(float(np.mean(any_hits[k])), 4) if any_hits[k] else None
    return out


def run_loco_benchmark(queries: list[dict], *, raw_keys: tuple[str, ...], compact_keys: tuple[str, ...]) -> dict:
    """按场景家族 (category) 执行严格 Leave-One-Category-Out 交叉验证。"""
    cats = sorted(set(q['category'] for q in queries))
    oof_scores: dict[str, list[np.ndarray | None]] = {
        'RM4D': [None] * len(queries),
        'Heuristic_FastScore': [None] * len(queries),
        'LogReg_RawFull': [None] * len(queries),
        'MLP_RawFull': [None] * len(queries),
        'LogReg_CompactCand': [None] * len(queries),
        'RankLinear_CompactCand': [None] * len(queries),
        'RankMLP_CompactCand': [None] * len(queries),
    }

    for fold_cat in cats:
        tr_idx = [i for i, q in enumerate(queries) if q['category'] != fold_cat]
        te_idx = [i for i, q in enumerate(queries) if q['category'] == fold_cat]
        tr_queries = [queries[i] for i in tr_idx]
        tr_items = [it for i in tr_idx for it in queries[i]['items']]
        te_items = [it for i in te_idx for it in queries[i]['items']]
        y_tr = np.array([it['y'] for it in tr_items], dtype=np.float64)

        X_tr_raw = _extract_feature_matrix(tr_items, raw_keys, include_fast_score=False)
        X_te_raw = _extract_feature_matrix(te_items, raw_keys, include_fast_score=False)
        X_tr_cmp = _extract_feature_matrix(tr_items, compact_keys, include_fast_score=False)
        X_te_cmp = _extract_feature_matrix(te_items, compact_keys, include_fast_score=False)

        p_lr_raw = fit_predict_logreg(X_tr_raw, y_tr, X_te_raw, l2=4.0)
        p_mlp_raw = fit_predict_mlp(X_tr_raw, y_tr, X_te_raw)
        p_lr_cmp = fit_predict_logreg(X_tr_cmp, y_tr, X_te_cmp, l2=4.0)
        p_rk_lin = fit_predict_pairwise_linear(tr_queries, X_tr_cmp, X_te_cmp, l2=6.0)
        p_rk_mlp = fit_predict_pairwise_mlp(tr_queries, X_tr_cmp, X_te_cmp)

        cursor = 0
        for qi in te_idx:
            m = queries[qi]['n_cands']
            oof_scores['RM4D'][qi] = np.array([it['rm4d_score'] for it in queries[qi]['items']], dtype=np.float64)
            oof_scores['Heuristic_FastScore'][qi] = np.array([it['fast_score'] for it in queries[qi]['items']], dtype=np.float64)
            oof_scores['LogReg_RawFull'][qi] = p_lr_raw[cursor:cursor + m]
            oof_scores['MLP_RawFull'][qi] = p_mlp_raw[cursor:cursor + m]
            oof_scores['LogReg_CompactCand'][qi] = p_lr_cmp[cursor:cursor + m]
            oof_scores['RankLinear_CompactCand'][qi] = p_rk_lin[cursor:cursor + m]
            oof_scores['RankMLP_CompactCand'][qi] = p_rk_mlp[cursor:cursor + m]
            cursor += m

    results: dict[str, dict] = {'Random': _evaluate_random_baseline(queries)}
    for name, sc_list in oof_scores.items():
        results[name] = _evaluate_ranking(queries, sc_list)

    # 额外报告按去重机器人状态查询（避免不同策略停在相同底盘位姿反复计权）
    seen_sigs: set = set()
    dedup_idx: list[int] = []
    for i, q in enumerate(queries):
        if q['dedup_sig'] not in seen_sigs:
            seen_sigs.add(q['dedup_sig'])
            dedup_idx.append(i)
    dedup_queries = [queries[i] for i in dedup_idx]
    dedup_results: dict[str, dict] = {'Random': _evaluate_random_baseline(dedup_queries)}
    for name, sc_list in oof_scores.items():
        dedup_results[name] = _evaluate_ranking(dedup_queries, [sc_list[i] for i in dedup_idx])

    return dict(
        cv_scheme='Leave-One-Category-Out (LOCO)',
        num_folds=len(cats),
        categories=cats,
        all_queries=results,
        dedup_queries=dedup_results,
        dedup_query_counts=dict(
            total=len(dedup_queries),
            feasible=sum(1 for q in dedup_queries if q['n_feas'] > 0),
        ),
    )


def _print_table(title: str, metrics_by_method: dict[str, dict]):
    print(f'\n=== {title} ===')
    print(f'{"Method":24s} | {"ROC":6s} | {"PR":6s} | {"R@1":6s} | {"R@2":6s} | {"R@3":6s} | {"R@5":6s} | {"R@8":6s} | {"E[Plan]":7s} | {"MRR":6s}')
    print('-' * 105)
    for m, d in metrics_by_method.items():
        print(
            f'{m:24s} | {d["roc_auc"]:6.4f} | {d["pr_auc"]:6.4f} '
            f'| {d["any_feas_at_1"]*100:5.1f}% | {d["any_feas_at_2"]*100:5.1f}% '
            f'| {d["any_feas_at_3"]*100:5.1f}% | {d["any_feas_at_5"]*100:5.1f}% '
            f'| {d["any_feas_at_8"]*100:5.1f}% | {d["mean_plans_to_first_feasible"]:7.3f} | {d["mrr"]:6.4f}'
        )


def main():
    parser = argparse.ArgumentParser(description='Ch.3 Offline Pre-Plan Candidate Feasibility Ranking Study')
    parser.add_argument('--mode', choices=('historical_safe', 'pre_plan_snapshot'), default='historical_safe')
    parser.add_argument('--inputs', nargs='*', type=Path, default=None)
    parser.add_argument('--include-unbudgeted', action='store_true', default=False)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    if args.inputs:
        in_paths = [p if p.is_absolute() else (ROOT / p) for p in args.inputs]
    else:
        in_paths = [ROOT / p for p in DEFAULT_HISTORICAL_POSTFIX_DIRS]

    raw_keys = SNAPSHOT_RAW_PREPLAN_KEYS if args.mode == 'pre_plan_snapshot' else HISTORICAL_SAFE_RAW_PREPLAN_KEYS
    compact_keys = COMPACT_SNAPSHOT_CANDIDATE_KEYS if args.mode == 'pre_plan_snapshot' else COMPACT_CANDIDATE_PREPLAN_KEYS
    queries, audit = _load_queries(in_paths, mode=args.mode, include_unbudgeted=args.include_unbudgeted)
    if not audit['unexecuted_null_verified']:
        raise RuntimeError('Found non-null physical label on unexecuted candidate!')

    bench = run_loco_benchmark(queries, raw_keys=raw_keys, compact_keys=compact_keys)
    print(f'[Ch.3 Pre-Plan Study] mode={args.mode} | include_unbudgeted={args.include_unbudgeted}')
    print(
        f'  queries={audit["total_queries"]} (feasible={audit["feasible_queries"]}, dedup_feas={bench["dedup_query_counts"]["feasible"]}) '
        f'| cands={audit["total_candidates"]} (feasible={audit["feasible_candidates"]}, stages={audit["stage_counts"]})'
    )
    print(f'  raw_features={len(raw_keys)}, compact_features={len(compact_keys)} | post_plan_overlap=0 | unexec_null_ok={audit["unexecuted_null_verified"]}')
    _print_table(f'All Queries (LOCO by {bench["num_folds"]} categories)', bench['all_queries'])
    _print_table(f'Deduplicated State Queries (n_feas={bench["dedup_query_counts"]["feasible"]})', bench['dedup_queries'])

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/exp03d_mobile_joint_greedy' / f'{ts}_ch3_preplan_ranking_{args.mode}')
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(
        timestamp=ts,
        inputs=[str(p) for p in in_paths],
        feature_keys_raw=list(raw_keys),
        feature_keys_compact=list(compact_keys),
        excluded_post_plan_keys=sorted(POST_PLAN_ONLY_FEATURE_KEY_SET),
        excluded_historical_flip_keys=sorted(HISTORICAL_FLIP_OVERWRITTEN_KEYS) if args.mode == 'historical_safe' else [],
        audit=audit,
        benchmark=bench,
    )
    out_fp = out_dir / 'summary.json'
    out_fp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'\n[Ch.3 Pre-Plan Study] Saved to {out_fp}')


if __name__ == '__main__':
    main()

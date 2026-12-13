"""阶段一（固定底盘、50cm 桌面）主动观察与可抓取性 PPO 训练、基线对比与可视化入口。

用法示例（在 env_isaaclab 环境中）：
  # 1) 快速核验 4 类布局的真实 RGB-D 画面、分割、可抓取性分数 + 1 次真实物理抓取
  python launch/experiments/train_active_view_ppo.py --mode check_views --headless --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"

  # 2) 仅跑 4 个非学习基线（固定测试布局池）
  python launch/experiments/train_active_view_ppo.py --mode baselines --headless --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"

  # 3) 完整 PPO 训练 + 基线对比 + 自动出组会图表 + 末尾真实物理抓取验收
  python launch/experiments/train_active_view_ppo.py --mode train --timesteps 2048 --headless --device cuda:1 --render-gpu 1 --kit_args="--/renderer/multiGpu/enabled=false"
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import numpy as np

if __package__ in (None, ''):
    ROOT = next(p for p in Path(__file__).resolve().parents if (p / 'mobile_manipulator/project_paths.py').is_file())
    sys.path.insert(0, str(ROOT))

from mobile_manipulator.config.launch_device import prepare_launch
from mobile_manipulator.config.camera_cfg import get_wrist_camera_config
from mobile_manipulator.config.gripper_cfg import resolve_gripper_type
from isaaclab.app import AppLauncher


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('check_views', 'baselines', 'train', 'eval'), default='train')
    parser.add_argument('--model', type=Path, default=None, help='Path to saved PPO .zip model (for --mode eval)')
    parser.add_argument('--commit-mode', choices=('geometry_eval', 'full_physics'), default='geometry_eval')
    parser.add_argument('--timesteps', type=int, default=4096, help='PPO total environment decision steps')
    parser.add_argument('--eval-per-class', type=int, default=5, help='Eval layouts per occlusion class (x4)')
    parser.add_argument('--physics-verify-episodes', type=int, default=12, help='Post-train full_physics eval count')
    parser.add_argument('--shaping-weight', type=float, default=0.5, help='Graspability delta shaping (0.0 for ablation)')
    parser.add_argument('--no-fast-snap', action='store_true', help='Disable fast viewpoint snap in geometry_eval')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--render-gpu', type=int, default=None)
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(device='cuda:1', headless=False, enable_cameras=True)
    args = parser.parse_args()
    args.enable_cameras = True
    return args


def make_policy_fn(name: str, rng: np.random.Generator):
    """4 个论文必做非学习对比基线策略。"""
    from mobile_manipulator.envs.active_view_env import COMMIT_ACTION

    if name == 'direct_commit':
        return lambda obs, step: COMMIT_ACTION
    if name == 'random_policy':
        return lambda obs, step: int(rng.integers(0, COMMIT_ACTION + 1))
    if name == 'fixed_sweep':
        # 固定顺序看 V1 -> V2 -> COMMIT
        seq = [1, 2, COMMIT_ACTION]
        return lambda obs, step: seq[min(step, len(seq) - 1)]
    if name == 'greedy_graspability':
        # 传统启发式：若 G(s_t) >= 0.45 立即抓取；否则根据障碍物相对 Y 往反侧宽视点看
        def _fn(obs, step):
            best_g = float(obs[25])
            if best_g >= 0.45 or step >= 2:
                return COMMIT_ACTION
            obs_seen = obs[21] > 0.5
            obs_y = float(obs[23])
            visited = obs[5:10] > 0.0
            pref = [2, 4, 1, 3] if (obs_seen and obs_y >= 0.0) else [1, 3, 2, 4]
            for v in pref:
                if not visited[v]:
                    return v
            return COMMIT_ACTION
        return _fn
    raise ValueError(f'Unknown baseline: {name}')


def evaluate_policy(env, policy_fn, layouts, *, label: str) -> dict:
    records = []
    by_class = defaultdict(list)
    for idx, layout in enumerate(layouts):
        obs, info = env.reset(options={'layout': layout})
        done = False
        ep_reward = 0.0
        actions = []
        step_i = 0
        while not done:
            act = int(policy_fn(obs, step_i))
            actions.append(act)
            obs, reward, terminated, truncated, info = env.step(act)
            ep_reward += reward
            done = terminated or truncated
            step_i += 1
        rec = dict(
            idx=idx,
            layout_class=layout.layout_class,
            actions=actions,
            view_steps=int(info['view_steps']),
            reward=float(ep_reward),
            success=bool(info.get('success', False)),
            collision=bool(info.get('collision', False)),
            reason=info.get('outcome', {}).get('reason', 'unknown'),
            best_graspability=float(info.get('best_graspability', 0.0)),
            center_error_xy_m=info.get('target_center_error_xy_m'),
        )
        records.append(rec)
        by_class[layout.layout_class].append(rec)

    def _agg(rows):
        n = max(1, len(rows))
        return dict(
            n=len(rows),
            success_rate=sum(r['success'] for r in rows) / n,
            collision_rate=sum(r['collision'] for r in rows) / n,
            mean_view_steps=float(np.mean([r['view_steps'] for r in rows])) if rows else 0.0,
            mean_reward=float(np.mean([r['reward'] for r in rows])) if rows else 0.0,
        )

    summary = dict(
        label=label,
        overall=_agg(records),
        by_class={k: _agg(v) for k, v in by_class.items()},
        episodes=records,
    )
    ov = summary['overall']
    print(f"[EVAL] {label:22s} | SR={ov['success_rate']*100:5.1f}% | Col={ov['collision_rate']*100:4.1f}% "
          f"| Views={ov['mean_view_steps']:.2f} | Ret={ov['mean_reward']:+6.2f}", flush=True)
    return summary


def save_plots(out_dir: Path, eval_results: dict, ep_rewards: list[float], ep_successes: list[float]):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # 1. 训练曲线
    if ep_rewards:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        w = max(5, min(25, len(ep_rewards) // 8 or 1))
        xs = np.arange(1, len(ep_rewards) + 1)
        ax1.plot(xs, ep_rewards, alpha=0.25, color='steelblue', label='Episode return')
        if len(ep_rewards) >= w:
            ma = np.convolve(ep_rewards, np.ones(w) / w, mode='valid')
            ax1.plot(xs[w - 1:], ma, color='navy', lw=2, label=f'MA({w})')
        ax1.set(title='PPO Training Return', xlabel='Episode', ylabel='Return')
        ax1.grid(alpha=0.25); ax1.legend()

        ax2.plot(xs, ep_successes, alpha=0.2, color='seagreen')
        if len(ep_successes) >= w:
            ma_s = np.convolve(ep_successes, np.ones(w) / w, mode='valid')
            ax2.plot(xs[w - 1:], ma_s * 100.0, color='darkgreen', lw=2, label=f'Success Rate MA({w})')
        ax2.set(title='PPO Training Grasp Success Rate', xlabel='Episode', ylabel='Success Rate (%)', ylim=(-5, 105))
        ax2.grid(alpha=0.25); ax2.legend()
        fig.tight_layout()
        fig.savefig(out_dir / 'training_curve.png', dpi=150)
        plt.close(fig)

    # 2. 基线 vs PPO 柱状对比图
    if eval_results:
        labels = list(eval_results.keys())
        srs = [eval_results[k]['overall']['success_rate'] * 100.0 for k in labels]
        views = [eval_results[k]['overall']['mean_view_steps'] for k in labels]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
        colors = ['#8d99ae', '#adb5bd', '#457b9d', '#2a9d8f', '#e76f51', '#d62828'][:len(labels)]
        ax1.bar(labels, srs, color=colors)
        ax1.set(title='Grasp Success Rate (%)', ylabel='Success Rate (%)', ylim=(0, 110))
        for i, v in enumerate(srs):
            ax1.text(i, v + 2.5, f'{v:.1f}%', ha='center', fontsize=9)
        ax1.tick_params(axis='x', rotation=20)
        ax1.grid(axis='y', alpha=0.25)

        ax2.bar(labels, views, color=colors)
        ax2.set(title='Mean Observation Steps', ylabel='Extra View Steps', ylim=(0, max(views + [1.0]) * 1.25))
        for i, v in enumerate(views):
            ax2.text(i, v + 0.06, f'{v:.2f}', ha='center', fontsize=9)
        ax2.tick_params(axis='x', rotation=20)
        ax2.grid(axis='y', alpha=0.25)
        fig.tight_layout()
        fig.savefig(out_dir / 'comparison_bar.png', dpi=150)
        plt.close(fig)


def run_check_views(env, out_dir: Path):
    """核验 4 类布局下 V0..V4 真实 RGB-D 画面、分割与可抓取性对比，并验证 1 次真实物理抓取。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mobile_manipulator.envs.active_view_env import (
        LAYOUT_CLASSES, VIEWPOINT_NAMES, COMMIT_ACTION, LayoutSpec,
    )
    from mobile_manipulator.tasks.active_view.visualization import overlay

    demo_layouts = [
        LayoutSpec('clear',          (1.02,  0.00, 0.527), (0.94,  0.22, 0.562)),
        LayoutSpec('left_occluded',  (1.02,  0.00, 0.527), (0.935, 0.03, 0.562)),
        LayoutSpec('right_occluded', (1.02,  0.00, 0.527), (0.935,-0.03, 0.562)),
        LayoutSpec('center_heavy',   (1.03,  0.00, 0.527), (0.94,  0.00, 0.562)),
    ]
    report = []
    fig, axes = plt.subplots(len(demo_layouts), 3, figsize=(13, 3.6 * len(demo_layouts)))
    for row_i, layout in enumerate(demo_layouts):
        t0 = time.monotonic()
        obs, info0 = env.reset(options={'layout': layout})
        img0 = overlay(env.last_frame.rgb, env.last_est['last_frame']['measured'])
        # 选互补视点：left_occluded -> V2_right_wide (2), 其余 -> V1_left_wide (1)
        alt_v = 2 if layout.layout_class == 'left_occluded' else 1
        obs1, _, term1, _, info1 = env.step(alt_v)
        img1 = overlay(env.last_frame.rgb, env.last_est['last_frame']['measured'])

        # 对比 V0 直接抓 vs 切视角后抓（clear 和 left_occluded 额外测 full_physics）
        if term1:
            info_c = info1
        else:
            orig_mode = env.cfg.commit_mode
            if layout.layout_class in ('clear', 'left_occluded'):
                env.cfg.commit_mode = 'full_physics'
            _, rew, _, _, info_c = env.step(COMMIT_ACTION)
            env.cfg.commit_mode = orig_mode
        dt = time.monotonic() - t0

        axes[row_i, 0].imshow(img0)
        axes[row_i, 0].set_title(f"{layout.layout_class} | V0 G={info0['best_graspability']:.2f} cov={info0['target_coverage']:.2f}")
        axes[row_i, 0].axis('off')
        axes[row_i, 1].imshow(img1)
        axes[row_i, 1].set_title(f"{VIEWPOINT_NAMES[alt_v]} | G={info1['best_graspability']:.2f} cov={info1['target_coverage']:.2f}")
        axes[row_i, 1].axis('off')
        axes[row_i, 2].text(0.05, 0.5,
            f"Layout: {layout.layout_class}\n"
            f"V0 err_xy: {info0['target_center_error_xy_m']}\n"
            f"After {VIEWPOINT_NAMES[alt_v]} err_xy: {info1['target_center_error_xy_m']}\n"
            f"Commit ({info_c['commit_mode']}):\n"
            f"  success={info_c.get('success')}\n"
            f"  reason={info_c.get('outcome', {}).get('reason')}\n"
            f"Wall time: {dt:.1f}s",
            va='center', fontsize=10, family='monospace')
        axes[row_i, 2].axis('off')
        row_data = dict(layout=layout.layout_class, v0=info0, after_view=info1, commit=info_c, wall_s=round(dt, 2))
        report.append(row_data)
        print(f"[CHECK] {layout.layout_class:15s} | V0 G={info0['best_graspability']:.2f} -> "
              f"{VIEWPOINT_NAMES[alt_v]} G={info1['best_graspability']:.2f} | "
              f"commit({info_c['commit_mode']})={info_c.get('success')} ({info_c.get('outcome',{}).get('reason')}) | {dt:.1f}s",
              flush=True)

    fig.tight_layout()
    fig.savefig(out_dir / 'check_views_gallery.png', dpi=140)
    plt.close(fig)
    (out_dir / 'check_views_report.json').write_text(json.dumps(report, indent=2, default=str) + '\n')


def main():
    args = parse_args()
    launch_request = prepare_launch(args)
    launcher = AppLauncher(args, width=640, height=480,
                           window_width=960, window_height=720, multi_gpu=False)
    app = launcher.app

    from mobile_manipulator.sim.runtime import SimulationRuntime, RuntimeOptions
    from mobile_manipulator.envs.active_view_env import (
        ActiveViewEnvConfig, ActiveViewGraspEnv, make_fixed_layout_pool,
    )

    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = args.out or (ROOT / 'generated/experiments/stage1_ppo' / f'{args.mode}_{stamp}')
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[RUN] mode={args.mode}, commit_mode={args.commit_mode}, out={out_dir}', flush=True)

    cam_cfg = get_wrist_camera_config('real_intrinsics', enable_camera_preview=False)
    runtime = SimulationRuntime(
        RuntimeOptions(
            device=args.device,
            gripper_type=resolve_gripper_type(),
            scene='experiment1_table50',
            enable_camera=True,
            camera_cfg=cam_cfg,
            render=not args.headless,
            base_safety_mode='task',
            settle_steps=15,
            strict_demo_asserts=False,
        ),
        launch_request=launch_request,
    )

    env_cfg = ActiveViewEnvConfig(
        commit_mode=args.commit_mode,
        graspability_shaping_weight=args.shaping_weight,
        render_during_motion=not args.headless,
        fast_view_snap=not args.no_fast_snap,
    )
    env = ActiveViewGraspEnv(runtime, env_cfg, seed=args.seed)

    try:
        if args.mode == 'check_views':
            run_check_views(env, out_dir)
            return

        if args.mode == 'eval':
            if args.model is None or not args.model.is_file():
                raise ValueError(f'--mode eval requires an existing --model .zip path, got: {args.model}')
            from stable_baselines3 import PPO
            model = PPO.load(str(args.model), device='cpu')
            eval_layouts = make_fixed_layout_pool(num_per_class=args.eval_per_class, seed=9999)
            ppo_fn = lambda obs, step: int(model.predict(obs, deterministic=True)[0])
            res = evaluate_policy(env, ppo_fn, eval_layouts, label=f'eval_{args.commit_mode}')
            for ep in res['episodes']:
                print(f"  ep {ep['idx']:2d} [{ep['layout_class']:14s}] actions={ep['actions']} "
                      f"G={ep['best_graspability']:.2f} success={ep['success']} ({ep['reason']})", flush=True)
            (out_dir / 'eval_report.json').write_text(json.dumps(res, indent=2, default=str) + '\n')
            print(f'[DONE] eval report written to {out_dir}', flush=True)
            return

        eval_layouts = make_fixed_layout_pool(num_per_class=args.eval_per_class, seed=2026)
        eval_results = {}
        rng = np.random.default_rng(args.seed)
        for bname in ('direct_commit', 'random_policy', 'fixed_sweep', 'greedy_graspability'):
            eval_results[bname] = evaluate_policy(env, make_policy_fn(bname, rng), eval_layouts, label=bname)

        ep_rewards, ep_successes = [], []
        if args.mode == 'train':
            from stable_baselines3 import PPO
            from stable_baselines3.common.callbacks import BaseCallback

            class LogCallback(BaseCallback):
                def __init__(self):
                    super().__init__()
                    self.cur_ret = 0.0
                    self.t_start = time.monotonic()

                def _on_step(self) -> bool:
                    self.cur_ret += float(self.locals['rewards'][0])
                    if self.locals['dones'][0]:
                        info = self.locals['infos'][0]
                        succ = 1.0 if info.get('success', False) else 0.0
                        ep_rewards.append(self.cur_ret)
                        ep_successes.append(succ)
                        if len(ep_rewards) % 20 == 0:
                            recent_r = float(np.mean(ep_rewards[-20:]))
                            recent_s = float(np.mean(ep_successes[-20:])) * 100.0
                            elapsed = time.monotonic() - self.t_start
                            print(f"[PPO] step={self.num_timesteps:5d}/{args.timesteps} | ep={len(ep_rewards):4d} "
                                  f"| MA20 SR={recent_s:5.1f}% | MA20 Ret={recent_r:+6.2f} | {elapsed:.0f}s",
                                  flush=True)
                        self.cur_ret = 0.0
                    return True

            model = PPO(
                'MlpPolicy',
                env,
                learning_rate=3e-4,
                n_steps=64,
                batch_size=64,
                n_epochs=10,
                gamma=0.98,
                ent_coef=0.04,
                policy_kwargs=dict(net_arch=[64, 64]),
                seed=args.seed,
                device='cpu',  # 31维 MLP 在 CPU 推理/更新更快且 0 额外占显存，全留给 Isaac Sim！
                verbose=0,
            )
            t_train = time.monotonic()
            model.learn(total_timesteps=args.timesteps, callback=LogCallback())
            train_s = time.monotonic() - t_train
            model_path = out_dir / 'ppo_active_view.zip'
            model.save(str(model_path))
            print(f'[PPO] training finished in {train_s:.1f}s; saved to {model_path}', flush=True)

            ppo_fn = lambda obs, step: int(model.predict(obs, deterministic=True)[0])
            eval_results['ppo_trained'] = evaluate_policy(env, ppo_fn, eval_layouts, label='ppo_trained')

            # 末尾自动用 full_physics 验收真实物理抓取表现！
            if args.commit_mode == 'geometry_eval' and args.physics_verify_episodes > 0:
                env.cfg.commit_mode = 'full_physics'
                phys_layouts = make_fixed_layout_pool(
                    num_per_class=max(1, args.physics_verify_episodes // 4), seed=9999)
                eval_results['direct_commit_phys'] = evaluate_policy(
                    env, make_policy_fn('direct_commit', rng), phys_layouts, label='direct_commit_phys')
                eval_results['ppo_full_physics'] = evaluate_policy(
                    env, ppo_fn, phys_layouts, label='ppo_full_physics')
                env.cfg.commit_mode = 'geometry_eval'

        save_plots(out_dir, eval_results, ep_rewards, ep_successes)
        summary = dict(
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            eval_results=eval_results,
            training_episodes=len(ep_rewards),
            training_returns=ep_rewards,
            training_successes=ep_successes,
        )
        (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2, default=str) + '\n')
        print(f'[DONE] artifacts written to {out_dir}', flush=True)
    except Exception:
        import traceback
        traceback.print_exc()
        raise
    finally:
        runtime.close()
        app.close()


if __name__ == '__main__':
    main()

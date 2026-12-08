"""CPU CartPole PPO 学习诊断；不导入 Isaac，不属于机器人论文实验。"""

import argparse
import csv
from datetime import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def evaluate(model, seeds, gif_path, label):
    """同组种子、确定性策略评估；第一局保留完整轨迹的半帧率 GIF。"""
    import gymnasium as gym
    import numpy as np
    from PIL import Image, ImageDraw

    env = gym.make('CartPole-v1', render_mode='rgb_array')
    rows, frames, probe_observations, probe_actions = [], [], [], []
    try:
        for episode, seed in enumerate(seeds):
            obs, _ = env.reset(seed=seed)
            total = 0.0
            for step in range(500):
                if episode == 0 and step % 2 == 0:
                    frame = Image.fromarray(env.render()).resize((450, 300))
                    ImageDraw.Draw(frame).text((8, 8), f'{label} | seed={seed} | step={step}', fill='black')
                    frames.append(frame)
                action, _ = model.predict(obs, deterministic=True)
                if episode == 0:
                    probe_observations.append(obs.copy())
                    probe_actions.append(int(action))
                obs, reward, terminated, truncated, _ = env.step(int(action))
                total += float(reward)
                if terminated or truncated:
                    break
            rows.append(dict(seed=seed, reward=total, steps=step + 1,
                             terminated=bool(terminated), truncated=bool(truncated)))
            if episode == 0:
                frame = Image.fromarray(env.render()).resize((450, 300))
                ImageDraw.Draw(frame).text((8, 8), f'{label} | END | return={total:g}', fill='black')
                frames.append(frame)
        frames[0].save(gif_path, save_all=True, append_images=frames[1:],
                       duration=40, loop=0)
    finally:
        env.close()
    return rows, np.asarray(probe_observations), np.asarray(probe_actions)


def plot_results(out, before, after):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    with (out / 'monitor.csv').open() as stream:
        next(stream)  # SB3 Monitor 的 JSON 注释行。
        episodes = list(csv.DictReader(stream))
    rewards = np.array([float(row['r']) for row in episodes])
    steps = np.cumsum([int(row['l']) for row in episodes])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(steps, rewards, alpha=.45, label='Training episodes')
    window = min(10, len(rewards))
    if window:
        axes[0].plot(steps[window - 1:], np.convolve(rewards, np.ones(window) / window, 'valid'),
                     label=f'{window}-episode mean')
    axes[0].set(xlabel='Training timesteps', ylabel='Episode return', title='PPO / CartPole-v1 / CPU')
    axes[0].legend()
    x = np.arange(len(before))
    axes[1].bar(x - .2, [r['reward'] for r in before], width=.4, label='Untrained policy')
    axes[1].bar(x + .2, [r['reward'] for r in after], width=.4, label='Trained policy (reloaded)')
    axes[1].set(xticks=x, xticklabels=[r['seed'] for r in before], xlabel='Same evaluation seeds',
                ylabel='Episode return', title='Deterministic evaluation (10 episodes)')
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / 'learning_and_evaluation.png', dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--timesteps', type=int, default=20000, help='上限；向下取整为 512 步 rollout 的倍数')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--replay', type=Path, help='只加载指定模型、评估一局并输出 replay.gif；不训练')
    args = parser.parse_args()
    if not 512 <= args.timesteps <= 20000:
        parser.error('--timesteps 必须在 [512, 20000] 内')
    out = args.out or ROOT / 'generated/experiments/rl0_cartpole' / datetime.now().strftime('%Y%m%d_%H%M%S')
    out.mkdir(parents=True, exist_ok=False)  # 不覆盖历史结果，也不隐式恢复/追加训练。
    os.environ.setdefault('MPLCONFIGDIR', str(out.resolve() / 'matplotlib_cache'))
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.logger import configure
    from stable_baselines3.common.monitor import Monitor

    torch.set_num_threads(1)
    if args.replay:
        model = PPO.load(args.replay, device='cpu')
        rows, _, _ = evaluate(model, [args.seed], out / 'replay.gif', 'Replay')
        write_json(out / 'evaluation.json', rows)
        print(f'REPLAY COMPLETE {out}', flush=True)
        return

    n_steps = 512
    budget = args.timesteps // n_steps * n_steps
    seeds = list(range(1000, 1010))
    params = dict(policy='MlpPolicy', device='cpu', seed=args.seed, n_steps=n_steps,
                  batch_size=64, n_epochs=10, learning_rate=3e-4, gamma=.99,
                  gae_lambda=.95, clip_range=.2, ent_coef=0.0, vf_coef=.5, max_grad_norm=.5,
                  policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64])))
    write_json(out / 'parameters.json', dict(
        requested_budget=args.timesteps, effective_budget=budget, ppo=params,
        environment='CartPole-v1', n_envs=1, torch_num_threads=1,
        evaluation_seeds=seeds, deterministic_evaluation=True,
        versions={p: importlib.metadata.version(p) for p in
                  ('stable-baselines3', 'gymnasium', 'torch', 'numpy', 'pygame', 'Pillow')},
        scope='算法学习诊断；单种子，非论文统计结果；训练前为同一随机初始化策略，非随机动作基线'))
    env = Monitor(gym.make('CartPole-v1'), str(out / 'monitor.csv'))
    started = time.monotonic()
    try:
        model = PPO(env=env, verbose=0, **params)
        model.set_logger(configure(str(out), ['csv']))
        model.save(out / 'before.zip')
        before, _, _ = evaluate(model, seeds, out / 'before.gif', 'Before training')
        write_json(out / 'evaluation_before.json', before)
        print(f'TRAIN START CPU seed={args.seed} timesteps={budget} (cap={args.timesteps})', flush=True)
        model.learn(total_timesteps=budget)
        assert model.num_timesteps == budget <= 20000
        model.save(out / 'after.zip')
        print(f'TRAIN COMPLETE actual_timesteps={model.num_timesteps}', flush=True)
        loaded = PPO.load(out / 'after.zip', device='cpu')
        after, observations, actions = evaluate(loaded, seeds, out / 'after.gif', 'After training')
        original_actions, _ = model.predict(observations, deterministic=True)
        np.testing.assert_array_equal(original_actions, actions)
        write_json(out / 'evaluation_after.json', after)
        plot_results(out, before, after)
        summary = dict(
            status='PASS', scope='train/save/load/inference and visualization; no reward threshold',
            actual_timesteps=model.num_timesteps, training_runs=1, isaac_startups=0,
            before_mean=float(np.mean([r['reward'] for r in before])),
            after_mean=float(np.mean([r['reward'] for r in after])),
            before_std=float(np.std([r['reward'] for r in before])),
            after_std=float(np.std([r['reward'] for r in after])),
            reload_actions_equal=True, reload_comparison_states=len(observations),
            elapsed_seconds=time.monotonic() - started)
        write_json(out / 'summary.json', summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
        print(f'OUTPUT {out.resolve()}', flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()

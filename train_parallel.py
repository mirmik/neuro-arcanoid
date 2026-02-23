#!/usr/bin/env python3
"""
Параллельное обучение DQN: N копий арканоида в отдельных процессах.

Запуск:
    python3 train_parallel.py                # 8 воркеров по умолчанию
    python3 train_parallel.py --num-envs 4   # указать количество
"""

import os
import time
import argparse

from parallel.vec_env import SubprocVecEnv
from agent.dqn import DQNAgent

# ─── гиперпараметры ───
NUM_ENVS = 8
TOTAL_STEPS = 10_000_000
TRAIN_EVERY = 4
LOG_EVERY = 10_000
SAVE_EVERY = 100_000
CHECKPOINT_DIR = "checkpoints"


def train(num_envs: int = NUM_ENVS):
    # ВАЖНО: создаём среды ДО агента, чтобы fork произошёл до инициализации CUDA
    vec_env = SubprocVecEnv(num_envs=num_envs)

    agent = DQNAgent(
        obs_size=vec_env.obs_size,
        action_size=vec_env.action_size,
        lr=1e-3,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=200_000,
        batch_size=1024,
        tau=0.005,
        buffer_size=500_000,
        hidden=256,
        dropout=0.02,
        n_step=3,
    )

    # LR schedule: 1e-3 → 1e-4 (линейный decay за ~2.5M env шагов)
    num_trains_per_iter = max(1, num_envs // TRAIN_EVERY)
    lr_decay_env_steps = 2_500_000
    lr_decay_train_steps = (lr_decay_env_steps // num_envs) * num_trains_per_iter
    agent.setup_lr_schedule(lr_decay_train_steps, min_lr=1e-4)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"Device: {agent.device}")
    print(f"Parallel envs: {num_envs}")
    print(f"Obs size: {vec_env.obs_size}, Actions: {vec_env.action_size}")
    print(f"Training for {TOTAL_STEPS:,} total steps...")
    print("=" * 60)

    # трекинг эпизодов по каждой среде отдельно
    ep_reward = [0.0] * num_envs
    ep_steps = [0] * num_envs

    finished_rewards = []
    finished_scores = []
    finished_steps = []
    best_score = 0

    obs = vec_env.reset()
    total_steps = 0
    t_start = time.time()
    last_log_step = 0
    last_save_step = 0

    try:
        while total_steps < TOTAL_STEPS:
            # 1. выбираем действия для всех сред за один forward pass
            actions = agent.select_actions_batch(obs, training=True)

            # 2. шагаем все среды параллельно
            next_obs, rewards, dones, infos = vec_env.step(actions)

            # 3. сохраняем переходы, отслеживаем эпизоды
            for i in range(num_envs):
                if dones[i]:
                    agent.store(obs[i], actions[i], rewards[i], infos[i]["terminal_obs"], True, env_id=i)
                else:
                    agent.store(obs[i], actions[i], rewards[i], next_obs[i], False, env_id=i)

                ep_reward[i] += rewards[i]
                ep_steps[i] += 1

                if dones[i]:
                    finished_rewards.append(ep_reward[i])
                    finished_scores.append(infos[i]["episode_score"])
                    finished_steps.append(ep_steps[i])

                    if infos[i]["episode_score"] > best_score:
                        best_score = infos[i]["episode_score"]
                        agent.save(os.path.join(CHECKPOINT_DIR, "best.pt"))

                    ep_reward[i] = 0.0
                    ep_steps[i] = 0

            obs = next_obs
            total_steps += num_envs

            # 4. обучаем на GPU (сохраняем соотношение ~1:4)
            num_trains = max(1, num_envs // TRAIN_EVERY)
            for _ in range(num_trains):
                agent.train_step()

            # 5. логирование
            if total_steps - last_log_step >= LOG_EVERY:
                last_log_step = total_steps
                if finished_rewards:
                    n = min(100, len(finished_rewards))
                    recent_r = finished_rewards[-n:]
                    recent_s = finished_scores[-n:]
                    recent_st = finished_steps[-n:]
                    elapsed = time.time() - t_start
                    sps = total_steps / elapsed
                    print(
                        f"Steps {total_steps:>9,} | "
                        f"Ep {len(finished_rewards):>5} | "
                        f"Reward {sum(recent_r)/n:7.1f} | "
                        f"Score {sum(recent_s)/n:5.0f} | "
                        f"EpLen {sum(recent_st)/n:5.0f} | "
                        f"Eps {agent.epsilon:.3f} | "
                        f"LR {agent.lr:.1e} | "
                        f"Best {best_score:5d} | "
                        f"SPS {sps:,.0f}"
                    )

            # 6. периодическое сохранение
            if total_steps - last_save_step >= SAVE_EVERY:
                last_save_step = total_steps
                agent.save(os.path.join(CHECKPOINT_DIR, f"step_{total_steps}.pt"))

    finally:
        vec_env.close()

    agent.save(os.path.join(CHECKPOINT_DIR, "final.pt"))
    elapsed = time.time() - t_start
    print("=" * 60)
    print(f"Done! {total_steps:,} steps in {elapsed:.0f}s ({total_steps/elapsed:,.0f} steps/s)")
    print(f"Episodes: {len(finished_rewards)}, best score: {best_score}")
    print(f"Models saved in {CHECKPOINT_DIR}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-envs", type=int, default=NUM_ENVS)
    args = parser.parse_args()
    train(num_envs=args.num_envs)

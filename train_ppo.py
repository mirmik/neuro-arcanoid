#!/usr/bin/env python3
"""
Параллельное обучение PPO: N копий арканоида в отдельных процессах.

Запуск:
    python3 train_ppo.py                # 8 воркеров по умолчанию
    python3 train_ppo.py --num-envs 4   # указать количество
"""

import os
import time
import argparse

from parallel.vec_env import SubprocVecEnv
from agent.ppo import PPOAgent

# ─── гиперпараметры ───
NUM_ENVS = 8
NUM_STEPS = 1024
TOTAL_STEPS = 10_000_000
LOG_EVERY = 10        # каждые N обновлений
SAVE_EVERY = 50       # каждые N обновлений
CHECKPOINT_DIR = "checkpoints_ppo"


def train(num_envs: int = NUM_ENVS):
    # ВАЖНО: создаём среды ДО агента (fork до CUDA)
    vec_env = SubprocVecEnv(num_envs=num_envs)

    agent = PPOAgent(
        obs_size=vec_env.obs_size,
        action_size=vec_env.action_size,
        hidden=512,
        lr=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        epochs=8,
        num_minibatches=8,
        vf_coef=0.5,
        ent_coef=0.01,
        max_grad_norm=0.5,
        num_steps=NUM_STEPS,
        num_envs=num_envs,
    )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    steps_per_update = NUM_STEPS * num_envs
    print(f"Device: {agent.device}")
    print(f"Parallel envs: {num_envs}")
    print(f"Obs size: {vec_env.obs_size}, Actions: {vec_env.action_size}")
    print(f"Rollout: {NUM_STEPS} steps × {num_envs} envs = {steps_per_update} transitions")
    print(f"Training for {TOTAL_STEPS:,} total steps...")
    print("=" * 60)

    ep_reward = [0.0] * num_envs
    finished_rewards = []
    finished_scores = []
    best_score = 0

    obs = vec_env.reset()
    total_steps = 0
    num_updates = 0
    t_start = time.time()

    try:
        while total_steps < TOTAL_STEPS:
            # === Фаза сбора роллаута ===
            for _ in range(NUM_STEPS):
                actions, log_probs, values = agent.select_actions_batch(obs, training=True)
                next_obs, rewards, dones, infos = vec_env.step(actions.tolist())

                agent.buffer.store(obs, actions, log_probs, rewards, dones, values)

                for i in range(num_envs):
                    ep_reward[i] += rewards[i]
                    if dones[i]:
                        finished_rewards.append(ep_reward[i])
                        finished_scores.append(infos[i]["episode_score"])
                        if infos[i]["episode_score"] > best_score:
                            best_score = infos[i]["episode_score"]
                            agent.save(os.path.join(CHECKPOINT_DIR, "best.pt"))
                        ep_reward[i] = 0.0

                obs = next_obs

            # === Фаза обучения ===
            last_value = agent.compute_last_value(obs)
            agent.buffer.compute_gae(last_value, agent.gamma, agent.gae_lambda)
            metrics = agent.train_step()

            total_steps += steps_per_update
            num_updates += 1

            # === Логирование ===
            if num_updates % LOG_EVERY == 0 and finished_rewards:
                n = min(100, len(finished_rewards))
                recent_r = finished_rewards[-n:]
                recent_s = finished_scores[-n:]
                elapsed = time.time() - t_start
                sps = total_steps / elapsed
                print(
                    f"Steps {total_steps:>9,} | "
                    f"Upd {num_updates:>5} | "
                    f"Ep {len(finished_rewards):>5} | "
                    f"Reward {sum(recent_r)/n:7.1f} | "
                    f"Score {sum(recent_s)/n:5.0f} | "
                    f"Best {best_score:5d} | "
                    f"PL {metrics['policy_loss']:6.3f} | "
                    f"VL {metrics['value_loss']:6.3f} | "
                    f"Ent {metrics['entropy']:.3f} | "
                    f"Clip {metrics['clip_frac']:.2f} | "
                    f"SPS {sps:,.0f}"
                )

            # === Сохранение ===
            if num_updates % SAVE_EVERY == 0:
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

#!/usr/bin/env python3
"""
Скрипт обучения DQN-агента играть в арканоид.

Запуск:
    python3 train.py

Чекпоинты сохраняются в checkpoints/.
Лог обучения выводится в консоль.
"""

import os
import time

from game.engine import ArkanoidEngine, Action
from agent.dqn import DQNAgent


# ─── гиперпараметры ───
NUM_EPISODES = 2000       # сколько эпизодов (игр) обучать
MAX_STEPS = 10000          # максимум шагов в одном эпизоде
LOG_EVERY = 50            # выводить статистику каждые N эпизодов
SAVE_EVERY = 200          # сохранять чекпоинт каждые N эпизодов
TRAIN_EVERY = 4           # обучать каждые N шагов (как в оригинальном DQN)
CHECKPOINT_DIR = "checkpoints"


def train():
    engine = ArkanoidEngine()

    agent = DQNAgent(
        obs_size=engine.obs_size,
        action_size=engine.action_size,
        lr=5e-4,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=200_000,
        batch_size=256,
        tau=0.005,
        buffer_size=500_000,
        hidden=128,
    )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    print(f"Device: {agent.device}")
    print(f"Obs size: {engine.obs_size}, Actions: {engine.action_size}")
    print(f"Training for {NUM_EPISODES} episodes...")
    print("=" * 60)

    best_score = 0
    # аккумуляторы для статистики
    episode_rewards = []
    episode_scores = []
    episode_steps = []

    t_start = time.time()

    for episode in range(1, NUM_EPISODES + 1):
        engine.reset()
        state = engine.get_obs()
        total_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            # выбираем действие
            action_idx = agent.select_action(state, training=True)
            action = Action(action_idx)

            # делаем шаг в среде
            _, reward, done, info = engine.step(action)
            next_state = engine.get_obs()

            # сохраняем переход
            agent.store(state, action_idx, reward, next_state, done)

            # обучаем на батче каждые N шагов
            if step % TRAIN_EVERY == 0:
                agent.train_step()

            state = next_state
            total_reward += reward

            if done:
                break

        episode_rewards.append(total_reward)
        episode_scores.append(engine.score)
        episode_steps.append(step)

        # лучший результат — сохраняем
        if engine.score > best_score:
            best_score = engine.score
            agent.save(os.path.join(CHECKPOINT_DIR, "best.pt"))

        # периодический лог
        if episode % LOG_EVERY == 0:
            recent_r = episode_rewards[-LOG_EVERY:]
            recent_s = episode_scores[-LOG_EVERY:]
            recent_st = episode_steps[-LOG_EVERY:]
            avg_r = sum(recent_r) / len(recent_r)
            avg_s = sum(recent_s) / len(recent_s)
            avg_st = sum(recent_st) / len(recent_st)
            elapsed = time.time() - t_start
            print(
                f"Ep {episode:5d} | "
                f"Reward {avg_r:7.1f} | "
                f"Score {avg_s:5.0f} | "
                f"Steps {avg_st:5.0f} | "
                f"Eps {agent.epsilon:.3f} | "
                f"Best {best_score:4d} | "
                f"Buffer {len(agent.buffer):6d} | "
                f"Time {elapsed:5.0f}s"
            )

        # периодическое сохранение
        if episode % SAVE_EVERY == 0:
            agent.save(os.path.join(CHECKPOINT_DIR, f"ep_{episode}.pt"))

    # финальное сохранение
    agent.save(os.path.join(CHECKPOINT_DIR, "final.pt"))
    elapsed = time.time() - t_start
    print("=" * 60)
    print(f"Done! {NUM_EPISODES} episodes in {elapsed:.0f}s")
    print(f"Best score: {best_score}")
    print(f"Models saved in {CHECKPOINT_DIR}/")


if __name__ == "__main__":
    train()

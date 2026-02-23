#!/usr/bin/env python3
"""
Просмотр игры обученного агента.

Запуск:
    python3 watch.py                        # загрузит последний чекпоинт
    python3 watch.py checkpoints/ep_1000.pt # конкретный чекпоинт

Управление:
    ESC — выход
    SPACE — перезапуск эпизода
"""

import sys
import os
import glob
import pygame
import torch

from game.engine import ArkanoidEngine, Action
from game.renderer import Renderer
from agent.dqn import DQNAgent
from agent.ppo import PPOAgent


def _load_agent(path: str):
    """Загрузить агента, автоматически определив тип (DQN или PPO)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    agent_type = checkpoint.get("agent_type", "dqn")
    if agent_type == "ppo":
        return PPOAgent.from_checkpoint(path)
    return DQNAgent.from_checkpoint(path)


def _latest_checkpoint(directory="checkpoints"):
    """Найти самый свежий .pt файл в директории."""
    files = glob.glob(os.path.join(directory, "*.pt"))
    if not files:
        print(f"No checkpoints found in {directory}/")
        sys.exit(1)
    return max(files, key=os.path.getmtime)


def main():
    checkpoint = sys.argv[1] if len(sys.argv) > 1 else _latest_checkpoint()

    engine = ArkanoidEngine()
    agent = _load_agent(checkpoint)
    print(f"Loaded: {checkpoint} ({type(agent).__name__})")

    renderer = Renderer(engine)
    engine.reset()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    checkpoint = sys.argv[1] if len(sys.argv) > 1 else _latest_checkpoint()
                    agent = _load_agent(checkpoint)
                    print(f"Loaded: {checkpoint} ({type(agent).__name__})")
                    engine.reset()

        if not engine.done:
            obs = engine.get_obs()
            action_idx = agent.select_action(obs, training=False)
            engine.step(Action(action_idx))

        renderer.draw()

        if engine.done:
            _draw_overlay(renderer)

        renderer.tick(60)

    renderer.close()


def _draw_overlay(renderer: Renderer):
    eng = renderer.engine
    screen = renderer.screen
    font_big = pygame.font.SysFont("monospace", 36, bold=True)
    font_small = pygame.font.SysFont("monospace", 18)

    if eng.lives <= 0:
        text = font_big.render(f"GAME OVER  Score: {eng.score}", True, (231, 76, 60))
    else:
        text = font_big.render(f"WIN!  Score: {eng.score}", True, (46, 204, 113))

    hint = font_small.render("SPACE restart | ESC quit", True, (200, 200, 200))
    screen.blit(text, (eng.width // 2 - text.get_width() // 2, eng.height // 2 - 30))
    screen.blit(hint, (eng.width // 2 - hint.get_width() // 2, eng.height // 2 + 20))
    pygame.display.flip()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Человеческий режим игры в арканоид.

Управление:
    ← / → или A / D — движение платформы
    SPACE — перезапуск после Game Over
    ESC — выход
"""

import pygame
import sys

from game.engine import ArkanoidEngine, Action
from game.renderer import Renderer


def main():
    engine = ArkanoidEngine()
    renderer = Renderer(engine)

    running = True
    while running:
        # обработка событий
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE and engine.done:
                    engine.reset()

        if not engine.done:
            # определяем действие по зажатым клавишам
            keys = pygame.key.get_pressed()
            action = Action.STAY
            if keys[pygame.K_LEFT] or keys[pygame.K_a]:
                action = Action.LEFT
            elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
                action = Action.RIGHT

            engine.step(action)

        renderer.draw()

        if engine.done:
            _draw_game_over(renderer)

        renderer.tick(60)

    renderer.close()


def _draw_game_over(renderer: Renderer):
    """Показать экран Game Over / Victory."""
    eng = renderer.engine
    screen = renderer.screen
    font_big = pygame.font.SysFont("monospace", 36, bold=True)
    font_small = pygame.font.SysFont("monospace", 18)

    if eng.lives <= 0:
        text = font_big.render("GAME OVER", True, (231, 76, 60))
    else:
        text = font_big.render("YOU WIN!", True, (46, 204, 113))

    restart = font_small.render("SPACE to restart | ESC to quit", True, (200, 200, 200))

    screen.blit(text, (eng.width // 2 - text.get_width() // 2, eng.height // 2 - 30))
    screen.blit(restart, (eng.width // 2 - restart.get_width() // 2, eng.height // 2 + 20))
    pygame.display.flip()


if __name__ == "__main__":
    main()

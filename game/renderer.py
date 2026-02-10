"""
Pygame-рендерер для арканоида.
Получает движок, рисует текущее состояние.
"""

import pygame

from .engine import ArkanoidEngine


# цвета
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
GRAY = (100, 100, 100)

# цвета кирпичей по рядам
BRICK_COLORS = [
    (231, 76, 60),   # красный
    (230, 126, 34),  # оранжевый
    (241, 196, 15),  # жёлтый
    (46, 204, 113),  # зелёный
    (52, 152, 219),  # синий
    (155, 89, 182),  # фиолетовый
    (149, 165, 166), # серый
    (236, 240, 241), # светло-серый
]

PADDLE_COLOR = (236, 240, 241)
BALL_COLOR = (255, 255, 255)


class Renderer:
    def __init__(self, engine: ArkanoidEngine):
        self.engine = engine
        pygame.init()
        self.screen = pygame.display.set_mode((engine.width, engine.height))
        pygame.display.set_caption("Arkanoid")
        self.font = pygame.font.SysFont("monospace", 18)
        self.clock = pygame.time.Clock()

    def draw(self):
        """Отрисовка текущего кадра."""
        self.screen.fill(BLACK)
        self._draw_bricks()
        self._draw_paddle()
        self._draw_ball()
        self._draw_hud()
        pygame.display.flip()

    def tick(self, fps: int = 60):
        """Ожидание до следующего кадра."""
        self.clock.tick(fps)

    def close(self):
        pygame.quit()

    def _draw_bricks(self):
        eng = self.engine
        for i, brick in enumerate(eng.bricks):
            if not brick.alive:
                continue
            row = i // eng.brick_cols
            color = BRICK_COLORS[row % len(BRICK_COLORS)]
            rect = pygame.Rect(brick.x, brick.y, brick.width, brick.height)
            pygame.draw.rect(self.screen, color, rect)
            pygame.draw.rect(self.screen, BLACK, rect, 1)

    def _draw_paddle(self):
        p = self.engine.paddle
        rect = pygame.Rect(p.x, p.y, p.width, p.height)
        pygame.draw.rect(self.screen, PADDLE_COLOR, rect, border_radius=4)

    def _draw_ball(self):
        b = self.engine.ball
        pygame.draw.circle(self.screen, BALL_COLOR, (int(b.x), int(b.y)), int(b.radius))

    def _draw_hud(self):
        eng = self.engine
        score_text = self.font.render(f"Score: {eng.score}", True, WHITE)
        lives_text = self.font.render(f"Lives: {eng.lives}", True, WHITE)
        self.screen.blit(score_text, (10, 10))
        self.screen.blit(lives_text, (eng.width - 100, 10))

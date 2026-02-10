"""
Arkanoid game engine — чистая логика без рендеринга.

Используется и для человеческой игры, и для обучения RL-агента.
"""

from enum import IntEnum
from dataclasses import dataclass, field
import math
import random


# ─── награды / штрафы ───
REWARD_TRACKING = 0.3       # за каждый шаг, когда платформа под мячом (макс)
REWARD_PADDLE_HIT = 1.0     # за отбитие мяча
REWARD_BRICK = 10.0         # за разбитый кирпич
REWARD_LEVEL_CLEAR = 50.0   # за прохождение уровня
PENALTY_BALL_LOST = -10.0   # за потерю мяча
PENALTY_WASTED_BOUNCE = -5.0  # отбил мяч, но ни одного кирпича не сбил


class Action(IntEnum):
    STAY = 0
    LEFT = 1
    RIGHT = 2


@dataclass
class Ball:
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 4.0


@dataclass
class Paddle:
    x: float
    y: float
    width: float = 80.0
    height: float = 12.0
    speed: float = 6.0


@dataclass
class Brick:
    x: float
    y: float
    width: float
    height: float
    alive: bool = True
    hits: int = 1  # сколько ударов нужно для разрушения


class ArkanoidEngine:
    """
    Headless Arkanoid engine.

    Координатная система: (0,0) — верхний левый угол.
    Ширина/высота задаются при создании.

    API для агента:
        state = engine.reset()
        state, reward, done, info = engine.step(action)
        obs = engine.get_obs()  # вектор наблюдений для нейросети
    """

    def __init__(
        self,
        width: int = 600,
        height: int = 400,
        brick_rows: int = 5,
        brick_cols: int = 10,
        ball_speed: float = 5.0,
        lives: int = 3,
    ):
        self.width = width
        self.height = height
        self.brick_rows = brick_rows
        self.brick_cols = brick_cols
        self.ball_speed = ball_speed
        self.max_lives = lives

        # вычисляемые размеры кирпичей
        self.brick_padding = 2
        self.brick_top_offset = 40
        self.brick_width = (width - self.brick_padding * (brick_cols + 1)) / brick_cols
        self.brick_height = 16

        self.reset()

    def reset(self) -> dict:
        """Сброс игры в начальное состояние. Возвращает state dict."""
        self.lives = self.max_lives
        self.score = 0
        self.done = False
        self.bricks_since_paddle = 0  # кирпичей сбито с последнего отбития
        self._init_bricks()
        self._init_paddle()
        self._launch_ball()
        return self._get_state()

    def step(self, action: Action) -> tuple[dict, float, bool, dict]:
        """
        Один шаг игры.

        Returns:
            state: dict с текущим состоянием
            reward: награда за шаг
            done: True если игра окончена
            info: доп. информация
        """
        if self.done:
            return self._get_state(), 0.0, True, {"reason": "already_done"}

        reward = 0.0

        # двигаем платформу
        self._move_paddle(action)

        # двигаем мяч
        reward += self._move_ball()

        # маленькая награда за отслеживание мяча платформой
        paddle_center = self.paddle.x + self.paddle.width / 2
        distance = abs(self.ball.x - paddle_center) / self.width  # 0..1
        reward += REWARD_TRACKING * (1.0 - distance)

        # все кирпичи разбиты — перезапуск уровня
        if self._all_bricks_destroyed():
            reward += REWARD_LEVEL_CLEAR
            self._init_bricks()

        return self._get_state(), reward, self.done, {}

    def get_obs(self) -> list[float]:
        """
        Вектор наблюдений для нейросети.
        Нормализован в [0, 1] где возможно.
        """
        brick_states = [1.0 if b.alive else 0.0 for b in self.bricks]
        return [
            self.paddle.x / self.width,
            self.ball.x / self.width,
            self.ball.y / self.height,
            self.ball.vx / self.ball_speed,
            self.ball.vy / self.ball_speed,
        ] + brick_states

    @property
    def obs_size(self) -> int:
        """Размер вектора наблюдений."""
        return 5 + self.brick_rows * self.brick_cols

    @property
    def action_size(self) -> int:
        """Количество возможных действий."""
        return 3

    # ------ внутренние методы ------

    def _init_bricks(self):
        self.bricks: list[Brick] = []
        for row in range(self.brick_rows):
            for col in range(self.brick_cols):
                x = self.brick_padding + col * (self.brick_width + self.brick_padding)
                y = self.brick_top_offset + row * (self.brick_height + self.brick_padding)
                self.bricks.append(
                    Brick(x=x, y=y, width=self.brick_width, height=self.brick_height)
                )

    def _init_paddle(self):
        self.paddle = Paddle(
            x=(self.width - 80) / 2,
            y=self.height - 30,
        )

    def _launch_ball(self):
        """Запуск мяча с платформы под случайным углом вверх."""
        angle = random.uniform(math.radians(220), math.radians(320))
        self.ball = Ball(
            x=self.paddle.x + self.paddle.width / 2,
            y=self.paddle.y - 6,
            vx=self.ball_speed * math.cos(angle),
            vy=self.ball_speed * math.sin(angle),
        )

    def _move_paddle(self, action: Action):
        if action == Action.LEFT:
            self.paddle.x -= self.paddle.speed
        elif action == Action.RIGHT:
            self.paddle.x += self.paddle.speed

        # ограничение по стенкам
        self.paddle.x = max(0, min(self.width - self.paddle.width, self.paddle.x))

    def _move_ball(self) -> float:
        """Двигает мяч, обрабатывает столкновения. Возвращает reward."""
        reward = 0.0
        ball = self.ball

        ball.x += ball.vx
        ball.y += ball.vy

        # отскок от стенок
        if ball.x - ball.radius <= 0:
            ball.x = ball.radius
            ball.vx = abs(ball.vx)
        elif ball.x + ball.radius >= self.width:
            ball.x = self.width - ball.radius
            ball.vx = -abs(ball.vx)

        # отскок от потолка
        if ball.y - ball.radius <= 0:
            ball.y = ball.radius
            ball.vy = abs(ball.vy)

        # мяч упал ниже платформы
        if ball.y + ball.radius >= self.height:
            self.lives -= 1
            reward += PENALTY_BALL_LOST
            if self.lives <= 0:
                self.done = True
                return reward
            self._launch_ball()
            return reward

        # столкновение с платформой
        if self._ball_hits_paddle():
            # угол отскока зависит от точки попадания
            hit_pos = (ball.x - self.paddle.x) / self.paddle.width  # 0..1
            angle = math.radians(220 + hit_pos * 100)  # от 220° до 320°
            speed = math.sqrt(ball.vx**2 + ball.vy**2)
            ball.vx = speed * math.cos(angle)
            ball.vy = speed * math.sin(angle)
            ball.y = self.paddle.y - ball.radius
            reward += REWARD_PADDLE_HIT
            if self.bricks_since_paddle == 0:
                reward += PENALTY_WASTED_BOUNCE
            self.bricks_since_paddle = 0

        # столкновение с кирпичами
        for brick in self.bricks:
            if not brick.alive:
                continue
            if self._ball_hits_brick(brick):
                brick.hits -= 1
                if brick.hits <= 0:
                    brick.alive = False
                    self.score += 10
                    reward += REWARD_BRICK
                    self.bricks_since_paddle += 1
                self._reflect_ball_off_brick(brick)
                break  # один кирпич за тик

        return reward

    def _ball_hits_paddle(self) -> bool:
        b = self.ball
        p = self.paddle
        return (
            b.y + b.radius >= p.y
            and b.y - b.radius <= p.y + p.height
            and b.x + b.radius >= p.x
            and b.x - b.radius <= p.x + p.width
            and b.vy > 0  # мяч летит вниз
        )

    def _ball_hits_brick(self, brick: Brick) -> bool:
        b = self.ball
        closest_x = max(brick.x, min(b.x, brick.x + brick.width))
        closest_y = max(brick.y, min(b.y, brick.y + brick.height))
        dx = b.x - closest_x
        dy = b.y - closest_y
        return (dx * dx + dy * dy) <= (b.radius * b.radius)

    def _reflect_ball_off_brick(self, brick: Brick):
        b = self.ball
        # определяем с какой стороны столкнулись
        cx = b.x - (brick.x + brick.width / 2)
        cy = b.y - (brick.y + brick.height / 2)

        if abs(cx / brick.width) > abs(cy / brick.height):
            b.vx = -b.vx
        else:
            b.vy = -b.vy

    def _all_bricks_destroyed(self) -> bool:
        return all(not b.alive for b in self.bricks)

    def _get_state(self) -> dict:
        return {
            "ball_x": self.ball.x,
            "ball_y": self.ball.y,
            "ball_vx": self.ball.vx,
            "ball_vy": self.ball.vy,
            "paddle_x": self.paddle.x,
            "bricks": [(b.x, b.y, b.alive) for b in self.bricks],
            "score": self.score,
            "lives": self.lives,
            "done": self.done,
        }

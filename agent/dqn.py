"""
DQN (Deep Q-Network) агент на чистом PyTorch.

Компоненты:
  1. Q-сеть (MLP) — предсказывает Q(s, a) для каждого действия
  2. Target-сеть — стабилизирует обучение (обновляется медленно)
  3. Prioritized Replay Buffer — чаще достаёт переходы с большой TD-ошибкой
  4. N-step Returns — смотрим на N шагов вперёд для быстрого распространения наград
  5. Epsilon-greedy — баланс между исследованием и эксплуатацией
"""

import random
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """
    Dueling DQN: общий backbone → две головы:
      - V(s)    — ценность состояния (1 число)
      - A(s, a) — преимущество каждого действия (action_size чисел)
      - Q(s, a) = V(s) + A(s, a) - mean(A)
    """

    def __init__(self, obs_size: int, action_size: int, hidden: int, dropout: float):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.value_head = nn.Linear(hidden, 1)
        self.advantage_head = nn.Linear(hidden, action_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        value = self.value_head(features)             # (batch, 1)
        advantage = self.advantage_head(features)     # (batch, action_size)
        # Q = V + (A - mean(A)) — вычитание среднего для однозначности
        return value + advantage - advantage.mean(dim=1, keepdim=True)


@dataclass
class Transition:
    """Один переход (s, a, r, s', done)."""
    state: list[float]
    action: int
    reward: float
    next_state: list[float]
    done: bool


class SumTree:
    """
    Бинарное дерево сумм для O(log N) сэмплирования
    пропорционально приоритетам.

    Листья хранят приоритеты, каждый родитель = сумма детей.
    Корень (tree[1]) = общая сумма всех приоритетов.
    """

    def __init__(self, capacity: int):
        # округляем до степени 2 — все пути одной глубины,
        # векторизованный обход работает корректно
        self.capacity = 1
        while self.capacity < capacity:
            self.capacity <<= 1
        self.tree = np.zeros(2 * self.capacity, dtype=np.float64)

    @property
    def total(self) -> float:
        return self.tree[1]

    def update(self, idx: int, priority: float):
        pos = idx + self.capacity
        delta = priority - self.tree[pos]
        self.tree[pos] = priority
        while pos > 1:
            pos >>= 1
            self.tree[pos] += delta

    def update_batch(self, indices: np.ndarray, priorities: np.ndarray):
        """Батчевое обновление приоритетов (без Python-цикла)."""
        positions = indices.astype(np.int64) + self.capacity
        self.tree[positions] = priorities
        # поднимаемся вверх, пересчитывая родителей из детей
        positions = np.unique(positions >> 1)
        while len(positions) > 0 and positions[0] >= 1:
            self.tree[positions] = self.tree[2 * positions] + self.tree[2 * positions + 1]
            positions = np.unique(positions >> 1)
            positions = positions[positions >= 1]

    def sample_batch(self, values: np.ndarray) -> np.ndarray:
        """Векторизованное сэмплирование N листьев одновременно."""
        pos = np.ones(len(values), dtype=np.int64)
        while pos.min() < self.capacity:
            left = 2 * pos
            left_sum = self.tree[left]
            go_left = values <= left_sum
            values = np.where(go_left, values, values - left_sum)
            pos = np.where(go_left, left, left + 1)
        return pos - self.capacity


class PrioritizedReplayBuffer:
    """
    Replay Buffer с приоритетами (Prioritized Experience Replay).

    Переходы с большой TD-ошибкой сэмплируются чаще.
    Importance Sampling weights компенсируют смещение.

    alpha — насколько сильно учитывать приоритеты (0 = uniform, 1 = полностью по приоритетам)
    """

    def __init__(self, capacity: int, obs_size: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.pos = 0
        self.size = 0
        self.max_priority = 1.0

        self.tree = SumTree(capacity)

        self.states = np.zeros((capacity, obs_size), dtype=np.float32)
        self.actions = np.zeros(capacity, dtype=np.int64)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, obs_size), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)

    def push(self, state, action: int, reward: float, next_state, done: bool):
        self.states[self.pos] = state
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.next_states[self.pos] = next_state
        self.dones[self.pos] = float(done)

        # новые переходы получают максимальный приоритет
        self.tree.update(self.pos, self.max_priority ** self.alpha)

        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, beta: float = 0.4):
        """
        Сэмплировать батч пропорционально приоритетам.
        beta — сила коррекции IS-весов (0 = без коррекции, 1 = полная коррекция).
        """
        # стратифицированное сэмплирование — всё через numpy, без Python-цикла
        segment = self.tree.total / batch_size
        lows = np.arange(batch_size, dtype=np.float64) * segment
        values = np.random.uniform(lows, lows + segment)

        indices = self.tree.sample_batch(values)
        priorities = self.tree.tree[indices + self.tree.capacity]

        # importance sampling weights
        probs = priorities / self.tree.total
        weights = (self.size * probs) ** (-beta)
        weights /= weights.max()

        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            indices,
            weights.astype(np.float32),
        )

    def update_priorities(self, indices: np.ndarray, td_errors: np.ndarray):
        """Обновить приоритеты по TD-ошибкам (батчевое обновление дерева)."""
        raw_priorities = np.abs(td_errors) + 1e-6
        self.max_priority = max(self.max_priority, raw_priorities.max())
        priorities = raw_priorities ** self.alpha
        self.tree.update_batch(indices, priorities)

    def __len__(self) -> int:
        return self.size


class DQNAgent:
    """
    DQN агент.

    Гиперпараметры:
        lr            — learning rate оптимизатора
        gamma         — коэффициент дисконтирования будущих наград
        epsilon_start — начальный epsilon (вероятность случайного действия)
        epsilon_end   — минимальный epsilon
        epsilon_decay — за сколько шагов epsilon падает от start до end
        batch_size    — размер батча для обучения
        tau           — коэффициент мягкого обновления target-сети
        buffer_size   — размер replay buffer
    """

    def __init__(
        self,
        obs_size: int,
        action_size: int,
        hidden: int,
        dropout: float = 0.0,
        lr: float = 1e-3,
        gamma: float = 0.996,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 5000,
        batch_size: int = 64,
        tau: float = 0.005,
        buffer_size: int = 50_000,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        per_beta_frames: int = 500_000,
        n_step: int = 1,
        device: str = "auto",
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.action_size = action_size
        self.gamma = gamma
        self.batch_size = batch_size
        self.tau = tau
        self.n_step = n_step

        # epsilon-greedy параметры
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        # PER параметры
        self.per_beta_start = per_beta_start
        self.per_beta_frames = per_beta_frames

        # N-step буферы (по одному на каждую среду)
        self._n_step_buffers: dict[int, deque] = {}

        # Q-сеть и её копия (target)
        self.q_net = QNetwork(obs_size, action_size, hidden, dropout).to(self.device)
        self.target_net = QNetwork(obs_size, action_size, hidden, dropout).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.scheduler = None  # настраивается через setup_lr_schedule()
        self.buffer = PrioritizedReplayBuffer(buffer_size, obs_size, alpha=per_alpha)

    def setup_lr_schedule(self, decay_steps: int, min_lr: float = 1e-4):
        """Линейный decay: lr снижается от начального до min_lr за decay_steps."""
        initial_lr = self.optimizer.param_groups[0]["lr"]
        self.scheduler = optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda step: max(
                min_lr / initial_lr,
                1.0 - step / decay_steps * (1.0 - min_lr / initial_lr),
            ),
        )

    @property
    def lr(self) -> float:
        """Текущий learning rate."""
        return self.optimizer.param_groups[0]["lr"]

    @property
    def epsilon(self) -> float:
        """Текущий epsilon — линейный спад от start до end."""
        progress = min(1.0, self.steps_done / self.epsilon_decay)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

    @property
    def beta(self) -> float:
        """Текущий beta для IS-коррекции PER — линейный рост от start до 1.0."""
        progress = min(1.0, self.steps_done / self.per_beta_frames)
        return self.per_beta_start + (1.0 - self.per_beta_start) * progress

    def select_action(self, state: list[float], training: bool = True) -> int:
        """
        Выбрать действие.
        training=True  → epsilon-greedy (исследование)
        training=False → жадный выбор (эксплуатация)
        """
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_size)

        with torch.no_grad():
            state_t = torch.tensor([state], dtype=torch.float32, device=self.device)
            q_values = self.q_net(state_t)
            return q_values.argmax(dim=1).item()

    def select_actions_batch(self, states: np.ndarray, training: bool = True) -> list[int]:
        """
        Выбрать действия для батча состояний (один forward pass).
        states: (N, obs_size) numpy array
        """
        with torch.no_grad():
            states_t = torch.from_numpy(states).to(self.device)
            greedy = self.q_net(states_t).argmax(dim=1).cpu().numpy()

        if not training:
            return greedy.tolist()

        eps = self.epsilon
        return [
            random.randrange(self.action_size) if random.random() < eps else int(a)
            for a in greedy
        ]

    def store(self, state, action: int, reward: float, next_state, done: bool, env_id: int = 0):
        """
        Сохранить переход. При n_step > 1 накапливает N шагов
        и вычисляет N-step return перед записью в буфер.
        """
        if self.n_step <= 1:
            self.buffer.push(state, action, reward, next_state, done)
            return

        buf = self._n_step_buffers.setdefault(env_id, deque())
        buf.append((state, action, reward))

        if done:
            # эпизод закончился — сбрасываем все накопленные переходы
            while buf:
                R = 0.0
                for i, (_, _, r) in enumerate(buf):
                    R += (self.gamma ** i) * r
                s0, a0, _ = buf[0]
                self.buffer.push(s0, a0, R, next_state, True)
                buf.popleft()
        elif len(buf) >= self.n_step:
            # накопили N шагов — записываем самый старый
            R = 0.0
            for i, (_, _, r) in enumerate(buf):
                R += (self.gamma ** i) * r
            s0, a0, _ = buf[0]
            self.buffer.push(s0, a0, R, next_state, False)
            buf.popleft()

    def train_step(self) -> float | None:
        """
        Один шаг обучения на приоритизированном батче.
        Возвращает loss или None если буфер ещё маленький.
        """
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, ns, d, indices, weights = self.buffer.sample(self.batch_size, self.beta)

        states = torch.from_numpy(s).to(self.device)
        actions = torch.from_numpy(a).to(self.device)
        rewards = torch.from_numpy(r).to(self.device)
        next_states = torch.from_numpy(ns).to(self.device)
        dones = torch.from_numpy(d).to(self.device)
        weights_t = torch.from_numpy(weights).to(self.device)

        # Q(s, a) — Q-значение для выбранного действия
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN: q_net выбирает действие, target_net оценивает
        with torch.no_grad():
            best_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, best_actions).squeeze(1)
            target = rewards + (self.gamma ** self.n_step) * next_q * (1 - dones)

        # TD-ошибки для обновления приоритетов
        td_errors = (q_values - target).detach().cpu().numpy()
        self.buffer.update_priorities(indices, td_errors)

        # Weighted Huber loss — IS-веса компенсируют смещение PER
        element_wise_loss = nn.functional.smooth_l1_loss(q_values, target, reduction="none")
        loss = (weights_t * element_wise_loss).mean()

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self._soft_update()

        if self.scheduler is not None:
            self.scheduler.step()

        self.steps_done += 1
        return loss.item()

    def _soft_update(self):
        for tp, sp in zip(self.target_net.parameters(), self.q_net.parameters()):
            tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

    def save(self, path: str):
        torch.save({
            "agent_type": "dqn",
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
            "obs_size": self.q_net.backbone[0].in_features,
            "action_size": self.action_size,
            "hidden": self.q_net.backbone[0].out_features,
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["target_net"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = checkpoint["steps_done"]

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "auto") -> "DQNAgent":
        """Создать агента из чекпоинта (автоматически определяет размеры)."""
        dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else device if device != "auto" else "cpu")
        checkpoint = torch.load(path, map_location=dev, weights_only=True)
        # определяем размеры из метаданных или из весов
        w0 = checkpoint["q_net"]["backbone.0.weight"]  # shape: (hidden, obs_size)
        obs_size = checkpoint.get("obs_size", w0.shape[1])
        action_size = checkpoint.get("action_size", checkpoint["q_net"]["advantage_head.weight"].shape[0])
        hidden = checkpoint.get("hidden", w0.shape[0])
        agent = cls(
            obs_size=obs_size,
            action_size=action_size,
            hidden=hidden,
            device=device,
        )
        agent.q_net.load_state_dict(checkpoint["q_net"])
        agent.target_net.load_state_dict(checkpoint["target_net"])
        agent.steps_done = checkpoint["steps_done"]
        return agent

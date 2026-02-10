"""
DQN (Deep Q-Network) агент на чистом PyTorch.

Компоненты:
  1. Q-сеть (MLP) — предсказывает Q(s, a) для каждого действия
  2. Target-сеть — стабилизирует обучение (обновляется медленно)
  3. Replay Buffer — хранит опыт для обучения на случайных батчах
  4. Epsilon-greedy — баланс между исследованием и эксплуатацией
"""

import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class QNetwork(nn.Module):
    """
    Простая полносвязная сеть.
    Вход: вектор состояния (obs_size)
    Выход: Q-значение для каждого действия (action_size)
    """

    def __init__(self, obs_size: int, action_size: int, hidden: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, action_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@dataclass
class Transition:
    """Один переход (s, a, r, s', done)."""
    state: list[float]
    action: int
    reward: float
    next_state: list[float]
    done: bool


class ReplayBuffer:
    """
    Циклический буфер опыта на numpy-массивах.
    Быстрее чем deque с dataclass-ами: меньше аллокаций,
    batch сразу готов для конвертации в тензоры.
    """

    def __init__(self, capacity: int, obs_size: int):
        self.capacity = capacity
        self.pos = 0
        self.size = 0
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
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx],
        )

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
        dropout: float,
        lr: float = 1e-3,
        gamma: float = 0.996,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: int = 5000,
        batch_size: int = 64,
        tau: float = 0.005,
        buffer_size: int = 50_000,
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

        # epsilon-greedy параметры
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0

        # Q-сеть и её копия (target)
        self.q_net = QNetwork(obs_size, action_size, hidden, dropout).to(self.device)
        self.target_net = QNetwork(obs_size, action_size, hidden, dropout).to(self.device)
        self.target_net.load_state_dict(self.q_net.state_dict())

        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size, obs_size)

    @property
    def epsilon(self) -> float:
        """Текущий epsilon — линейный спад от start до end."""
        progress = min(1.0, self.steps_done / self.epsilon_decay)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * progress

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

    def store(self, state, action: int, reward: float, next_state, done: bool):
        """Сохранить переход в буфер."""
        self.buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        """
        Один шаг обучения на случайном батче.
        Возвращает loss или None если буфер ещё маленький.
        """
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, ns, d = self.buffer.sample(self.batch_size)

        # numpy → torch (zero-copy через from_numpy, потом на device)
        states = torch.from_numpy(s).to(self.device)
        actions = torch.from_numpy(a).to(self.device)
        rewards = torch.from_numpy(r).to(self.device)
        next_states = torch.from_numpy(ns).to(self.device)
        dones = torch.from_numpy(d).to(self.device)

        # Q(s, a) — Q-значение для выбранного действия
        q_values = self.q_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN: q_net выбирает действие, target_net оценивает
        with torch.no_grad():
            best_actions = self.q_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, best_actions).squeeze(1)
            target = rewards + self.gamma * next_q * (1 - dones)

        # Huber loss — менее чувствителен к выбросам чем MSE
        loss = nn.functional.smooth_l1_loss(q_values, target)

        self.optimizer.zero_grad()
        loss.backward()
        # clip gradients для стабильности
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        # мягкое обновление target-сети: θ_target ← τ·θ + (1-τ)·θ_target
        self._soft_update()

        self.steps_done += 1
        return loss.item()

    def _soft_update(self):
        for tp, sp in zip(self.target_net.parameters(), self.q_net.parameters()):
            tp.data.copy_(self.tau * sp.data + (1 - self.tau) * tp.data)

    def save(self, path: str):
        torch.save({
            "q_net": self.q_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
            "obs_size": self.q_net.net[0].in_features,
            "action_size": self.action_size,
            "hidden": self.q_net.net[0].out_features,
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
        w0 = checkpoint["q_net"]["net.0.weight"]  # shape: (hidden, obs_size)
        wlast = checkpoint["q_net"]["net.6.weight"]  # shape: (action_size, hidden)
        obs_size = checkpoint.get("obs_size", w0.shape[1])
        action_size = checkpoint.get("action_size", wlast.shape[0])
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

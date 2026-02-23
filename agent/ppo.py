"""
PPO (Proximal Policy Optimization) агент на чистом PyTorch.

Компоненты:
  1. ActorCritic-сеть (MLP) — общий backbone, две головы (actor + critic)
  2. RolloutBuffer — хранит N шагов для вычисления GAE и обучения
  3. Clipped surrogate — ограничивает обновление policy
  4. Entropy bonus — поощряет исследование
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class ActorCritic(nn.Module):
    """
    Сеть с общим backbone и двумя головами:
      - actor: логиты для Categorical (дискретные действия)
      - critic: V(s) — оценка ценности состояния
    """

    def __init__(self, obs_size: int, action_size: int, hidden: int):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden, action_size)
        self.critic_head = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        """Ортогональная инициализация — ускоряет сходимость PPO."""
        for module in self.backbone:
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=math.sqrt(2))
                nn.init.zeros_(module.bias)
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.zeros_(self.actor_head.bias)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)
        nn.init.zeros_(self.critic_head.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Возвращает (action_logits, value)."""
        features = self.backbone(x)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        """
        Сбор данных (action=None): сэмплирует действие из policy.
        Обучение (action задан): вычисляет log_prob для заданного действия.

        Возвращает: (action, log_prob, entropy, value)
        """
        logits, value = self(x)
        dist = torch.distributions.Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


class RolloutBuffer:
    """
    Буфер для одного роллаута (N шагов от M сред).
    После заполнения вычисляет GAE advantages, затем отдаёт минибатчи.
    """

    def __init__(self, num_steps: int, num_envs: int, obs_size: int):
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.obs_size = obs_size
        self.pos = 0

        self.obs = np.zeros((num_steps, num_envs, obs_size), dtype=np.float32)
        self.actions = np.zeros((num_steps, num_envs), dtype=np.int64)
        self.log_probs = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.rewards = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((num_steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((num_steps, num_envs), dtype=np.float32)

    def store(self, obs, actions, log_probs, rewards, dones, values):
        """Записать один шаг от всех сред."""
        self.obs[self.pos] = obs
        self.actions[self.pos] = actions
        self.log_probs[self.pos] = log_probs
        self.rewards[self.pos] = rewards
        self.dones[self.pos] = dones
        self.values[self.pos] = values
        self.pos += 1

    def compute_gae(self, last_value: np.ndarray, gamma: float, gae_lambda: float):
        """
        Generalized Advantage Estimation (GAE-λ).
        last_value: V(s_{T+1}) — оценка после последнего шага.
        """
        last_gae = np.zeros(self.num_envs, dtype=np.float32)
        for t in reversed(range(self.num_steps)):
            if t == self.num_steps - 1:
                next_value = last_value
            else:
                next_value = self.values[t + 1]
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae
        self.returns = self.advantages + self.values

    def get_batches(self, num_minibatches: int):
        """
        Генератор минибатчей.
        Перемешивает все (steps × envs) переходов и нарезает.
        """
        batch_size = self.num_steps * self.num_envs
        indices = np.random.permutation(batch_size)
        minibatch_size = batch_size // num_minibatches

        flat_obs = self.obs.reshape(batch_size, self.obs_size)
        flat_actions = self.actions.reshape(batch_size)
        flat_log_probs = self.log_probs.reshape(batch_size)
        flat_advantages = self.advantages.reshape(batch_size)
        flat_returns = self.returns.reshape(batch_size)

        for start in range(0, batch_size, minibatch_size):
            idx = indices[start:start + minibatch_size]
            yield (
                flat_obs[idx],
                flat_actions[idx],
                flat_log_probs[idx],
                flat_advantages[idx],
                flat_returns[idx],
            )

    def reset(self):
        self.pos = 0


class PPOAgent:
    """
    PPO агент.

    Гиперпараметры:
        lr              — learning rate
        gamma           — дисконтирование
        gae_lambda      — λ для GAE
        clip_eps        — порог обрезки surrogate objective
        epochs          — эпох обучения на одном роллауте
        num_minibatches — на сколько минибатчей делить роллаут
        vf_coef         — вес value loss
        ent_coef        — вес энтропийного бонуса
        max_grad_norm   — ограничение нормы градиентов
    """

    def __init__(
        self,
        obs_size: int,
        action_size: int,
        hidden: int = 256,
        lr: float = 2.5e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        epochs: int = 4,
        num_minibatches: int = 4,
        vf_coef: float = 0.5,
        ent_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        num_steps: int = 256,
        num_envs: int = 8,
        device: str = "auto",
    ):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.action_size = action_size
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.epochs = epochs
        self.num_minibatches = num_minibatches
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.steps_done = 0

        self.network = ActorCritic(obs_size, action_size, hidden).to(self.device)
        self.optimizer = optim.Adam(self.network.parameters(), lr=lr, eps=1e-5)
        self.buffer = RolloutBuffer(num_steps, num_envs, obs_size)

    def select_action(self, state: list[float], training: bool = True) -> int:
        """Выбрать действие для одного состояния."""
        with torch.no_grad():
            state_t = torch.tensor([state], dtype=torch.float32, device=self.device)
            logits, _ = self.network(state_t)
            if training:
                dist = torch.distributions.Categorical(logits=logits)
                return dist.sample().item()
            else:
                return logits.argmax(dim=1).item()

    def select_actions_batch(self, states: np.ndarray, training: bool = True):
        """
        Выбрать действия для батча состояний.
        Возвращает (actions, log_probs, values) как numpy массивы.
        """
        with torch.no_grad():
            states_t = torch.from_numpy(states).to(self.device)
            if training:
                actions, log_probs, _, values = self.network.get_action_and_value(states_t)
                return (
                    actions.cpu().numpy(),
                    log_probs.cpu().numpy(),
                    values.cpu().numpy(),
                )
            else:
                logits, _ = self.network(states_t)
                return logits.argmax(dim=1).cpu().numpy()

    def compute_last_value(self, obs: np.ndarray) -> np.ndarray:
        """V(s) для последнего наблюдения (bootstrap GAE)."""
        with torch.no_grad():
            obs_t = torch.from_numpy(obs).to(self.device)
            _, value = self.network(obs_t)
        return value.cpu().numpy()

    def train_step(self) -> dict:
        """
        Обучение на собранном роллауте.
        Возвращает метрики: policy_loss, value_loss, entropy, clip_frac.
        """
        all_pl, all_vl, all_ent, all_cf = [], [], [], []

        for _ in range(self.epochs):
            for obs, actions, old_lp, advantages, returns in self.buffer.get_batches(self.num_minibatches):
                obs_t = torch.from_numpy(obs).to(self.device)
                actions_t = torch.from_numpy(actions).to(self.device)
                old_lp_t = torch.from_numpy(old_lp).to(self.device)
                adv_t = torch.from_numpy(advantages).to(self.device)
                ret_t = torch.from_numpy(returns).to(self.device)

                # нормализация advantages
                adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

                # forward: новые log_prob, entropy, value
                _, new_lp, entropy, new_values = self.network.get_action_and_value(obs_t, actions_t)

                # ratio для clipped surrogate
                ratio = torch.exp(new_lp - old_lp_t)

                # clipped surrogate objective
                surr1 = ratio * adv_t
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_t
                policy_loss = -torch.min(surr1, surr2).mean()

                # value loss (MSE)
                value_loss = nn.functional.mse_loss(new_values, ret_t)

                # entropy bonus
                entropy_loss = -entropy.mean()

                loss = policy_loss + self.vf_coef * value_loss + self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    clip_frac = ((ratio - 1.0).abs() > self.clip_eps).float().mean().item()
                all_pl.append(policy_loss.item())
                all_vl.append(value_loss.item())
                all_ent.append(entropy.mean().item())
                all_cf.append(clip_frac)

        self.steps_done += self.num_steps * self.num_envs
        self.buffer.reset()

        return {
            "policy_loss": sum(all_pl) / len(all_pl),
            "value_loss": sum(all_vl) / len(all_vl),
            "entropy": sum(all_ent) / len(all_ent),
            "clip_frac": sum(all_cf) / len(all_cf),
        }

    def save(self, path: str):
        torch.save({
            "agent_type": "ppo",
            "network": self.network.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
            "obs_size": self.network.backbone[0].in_features,
            "action_size": self.network.actor_head.out_features,
            "hidden": self.network.backbone[0].out_features,
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        self.network.load_state_dict(checkpoint["network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.steps_done = checkpoint["steps_done"]

    @classmethod
    def from_checkpoint(cls, path: str, device: str = "auto") -> "PPOAgent":
        """Создать агента из чекпоинта."""
        dev = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else device if device != "auto" else "cpu"
        )
        checkpoint = torch.load(path, map_location=dev, weights_only=True)
        agent = cls(
            obs_size=checkpoint["obs_size"],
            action_size=checkpoint["action_size"],
            hidden=checkpoint["hidden"],
            device=device,
        )
        agent.network.load_state_dict(checkpoint["network"])
        agent.steps_done = checkpoint["steps_done"]
        return agent

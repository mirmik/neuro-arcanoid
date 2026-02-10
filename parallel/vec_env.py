"""
Параллельные среды через subprocess.

Каждая копия ArkanoidEngine живёт в отдельном процессе.
Главный процесс отправляет действия через Pipe, воркеры
шагают движок и возвращают наблюдения.
"""

import numpy as np
from multiprocessing import Process, Pipe
from multiprocessing.connection import Connection

from game.engine import ArkanoidEngine, Action


def _worker(pipe: Connection, env_kwargs: dict):
    """
    Воркер: крутит свою копию ArkanoidEngine в отдельном процессе.

    Протокол команд через pipe:
        ("reset", None)      → np.array (obs)
        ("step", action_int) → (obs, reward, done, info)
        ("close", None)      → завершение
    """
    engine = ArkanoidEngine(**env_kwargs)

    while True:
        cmd, data = pipe.recv()

        if cmd == "reset":
            engine.reset()
            pipe.send(np.array(engine.get_obs(), dtype=np.float32))

        elif cmd == "step":
            _, reward, done, info = engine.step(Action(data))
            obs = np.array(engine.get_obs(), dtype=np.float32)

            info["episode_score"] = engine.score

            if done:
                # auto-reset: сохраняем терминальное наблюдение,
                # сразу перезапускаем и возвращаем свежий obs
                info["terminal_obs"] = obs
                engine.reset()
                obs = np.array(engine.get_obs(), dtype=np.float32)

            pipe.send((obs, reward, done, info))

        elif cmd == "close":
            break

    pipe.close()


class SubprocVecEnv:
    """
    N параллельных ArkanoidEngine в отдельных процессах.

    Использование:
        vec = SubprocVecEnv(num_envs=8)
        obs = vec.reset()                          # (N, obs_size)
        obs, rewards, dones, infos = vec.step(actions)  # actions: list[int]
        vec.close()
    """

    def __init__(self, num_envs: int, env_kwargs: dict | None = None):
        env_kwargs = env_kwargs or {}
        self.num_envs = num_envs
        self.closed = False

        # узнаём размеры из временного движка
        tmp = ArkanoidEngine(**env_kwargs)
        self.obs_size = tmp.obs_size
        self.action_size = tmp.action_size
        del tmp

        # буферы для сбора результатов (без аллокаций на каждом шаге)
        self._obs_buf = np.zeros((num_envs, self.obs_size), dtype=np.float32)
        self._reward_buf = np.zeros(num_envs, dtype=np.float32)
        self._done_buf = np.zeros(num_envs, dtype=np.bool_)

        # создаём процессы
        self.parent_pipes: list[Connection] = []
        self.processes: list[Process] = []

        for _ in range(num_envs):
            parent_conn, child_conn = Pipe()
            proc = Process(target=_worker, args=(child_conn, env_kwargs), daemon=True)
            proc.start()
            child_conn.close()  # родителю не нужен child-конец
            self.parent_pipes.append(parent_conn)
            self.processes.append(proc)

    def reset(self) -> np.ndarray:
        """Сброс всех сред. Возвращает (N, obs_size)."""
        for pipe in self.parent_pipes:
            pipe.send(("reset", None))
        for i, pipe in enumerate(self.parent_pipes):
            self._obs_buf[i] = pipe.recv()
        return self._obs_buf.copy()

    def step(self, actions: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        """
        Шаг во всех средах параллельно.

        Важно: сначала отправляем ВСЕ действия, потом собираем ВСЕ результаты.
        Так воркеры работают одновременно, а не по очереди.
        """
        # отправляем действия (неблокирующие send через буфер pipe)
        for pipe, action in zip(self.parent_pipes, actions):
            pipe.send(("step", action))

        # собираем результаты
        infos = []
        for i, pipe in enumerate(self.parent_pipes):
            obs, reward, done, info = pipe.recv()
            self._obs_buf[i] = obs
            self._reward_buf[i] = reward
            self._done_buf[i] = done
            infos.append(info)

        return self._obs_buf.copy(), self._reward_buf.copy(), self._done_buf.copy(), infos

    def close(self):
        if self.closed:
            return
        for pipe in self.parent_pipes:
            try:
                pipe.send(("close", None))
            except BrokenPipeError:
                pass
        for proc in self.processes:
            proc.join(timeout=5)
        self.closed = True

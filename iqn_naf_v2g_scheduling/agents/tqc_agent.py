"""Stable-Baselines3-Contrib TQC adapter for the shared training pipeline."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

try:
    from config import TQCConfig
except ImportError:  # pragma: no cover
    from ..config import TQCConfig  # type: ignore


class _HostEnv:
    """Tiny Gymnasium host used to construct TQC; transitions are supplied by train.py."""
    def __new__(cls, cfg):
        import gymnasium as gym
        from gymnasium import spaces

        class HostEnv(gym.Env):
            metadata = {"render_modes": []}

            def __init__(self):
                super().__init__()
                self.observation_space = spaces.Box(
                    low=-np.inf, high=np.inf, shape=(cfg.state_dim,), dtype=np.float32)
                self.action_space = spaces.Box(
                    low=-1.0, high=1.0, shape=(cfg.action_dim,), dtype=np.float32)

            def reset(self, *, seed=None, options=None):
                super().reset(seed=seed)
                return np.zeros(cfg.state_dim, dtype=np.float32), {}

            def step(self, action):
                return np.zeros(cfg.state_dim, dtype=np.float32), 0.0, True, False, {}

        return HostEnv()


class TQCAgent:
    """Expose the project's select/store/update/save protocol around SB3 TQC.

    The environment applies the feasible-power projection. Actions are exposed
    in kW to the shared loop and stored in TQC's normalized [-1, 1] space.
    """

    def __init__(self, cfg: TQCConfig | None = None, seed: int = 0):
        self.cfg = cfg or TQCConfig()
        try:
            from sb3_contrib import TQC
            from stable_baselines3.common.vec_env import DummyVecEnv
        except ImportError as exc:  # pragma: no cover - server dependency
            raise ImportError(
                "E3 TQC requires sb3-contrib and stable-baselines3; install "
                "the versions listed in requirements.txt") from exc
        c = self.cfg
        self.device = c.device
        env = DummyVecEnv([lambda: _HostEnv(c)])
        self.model = TQC(
            "MlpPolicy", env, learning_rate=c.lr, buffer_size=c.buffer_size,
            learning_starts=c.learning_starts, batch_size=c.batch_size,
            tau=c.tau, gamma=c.gamma, train_freq=c.train_freq,
            gradient_steps=c.gradient_steps,
            top_quantiles_to_drop_per_net=c.top_quantiles_to_drop_per_net,
            ent_coef="auto", target_entropy=c.target_entropy,
            policy_kwargs={"net_arch": list(c.hidden)}, seed=seed,
            device=c.device, verbose=0)
        # The shared runner calls train() directly instead of SB3.learn(),
        # which would normally initialize the logger.
        from stable_baselines3.common.logger import configure
        self.model.set_logger(configure(format_strings=[]))
        self._env_steps = 0

    def select_action(self, state, deterministic: bool = False) -> float:
        action, _ = self.model.predict(
            np.asarray(state, dtype=np.float32).reshape(1, -1),
            deterministic=deterministic)
        normalized = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0))
        return normalized * self.cfg.action_bound

    def store(self, s, a, r, c, s2, done) -> None:
        normalized_action = np.clip(float(a) / self.cfg.action_bound, -1.0, 1.0)
        self.model.replay_buffer.add(
            np.asarray(s, dtype=np.float32).reshape(1, -1),
            np.asarray(s2, dtype=np.float32).reshape(1, -1),
            np.asarray([[normalized_action]], dtype=np.float32),
            np.asarray([float(r) - self.cfg.sigma * float(c)], dtype=np.float32),
            np.asarray([float(done)], dtype=np.float32), [{}])
        self._env_steps += 1

    def update(self) -> dict:
        c = self.cfg
        if self._env_steps < c.learning_starts or self.model.replay_buffer.size() < c.batch_size:
            return {}
        self.model._current_progress_remaining = max(
            0.0, 1.0 - self._env_steps / max(1, 200_000))
        self.model.train(gradient_steps=c.gradient_steps, batch_size=c.batch_size)
        return {"tqc_updates": int(self.model._n_updates)}

    def save(self, path: str) -> None:
        self.model.save(path)
        generated = Path(path + ".zip")
        if generated.is_file():
            os.replace(generated, path)

    def load(self, path: str) -> None:
        from sb3_contrib import TQC
        self.model = TQC.load(path, device=self.cfg.device, env=self.model.env)
        from stable_baselines3.common.logger import configure
        self.model.set_logger(configure(format_strings=[]))

"""Adapter: the fleet env at N=1, presented through the ORIGINAL scalar API.

Why this exists
===============
`envs/fleet_ev_charging_env.py` works with `(n, 25)` states and `(n,)` actions
so that N=1000 stays cheap. Every agent in `agents/` was written for a 1-D
state and a length-1 action. Squeezing at each call site instead would spread
`.reshape` calls through the training loop, where a silent broadcasting bug
(shape `(1,)` versus `(B,)` reaching a loss) is easy to introduce and hard to
see. The adapter squeezes exactly at the boundary, so the trainers stay as they
were.

This is not an approximation: `_tools/verify_fleet_env.py` shows the fleet env
at N=1 reproduces the original single-vehicle env **bit for bit** (identical
violation mean AND spread over 400 consecutive days).

The information dict is currency-explicit: the price series is CNY/kWh, so the
key is `charging_cost_cny` (the old env's `charging_cost_eur` would be a lie).
"""
from __future__ import annotations

import numpy as np

from config import EnvConfig
from envs.fleet_ev_charging_env import (FleetEVChargingEnv, FleetSpec,
                                        FleetPlugAndPlay)


class SingleEVEnv:
    """One vehicle, scalar interface, same physics as the fleet env."""

    def __init__(self, price: np.ndarray, base_load_kw: np.ndarray | None = None,
                 cfg: EnvConfig | None = None, price_scale: float | None = None,
                 seed: int = 0):
        if base_load_kw is None:
            # Stage 1 is a single vehicle under a FIXED price (no closed loop),
            # so the base load cannot influence anything the trainers observe;
            # zeros make that explicit rather than inviting a silent coupling.
            base_load_kw = np.zeros_like(price)
        self.inner = FleetEVChargingEnv(price, base_load_kw,
                                        spec=FleetSpec(n_evs=1), cfg=cfg,
                                        price_scale=price_scale, seed=seed)
        self.cfg = self.inner.cfg
        self.state_dim = self.inner.state_dim
        self.action_dim = self.inner.action_dim
        #: same attributes the original env exposed, so existing probes work
        self.prices = self.inner.price

    # ------------------------------------------------------------------ env API
    def reset(self, day_index: int | None = None, scenarios=None) -> np.ndarray:
        return self.inner.reset(day_index, scenarios)[0]

    def step(self, action):
        a = np.asarray(action, dtype=np.float64).reshape(-1)[:1]
        if a.size != 1:
            raise ValueError(f"SingleEVEnv expects 1 action, got {a.size}")
        s, r, c, done, info = self.inner.step(a)
        # Forward the per-step keys as well as the episode block: the trainers
        # read hour / price / action_applied / soc / home for the recorded
        # schedule traces, and arrival_hour / departure_hour for the probe
        # bookkeeping. Dropping them made every probe die with
        # KeyError: 'arrival_hour' -- and a smoke test BELOW eval_every never
        # exercises a probe, which is why this only surfaced at full budget.
        out = dict(info)
        ep = info.get("episode")
        if ep is not None:
            out["episode"] = {k: float(np.asarray(v).reshape(-1)[0])
                              for k, v in ep.items()}
        return (s[0], float(r[0]), float(c[0]), bool(done[0]), out)

    # ------------------------------------------------------- convenience views
    @property
    def soc(self) -> float:
        return float(self.inner.soc[0])

    # The original env exposed these three as plain attributes and
    # `common.baseline_mpc` reads them (`env.prices[env.day]`, `env.arrival_hour`,
    # `env.departure_hour`), so the adapter has to provide them or the MPC
    # baseline dies with AttributeError: 'SingleEVEnv' object has no attribute
    # 'day'.
    @property
    def day(self) -> int:
        return int(self.inner.day)

    @property
    def hour(self) -> int:
        return int(self.inner.hour)

    @property
    def arrival_hour(self) -> int:
        return int(self.inner.arrival[0])

    @property
    def departure_hour(self) -> int:
        return int(self.inner.departure[0])

    def select_plug_and_play(self) -> np.ndarray:
        return FleetPlugAndPlay().select_action(None)


#: the asset classes the old trainers referenced, kept so nothing else breaks
PLUG_AND_PLAY = FleetPlugAndPlay()

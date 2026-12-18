"""Vectorised fleet environment: N electric vehicles on a community-scale load.

Design notes
============
* **Fully vectorised.** Every per-vehicle quantity is a numpy array of shape
  (n_evs,), so the step cost is essentially independent of N: the price lookup
  is shared and all the physics is elementwise. A Python loop over vehicles
  would make N=500 unusable.

* **Shared policy, decentralised control.** All vehicles are homogeneous, so
  ONE policy is trained and every vehicle runs it on its own observation. There
  is no coordination channel -- that is the point: the study asks whether
  *individually* price-responsive charging, with no explicit grid objective,
  already flattens the aggregate load.

* **The observation is unchanged** from the single-vehicle study:
  `(SOC/24, P_{t-23..t})`, 25 dims. The coupling to the grid enters through the
  price, which in the closed loop is a function of the aggregate load. Keeping
  the state identical means the ported agents (`iqn_naf`, `iqn_sac`, `naf`,
  `sac_penalty`, `ddpg`, all [256,256]) work without modification.

* **Physics mirrored exactly** from `envs/ev_charging_env.py`:
  clip to +-p_max, mask away-hours to zero, then project onto the feasible
  energy interval `[-SOC, C-SOC]` so the battery never over/under-fills and the
  reward only ever bills energy the battery actually accepted. The two-term
  constraint cost is identical.

* **Aggregate load** is exposed through `aggregate_load_kw()`, which is what
  `pricing.close_loop` consumes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from config import EnvConfig


@dataclass
class FleetSpec:
    """Fleet-level knobs (the EV hardware comes from EnvConfig)."""

    n_evs: int = 200
    #: peak of the scaled community base load, in kW. Together with n_evs this
    #: fixes the EV penetration, which is the quantity the results are
    #: reported against (penetration = n_evs * p_max / base_peak_kw).
    base_peak_kw: float = 5000.0

    @property
    def ev_peak_kw(self) -> float:
        return float(self.n_evs * 6.0)

    @property
    def penetration(self) -> float:
        return self.ev_peak_kw / self.base_peak_kw


def scale_base_load(load_mw: np.ndarray, target_peak_kw: float) -> np.ndarray:
    """Community-scale base load in kW, with its peak set to `target_peak_kw`.

    The price model is invariant to this rescaling (z-scores and the min/max
    normalisation), so the BASELINE price is untouched -- but the fleet, now a
    meaningful share of a small load, can actually move it. Verified in
    `_tools/verify_rtprice.py` (scale invariance to 1e-16).
    """
    peak = float(np.max(load_mw))
    if peak <= 0:
        raise ValueError("base load must be positive")
    return load_mw * (target_peak_kw / peak)


class FleetEVChargingEnv:
    """N vehicles, 24 hourly steps per episode, one day per episode."""

    def __init__(self, price: np.ndarray, base_load_kw: np.ndarray,
                 spec: FleetSpec | None = None, cfg: EnvConfig | None = None,
                 price_scale: float | None = None, seed: int = 0):
        self.cfg = cfg or EnvConfig()
        self.spec = spec or FleetSpec()
        if price.ndim != 2 or price.shape[1] != 24:
            raise ValueError(f"price must be (n_days, 24), got {price.shape}")
        if base_load_kw.shape != price.shape:
            raise ValueError(f"base_load_kw {base_load_kw.shape} != "
                             f"price {price.shape}")
        self.price = np.asarray(price, dtype=np.float64)
        self.base_load = np.asarray(base_load_kw, dtype=np.float64)
        self.n_days = self.price.shape[0]
        self.n = int(self.spec.n_evs)
        self.rng = np.random.default_rng(seed)
        self.price_scale = (float(self.cfg.price_scale) if price_scale is None
                            else float(price_scale))
        self.state_dim = 1 + self.cfg.price_history
        self.action_dim = 1

        # per-vehicle state (shape (n,))
        self.soc = np.full(self.n, self.cfg.soc_target_kwh / 2.0)
        self.day = 0
        self.hour = 0
        self.arrival = np.zeros(self.n, dtype=np.int64)
        self.departure = np.zeros(self.n, dtype=np.int64)
        self._ep_cost = np.zeros(self.n)
        self._ep_viol = np.zeros(self.n)
        self._ep_viol_disc = np.zeros(self.n)
        self._ep_energy = np.zeros(self.n)
        self._hours = np.zeros((24, self.n))     # realised power per hour

    # ------------------------------------------------------------- sampling
    def _truncnorm(self, mean, std, low, high, size):
        """Vectorised rejection sampling; draws a full block each iteration."""
        x = np.full(size, float(mean))
        todo = np.ones(size, dtype=bool)
        for _ in range(1000):
            if not todo.any():
                break
            x[todo] = self.rng.normal(mean, std, size=int(todo.sum()))
            todo = (x < low) | (x > high)
        return np.clip(x, low, high)

    def _sample_arrival_soc(self) -> np.ndarray:
        frac = self._truncnorm(self.cfg.soc0_mean, self.cfg.soc0_std,
                               self.cfg.soc0_low, self.cfg.soc0_high, self.n)
        return frac * self.cfg.battery_capacity_kwh

    # ------------------------------------------------------------------ reset
    def reset(self, day_index: int | None = None, scenarios=None) -> np.ndarray:
        """Start a day. `scenarios=(arrival, departure, soc0)` bypasses sampling.

        Passing scenarios makes the physics deterministically testable, which is
        how the port from the single-vehicle env is verified.
        """
        self.day = int(day_index) if day_index is not None \
            else int(self.rng.integers(self.n_days))
        self.hour = 0
        if scenarios is not None:
            arr, dep, soc0 = scenarios
            self.arrival = np.asarray(arr, dtype=np.int64).reshape(-1)
            self.departure = np.asarray(dep, dtype=np.int64).reshape(-1)
            self.soc = np.asarray(soc0, dtype=np.float64).reshape(-1).copy()
        else:
            self.arrival = np.round(self._truncnorm(
                self.cfg.arrival_mean, self.cfg.arrival_std,
                self.cfg.arrival_low, self.cfg.arrival_high, self.n)).astype(np.int64)
            self.departure = np.round(self._truncnorm(
                self.cfg.departure_mean, self.cfg.departure_std,
                self.cfg.departure_low, self.cfg.departure_high, self.n)).astype(np.int64)
            self.soc = self._sample_arrival_soc()          # [ASSUMPTION A1]
        self._ep_cost = np.zeros(self.n)
        self._ep_viol = np.zeros(self.n)
        self._ep_viol_disc = np.zeros(self.n)
        self._ep_energy = np.zeros(self.n)
        self._hours = np.zeros((24, self.n))
        return self._state()

    # ------------------------------------------------------------------ state
    def _is_home(self, hour: int) -> np.ndarray:
        """`hour >= arrival or hour < departure` -- identical to the single-EV env."""
        return (hour >= self.arrival) | (hour < self.departure)

    def _price_history(self) -> np.ndarray:
        """(n, 24) trailing prices P_{t-23..t}, cross-midnight padded (A3)."""
        h = min(self.hour, self.cfg.n_hours - 1)
        idx = np.arange(h - self.cfg.price_history + 1, h + 1)
        rows = np.where(idx >= 0, self.day, np.maximum(self.day - 1, 0))
        cols = np.where(idx >= 0, idx, 24 + idx)
        prev = self.price[rows, cols]                        # (24,)
        return np.tile(prev, (self.n, 1))

    def _state(self) -> np.ndarray:
        prev = self._price_history() * self.price_scale
        soc = (self.soc / self.cfg.battery_capacity_kwh)[:, None]
        return np.hstack([soc, prev]).astype(np.float32)

    # ------------------------------------------------------------------- step
    def step(self, action: np.ndarray):
        """One hour for the whole fleet.

        Returns states (n, 25), rewards (n,), costs (n,), dones (n,), info.
        `costs` is the CONSTRAINED quantity (kWh); the penalty reshaping
        `r' = r - sigma*c` stays in the agents, exactly as before.
        """
        a = np.asarray(action, dtype=np.float64).reshape(-1)
        if a.size != self.n:
            raise ValueError(f"expected {self.n} actions, got {a.size}")
        hour = self.hour
        home = self._is_home(hour)
        cap, p_max = self.cfg.battery_capacity_kwh, self.cfg.p_max_kw

        a_in = np.clip(a, -p_max, p_max)
        a_in = np.where(home, a_in, 0.0)                     # away -> forced 0

        # [ASSUMPTION A2] vehicles arriving this hour get a fresh SOC. ORDER
        # MATTERS and mirrors the single-vehicle env: the resample happens
        # BEFORE `prev_soc` is captured and before the projection, so both the
        # feasible interval and the Eq.(6) line-2 cost see the fresh value.
        arrived = (hour == self.arrival)
        if arrived.any():
            self.soc = np.where(arrived, self._sample_arrival_soc(), self.soc)

        prev_soc = self.soc.copy()
        # project onto the feasible energy interval (never over/under-fill)
        a_real = np.clip(a_in, -prev_soc, cap - prev_soc)
        self.soc = prev_soc + a_real

        price = self.price[self.day, hour]
        reward = -a_real * price

        cost = np.zeros(self.n)
        low = home & (prev_soc < self.cfg.soc_min_kwh)       # Eq.(6) line 2
        cost += np.where(low, self.cfg.soc_min_kwh - prev_soc, 0.0)
        leaving = (hour == self.departure)                   # Eq.(6) line 1
        cost += np.where(leaving,
                         np.abs(self.soc - self.cfg.soc_target_kwh), 0.0)

        self._hours[hour] = a_real
        self._ep_cost += reward
        self._ep_viol += cost
        # discounted violation, mirroring the original single-vehicle env:
        # common.evaluate reports it, so omitting it raises
        # KeyError: 'violation_discounted_kwh' at the first test day.
        self._ep_viol_disc += (self.cfg.gamma ** hour) * cost
        self._ep_energy += np.abs(a_real)

        self.hour += 1
        done = self.hour >= self.cfg.n_hours
        self.hour = min(self.hour, self.cfg.n_hours)

        info = {}
        # Per-step keys (hour / price / applied action / soc / home / arrival /
        # departure) are needed ONLY by the single-vehicle trainers, which record
        # them for the schedule traces and for the probe bookkeeping. Building
        # them costs a copy of the whole fleet state, so at N>1 they are
        # skipped -- nothing in the load-impact path reads them.
        if self.n == 1:
            info.update(hour=int(hour), price=float(price),
                        action_applied=float(a_real[0]),
                        soc=float(self.soc[0]), home=bool(home[0]),
                        arrival_hour=int(self.arrival[0]),
                        departure_hour=int(self.departure[0]))
        if done:
            info["episode"] = dict(
                charging_cost_cny=-self._ep_cost,
                energy_kwh=self._ep_energy,
                violation_kwh=self._ep_viol,
                violation_discounted_kwh=self._ep_viol_disc)
        return self._state(), reward, cost, np.full(self.n, done), info

    # --------------------------------------------------------------- load view
    def ev_load_profile(self) -> np.ndarray:
        """(24,) net fleet power (kW) for the day just simulated, per hour."""
        return self._hours.sum(axis=1)

    def aggregate_load_kw(self) -> np.ndarray:
        """(24,) base + fleet, the quantity the price model is a function of."""
        return self.base_load[self.day] + self.ev_load_profile()

    def base_load_kw(self) -> np.ndarray:
        return self.base_load[self.day].copy()


class FleetPlugAndPlay:
    """Charge at maximum whenever at home -- the fleet reference policy."""

    def __init__(self, p_max_kw: float = 6.0):
        self.p_max = float(p_max_kw)

    def select_action(self, state, deterministic: bool = True):
        st = np.asarray(state)
        n = st.shape[0] if st.ndim > 1 else 1
        return np.full(n, self.p_max)

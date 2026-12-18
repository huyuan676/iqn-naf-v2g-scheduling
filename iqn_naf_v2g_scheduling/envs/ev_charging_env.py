"""Single-EV charging/discharging environment as a CMDP (paper Section 2.2).

Episode = one entire day, 24 hourly steps (Section 4.1).

Calendar-day timeline (matches the blank gaps in the paper's Fig. 6-11):
    hours [0, departure)         EV at home (parked since previous evening)
    hours [departure, arrival)   EV away ( commuting, action forced to 0 )
    hours [arrival, 24)          EV at home

State   s_t = (SOC_t, P_{t-23}, ..., P_t)                 -> 25-dim
Action  a_t in [-6, 6] kW, negative = discharging (V2G)
Dynamics SOC_{t+1} = SOC_t + a_t, with a_t projected onto the feasible
         interval [-SOC_t, C - SOC_t] before it is applied and billed, so the
         battery can never be charged past C nor discharged below 0 and the
         reward only ever prices energy that was actually exchanged
         (100 % efficiency assumed)
Reward  R_t   = -a_t * P_t                                (Eq. 5)
Cost    R^c_t = |SOC - SOC_target|  at the departure hour (Eq. 6, line 1)
              + max(0, SOC_min - SOC) at home hours       (Eq. 6, line 2)

[ASSUMPTIONS] (the paper does not fully specify episode boundaries):
  A1. At reset (hour 0) SOC is drawn from the arrival-SOC distribution
      (interpretation: EV arrived the previous evening and has not charged).
  A2. When the clock reaches the arrival hour, SOC jumps to a freshly sampled
      arrival SOC (the EV returns from the trip with random remaining energy).
  A3. Price history before hour 0 is padded with the previous day's tail when
      available, otherwise with the day's first price.
"""
from __future__ import annotations

import numpy as np

try:
    from config import EnvConfig
except ImportError:  # package-style import fallback
    from ..config import EnvConfig  # type: ignore


class EVChargingEnv:
    """Gym-style API: reset() -> s; step(a) -> (s', reward, cost, done, info).

    Note: step returns reward AND cost separately (CMDP), unlike classic gym.
    """

    def __init__(self, prices: np.ndarray, cfg: EnvConfig | None = None,
                 seed: int | None = None):
        prices = np.asarray(prices, dtype=np.float32)
        assert prices.ndim == 2 and prices.shape[1] == 24, \
            "prices must have shape (n_days, 24)"
        self.prices = prices
        self.cfg = cfg or EnvConfig()
        self.rng = np.random.default_rng(seed)

        self.state_dim = 1 + self.cfg.price_history
        self.action_dim = 1

        # episode state (set by reset)
        self.day = 0
        self.hour = 0
        self.soc = 0.0
        self.arrival_hour = 18
        self.departure_hour = 8
        self._ep_reward = 0.0
        self._ep_energy = 0.0
        self._ep_violation = 0.0
        self._ep_violation_disc = 0.0

    # ------------------------------------------------------------------ utils
    def _truncnorm(self, mean, std, low, high) -> float:
        """Rejection-sampling truncated normal (exact for our narrow bounds)."""
        x = mean
        for _ in range(1000):
            x = self.rng.normal(mean, std)
            if low <= x <= high:
                return float(x)
        return float(np.clip(x, low, high))

    def _sample_arrival_soc(self) -> float:
        frac = self._truncnorm(self.cfg.soc0_mean, self.cfg.soc0_std,
                               self.cfg.soc0_low, self.cfg.soc0_high)
        return frac * self.cfg.battery_capacity_kwh

    def _price_at(self, day: int, hour: int) -> float:
        return float(self.prices[day, hour])

    def _price_history(self) -> np.ndarray:
        """P_{t-23..t}; pad pre-midnight hours with previous day's tail (A3)."""
        hist = np.empty(self.cfg.price_history, dtype=np.float32)
        # clamp: after the final step the clock saturates at n_hours (=24),
        # and hour index 23 is the last valid column of the price matrix
        h = min(self.hour, self.cfg.n_hours - 1)
        for i, k in enumerate(range(h - self.cfg.price_history + 1, h + 1)):
            if k >= 0:
                hist[i] = self.prices[self.day, k]
            elif self.day > 0:
                hist[i] = self.prices[self.day - 1, 24 + k]
            else:
                hist[i] = self.prices[self.day, 0]
        if self.cfg.normalize_state:
            hist = hist * self.cfg.price_scale
        return hist

    def _state(self) -> np.ndarray:
        soc = self.soc / self.cfg.battery_capacity_kwh \
            if self.cfg.normalize_state else self.soc
        return np.concatenate([[soc], self._price_history()]).astype(np.float32)

    def _is_home(self, hour: int) -> bool:
        return (hour >= self.arrival_hour) or (hour < self.departure_hour)

    # ------------------------------------------------------------------- API
    def reset(self, day_index: int | None = None) -> np.ndarray:
        self.day = int(day_index) if day_index is not None \
            else int(self.rng.integers(len(self.prices)))
        self.hour = 0
        self.arrival_hour = int(round(self._truncnorm(
            self.cfg.arrival_mean, self.cfg.arrival_std,
            self.cfg.arrival_low, self.cfg.arrival_high)))
        self.departure_hour = int(round(self._truncnorm(
            self.cfg.departure_mean, self.cfg.departure_std,
            self.cfg.departure_low, self.cfg.departure_high)))
        self.soc = self._sample_arrival_soc()          # [ASSUMPTION A1]
        self._ep_reward = 0.0
        self._ep_energy = 0.0
        self._ep_violation = 0.0
        self._ep_violation_disc = 0.0
        return self._state()

    def step(self, action):
        a_in = float(np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[0],
                             -self.cfg.p_max_kw, self.cfg.p_max_kw))
        hour = self.hour

        # [ASSUMPTION A2] EV returns home with freshly sampled SOC
        if hour == self.arrival_hour:
            self.soc = self._sample_arrival_soc()

        home = self._is_home(hour)
        a_in = a_in if home else 0.0                   # action mask

        # The charger can only exchange the energy the battery can actually
        # accept/deliver in this hour, so the action is projected onto the
        # feasible interval [-SOC_t, C - SOC_t] (also intersecting [-6, 6]).
        # Without this projection an action of +6 kW on a full battery would be
        # billed at 6 kW while storing nothing, which inflates every
        # "always charge" policy and makes the reward inconsistent with the
        # transition Eq. (5) is supposed to price.
        prev_soc = self.soc
        a_real = float(np.clip(a_in, -prev_soc,
                               self.cfg.battery_capacity_kwh - prev_soc))
        self.soc = prev_soc + a_real
        price = self._price_at(self.day, hour)
        reward = -a_real * price                       # Eq. (5), realised rate

        cost = 0.0
        if home and prev_soc < self.cfg.soc_min_kwh:   # Eq. (6), line 2
            cost += self.cfg.soc_min_kwh - prev_soc
        if hour == self.departure_hour:                # Eq. (6), line 1
            cost += abs(self.soc - self.cfg.soc_target_kwh)

        self._ep_reward += reward
        self._ep_energy += abs(a_real)
        self._ep_violation += cost
        self._ep_violation_disc += (self.cfg.gamma ** hour) * cost

        self.hour += 1
        done = self.hour >= self.cfg.n_hours
        # Saturate the clock at n_hours so the terminal _state() call stays
        # in bounds (terminal states are never used for learning anyway).
        self.hour = min(self.hour, self.cfg.n_hours)
        next_state = self._state()

        info = dict(
            day=self.day, hour=hour, home=home,
            action_requested=a_in, action_applied=a_real, price=price,
            soc=self.soc, arrival_hour=self.arrival_hour,
            departure_hour=self.departure_hour,
        )
        if done:
            info["episode"] = dict(
                charging_cost_eur=-self._ep_reward,        # sum a_t * P_t
                energy_kwh=self._ep_energy,                # |energy exchanged|
                violation_kwh=self._ep_violation,          # undiscounted sum
                violation_discounted_kwh=self._ep_violation_disc,
            )
        return next_state, reward, cost, done, info

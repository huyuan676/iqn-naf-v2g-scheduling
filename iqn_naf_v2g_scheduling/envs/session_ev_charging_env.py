"""Single-EV environment whose episodes are complete home-parking sessions.

Arrival/departure hours use nearest-integer rounding with half hours rounded
up. A session starts at the arrival hour and ends immediately before the next
departure hour, so its transition count is 24 + departure - arrival.
"""
from __future__ import annotations

import numpy as np

from config import EnvConfig


def round_hour(value: float) -> int:
    """Round a non-negative sampled clock hour, with .5 rounded upward."""
    return int(np.floor(float(value) + 0.5))


class SessionEVChargingEnv:
    """Scalar Gym-style API over a continuous hourly price sequence."""

    def __init__(self, prices: np.ndarray, cfg: EnvConfig | None = None,
                 seed: int = 0, start_days: np.ndarray | None = None,
                 history_prefix: np.ndarray | None = None,
                 dates: list[str] | None = None):
        values = np.asarray(prices, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != 24:
            raise ValueError(f"prices must have shape (days, 24), got {values.shape}")
        if values.shape[0] < 2 or not np.isfinite(values).all():
            raise ValueError("prices need at least two complete, finite days")
        self.cfg = cfg or EnvConfig()
        if not (0 < self.cfg.charge_efficiency <= 1 and
                0 < self.cfg.discharge_efficiency <= 1):
            raise ValueError('charge/discharge efficiency must be in (0,1]')
        if not np.isfinite(self.cfg.degradation_cny_per_kwh) or self.cfg.degradation_cny_per_kwh < 0:
            raise ValueError('degradation price must be finite and nonnegative')
        if self.cfg.time_step_hours != 1.0:
            raise ValueError('the hourly session environment requires a 1-hour step')
        self.daily_prices = values
        self.prices = values
        self.flat_prices = values.reshape(-1)
        self.history_prefix = (np.asarray(history_prefix, dtype=np.float64).reshape(-1)
                               if history_prefix is not None else np.empty(0))
        if self.history_prefix.size not in (0, 24):
            raise ValueError("history_prefix must be empty or exactly 24 hourly prices")
        if self.history_prefix.size and not np.isfinite(self.history_prefix).all():
            raise ValueError("history_prefix must be finite")
        self.price_stream = np.concatenate([self.history_prefix, self.flat_prices])
        self._prefix_hours = self.history_prefix.size
        if start_days is None:
            start_days = (np.arange(values.shape[0] - 1) if self._prefix_hours
                          else np.arange(1, values.shape[0] - 1))
        self.start_days = np.asarray(start_days, dtype=np.int64).reshape(-1)
        if self.start_days.size == 0 or np.any(self.start_days < 0) or \
                np.any(self.start_days >= values.shape[0] - 1):
            raise ValueError("start_days must contain days with a following day in this split")
        self.dates = dates or [str(i) for i in range(values.shape[0])]
        if len(self.dates) != values.shape[0]:
            raise ValueError("dates length must match the price day count")
        self.rng = np.random.default_rng(seed)
        self.state_dim = 1 + self.cfg.price_history
        self.action_dim = 1
        self.session_index = -1
        self.day = 0
        self.hour = 0
        self.arrival_hour = 18
        self.departure_hour = 8
        self.arrival_soc = 12.0
        self.soc = self.arrival_soc
        self._global_hour = 0
        self._step_index = 0
        self._horizon = 0
        self._ep_cost = 0.0
        self._ep_degradation = 0.0
        self._ep_energy = 0.0
        self._ep_purchase = 0.0
        self._ep_sale = 0.0
        self._ep_violation = 0.0
        self._ep_run_violation = 0.0
        self._ep_departure_gap = 0.0

    def _truncnorm(self, mean: float, std: float,
                   low: float, high: float) -> float:
        for _ in range(1000):
            value = float(self.rng.normal(mean, std))
            if low <= value <= high:
                return value
        return float(np.clip(value, low, high))

    def sample_scenarios(self, count: int, seed: int) -> dict[str, np.ndarray]:
        """Create common-random-number session scenarios independent of training."""
        rng = np.random.default_rng(seed)

        def draw(mean, std, low, high):
            result = np.empty(count, dtype=np.float64)
            for i in range(count):
                for _ in range(1000):
                    value = float(rng.normal(mean, std))
                    if low <= value <= high:
                        result[i] = value
                        break
                else:
                    result[i] = np.clip(value, low, high)
            return result

        arrival = draw(self.cfg.arrival_mean, self.cfg.arrival_std,
                       self.cfg.arrival_low, self.cfg.arrival_high)
        departure = draw(self.cfg.departure_mean, self.cfg.departure_std,
                         self.cfg.departure_low, self.cfg.departure_high)
        soc_fraction = draw(self.cfg.soc0_mean, self.cfg.soc0_std,
                            self.cfg.soc0_low, self.cfg.soc0_high)
        return {
            "arrival_hour": np.floor(arrival + 0.5).astype(np.int64),
            "departure_hour": np.floor(departure + 0.5).astype(np.int64),
            "arrival_soc_kwh": soc_fraction * self.cfg.battery_capacity_kwh,
        }

    def _scenario(self, scenario) -> tuple[int, int, float]:
        if scenario is None:
            a = round_hour(self._truncnorm(
                self.cfg.arrival_mean, self.cfg.arrival_std,
                self.cfg.arrival_low, self.cfg.arrival_high))
            d = round_hour(self._truncnorm(
                self.cfg.departure_mean, self.cfg.departure_std,
                self.cfg.departure_low, self.cfg.departure_high))
            s = self._truncnorm(self.cfg.soc0_mean, self.cfg.soc0_std,
                                self.cfg.soc0_low, self.cfg.soc0_high) * \
                self.cfg.battery_capacity_kwh
            return a, d, float(s)
        if isinstance(scenario, dict):
            a = int(scenario["arrival_hour"])
            d = int(scenario["departure_hour"])
            s = float(scenario["arrival_soc_kwh"])
        else:
            a, d, s = scenario
            a, d, s = int(a), int(d), float(s)
        if not self.cfg.arrival_low <= a <= self.cfg.arrival_high:
            raise ValueError(f"arrival hour outside configured support: {a}")
        if not self.cfg.departure_low <= d <= self.cfg.departure_high:
            raise ValueError(f"departure hour outside configured support: {d}")
        if not self.cfg.soc0_low * self.cfg.battery_capacity_kwh <= s <= \
                self.cfg.soc0_high * self.cfg.battery_capacity_kwh:
            raise ValueError(f"arrival SOC outside configured support: {s}")
        return a, d, s

    def reset(self, day_index: int | None = None, scenario=None) -> np.ndarray:
        if day_index is None:
            self.session_index = int(self.rng.integers(self.start_days.size))
        else:
            self.session_index = int(day_index)
            if not 0 <= self.session_index < self.start_days.size:
                raise IndexError(f"session index {self.session_index} outside "
                                 f"0..{self.start_days.size - 1}")
        self.day = int(self.start_days[self.session_index])
        self.arrival_hour, self.departure_hour, self.arrival_soc = self._scenario(scenario)
        self.soc = self.arrival_soc
        self.hour = self.arrival_hour
        self._global_hour = self.day * 24 + self.arrival_hour
        self._step_index = 0
        self._horizon = 24 + self.departure_hour - self.arrival_hour
        if not 9 <= self._horizon <= 20:
            raise AssertionError(f"unexpected session length {self._horizon}")
        self._ep_cost = self._ep_energy = 0.0
        self._ep_degradation = 0.0
        self._ep_purchase = self._ep_sale = 0.0
        self._ep_violation = self._ep_run_violation = self._ep_departure_gap = 0.0
        return self._state()

    def _state(self) -> np.ndarray:
        end = self._prefix_hours + self._global_hour
        start = end - self.cfg.price_history + 1
        if start < 0:
            raise RuntimeError("session starts before continuous price history is available")
        history = self.price_stream[start:end + 1].astype(np.float32, copy=True)
        if history.size != self.cfg.price_history:
            raise RuntimeError(f"expected {self.cfg.price_history} price observations, "
                               f"got {history.size}")
        if self.cfg.normalize_state:
            history *= self.cfg.price_scale
            soc = self.soc / self.cfg.battery_capacity_kwh
        else:
            soc = self.soc
        return np.concatenate(([soc], history)).astype(np.float32)

    def step(self, action):
        if self._step_index >= self._horizon:
            raise RuntimeError("step() called after session termination; call reset()")
        raw = float(np.asarray(action, dtype=np.float64).reshape(-1)[0])
        soc_start = float(self.soc)
        low = max(-self.cfg.p_max_kw, -soc_start * self.cfg.discharge_efficiency)
        high = min(self.cfg.p_max_kw,
                   (self.cfg.battery_capacity_kwh - soc_start) / self.cfg.charge_efficiency)
        if not np.isfinite(raw):
            raise ValueError('requested action must be finite')
        executed = float(np.clip(raw, low, high))
        energy_change = (self.cfg.charge_efficiency * max(executed, 0.0)
                         - max(-executed, 0.0) / self.cfg.discharge_efficiency)
        self.soc = soc_start + energy_change
        price = float(self.price_stream[self._prefix_hours + self._global_hour])
        electricity_cost = price * executed
        degradation_cost = self.cfg.degradation_cny_per_kwh * abs(executed)
        reward = -electricity_cost - degradation_cost
        is_last = self._step_index == self._horizon - 1
        run_violation = (0.0 if is_last else
                         max(self.cfg.soc_min_kwh - self.soc, 0.0))
        departure_gap = (max(self.cfg.soc_target_kwh - self.soc, 0.0)
                         if is_last else 0.0)
        violation = run_violation + departure_gap

        step_date = self.dates[self.day + (self.hour < self.arrival_hour)]
        step_hour = int(self.hour)
        self._ep_cost += electricity_cost
        self._ep_degradation += degradation_cost
        self._ep_energy += abs(executed)
        self._ep_purchase += max(executed, 0.0)
        self._ep_sale += max(-executed, 0.0)
        self._ep_violation += violation
        self._ep_run_violation += run_violation
        self._ep_departure_gap += departure_gap
        self._step_index += 1
        self._global_hour += 1
        self.hour = self._global_hour % 24
        done = is_last

        info = dict(
            session_index=self.session_index,
            start_day=self.day,
            session_date=self.dates[self.day],
            date=str(step_date),
            hour=step_hour,
            price=price,
            action_requested=raw,
            action_applied=executed,
            soc_start=soc_start,
            soc_end=float(self.soc),
            soc=float(self.soc),
            reward=float(reward),
            electricity_cost_cny=float(electricity_cost),
            degradation_cost_cny=float(degradation_cost),
            total_cost_cny=float(electricity_cost + degradation_cost),
            battery_energy_change_kwh=float(energy_change),
            run_violation=float(run_violation),
            departure_gap=float(departure_gap),
            violation=float(violation),
            done=bool(done),
            arrival_hour=self.arrival_hour,
            departure_hour=self.departure_hour,
            arrival_soc_kwh=self.arrival_soc,
            connected=True,
        )
        if done:
            info["episode"] = dict(
                charging_cost_cny=float(self._ep_cost),
                degradation_cost_cny=float(self._ep_degradation),
                total_cost_cny=float(self._ep_cost + self._ep_degradation),
                grid_throughput_kwh=float(self._ep_energy),
                battery_throughput_kwh=float(self.cfg.charge_efficiency*self._ep_purchase
                                             + self._ep_sale/self.cfg.discharge_efficiency),
                net_energy_kwh=float(self._ep_purchase - self._ep_sale),
                purchase_kwh=float(self._ep_purchase),
                sale_kwh=float(self._ep_sale),
                energy_kwh=float(self._ep_energy),
                violation_kwh=float(self._ep_violation),
                run_violation_kwh=float(self._ep_run_violation),
                departure_gap_kwh=float(self._ep_departure_gap),
                violation_discounted_kwh=float(self._ep_violation),
                session_hours=int(self._horizon),
            )
        return self._state(), float(reward), float(violation), bool(done), info

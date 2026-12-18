"""E3 peak/off-peak rule baselines for session-based charging."""
from __future__ import annotations


class PeakValleyRule:
    def __init__(self, rule: str):
        if rule not in ("A", "B"):
            raise ValueError("rule must be A or B")
        self.rule = rule
        self.env = None

    def bind_env(self, env) -> None:
        self.env = env

    def select_action(self, state, deterministic=True) -> float:
        if self.env is None:
            raise RuntimeError("rule policy must be bound to the active session environment")
        env = self.env
        hour = int(env.hour)
        # Valley period wraps midnight. Charge at rated power without exceeding
        # the battery capacity; the environment projects every requested action.
        if hour >= 23 or hour < 7:
            return float(env.cfg.p_max_kw if env.soc < env.cfg.battery_capacity_kwh else 0.0)
        # The discharge window ends at 21:00 on the arrival day only. After
        # midnight rule B follows rule A and idles after the 07:00 valley end.
        arrival_day_remaining = 21 - int(env.arrival_hour)
        if (self.rule == "B" and env._step_index < arrival_day_remaining and
                int(env.arrival_hour) <= hour < 21):
            available = max(0.0, float(env.soc) - env.cfg.soc_min_kwh) * env.cfg.discharge_efficiency
            return -min(float(env.cfg.p_max_kw), available)
        # Rule A never discharges; rule B is idle from 21:00 to the valley.
        return 0.0

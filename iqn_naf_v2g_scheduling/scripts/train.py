"""Phase 3: unified training pipeline for all six trained configurations.

    python scripts/train.py --runs alsac --budget 20000     # quick probe
    python scripts/train.py --runs all                     # paper budget

Produces, per run, under results/<run>/:
    train_log.npz   steps / cost / violation, one entry per training episode
    eval_log.npz    periodic probe on FIXED training days, with the composite
                    score of every probe (see below)
    eval_<steps>.pt a checkpoint at EVERY probe, so the selection rule can be
                    re-applied offline without retraining
    best.pt         the probe the rule selected
    last.pt         final checkpoint
    meta.json       budget, seed, timing, selection info

Sample accounting follows the paper's Fig. 1/2 x-axis: 1 sample = 1 env step
(24 steps = 1 episode = 1 simulated day).

Model selection
---------------
Every `eval_every` env steps the agent is probed deterministically on a fixed,
evenly spread set of training days and scored with

    score = mean_cost + sigma * mean_violation

where sigma comes from the run's own objective (see TrainConfig): the penalty
coefficient for DDPG/SAC, the Lagrange multiplier lambda for AL-SAC, and a
feasible-first fallback for CPO. The checkpoint with the lowest score wins.
Because every probe is kept on disk, `scripts/reselect.py` can re-derive the
choice for any sigma afterwards.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import common as C
from config import EnvConfig, TrainConfig
from utils.risk import CVAR_TAIL

#: presentation order for `--runs all`; mirrors the registry
ORDER = list(C.RT_ALGORITHMS)

#: score added for a probe that violates the constraint when sigma is None
INFEASIBLE_PENALTY = 1.0e6


def _train_eval_days(n_train: int, k: int) -> np.ndarray:
    """Deterministic, evenly spread probe days out of the training split."""
    return np.unique(np.linspace(0, n_train - 1, min(k, n_train)).astype(int))


def _probe(agent, prices, days, seed, scenarios, out_dir,
           cvar_alpha: float = 0.1, env_cfg: EnvConfig | None = None) -> dict:
    """Deterministic validation probe on fixed scenarios shared by all runs."""
    from utils.risk import cvar_worst

    env = C.make_env(prices, env_cfg or EnvConfig(), seed=seed, split="validation")
    cost, viol, run_v, gaps, lows = [], [], [], [], []
    for d in days:
        scenario = {key: value[int(d)] for key, value in scenarios.items()}
        ep = C.rollout_episode(env, agent, int(d), deterministic=True,
                               scenario=scenario)
        cost.append(ep.get('total_cost_cny', ep['charging_cost_cny']))
        viol.append(ep["violation_kwh"])
        run_v.append(ep["run_violation_kwh"])
        gaps.append(ep["departure_gap_kwh"])
        lows.append(ep["low_soc_hours"])
    cost = np.asarray(cost, dtype=np.float64)
    viol = np.asarray(viol, dtype=np.float64)
    return dict(cost=float(cost.mean()), violation=float(viol.mean()),
                run_violation=float(np.mean(run_v)),
                departure_gap=float(np.mean(gaps)),
                low_soc_hours=float(np.mean(lows)),
                cost_cvar=cvar_worst(cost, cvar_alpha),
                violation_cvar=cvar_worst(viol, cvar_alpha),
                session_cost=cost, session_violation=viol)


def score_probe(ev: dict, sigma: float | None,
                alpha: float | None = None,
                feas_tol: float = 1e-9) -> float:
    """Composite score of one probe; lower is better.

    `sigma is None` selects the constraint-native rule (feasible-first), used
    for methods whose objective is a hard constraint rather than a penalty.
    `alpha` switches from the mean to the WORST-tail CVaR (upper tail) --
    decision 5: the risk-distorted runs are scored on their own objective.
    """
    if alpha is not None and "cost_cvar" in ev:
        cost, viol = ev["cost_cvar"], ev["violation_cvar"]
    else:
        cost, viol = ev["cost"], ev["violation"]
    if sigma is None:
        bad = 0.0 if viol <= feas_tol else 1.0
        return bad * INFEASIBLE_PENALTY + cost
    return cost + float(sigma) * viol


def eval_ckpt_name(steps: int) -> str:
    return f"eval_{int(steps):07d}"


def train_one(name: str, tcfg: TrainConfig, budget: int | None = None,
              seed: int | None = None, verbose: bool = True,
              overrides: dict | None = None, run_key: str | None = None,
              select_sigma: float | None = None,
              select_alpha: float | None = None) -> dict:
    key = run_key or name
    spec = C.RUN_SPECS[name]
    seed = tcfg.seed if seed is None else seed
    budget = int(budget or getattr(tcfg, spec["budget"]))
    train_prices, validation_prices, _ = C.load_splits(
        validation_fraction=tcfg.validation_fraction)
    env_cfg = C.env_config_for_run(name)
    env = C.make_env(train_prices, env_cfg, seed=seed, split="train")
    # the device is injected here so every config dataclass gets it uniformly
    ov = dict(overrides or {})
    ov.setdefault("device", tcfg.device)
    # Effective overrides = the run registry's own + the caller's. meta.json
    # must record the MERGED dict: storing only the caller's would hide values
    # that come from the registry (e.g. AL-SAC's delta_lambda), and then nobody
    # could tell afterwards which delta_lambda a reported number used.
    effective_ov = dict(C.RUN_SPECS.get(name, {}).get("overrides") or {})
    effective_ov.update(ov)
    agent = C.build_agent(name, seed=seed, overrides=ov)
    on_policy = spec["kind"] == "on"

    # Risk-distorted runs (cpw / cvar / wang) use the same CVaR probe score:
    # CVaR_alpha(cost) + sigma CVaR_alpha(violation); everything else
    # keeps the plain mean. `None` from tail_selection_alpha means "use means".
    # `select_alpha` pins the level explicitly, which is what a parameter sweep
    # needs so that every sweep point is scored by the same rule.
    if select_alpha is not None:
        sel_alpha = float(select_alpha)
    elif tcfg.selection == "objective":
        sel_alpha = C.tail_selection_alpha(name, agent)
    else:
        sel_alpha = None
    prob_alpha = sel_alpha if sel_alpha is not None else 0.1

    probe_days = _train_eval_days(C.session_count("validation"), tcfg.eval_days)
    validation_scenarios = C.load_scenarios("validation", tcfg.out_dir, tcfg)
    out = C.run_dir(tcfg, key)

    ep_rows: list[tuple] = []
    ev_rows: list[dict] = []

    total, episode = 0, 0
    next_eval = tcfg.eval_every
    t0 = time.time()

    while total < budget:
        state = env.reset()                       # random training day
        done = False
        info: dict = {}
        while not done and total < budget:
            a = agent.select_action(state, deterministic=False)
            s2, r, c, done, info = env.step(a)
            agent.store(state, info["action_applied"], r, c, s2, done)
            if not on_policy:
                step_no = total + 1
                if step_no >= tcfg.warmup_steps and \
                        step_no % tcfg.train_every == 0:
                    agent.update()
            state = s2
            total += 1

        episode += 1
        # Only log COMPLETED episodes: when the budget cuts an episode short,
        # `done` is False and `info` carries no "episode" block. Logging it
        # anyway would put a NaN into the curve files.
        ep = info.get("episode")
        if ep is not None and episode % tcfg.log_every == 0:
            ep_rows.append((total, ep.get('total_cost_cny', ep['charging_cost_cny']),
                            ep["violation_kwh"]))

        if on_policy:
            agent.update()                        # fires at episode boundaries

        if total >= next_eval:
            ev = _probe(agent, validation_prices, probe_days,
                        tcfg.validation_scenario_seed, validation_scenarios,
                        tcfg.out_dir, cvar_alpha=prob_alpha, env_cfg=env_cfg)
            sig = select_sigma
            if sig is None and tcfg.selection == "objective":
                sig = C.selection_sigma(name, agent)
            ev_rows.append(dict(steps=total, sigma=sig,
                                lam=float(getattr(agent, "lam", 0.0)), **ev))
            # keep EVERY probe so the rule can be re-applied offline
            agent.save(C.ckpt_path(tcfg, key, eval_ckpt_name(total)))
            next_eval += tcfg.eval_every
            if verbose:
                print(f"    {key:<14} {total:>7} steps | probe cost "
                      f"{ev['cost']:+.4f} CNY | viol {ev['violation']:7.4f} kWh "
                      f"| sigma {sig if sig is None else round(sig, 4)} "
                      f"| {time.time() - t0:6.1f}s", flush=True)

    # The reporting checkpoint is always the final training checkpoint.
    agent.save(C.ckpt_path(tcfg, key, "last"))
    final_lambda = float(getattr(agent, "lam", 0.0))
    final_alpha = float(getattr(agent, "alpha", 0.0))
    validation_result = C.evaluate(
        agent, validation_prices, env_cfg=env_cfg,
        seed=tcfg.validation_scenario_seed, deterministic=True,
        split="validation", out_dir=tcfg.out_dir,
        scenarios=validation_scenarios)

    np.savez_compressed(
        os.path.join(out, "train_log.npz"),
        steps=np.array([r[0] for r in ep_rows], dtype=np.int64),
        cost=np.array([r[1] for r in ep_rows], dtype=np.float64),
        violation=np.array([r[2] for r in ep_rows], dtype=np.float64))
    if ev_rows:
        np.savez_compressed(
            os.path.join(out, "eval_log.npz"),
            steps=np.array([r["steps"] for r in ev_rows], dtype=np.int64),
            cost=np.array([r["cost"] for r in ev_rows], dtype=np.float64),
            violation=np.array([r["violation"] for r in ev_rows], dtype=np.float64),
            cost_cvar=np.array([r["cost_cvar"] for r in ev_rows], dtype=np.float64),
            violation_cvar=np.array([r["violation_cvar"] for r in ev_rows],
                                    dtype=np.float64),
            session_cost=np.stack([r["session_cost"] for r in ev_rows]),
            session_violation=np.stack([r["session_violation"] for r in ev_rows]),
            sigma=np.array([np.nan if r["sigma"] is None else r["sigma"]
                            for r in ev_rows], dtype=np.float64),
            lam=np.array([r["lam"] for r in ev_rows], dtype=np.float64),
            score=np.array([score_probe(r, C.selection_sigma(name, agent), sel_alpha)
                            for r in ev_rows], dtype=np.float64),
            # provenance: `cvar_tail` == CVAR_TAIL means the *_cvar columns are
            # the UPPER (worst) tail. Files written before 2026-09-23 lack this
            # key and hold the inverted (best-tail) values -- see reselect.py.
            cvar_alpha=np.float64(prob_alpha),
            cvar_tail=np.array(CVAR_TAIL))

    splits = C.load_splits(validation_fraction=tcfg.validation_fraction)
    train_dates = C._SPLIT_CONTEXT[id(splits["train"][0])]["dates"]
    validation_dates = C._SPLIT_CONTEXT[id(splits["validation"][0])]["dates"]
    test_dates = C._SPLIT_CONTEXT[id(splits["test"][0])]["dates"]
    meta = dict(name=name, run_key=key, label=spec["label"], budget=int(budget),
                seed=int(seed), warmup_steps=tcfg.warmup_steps,
                train_every=tcfg.train_every, eval_every=tcfg.eval_every,
                eval_days=int(len(probe_days)), selection=tcfg.selection,
                selection_alpha=sel_alpha,
                overrides=dict(effective_ov),
                effective_agent_config=dict(vars(agent.cfg)),
                effective_env_config=dict(vars(env_cfg)),
                code_version=C.code_version(),
                episodes=int(episode), env_steps=int(total),
                wall_seconds=float(time.time() - t0),
                final_lambda=final_lambda,
                final_alpha=final_alpha,
                reported_checkpoint="last.pt",
                validation_metrics={k: float(validation_result[k]) for k in
                                    ("mean_cost", "mean_violation", "run_violation_mean",
                                     "departure_gap_mean", "P0", "P0_24", "P1_2",
                                     "P2_4", "max_departure_gap", "max_daily_violation",
                                     "cvar95_violation", "var95_violation",
                                     "low_soc_hours_mean")},
                violation_tolerance_kwh=tcfg.violation_tolerance_kwh,
                split_dates={"train": [train_dates[0], train_dates[-1]],
                             "validation": [validation_dates[0], validation_dates[-1]],
                             "test": [test_dates[0], test_dates[-1]]},
                validation_sessions=C.session_count("validation"),
                test_sessions=C.session_count("test"),
                scenario_seeds={"validation": tcfg.validation_scenario_seed,
                                "test": tcfg.test_seed},
                scenario_files={
                    "validation": os.path.relpath(
                        C.scenario_file("validation", tcfg.out_dir), C.ROOT),
                    "test": os.path.relpath(
                        C.scenario_file("test", tcfg.out_dir), C.ROOT)})
    if name.startswith('e7_'):
        import e7_spec
        meta['e7_provenance'] = dict(protocol_sha256=e7_spec.protocol_sha256(),
                                     setting=spec['e7_setting'],
                                     full_protocol=e7_spec.load_protocol())
    if name.startswith('e61_'):
        import e61_spec
        meta['e61_provenance'] = dict(protocol_sha256=e61_spec.protocol_sha256(),
                                      full_protocol=e61_spec.load_protocol())
    with open(os.path.join(out, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    if verbose:
        print(f"  [{key}] done: {total} env steps / {episode} episodes / "
              f"{meta['wall_seconds']:.1f}s -> {out}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="alsac",
                    help="comma list, or 'all' (default: alsac)")
    ap.add_argument("--budget", type=int, default=None,
                    help="override the per-run env-step budget")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--selection", default=None,
                    choices=["objective", "feasible_first"])
    ap.add_argument("--override", action="append", default=[],
                    metavar="KEY=VALUE",
                    help="patch the agent config, repeatable, "
                         "e.g. --override delta_lam=0.5 --override mult_lr=1e-3")
    ap.add_argument("--device", default=None,
                    help="cpu | cuda | cuda:0 ... "
                         "(default: $V2G_DEVICE or 'cpu')")
    ap.add_argument("--out-key", default=None,
                    help="write into <out-dir>/<out-key> instead of <runs[0]>, "
                         "used when one run key is trained many times")
    args = ap.parse_args()

    overrides: dict = {}
    for kv in args.override:
        key, sep, val = kv.partition("=")
        if not sep:
            raise SystemExit(f"--override expects KEY=VALUE, got {kv!r}")
        try:
            parsed: object = float(val)
        except ValueError:
            parsed = val
        overrides[key.strip()] = parsed

    tcfg = TrainConfig()
    if args.out_dir:
        tcfg.out_dir = args.out_dir
    if args.selection:
        tcfg.selection = args.selection
    tcfg.device = (args.device or os.environ.get("V2G_DEVICE")
                   or tcfg.device)
    runs = ORDER if args.runs == "all" else [r.strip() for r in args.runs.split(",")]

    print(f"training {len(runs)} run(s): {runs} | selection={tcfg.selection}"
          f" | device={tcfg.device}"
          + (f" | overrides={overrides}" if overrides else ""), flush=True)
    results = []
    for name in runs:
        print(f"== {name} ({C.RUN_SPECS[name]['label']}) ==", flush=True)
        results.append(train_one(name, tcfg, budget=args.budget, seed=args.seed,
                                 overrides=overrides or None,
                                 run_key=args.out_key))
    print(f"\nall done in {sum(r['wall_seconds'] for r in results):.1f}s")


if __name__ == "__main__":
    main()

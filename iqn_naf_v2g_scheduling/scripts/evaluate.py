"""Evaluate final checkpoints on common session scenarios and write E1/E2/E4 tables."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.stats import t as student_t

import common as C
from config import TrainConfig


TABLE4_FIELDS = (
    "run", "algorithm", "seed", "n_sessions", "mean_cost_cny",
    "mean_net_energy_kwh", "mean_purchase_kwh", "mean_sale_kwh",
    "mean_arrival_soc_kwh", "mean_departure_soc_kwh", "mean_violation_kwh",
    "run_violation_mean", "departure_gap_mean", "compliant", "checkpoint",
)
TABLE5_FIELDS = (
    "run", "algorithm", "seed", "n_sessions", "mean_purchase_kwh",
    "mean_sale_kwh", "mean_net_energy_kwh", "identity_rhs_kwh",
    "energy_identity_abs_error_kwh",
)
TABLE8_FIELDS = (
    "run", "algorithm", "seed", "n_sessions", "P0", "P0_24", "P1_2",
    "P2_4", "max_departure_gap", "max_daily_violation",
    "cvar95_violation", "var95_violation", "low_soc_hours_mean",
    "run_violation_mean", "departure_gap_mean", "mean_violation_kwh",
)


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as source:
            return json.load(source)
    except (OSError, json.JSONDecodeError):
        return {}


def label(name: str, meta: dict | None = None) -> str:
    return (meta or {}).get("label") or C.RUN_SPECS.get(name, {}).get("label", name)


def load_agent(name: str, run_dir: str, device: str):
    meta = _read_json(os.path.join(run_dir, "meta.json"))
    if not meta:
        return None, meta
    overrides = dict(meta.get("overrides") or {})
    overrides["device"] = device
    agent = C.build_agent(meta.get("name", name), seed=int(meta.get("seed", 0)),
                          overrides=overrides)
    checkpoint = os.path.join(run_dir, "last.pt")
    if not os.path.isfile(checkpoint):
        return None, meta
    agent.load(checkpoint)
    return agent, meta


def _write_csv(path: str, rows: list[dict], fields: tuple[str, ...] | None = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if fields is None:
        fields = tuple(rows[0]) if rows else ()
    with open(path, "w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _session_summary(name: str, run_label: str, seed: int,
                     result: dict, checkpoint: str) -> dict:
    return dict(
        run=name, algorithm=run_label, seed=seed,
        n_sessions=len(result["cost"]), mean_cost_cny=result["mean_cost"],
        mean_net_energy_kwh=float(np.mean(result["purchase"] - result["sale"])),
        mean_purchase_kwh=float(np.mean(result["purchase"])),
        mean_sale_kwh=float(np.mean(result["sale"])),
        mean_arrival_soc_kwh=float(np.mean(result["arrival_soc"])),
        mean_departure_soc_kwh=float(np.mean(result["departure_soc"])),
        mean_violation_kwh=result["mean_violation"],
        run_violation_mean=result["run_violation_mean"],
        departure_gap_mean=result["departure_gap_mean"],
        compliant=result["mean_violation"] <= TrainConfig().violation_tolerance_kwh,
        checkpoint=checkpoint)


def _energy_row(summary: dict) -> dict:
    rhs = (24.0 - summary["mean_arrival_soc_kwh"] -
           summary["departure_gap_mean"])
    net = summary["mean_purchase_kwh"] - summary["mean_sale_kwh"]
    return dict(run=summary["run"], algorithm=summary["algorithm"],
                seed=summary["seed"], n_sessions=summary["n_sessions"],
                mean_purchase_kwh=summary["mean_purchase_kwh"],
                mean_sale_kwh=summary["mean_sale_kwh"],
                mean_net_energy_kwh=net, identity_rhs_kwh=rhs,
                energy_identity_abs_error_kwh=abs(net - rhs))


def _tail_row(name: str, run_label: str, seed: int, result: dict) -> dict:
    return dict(run=name, algorithm=run_label, seed=seed,
                n_sessions=len(result["cost"]),
                **{key: result[key] for key in (
                    "P0", "P0_24", "P1_2", "P2_4", "max_departure_gap",
                    "max_daily_violation", "cvar95_violation", "var95_violation",
                    "low_soc_hours_mean", "run_violation_mean", "departure_gap_mean")},
                mean_violation_kwh=result["mean_violation"])


def evaluate_into(tcfg: TrainConfig, runs: list[str], scenario_dir: str,
                  device: str, tag: str = "last") -> tuple[list[dict], dict]:
    if any(name.startswith('e7_') for name in runs):
        raise ValueError('E7 has separate physics/cost/transfer audits. Use scripts/evaluate_e7.py instead of the legacy Table 4 evaluator.')
    splits = C.load_splits(validation_fraction=tcfg.validation_fraction)
    test_prices = splits["test"][0]
    scenarios = C.load_scenarios("test", scenario_dir, tcfg)
    seed_dir = os.path.join(C.ROOT, tcfg.out_dir)
    os.makedirs(seed_dir, exist_ok=True)
    summary_rows, energy_rows, tail_rows = [], [], []
    daily = {}
    results = {}

    for name in runs:
        run_dir = C.run_dir(tcfg, name)
        agent, meta = load_agent(name, run_dir, device)
        if agent is None:
            print(f"[skip] {name}: no completed last.pt in {run_dir}")
            continue
        if tag != "last":
            print(f"[warn] E2 protocol reports last.pt; ignoring requested tag={tag!r}")
        result = C.evaluate(
            agent, test_prices, env_cfg=C.env_config_for_run(name, meta), seed=tcfg.test_seed,
            deterministic=True, split="test", out_dir=scenario_dir,
            scenarios=scenarios, record_all=True)
        run_label = label(name, meta)
        result["label"] = run_label
        results[name] = result
        summary = _session_summary(name, run_label, int(meta["seed"]), result,
                                   "last.pt")
        summary_rows.append(summary)
        energy_rows.append(_energy_row(summary))
        tail_rows.append(_tail_row(name, run_label, int(meta["seed"]), result))
        daily[f"{name}__cost"] = result["cost"]
        daily[f"{name}__violation"] = result["violation"]
        daily[f"{name}__run_violation"] = result["run_violation"]
        daily[f"{name}__departure_gap"] = result["departure_gap"]
        _write_csv(os.path.join(seed_dir, f"test_hourly_{name}.csv"),
                   result["hourly_rows"])
        _write_csv(os.path.join(seed_dir, f"test_sessions_{name}.csv"),
                   result["session_rows"])
        print(f"{name:<30} cost {result['mean_cost']:+.4f} CNY/session | "
              f"violation {result['mean_violation']:.4f} | "
              f"gap {result['departure_gap_mean']:.4f} | "
              f"CVaR95 {result['cvar95_violation']:.4f}", flush=True)

    pp = C.baseline_plug_and_play(test_prices, seed=tcfg.test_seed,
                                  split="test", scenarios=scenarios,
                                  out_dir=scenario_dir, record_all=True)
    oracle = C.baseline_oracle(test_prices, split="test", out_dir=scenario_dir,
                               scenarios=scenarios, record_all=True)
    for name, result in (("unmanaged_charge", pp), ("oracle", oracle)):
        run_label = "Unmanaged charging" if name == "unmanaged_charge" else "LP oracle"
        result["label"] = run_label
        results[name] = result
        summary = _session_summary(name, run_label, -1, result, "analytic")
        summary_rows.append(summary)
        energy_rows.append(_energy_row(summary))
        tail_rows.append(_tail_row(name, run_label, -1, result))
        daily[f"{name}__cost"] = result["cost"]
        daily[f"{name}__violation"] = result["violation"]
        daily[f"{name}__run_violation"] = result["run_violation"]
        daily[f"{name}__departure_gap"] = result["departure_gap"]
        _write_csv(os.path.join(seed_dir, f"test_hourly_{name}.csv"),
                   result["hourly_rows"])
        _write_csv(os.path.join(seed_dir, f"test_sessions_{name}.csv"),
                   result["session_rows"])

    C.save_npz(os.path.join(seed_dir, "test_daily.npz"), **daily)
    _write_csv(os.path.join(seed_dir, "table4.csv"), summary_rows, TABLE4_FIELDS)
    _write_csv(os.path.join(seed_dir, "table5_energy.csv"), energy_rows, TABLE5_FIELDS)
    _write_csv(os.path.join(seed_dir, "table8_tail.csv"), tail_rows, TABLE8_FIELDS)
    for summary in energy_rows:
        if summary["energy_identity_abs_error_kwh"] >= 1e-6:
            raise AssertionError(f"energy accounting failed for {summary['run']}: {summary}")
    return summary_rows, daily


def _mean_std_ci(values: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    std = float(values.std(ddof=1)) if values.size > 1 else 0.0
    if values.size > 1:
        half = float(student_t.ppf(0.975, values.size - 1) * std / np.sqrt(values.size))
    else:
        half = 0.0
    return mean, std, mean - half, mean + half


def aggregate_seeds(base: str, seed_rows: dict[int, list[dict]]) -> None:
    seeds = sorted(seed_rows)
    by_run: dict[str, list[dict]] = {}
    for seed, rows in seed_rows.items():
        for row in rows:
            by_run.setdefault(row["run"], []).append(row)
    aggregate_rows = []
    for run, rows in by_run.items():
        if run not in ("oracle", "unmanaged_charge") and len(rows) != len(seeds):
            raise ValueError(f"{run} has {len(rows)} rows; expected one for each of {len(seeds)} seeds")
        numeric = ("mean_cost_cny", "mean_net_energy_kwh", "mean_purchase_kwh",
                   "mean_sale_kwh", "mean_arrival_soc_kwh", "mean_departure_soc_kwh",
                   "mean_violation_kwh", "run_violation_mean", "departure_gap_mean")
        out = dict(run=run, algorithm=rows[0]["algorithm"], n_seeds=len(rows),
                   seeds=";".join(str(row["seed"]) for row in rows))
        for metric in numeric:
            mean, std, low, high = _mean_std_ci(np.array([row[metric] for row in rows]))
            out[f"{metric}_mean"] = mean
            out[f"{metric}_std"] = std
            out[f"{metric}_ci95_low"] = low
            out[f"{metric}_ci95_high"] = high
        out["compliant"] = out["mean_violation_kwh_mean"] <= TrainConfig().violation_tolerance_kwh
        aggregate_rows.append(out)
    order = {key: idx for idx, key in enumerate(C.RUN_SPECS)}
    aggregate_rows.sort(key=lambda row: order.get(row["run"], 10000))
    out_dir = os.path.join(C.ROOT, base)
    _write_csv(os.path.join(out_dir, "table4_seeds.csv"), aggregate_rows)

    tail_by_run: dict[str, list[dict]] = {}
    energy_by_run: dict[str, list[dict]] = {}
    for seed in seeds:
        root = os.path.join(C.ROOT, base, f"seed{seed}")
        for filename, target in (("table8_tail.csv", tail_by_run),
                                 ("table5_energy.csv", energy_by_run)):
            with open(os.path.join(root, filename), newline="", encoding="utf-8-sig") as source:
                for row in csv.DictReader(source):
                    target.setdefault(row["run"], []).append(row)

    tail_fields = ("P0", "P0_24", "P1_2", "P2_4", "max_departure_gap",
                   "max_daily_violation", "cvar95_violation", "var95_violation",
                   "low_soc_hours_mean", "run_violation_mean", "departure_gap_mean",
                   "mean_violation_kwh")
    tail_aggregate = []
    for run, rows in tail_by_run.items():
        row = dict(run=run, algorithm=rows[0]["algorithm"], n_seeds=len(rows))
        for field in tail_fields:
            values = np.array([float(item[field]) for item in rows])
            mean, std, low, high = _mean_std_ci(values)
            row.update({f"{field}_mean": mean, f"{field}_std": std,
                        f"{field}_ci95_low": low, f"{field}_ci95_high": high})
        row["max_departure_gap_all_seeds"] = max(
            float(item["max_departure_gap"]) for item in rows)
        tail_aggregate.append(row)
    _write_csv(os.path.join(out_dir, "table8_tail_seeds.csv"), tail_aggregate)

    energy_aggregate = []
    for run, rows in energy_by_run.items():
        row = dict(run=run, algorithm=rows[0]["algorithm"], n_seeds=len(rows))
        for field in TABLE5_FIELDS[4:]:
            vals = np.array([float(item[field]) for item in rows])
            mean, std, low, high = _mean_std_ci(vals)
            row.update({f"{field}_mean": mean, f"{field}_std": std,
                        f"{field}_ci95_low": low, f"{field}_ci95_high": high})
        energy_aggregate.append(row)
    _write_csv(os.path.join(out_dir, "table5_energy_seeds.csv"), energy_aggregate)
    print(f"wrote seed aggregates to {out_dir}")


def discover_runs(base_dir: str, seed: int) -> list[str]:
    path = os.path.join(C.ROOT, base_dir, f"seed{seed}")
    if not os.path.isdir(path):
        return []
    return sorted(name for name in os.listdir(path)
                  if os.path.isfile(os.path.join(path, name, "last.pt")) and
                  os.path.isfile(os.path.join(path, name, "meta.json")))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="last", help="E2 uses last.pt")
    parser.add_argument("--runs", default=None, help="comma-separated run keys")
    parser.add_argument("--study", choices=("e3", "e5-full-grid"), default=None,
                        help="evaluate a named run group")
    parser.add_argument("--out-dir", default="results_remote")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument("--device", default=os.environ.get("V2G_DEVICE", "cpu"))
    args = parser.parse_args()
    if args.runs and args.study:
        parser.error("choose only one of --runs and --study")
    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    base = args.out_dir
    cfg = TrainConfig(out_dir=base, device=args.device)
    C.prepare_scenario_files(base, cfg)
    seed_rows: dict[int, list[dict]] = {}
    start = time.time()
    for seed in seeds:
        seed_cfg = TrainConfig(out_dir=os.path.join(base, f"seed{seed}"),
                               seed=seed, device=args.device)
        runs = ([item.strip() for item in args.runs.split(",") if item.strip()]
                if args.runs else
                (list(C.E3_RUNS) if args.study == "e3" else
                 (list(C.E5_FULL_GRID_RUNS) if args.study == "e5-full-grid" else
                  discover_runs(base, seed))))
        if not runs:
            print(f"[skip] seed {seed}: no completed checkpoint directories")
            continue
        print(f"\n===== seed {seed}: {len(runs)} run(s), test last checkpoints =====")
        rows, _ = evaluate_into(seed_cfg, runs, base, args.device, args.tag)
        seed_rows[seed] = rows
    if seed_rows:
        aggregate_seeds(base, seed_rows)
    print(f"evaluation complete in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()

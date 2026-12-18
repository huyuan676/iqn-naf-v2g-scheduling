"""Launch a named group or explicit run keys through the shared run driver.

Examples:
    python scripts/run_study.py --list
    python scripts/run_study.py --study iqnnaf-sigma --seeds 42,43,44 --devices cuda:0,cuda:1
    python scripts/run_study.py --runs iqnnaf_fix_s08,sac_s08 --budget-off 200000 --dry-run
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
for path in (SCRIPTS, ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

import common as C  # noqa: E402


STUDIES: dict[str, list[str]] = {
    "paper-five": list(C.RT_ALGORITHMS),
    "iqnnaf-fix": list(C.FIX_RUNS_ALL),
    "iqnnaf-sigma": list(C.IQNNAF_FIX_SIGMA_RUNS) + list(C.SIGMA_REFINE_RUNS),
    "iqnnaf-xi": list(C.XI_SWEEP_RUNS) + list(C.XI_REFINE_RUNS),
    "iqnsac-sigma": list(C.IQNSAC_SIGMA_RUNS),
    "ablation-s08": list(C.ABLATION_RUNS),
    "same-sigma-s08": ["iqnnaf_fix_s08", "naf_s08", "iqnsac_s08",
                       "sac_s08", "ddpg_s08"],
    "same-sigma-s075": list(C.SAME_SIGMA_075_RUNS),
    "main-table": list(C.MAIN_TABLE_RUNS),
    "xi-and-cpo": list(C.XI_AND_CPO_RUNS),
    "e5-iqnnaf-grid": list(C.E5_IQNNAF_GRID_RUNS),
    "e5-baseline-grid": list(C.E5_BASELINE_GRID_RUNS),
    "e5-full-grid": list(C.E5_FULL_GRID_RUNS),
    "e6": list(C.E6_RUNS),
    "e61": list(C.E61_RUNS),
    "e3": list(C.E3_RUNS),
    "all-registered": list(C.RUN_SPECS),
}


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _csv_ints(value: str, arg_name: str) -> list[int]:
    try:
        parsed = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"{arg_name} must be comma-separated integers") from exc
    if not parsed:
        raise argparse.ArgumentTypeError(f"{arg_name} cannot be empty")
    if len(set(parsed)) != len(parsed):
        raise argparse.ArgumentTypeError(f"{arg_name} contains duplicate values")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="list named studies and registered run keys")
    select = parser.add_mutually_exclusive_group()
    select.add_argument("--study", help="named study; multiple names may be comma-separated")
    select.add_argument("--runs", help="explicit comma-separated run keys")
    parser.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9",
                        help="comma-separated seeds (default: 0..9 per E2)")
    parser.add_argument("--budget-off", type=int, default=200_000, help="steps per off-policy run")
    parser.add_argument("--budget-on", type=int, default=800_000, help="steps per on-policy run")
    parser.add_argument("--procs", type=int, default=1, help="concurrent training processes")
    parser.add_argument("--device", default=None, help="single device, e.g. cpu or cuda:0")
    parser.add_argument("--devices", default=None, help="round-robin devices, e.g. cuda:0,cuda:1")
    parser.add_argument("--out-dir", default="results_sessions_e1",
                        help="output directory under this package")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", help="skip runs with a completed meta.json")
    args = parser.parse_args()

    if args.list:
        print("Named studies:")
        for name, runs in STUDIES.items():
            print(f"  {name:<20} {len(_unique(runs)):>3} runs: {','.join(_unique(runs))}")
        print(f"\nRegistered keys ({len(C.RUN_SPECS)}):")
        for name in C.RUN_SPECS:
            print(f"  {name}")
        return 0

    if args.budget_off <= 0 or args.budget_on <= 0 or args.procs <= 0:
        parser.error("budgets and --procs must be positive")
    seeds = _csv_ints(args.seeds, "--seeds")
    if args.runs:
        runs = [item.strip() for item in args.runs.split(",") if item.strip()]
    elif args.study:
        names = [item.strip() for item in args.study.split(",") if item.strip()]
        unknown = sorted(set(names) - STUDIES.keys())
        if unknown:
            parser.error(f"unknown study {unknown}; use --list")
        runs = _unique([key for name in names for key in STUDIES[name]])
    else:
        parser.error("choose --study or --runs; use --list to inspect available groups")
    if not runs:
        parser.error("selection contains no run keys")
    unknown_runs = sorted(set(runs) - C.RUN_SPECS.keys())
    if unknown_runs:
        parser.error(f"unknown run keys {unknown_runs}; use --list")
    if args.devices and args.device:
        parser.error("use only one of --device and --devices")

    command = [sys.executable, os.path.join(SCRIPTS, "run_all.py"),
               "--runs", ",".join(runs), "--seeds", ",".join(map(str, seeds)),
               "--budget-off", str(args.budget_off), "--budget-on", str(args.budget_on),
               "--procs", str(args.procs), "--out-dir", args.out_dir]
    if args.device:
        command += ["--device", args.device]
    if args.devices:
        command += ["--devices", args.devices]
    if args.dry_run:
        command.append("--dry-run")
    if args.skip_existing:
        command.append("--skip-existing")

    print(f"selected {len(runs)} run(s) x {len(seeds)} seed(s)")
    print("run keys: " + ", ".join(runs))
    return subprocess.run(command, cwd=ROOT, check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

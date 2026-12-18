"""Run the whole Phase 3 training matrix in parallel worker processes.

    python scripts/run_all.py                        # 100k off-policy, 400k CPO
    python scripts/run_all.py --budget 20000 --procs 4

Why a driver instead of six shells: AL-SAC is *latency*-bound on this CPU
(38 steps/s with 2 torch threads vs 35 steps/s with 16), so running the runs
concurrently costs almost nothing in throughput while cutting wall-clock by
roughly the number of workers.

Sample budgets: the paper's Fig. 1/2 x-axis goes to 20e4 samples for the
off-policy methods and 8e5 for CPO. This pipeline is CPU-only, so the defaults
here are halved (10e4 / 40e4); pass --budget to change. The chosen budget is
recorded in each run's meta.json and drawn on the figures.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time

# Must be set before torch is imported anywhere (incl. in the workers).
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "scripts")
for p in (SCRIPTS, ROOT):          # top level: spawn children re-import this
    if p not in sys.path:          # module and must resolve `train` / `common`
        sys.path.insert(0, p)

DEFAULT_BUDGET = {"off": 100_000, "on": 400_000}


def _worker(job):
    name, budget, seed, out_dir, device, run_key = job
    import config
    import train
    tcfg = config.TrainConfig(out_dir=out_dir, device=device, seed=seed)
    t0 = time.time()
    try:
        meta = train.train_one(name, tcfg, budget=budget, seed=seed,
                               run_key=run_key, verbose=True)
    except Exception as exc:                       # noqa: BLE001
        # Never let one job's failure tear down the pool (imap_unordered
        # re-raises in the parent, which then terminates the siblings).
        import traceback
        return (run_key or name, -1.0, time.time() - t0,
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")
    return run_key or name, meta["wall_seconds"], time.time() - t0, None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=None)
    ap.add_argument("--budget", type=int, default=None,
                    help="uniform budget override for every run")
    ap.add_argument("--budget-off", type=int, default=DEFAULT_BUDGET["off"])
    ap.add_argument("--budget-on", type=int, default=DEFAULT_BUDGET["on"])
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0,
                    help="single seed; output goes straight into --out-dir")
    ap.add_argument("--seeds", default=None,
                    help="comma list, e.g. 42,43,44; output goes into "
                         "<out-dir>/seed<k>/<run> for each seed")
    ap.add_argument("--device", default=None,
                    help="cpu | cuda | cuda:0 ... (default: $V2G_DEVICE/cpu)")
    ap.add_argument("--devices", default=None,
                    help="comma list of devices to round-robin over, e.g. "
                         "cuda:0,cuda:1 -- use this on a multi-GPU box so the "
                         "workers do not all pile onto GPU 0")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the job list and exit without training")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a run whose <out-dir>/<run>/meta.json already "
                         "exists -- makes a restart after a crash resume "
                         "instead of redoing every finished run")
    args = ap.parse_args()

    sys.path.insert(0, SCRIPTS)
    import common as C

    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds
             else [args.seed])
    per_seed_dir = args.seeds is not None
    if args.devices:
        devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    else:
        devices = [args.device or os.environ.get("V2G_DEVICE", "cpu")]

    # `--runs all` (or omitting it) means every registered run key. Without the
    # explicit "all" branch the literal string became a run key and every worker
    # died with KeyError: 'all'.
    if not args.runs or args.runs.strip().lower() == "all":
        runs = list(C.RUN_SPECS)
    else:
        runs = [r.strip() for r in args.runs.split(",") if r.strip()]
    jobs = []
    skipped = 0
    k = 0
    for seed in seeds:
        sub = os.path.join(args.out_dir, f"seed{seed}") if per_seed_dir \
            else args.out_dir
        for name in runs:
            kind_budget = args.budget or (
                args.budget_on if C.RUN_SPECS[name]["kind"] == "on"
                else args.budget_off)
            if args.skip_existing and os.path.exists(
                    os.path.join(C.ROOT, sub, name, "meta.json")):
                skipped += 1
                continue
            jobs.append((name, kind_budget, seed, sub, devices[k % len(devices)],
                         name))
            k += 1

    print(f"launching {len(jobs)} job(s) with {args.procs} workers "
          f"(OMP_NUM_THREADS={os.environ['OMP_NUM_THREADS']}, "
          f"devices={devices})")
    for seed in seeds:
        sub = (os.path.join(args.out_dir, f"seed{seed}")
               if per_seed_dir else args.out_dir)
        print(f"  seed {seed:<4} -> {sub}   {len(runs)} run(s)")
    if skipped:
        print(f"  ({skipped} already finished job(s) skipped)")
    if args.dry_run:
        print("\n--dry-run: nothing was executed. Planned jobs:")
        for i, (n, b, s, sub, dev, _) in enumerate(jobs, 1):
            print(f"  {i:>3}. seed {s:<4} {n:<14} {b:>8} steps  {dev}  "
                  f"-> {sub}")
        return 0
    if not jobs:
        print("nothing to do")
        return 0
    C.prepare_scenario_files(args.out_dir)
    print(flush=True)

    t0 = time.time()
    n_ok = n_fail = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=min(args.procs, len(jobs))) as pool:
        for name, inner, outer, err in pool.imap_unordered(_worker, jobs):
            if err:
                n_fail += 1
                print(f"[FAIL] {name:<14} {err}", flush=True)
                continue
            n_ok += 1
            print(f"[done] {name:<14} train {inner:7.1f}s  "
                  f"elapsed {outer:7.1f}s", flush=True)

    print(f"\n{'-' * 62}")
    print(f"finished {n_ok} ok, {n_fail} failed, "
          f"{time.time() - t0:.1f}s wall-clock (total)")
    if n_fail:
        print("re-run with --skip-existing to retry only what is missing")
    else:
        print("-> next: tar the results up and fetch them back "
              "(guide step 7)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

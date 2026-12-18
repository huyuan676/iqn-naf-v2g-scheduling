# IQN-NAF EV scheduling paper: code and experimental data

This repository contains the training and evaluation code for IQN-NAF and the
comparison schedulers, the fixed single-vehicle scenarios, a price-only hourly
series, and the compact seed-level results used for Tables 2–3 and Figures 4–8
of the manuscript. It does not include trained checkpoints or the original
Gridwatch load record. The included result tables let you regenerate the reported
summary tables and figures without downloading the large training outputs.

## Environment

The pinned environment is Python 3.10.16 with NumPy 1.26.4, PyTorch 2.5.1 /
CUDA 12.1, pandas 2.2.3, SciPy 1.14.1, Matplotlib 3.9.2, Gymnasium 0.29.1,
Stable-Baselines3 2.4.1 and SB3-Contrib 2.4.1. These pins provide a reproducible
reference environment; historical run metadata did not preserve a complete
package lock, so they should not be interpreted as an exact archived `pip freeze`.

Create the environment with:

```bash
conda env create -f environment.yml
conda activate iqn-naf-paper
```

For CPU-only work, replace the CUDA-enabled PyTorch packages in `environment.yml`
with a CPU build of PyTorch 2.5.1.

## Recreate the released tables and figures

From the repository root, run:

```bash
python scripts/reproduce_paper.py
```

The script writes `derived/table2_single_vehicle.csv`,
`derived/table3_fleet.csv`, and Figures 4–8 in both PNG and PDF under
`derived/figures/`. Figures are regenerated from the included seed-level result
files. Fig. 5 uses the selected three-session trajectory. Table 2's MPC row is a
published summary because its ten individual forecast-noise runs were not present
in the archived result bundle.

## Retrain and evaluate the single-vehicle methods

The paper's main learned methods are run with 200,000 environment steps and seeds
0–9. The following command trains DDPG, SAC, NAF, IQN-NAF, IQN-SAC, TQC and AL-SAC
on one GPU (change `--device` as needed):

```bash
python scripts/run_study.py --runs ddpg_s08,sac_s08,naf_s08,iqnnaf_xi08_s08,iqnsac_s08,e3_tqc_w0p8,e3_alsac_multlr_1e4 --seeds 0,1,2,3,4,5,6,7,8,9 --budget-off 200000 --procs 1 --device cuda:0 --out-dir results_sessions_e1
```

Then evaluate the final checkpoints on the fixed test scenarios:

```bash
python scripts/evaluate.py --runs ddpg_s08,sac_s08,naf_s08,iqnnaf_xi08_s08,iqnsac_s08,e3_tqc_w0p8,e3_alsac_multlr_1e4 --seeds 0,1,2,3,4,5,6,7,8,9 --device cuda:0 --out-dir results_sessions_e1
```

The scripts save checkpoints and logs in the chosen output directory. Training
results will vary slightly with hardware, library builds and nondeterministic GPU
operations; seed-level comparisons should therefore be recomputed after retraining.

## Gridwatch input and fleet feedback

The source load is not included. In the final manuscript it is reference **[35]**
([Gridwatch download page](https://www.gridwatch.templar.co.uk/download.php); the manuscript's [31] is a different reference). Obtain
the 5-minute demand series from the source cited there, retain the timestamp and
demand fields locally, and run:

```bash
python scripts/build_price_series.py --input local_data/gridwatch_demand_5min.csv --price-out data/price_series.csv --full-out local_data/realtime_price_full.csv
```

Preprocessing follows the paper: average 5-minute observations into hourly
values; interpolate missing hours; construct the Sichuan TOU component; calculate
the same-hour-across-days variance and first difference; z-score the load,
variance and difference; min–max scale their sum to the floating-price component;
and blend the components equally. The full-window statistics used by the
single-vehicle price sequence are retained for exact protocol reproduction. The
script writes the stripped price series to `--price-out`; its optional full output
contains processed load-derived fields and is meant to stay local. `local_data/`
is git-ignored.

To rerun the Scheme-B fleet feedback analysis, first retrain/load the required
checkpoints, generate the local full processed series, and point the code to it:

```bash
export V2G_GRIDWATCH_PROCESSED_CSV=local_data/realtime_price_full.csv
python scripts/run_e10_closed_loop.py --help
```

The fixed fleet results supplied here can reproduce Table 3/Fig. 6 without source
load access. Re-running the underlying fleet simulation requires the locally
obtained load data and checkpoints.

## File-to-paper map

| Repository item | Paper location / use |
|---|---|
| `agents/iqn_naf.py`, `agents/networks.py`, `utils/risk.py` | Section 3: IQN-NAF, NAF critic and quantile distortion |
| `agents/naf.py`, `agents/ddpg.py`, `agents/sac_penalty.py`, `agents/iqn_sac.py`, `agents/tqc_agent.py`, `agents/alsac.py` | Section 4: comparison methods |
| `envs/session_ev_charging_env.py`, `config.py` | Sections 2 and 4; vehicle constraints and training settings |
| `data/price_series.csv`, `data/scenarios/` | Section 4: tariff and fixed validation/test sessions |
| `data/results/single_vehicle_seed_results.csv` | Table 2 and Fig. 4 |
| `data/results/fig5_representative_sessions.csv` | Fig. 5 |
| `data/results/fig6_fleet_seed_results.csv`, `table3_fleet_summary.csv` | Table 3 and Fig. 6, Scheme B |
| `data/results/fig7_penalty_seed_results.csv` | Fig. 7, penalty sensitivity |
| `data/results/fig8_risk_seed_results.csv` | Fig. 8, distortion comparison |
| `scripts/reproduce_paper.py` | Regenerates the released tables and Figures 4–8 |
| `scripts/build_price_series.py` | Rebuilds the price-only series from a user-provided source file |
| `LICENSE`, `DATA_LICENSE.md`, `CITATION.cff` | Code terms, data provenance and citation metadata |

## License and citation

Code is released under MIT. Scenario and experimental-result files authored for
this study are released under CC BY 4.0; the processed price series remains
subject to the upstream source terms. See `DATA_LICENSE.md`. Cite the paper using
`CITATION.cff`; no DOI or publication status is asserted here.

# Release data inventory

- `price_series.csv`: 577 complete days, hourly timestamps and the processed
  tariff `Ct` in CNY/kWh. No load measurements or load-derived columns are present.
- `scenarios/scenarios_validation.npz`: the fixed 79-session validation scenarios
  (seed 23456).
- `scenarios/scenarios_test.npz`: the fixed 174-session test scenarios
  (seed 12345).
- `results/single_vehicle_seed_results.csv`: ten-seed summaries used by Table 2
  and Fig. 4.
- `results/fig5_representative_sessions.csv`: hourly actions, energy and tariff
  for the three representative test sessions in Fig. 5.
- `results/fig6_fleet_seed_results.csv` and `table3_fleet_summary.csv`: selected
  per-seed and summarized Scheme-B fleet results used by Table 3 and Fig. 6.
- `results/fig7_penalty_seed_results.csv`: seed-level data for the six methods and
  three penalty settings in Fig. 7.
- `results/fig8_risk_seed_results.csv`: CPW, mirrored CPW and undistorted per-seed
  results for Fig. 8.
- `manuscript_figures/`: the final manuscript PNG images for direct
  comparison with generated figures.

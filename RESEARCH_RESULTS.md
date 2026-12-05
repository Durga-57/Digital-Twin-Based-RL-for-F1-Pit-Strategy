# Initial research results

Run: `constrained-20260918`. Exploratory development run, not a confirmatory result.

The field model uses sensitivity assumptions. These finishing positions cannot be compared directly with proprietary RSRL.

| Circuit | Method | Mean position ± SD | Legal runs |
|---|---|---:|---:|
| Bahrain | shaped | 20.00 ± 0.00 | 100% |
| Bahrain | unshaped | 19.85 ± 0.82 | 100% |
| Bahrain | fixed | 11.40 ± 1.73 | 100% |
| Bahrain | greedy | 8.65 ± 1.42 | 100% |
| Bahrain | historical_schedule | 9.60 ± 1.05 | 100% |
| Silverstone | shaped | 16.60 ± 0.87 | 100% |
| Silverstone | unshaped | 18.75 ± 1.64 | 100% |
| Silverstone | fixed | 7.40 ± 0.75 | 100% |
| Silverstone | greedy | 16.60 ± 0.88 | 100% |
| Silverstone | historical_schedule | 14.70 ± 0.86 | 100% |
| Monza | shaped | 19.90 ± 0.30 | 100% |
| Monza | unshaped | 16.43 ± 3.72 | 100% |
| Monza | fixed | 9.55 ± 0.94 | 100% |
| Monza | greedy | 16.65 ± 1.09 | 100% |
| Monza | historical_schedule | 11.75 ± 1.07 | 100% |

Baselines have one result per scenario; replicating them across agent seeds does not add independent samples.

| Circuit | Baseline | Shaped minus baseline | 95% paired bootstrap CI | p | Holm p |
|---|---|---:|---|---:|---:|
| Bahrain | fixed | 8.60 | [7.85, 9.30] | 0.25 | 1.0 |
| Bahrain | greedy | 11.35 | [10.70, 11.95] | 0.25 | 1.0 |
| Bahrain | historical_schedule | 10.40 | [9.95, 10.85] | 0.25 | 1.0 |
| Bahrain | unshaped | 0.15 | [0.00, 0.63] | 1.0 | 1.0 |
| Silverstone | fixed | 9.20 | [8.75, 9.65] | 0.25 | 1.0 |
| Silverstone | greedy | 0.00 | [0.00, 0.00] | 1.0 | 1.0 |
| Silverstone | historical_schedule | 1.90 | [1.45, 2.30] | 0.25 | 1.0 |
| Silverstone | unshaped | -2.15 | [-3.52, 0.00] | 0.5 | 1.0 |
| Monza | fixed | 10.35 | [9.95, 10.75] | 0.25 | 1.0 |
| Monza | greedy | 3.25 | [2.80, 3.65] | 0.25 | 1.0 |
| Monza | historical_schedule | 8.15 | [7.70, 8.60] | 0.25 | 1.0 |
| Monza | unshaped | 3.47 | [0.82, 7.70] | 0.25 | 1.0 |

Negative differences favor the shaped agent. Three training seeds give a minimum exact two-sided sign-flip p-value of 0.25. Bootstrap intervals and the seed-level test answer differently conditioned questions and should not be treated as confirmatory with this sample size.

| Validation race | Clean laps | MAE (s) | RMSE (s) |
|---|---:|---:|---:|
| 2023-Bahrain | 889 | 1.041 | 1.289 |
| 2023-Silverstone | 782 | 1.901 | 2.104 |
| 2023-Monza | 859 | 0.512 | 0.671 |

Current status: agent superiority, faster shaping convergence, improved balanced-surrogate fidelity and unseen-circuit generalization are **not established**.

See `RESEARCH.md` for protocol changes, held-out data limitations and reproduction commands.

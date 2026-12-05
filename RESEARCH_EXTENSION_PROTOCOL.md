# Research extensions: protocol recorded before the new RL run

Date: 19 September 2026. This is development research, not a confirmatory evaluation.

The supplied SAC 2025 paper already implements recurrent RL, TimeSHAP, VIPER and tree counterfactuals, and studies 14 tracks. It is not an unexplained single-track baseline. Its proprietary Mercedes simulator and baseline cannot be reproduced exactly from the paper alone. Our implementation is an open RSRL-inspired system, not a reproduction of the reported P5.33 result.

## Experiment A: causal online pace adaptation

Train/frozen calibration: 2022 Bahrain, Silverstone and Monza. Development evaluation: the already inspected 2023 races. Predict each clean lap using the frozen model plus a driver-specific residual offset from **previous completed clean laps only**. Update the offset after scoring that prediction, using fixed EWMA alpha=0.2. Reset all offsets between races. Compare exactly the same rows against frozen-model forecasts. Report MAE/RMSE/bias overall, per driver, per compound and per stint, plus a separately labeled post-warmup view.

This measures forecasting adaptation using observed race history. It does not supply future residual observations in simulated alternate strategies, validate race finishing positions, identify true fuel mass, or establish RL superiority. No wet/SC/pit forecasts are included. The 2023 data are development data and cannot become a final untouched test set after repeated inspection.

## Experiment B: recurrent credit-assignment development run

Run name: `credit-assignment-20260919`.

- Existing 22-feature open twin; HAM; starting P6; deterministic assumed field plus the existing seeded noise; all three circuits.
- 600 training episodes per model, seeds 11/22/33, hidden size 32, terminal finishing-position objective and gamma=1.
- 10-step Double-DQN targets; four gradient updates per episode; otherwise the existing prioritized full-episode recurrent replay.
- Shaped and unshaped arms receive identical architecture, budgets, exploration prior, circuit allocation and seeds. Potential-based shaping is the only difference between these two arms.
- 20 common development evaluation scenario seeds per circuit. Original old checkpoints remain intact. The new artifact is not exported over the older explanation pair automatically.
- Report finishing position, legality, modeled race time, pit counts, paired intervals, exact training-seed tests and Holm correction. Three independent training seeds cannot establish p<0.05 using the two-sided exact sign-flip test.
- The comparison with the old 1-step/1-update run changes two learning settings; it is not an isolated n-step ablation. A future 1-step/4-update matched run is required for that causal attribution.
- Multi-step returns from exploratory replay are uncorrected off-policy approximations. Improvement is empirical, not guaranteed by the shaping theorem.

## Confirmatory work still required

Reserve an uninspected season/event split before further tuning. Power/budget the number of independent training seeds. Reproduce an RSRL-style reference in the same open environment with explicitly documented architecture substitutions. Add stronger multi-stop planning controls, driver holdouts, rare-action explanation support, uncertainty and weather/SC validation. Actual historical outcomes are observed facts; alternate-action outcomes remain conditional model estimates.

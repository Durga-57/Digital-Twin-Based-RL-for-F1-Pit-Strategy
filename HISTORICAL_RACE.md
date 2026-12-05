# Silverstone 2023 replay

PITWALL places Lewis Hamilton's recorded British Grand Prix timing beside a 52-lap rollout of the verified D3RQN-PER checkpoint. The [workstation guide](src/dashboard/workstation/README.md) shows how to launch the backend and dashboard.

1. Choose **Run Silverstone Simulation** to load the checkpoint and execute a fresh inference run for scenario seed `20230709`.
2. Use the event timeline or the model stint strip to select a lap. The recorded safety-car and pit events and the simulated calls have separate labels.
3. Choose **Inspect This Decision** to see the same lap's Q-values, legal actions, TimeSHAP attributions, VIPER path and simulated alternatives.
4. Open **Twin Validation** to inspect calibration and held-out lap prediction errors. **Experiments** contains the multi-scenario policy comparisons.

| Outcome | Finish | Pit strategy |
|---|---:|---|
| Hamilton's official result | P3 | Medium → soft, pit entry lap 33 |
| D3RQN-PER in the twin | P17 | Medium → hard, before simulated lap 52 |
| Hamilton's recorded schedule replayed in the same twin | P14 | Medium → soft, following the recorded entry |
| Planning baseline in the same twin | P6 | Schedule selected by the planner |

The final-lap compound change is required by the simulator's legality mask. The agent chooses hard from the allowed actions. This run exposes a pit-timing weakness.

Historical timing comes from the cached FastF1 session. Grid and classification come from the [official starting grid](https://www.formula1.com/en/results/2023/races/1214/great-britain/starting-grid) and [official race result](https://www.formula1.com/en/results/2023/races/1214/great-britain/race-result). Track markers interpolate between timing lines on a schematic. The simulated lane uses calibrated pace and modelled field, traffic and race conditions. The paired simulated policies share a scenario. The observed P3 is historical context.

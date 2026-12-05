# Historical race dashboard

Refresh/export Silverstone data from the project root:

```powershell
./myenv/Scripts/python.exe -m src.data.dashboard_replay
```

Start the dashboard from `src/dashboard` with `npm run dev`.
The cached JSON in `public/data/silverstone-2023.json` supports offline replay.

Timing, sectors, compounds and tyre ages come from FastF1. Snapshots represent
completion of the same numbered lap, not simultaneous live timing. Gaps are
completion-timestamp differences. Missing readings are unavailable, not zero.
Circuit markers are illustrative. Fuel, physical tyre wear and temperature use
explicitly labelled sample formulas; they are not sensor measurements.
PPO/DQN recommendations and SHAP explanations are pending model integration.

Validation races are filtered from training selections before fetching. Existing
older training exports must be rebuilt before training to remove any overlap.

## Calibration and PPO pilot

```powershell
./myenv/Scripts/python.exe -m src.agent.calibration_pilot --timesteps 150000
```

Outputs: `public/data/twin-calibration.json`, `public/data/strategy-pilot.json`,
and `data/models/ppo_silverstone_pilot.zip`. Analysis shows clean-lap temporal
validation; Strategy shows the separate synthetic green-track PPO rollout and
fixed/history schedule comparators. This pilot uses Silverstone for calibration
and does not count as held-out-race evaluation. Only legal runs may be compared
as successful strategies. A negative simulated delta is not a real-race advantage.
Fuel correction is fixed because fuel burn and tyre age are confounded. Tyre
inventory, traffic, weather and safety-car behavior are not implemented here.

## PPO SHAP explanations

```powershell
./myenv/Scripts/python.exe -m src.explainability.ppo_pilot_explainer
```

Run this after retraining PPO. It exports `public/data/ppo-explanations.json` and
stamps the pilot results with the saved-model SHA256. The dashboard rejects
fingerprint mismatches. Kernel SHAP explains categorical probability outputs;
signed charts compare the preferred action with the second-ranked action.
Attribution is not causality or calibrated confidence. The opening-lap override
is shown separately. Replacing masked features can create unreachable states.

## Traffic and safety-car sensitivity model

```powershell
./myenv/Scripts/python.exe -m src.agent.traffic_pilot --timesteps 150000
```

Separate model: `data/models/ppo_traffic_pilot.zip`; report:
`public/data/traffic-strategy.json`. Strategy lets you switch between green and
SC-at-lap-35 scenarios. The 12 rivals are scripted synthetic cars; SC, queue,
traffic and tyre extrapolation coefficients are declared sensitivity assumptions.
Randomized training and independent evaluation seeds are not real-race validation.
The existing Explanation screen still explains the earlier six-input model.

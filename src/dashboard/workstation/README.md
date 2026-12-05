# PITWALL race strategy workstation

## Run locally

Start the Python backend from the project root:

```powershell
.\myenv\Scripts\python.exe -m src.research.training_server --port 8765
```

Start the dashboard in a second terminal:

```powershell
Set-Location src/dashboard
npm run race
```

Open [PITWALL](http://127.0.0.1:3001/). The verified export loads on startup. **Run Silverstone Simulation** requests fresh inference through Vite's local backend proxy and loads the returned replay. Playback controls act on the loaded trajectory. The demo uses the verified recurrent checkpoint from `audit-20261016`, trained with seed 11, and fixed Silverstone scenario seed `20230709`.

## Follow the workflow

- **Race Workstation** shows recorded FastF1 lap and sector timing alongside the simulated Hamilton trajectory and pit calls. Use the event controls or stint strip to seek. **Inspect This Decision** opens that same model lap in Decision Lab.
- **Decision Lab** shows checkpoint Q-values, the pre-decision legality mask, TimeSHAP, the VIPER surrogate and legal counterfactuals. Q-values estimate returns. VIPER can disagree with the policy. Counterfactuals share the selected simulator scenario.
- **Twin Validation** shows calibrated coefficients and held-out lap-time residuals. **Car Engineering** pairs an interactive Mercedes W17 reference model with the selected simulator lap. Use the lap slider to update the compound, tyre age, position and policy action. Orbit, inspect or isolate components, and expand the assembly. The model lap traces and fitted tyre-pace comparison are below the viewer. The W17 is reference geometry for the interface.
- **Experiments** shows the recurrent policy benchmark and a separately labelled Double DQN pit-timing study. Their data come from different experiment exports.

Recorded track markers interpolate between FastF1 timing lines. Simulated race positions and gaps depend on the twin's pace, opponent and traffic assumptions. Recorded classification remains separate from the recorded schedule replayed inside the twin. See the [Silverstone demo and results](../../../HISTORICAL_RACE.md).

In **Car Engineering**, choose **Fullscreen**, **Wireframe**, **Side**, and **CFD Flow**, then start airflow to reproduce the report's wind tunnel view. Adjust tunnel velocity, yaw and particle density, or switch between combined, streamline and wake views. The airflow is illustrative. The 3D viewer can export 1080p and 4K PNG images.

## Refresh and verify

Run from the project root:

```powershell
.\myenv\Scripts\python.exe -m src.research.workstation
.\myenv\Scripts\python.exe -m src.dashboard.workstation.verify_artifacts
```

The exporter verifies the saved run, performs the Silverstone rollout, and checks that the replay and explanation action and Q-values agree before publishing `src/dashboard/public/data/workstation.json`. The Python backend uses the same verification before returning a fresh replay.

From `src/dashboard`, run `npm run test:race` for replay checks or `npm run build:race` to build into `dist-workstation`.

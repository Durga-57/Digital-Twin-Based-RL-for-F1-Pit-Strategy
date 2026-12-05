# ML training audit — 16 October 2026

## Conclusion

Genuine ML training code and previously trained research checkpoints existed before this audit. Opening the frontend did **not** execute that training. The current default frontend was an illustrative vehicle inspector; the research views loaded saved JSON reports. There was no existing browser training button wired to Python, and no ML readiness API. A 3D asset's `ready` state was a rendering state, not model readiness.

The new verified research run completed successfully, but **the learned pit policies do not beat the strongest simple controls**. Completion verifies execution and persistence, not research success or suitability for real racing.

## Before the audit: implementation and defects

| Path | Actual behavior |
|---|---|
| `src/dashboard/src/main.tsx` → `App.tsx` → `DigitalTwinInspector.tsx` | Default app generated car quantities with formulas and `Math.random()`. It did not load a trained policy. Unsupported live FastF1/CFD/calibration captions and a hardcoded pit-window advantage were misleading; these captions have been corrected. |
| `ResearchConsole.tsx`, `workstation/Workstation.tsx` | Fetch previously exported research reports/explanations. Existing checkpoint/explanation matching is useful, but JSON display is not new training or live artifact loading. |
| `telemetry-cloud/components/pitwall/research.tsx` | Imports previously packaged research evidence. Now explicitly labeled as recorded results from previously trained models. Cloud telemetry and replay routes do not train or serve Python policies. |
| `src/research/data.py::calibrate` | Genuine bounded least-squares fit of lap pace, then training-race pit-loss calibration. |
| `src/research/experiment.py::train` → `src/research/agent.py::Learner.update` | Genuine freshly initialized Double/Dueling recurrent Q network with prioritized replay, backpropagation and Adam updates. `Learner.save/load` persist/reload weights. |
| `src/agent/calibration_pilot.py::main`, `traffic_pilot.py::main` | Genuine PPO `.learn()` calls. Silverstone calibration and synthetic scenario pilots, not whole historical-corpus training. Existing `.zip` artifacts remain untouched. |
| `src/agent/trainer.py` | Genuine DQN `.learn()`, but environment creation selected at most four driver episodes once and reused them forever. Main evaluated training episodes as if they were test episodes. Missing input returned success without training. Resume path did not save its final update. Corrected. |
| `src/data/preprocessor.py` | Expected absent `PitIn`/`PitOut` columns despite actual `PitInTime`/`PitOutTime`; could produce negative fuel and NaN degradation. Corrected, retaining optional legacy columns. Stints now use actual Stint IDs, including same-compound changes. |
| `src/twin/degradation_fitter.py::main` | Fitted on train **and test** episodes, contaminating the legacy twin. Now fits training episodes only. |
| `src/explainability/evaluator.py::evaluate_all_validation_races` | Fabricated stay-out actions and fixed Q-values for SHAP evaluation. Now raises an explicit error instead of producing those metrics; no-input runs also fail. Its older ablation helper remains a heuristic, not a measured intervention. The legacy CLI is not a verified evaluation path. |

Six prior `credit-assignment-20260919` checkpoints were loaded during this audit. All six hashes matched the recorded report, each recorded 2,372 gradient updates, and all differed from the same-seed initialization (L2 weight differences 5.28–7.86). This supports previous genuine training, although historical runtime claims cannot be independently reconstructed from saved metadata alone. Evidence: `tmp/prior-model-verification.json`.

No new fine-tuning or pretrained initialization was used for the audited run. Restoring an existing checkpoint for inference is explicitly distinguished from training. The legacy `--resume` option is continuation training, not training from scratch.

## Dataset inventory and scope

The two corpora are separate and partly overlap; their row totals must not be added as unique observations.

**Research corpus used in this run:** `data/research/races/*.json`, nine files, **2,174,620 bytes and 9,003 driver-lap rows**. Ten columns: `driver`, `lap`, `time`, `compound`, `age`, `stint`, `pitIn`, `pitOut`, `status`, `accurate`.

| File | Raw rows | Eligible rows | Role |
|---|---:|---:|---|
| 2022-Bahrain.json | 1,125 | 838 | Fit |
| 2022-Silverstone.json | 815 | 654 | Fit |
| 2022-Monza.json | 971 | 730 | Fit |
| 2023-Bahrain.json | 1,056 | 889 | Development validation |
| 2023-Silverstone.json | 971 | 782 | Development validation |
| 2023-Monza.json | 967 | 859 | Development validation |
| 2024-Bahrain.json | 1,129 | 987 | Previously inspected temporal test |
| 2024-Silverstone.json | 961 | 643 | Previously inspected temporal test |
| 2024-Monza.json | 1,008 | 907 | Previously inspected temporal test |

All nine files and all their rows were processed; no sample cap was used. The existing filter retains accurate, green, non-pit dry-compound laps after lap 2 with known time and tyre age. It retained **2,222 fitting rows, 2,530 validation rows, and 2,537 test rows**. The 1,714 excluded rows were not used to fit/score pace. Pit-loss fitting additionally examines qualifying pit-in/out pairs in the training races, recorded as `pitSamples` in calibration metadata.

Research coverage is 2022–2024 on three circuits, not complete F1 seasons. The older six JSON exports lack exact event-date fields; no exact dates were invented for them. The 2024 files record 2 March, 7 July and 1 September respectively and have exact event names. A quarantined misidentified Silverstone/Austria export is excluded. Older event identity relies on IDs and source hashes; prospective ingestion should retain provider event identity for every race.

Pace features: intercept, soft/hard indicators, three compound-specific tyre ages and driver indicators (first driver reference category). Target: lap-time seconds minus an explicitly assumed fuel penalty. Fuel starts at 105 kg, burns linearly and adds 0.03 seconds/kg. It is an assumption, not an independently learned fuel sensor model.

RL observations: 22 normalized fields—race progress, tyre age, fitted-compound indicators, used-compound indicators, inventories, position, gaps ahead/behind/to leader, previous lap/reference, estimated degradation, current safety car, pit loss and three circuit indicators. The twin computes these inputs. Actions: stay out/pit soft/pit medium/pit hard. Training targets are Bellman returns in the calibrated simulator, **not historical optimal-action labels**. Historical rows calibrate the environment; policy fitting consumes generated trajectories rather than treating each historical row as a supervised example.

**Legacy corpus inventoried separately:** `data/raw/train/*.parquet` (24 files, 27,185 rows), `data/raw/test/2023_Great_Britain.parquet` (971 rows): **25 files, 28,156 rows, 2,873,274 bytes, 35 columns**. Recorded `LapStartDate` range: 20 March 2022 15:03:34.889 through 27 August 2023 15:26:45.073 (source timestamps, timezone not encoded in the Parquet values). Every column, file size, SHA-256, row count and date range is in `data/research/verified/audit-20261016/legacy-inventory.json`.

After the fixes, preprocessing and episode construction were executed on all 25 available files, retaining **22,869 rows and 489 driver episodes** in memory. Evidence: `tmp/legacy-preprocessing-audit.json` and `.log`. These episodes were **not** used in the new research training; claiming otherwise would be false.

Four intended legacy files are absent: training `2022_Australia.parquet`, `2022_Emilia_Romagna.parquet`; test `2023_Bahrain.parquet`, `2023_Italy.parquet`. No `data/episodes` or `data/processed` corpus existed before this audit, and no legacy DQN final checkpoint was present. The legacy split also mixes 2022/2023 training races with 2023 held-out races and is not a globally chronological forecasting protocol. It is not promoted to verified status by the new service.

## Fresh execution and evidence

Command executed from the project root:

```powershell
.\myenv\Scripts\python.exe -m src.research.verified_training --episodes 600 --seeds 11 22 33 --eval-seeds 20 --run-name audit-20261016
```

- Start: **16 October 2026 17:42:08.141986 IST** (`12:12:08.141986Z`).
- End: **17:49:09.603571 IST** (`12:19:09.603571Z`).
- Total measured wall duration: **421.461609 seconds**.
- Summed policy training timers: **378.136847 seconds** (include periodic validation; not pure optimizer CPU time).
- CPU, PyTorch `2.13.0+cpu`, Python `3.13.3`; CUDA unavailable; one Torch thread.
- 600 episodes × 3 seeds × 2 reward-shaping arms = **3,600 generated training episodes**; each checkpoint sees 200 episodes per circuit.
- **194,400 environment steps, 14,232 gradient updates**; 32,400 steps and 2,372 updates per checkpoint.
- Configuration: hidden size 64; four actions; Adam learning rate 0.0005; batch size 8; replay capacity 500 complete episodes; PER alpha 0.6; gamma 1; n-step 5; four update attempts/episode; target synchronization every 50 updates. Early attempts before eight episodes do not update weights.
- No training errors. No artificial delays or fabricated percentage progress.

Logs: `tmp/training-audit-20261016.log`; structured stage/episode/update/timestamp evidence: `data/research/verified/audit-20261016/events.jsonl`. Each checkpoint's detailed configuration, source hashes, loss/convergence observations, circuit coverage and timing are under `experiment/*.json`.

## Evaluation results

Splits are temporal at race/year level: 2022 fit, 2023 development, 2024 test. No 2023/2024 rows fit calibration coefficients. Causal adaptation predicts before incorporating each observed lap residual. Alpha 0.2 is unchanged. Because these test races were already inspected by earlier work, this is a **reproduction on held-out-from-fitting data, not a new untouched prospective test**. No parameters were tuned against the results below.

| 2024 race | Laps | Training-mean baseline MAE | Frozen MAE / RMSE / R² | Causal adaptive MAE / RMSE / R² |
|---|---:|---:|---|---|
| Bahrain | 987 | 2.524 s | 2.577 s / 2.777 s / -3.930 | 0.487 s / 0.710 s / 0.678 |
| Silverstone | 643 | 3.120 s | 3.129 s / 3.556 s / -0.387 | 1.875 s / 2.844 s / 0.113 |
| Monza | 907 | 2.230 s | 2.195 s / 2.343 s / -2.580 | 0.543 s / 0.744 s / 0.639 |

The baseline is each circuit's mean **training** lap time, never a test-fitted mean. Full baseline RMSE/R², train/validation metrics and all test metrics are in `evaluation.json`. Frozen predictions are weak under cross-year distribution shift; negative R² is retained. Adaptation helps but Silverstone remains substantially harder.

Policy evaluation uses 20 separate simulator seeds per circuit, paired across methods and the three training seeds. These are held-out stochastic scenarios within the assumed twin, not real-world causal race outcomes. Training validation uses different simulator seeds (10001–10003); evaluation uses 50000–50019. All circuits are seen during RL training. The recorded historical schedule is a hindsight comparator, not deployable foresight.

| Circuit | Shaped mean finish | Unshaped mean finish | Fixed one-stop | Greedy | Historical schedule replay |
|---|---:|---:|---:|---:|---:|
| Bahrain | 16.50 | 11.60 | 11.40 | **8.65** | 9.60 |
| Silverstone | 14.98 | 13.75 | **7.40** | 16.60 | 14.70 |
| Monza | 16.57 | 11.13 | **9.55** | 16.65 | 11.75 |

Lower finish position is better. Neither learned arm beats the strongest control on any circuit. All evaluated strategies are legal, but the common action mask forces a final compound change when necessary; **100% legality is not proof of learned strategic skill**. The three saved shaped-seed-11 decision traces contain 157 stay-outs, 0 soft pits, 1 medium pit and 3 hard pits (161 decisions); this is an illustrative action imbalance count, not full evaluation-class support.

Precision/recall/F1/confusion matrices are not appropriate measures of optimal pit strategy here: there are no verified optimal pit labels. Existing tree-surrogate classification metrics concern imitation fidelity, not racing success, and were not regenerated or falsely attributed to this new model.

Data-quality concern: fourteen 2022 Silverstone lap-3 records pass the existing clean filter despite lap times above 120 seconds. They were retained rather than removed after seeing outcomes. Silverstone training MAE/RMSE is 1.808/5.707 seconds. A future, preregistered cleaning/calibration revision should inspect these records. The test's clean-lap eligibility itself uses post-lap status/accuracy/pit information, so scores are conditional retrospective metrics, not validated all-lap live forecasts.

## Persistence, readiness and API

Artifacts are under `data/research/verified/audit-20261016/`:

- `calibration.json`: freshly fitted preprocessing/pace model.
- `dataset.json`: input paths, sizes, hashes, feature schema, split and compound support.
- `experiment/{shaped,unshaped}-{11,22,33}.pt`: six trained policies with metadata.
- `experiment/report.json`, `experiment/raw-evaluation.json`: actual policy evaluation and comparison results.
- `evaluation.json`: pace metrics, baselines and reload/weight-change verification.
- `verified.json`: artifact hashes, checkpoint selection, feature schema, dataset version and timestamps.
- `status.json`, `events.jsonl`: actual lifecycle and progress.

The selected inference checkpoint is `experiment/shaped-11.pt`, SHA-256 `051eaf5b3ec5871447ab37d85de3d6ebf199acdecb8ad8306a41a789fb4aa690`. Selection is the predetermined shaped seed 11, not a claim that it is the best policy. All six checkpoints reload successfully and differ from initialization. The selected checkpoint's reloaded traces exactly match the in-memory evaluation traces on all three circuits. Two independent backend processes then returned identical 52-lap Silverstone predictions and the same checkpoint hash: `tmp/restart-verification.json`.

New execution flow:

```text
TrainingStatus.tsx button
  → POST /api/training/start through Vite proxy
  → training_server.Service.start launches the real Python worker
  → verified_training.Job.execute
  → preprocessing + data.calibrate
  → experiment.run/train → Learner.update → Learner.save
  → actual temporal pace scoring + paired policy evaluation
  → checkpoint reload, weight-change and prediction checks
  → verified.json + completed status + atomic active.json pointer
```

Frontend polls `GET /api/training/status`. Stages are queued, training, evaluating, completed and failed; no fabricated progress percent. Episode counts and recorded elapsed seconds come from actual backend observations. Offline backend, missing/corrupt artifacts and interrupted workers cannot become ready. On startup, saved models are reverified and labeled **previously trained model**; startup never initializes a replacement policy or starts training.

`POST /api/training/predict` with `{"circuit":"Silverstone"}` loads the hash-verified policy/calibration bundle and uses the same twin to construct normalized inputs and recurrent context. It returns a simulated rollout with run ID/hash. It is not an API for actual live sensor data. The Vite proxy was exercised successfully; evidence: `tmp/api-prediction.json`. Existing visualizations and saved research reports remain separate from this API's output.

## Verification and remaining limits

- Final Python test run: **52 passed**, six warnings; `tmp/audit-tests-final.log`. Includes artifact corruption, failed jobs, duplicate submission, restart/no-model state, genuine worker command, real raw-file preprocessing, full episode cycling and refusal of fabricated evaluation.
- Default dashboard TypeScript/Vite production build passed. It retains an existing large-chunk warning.
- Workstation TypeScript/Vite build passed; cloud TypeScript check passed.
- Browser inspection confirmed the completed status, 421.5-second duration, run ID and explicit previously-trained label. UI synthetic-data captions were also checked.
- A real training run was executed through the CLI. The button-to-worker command is unit-tested and the browser/status/prediction routes were checked; the browser button was not clicked to launch a redundant second full training run.
- Initial pytest runs hit OS temporary-directory permissions (even outside the sandbox). Using a fresh workspace `--basetemp` resolved this; failures are retained in `tmp/audit-tests.log`. Localhost checks also required running the loopback services outside sandbox isolation.
- No cloud deployment was performed. The cloud site is a recorded-evidence viewer; the local API is not a durable distributed production job queue. Run one local service instance, keep it loopback-only. Server restarts during training report the worker as unowned/failed rather than claiming it resumed; cancellation and orphan-worker reconciliation remain future work.
- Legacy whole-corpus DQN training was not run: four intended raw files are missing, the historical split requires redesign for strict temporal prediction, and the archived twin contains fallback physical assumptions. The successful run applies to the full **research** corpus, not the legacy 26-training-race plan or complete F1 history.
- Existing published reports, explanations, pilot checkpoints and the frozen 2024 protocol were preserved. New explanations for the new policy, broader/unseen-circuit testing and improved policy quality remain uncompleted research work.

## Reproduce

Use a new run name; existing run directories are intentionally not overwritten:

```powershell
.\myenv\Scripts\python.exe -m src.research.verified_training --episodes 600 --seeds 11 22 33 --eval-seeds 20 --run-name audit-repeat-unique-name
.\myenv\Scripts\python.exe -m src.research.training_server --port 8765
```

In another terminal, run `npm run dev` from `src/dashboard`; the default and workstation Vite configs proxy `/api/training` to loopback port 8765. Production/static hosting needs equivalent explicit API routing; without it the panel reports the backend offline.

Legacy missing-data recovery starts with `.\myenv\Scripts\python.exe -m src.data.bulk_fetcher` (network required), then preprocessing and episode building. Do not describe `python -m src.pipeline` as verified end-to-end: the archived protocol needs temporal split/fallback review and its legacy explanation evaluator now correctly refuses fabricated evidence. The supported verified training command is the research command above.

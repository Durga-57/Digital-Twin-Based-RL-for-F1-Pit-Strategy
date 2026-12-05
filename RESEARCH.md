# Open RSRL research implementation

The target is an explainable, recurrent RL agent for lap-by-lap F1 pit strategy on an open FastF1-grounded twin. The movie images specify the interface style only. CFD, live race operations and vehicle design are outside this research scope.

## What is implemented

| Deliverable | Implementation | Evidence status |
|---|---|---|
| Open Gym twin | `src/research/data.py`, `env.py` | Real pace/compound-age and pit-loss calibration; field dynamics remain assumed |
| D3RQN-PER | `src/research/agent.py` | Double DQN targets, dueling heads, LSTM, prioritized full-episode replay; saved trained checkpoints |
| Three-circuit benchmark | `experiment.py`, `report.py` | Fixed, greedy, recorded schedule, shaped and unshaped agent; paired raw outcomes, SD, CI, exact p-values and Holm adjustment |
| Explanation layer | `explain.py` | TimeSHAP; ordinary and class-balanced Q-weighted DAGGER/VIPER trees; feasible action counterfactuals |
| Shaping ablation | `env.py`, `experiment.py` | Matched seeds/budgets, zero terminal potential, convergence curves; no benefit established |
| Generalization | `--train-circuits` | Supported by runner; independent unseen-circuit experiment not yet executed |
| Research dashboard | `ResearchConsole.tsx` | Model-matched decisions, explanations, alternative outcomes, statistics and calibration |

This is a functioning research pipeline, not a successful reproduction claim. The initial learned policy is weak and frequently waits until the last legal tyre-change opportunity. It does not beat the fixed baseline. Improving optimization and validating the field model remain essential work.

## Reproduce

Run these from the repository root with a Python environment containing `requirements.txt` and `requirements-research.txt`:

```powershell
./myenv/Scripts/python.exe -m src.research.data --fetch
./myenv/Scripts/python.exe -m src.research.experiment --episodes 600 --seeds 11 22 33 --eval-seeds 20 --hidden 32 --run-name my-reproduction
./myenv/Scripts/python.exe -m src.research.explain --run-name my-reproduction --iterations 4 --samples 128
./myenv/Scripts/python.exe -m src.research.report --run-name my-reproduction
./myenv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider
```

Use a new run name; existing experiment directories are protected against overwrite. `data/research/environment.json` records installed package versions. `requirements-research-lock.txt` records the environment used for this first implementation; platform-specific packages may need adjustment outside Windows/Python 3.13. TimeSHAP 1.0.4 still imports an older SHAP class name; our adapter aliases that renamed symbol in process without modifying installed packages. Numerical reconstruction is tested.

Launch the frontend:

```powershell
cd src/dashboard
npm run build
node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 3000
```

Open http://127.0.0.1:3000. The research console is the default screen. Earlier prototype components remain in the repository; they are not used as evidence for the new experiment.

## Artifacts

- `data/research/races/`: normalized FastF1 laps for 2022/2023 Bahrain, Silverstone and Monza.
- `data/research/calibration.json`: fitted parameters, source hashes and clean-lap validation metrics.
- `data/research/runs/constrained-20260918/`: six checkpoints, training curves, raw paired outcomes, results, explanations, readable tree and convergence PNG.
- `src/dashboard/public/data/research-report.json` and `research-explanations.json`: displayed artifacts; run ID and model fingerprint must match.
- `RESEARCH_RESULTS.md`: benchmark table regenerated from raw outcomes.

## Experiment specification

Calibration uses 2022 races; 2023 races are excluded from parameter fitting. Clean-lap selection requires FastF1's accurate flag, green track status, no pit entry/exit, lap > 2 and a supported dry compound. Features include compound intercepts, nonnegative compound-age slopes and driver intercepts. Fuel is explicitly fixed at 105 kg initially, linear burn over race distance, and 0.03 s/kg: public lap observations do not independently identify fuel and tyre degradation. Missing compound coverage or pit-loss samples causes an error rather than a fallback calibration.

Pit loss is the median excess of green pit-in/out pairs over fitted pace. Initial estimates are 24.66 s at Bahrain (33 samples), 21.11 s at Silverstone (18), and 25.46 s at Monza (19). These are combined pair losses, not isolated stationary service times.

The current scenario uses HAM, P6, a 20-car assumed field, two sets per compound including the starting set, and dry conditions. Rival pace offsets, stops, traffic penalties and optional safety-car response are declared model assumptions. No wet model, lapped-car physics, responsive opponents, safety-car queue compression or complete regulation engine is implemented. Every finishing-position result is conditional on these assumptions.

An action is chosen before the displayed lap: stay out, pit soft, pit medium, pit hard. A pit resets age and charges loss once. The opening lap permits only stay out. Unavailable sets are masked. At the final decision, if only one compound has been used, the action mask requires a different compound. This hard constraint is identical for all policies and both shaping arms. Constraints do not establish agent competence.

The final implementation uses a terminal objective `1 - position / 20`, zero intermediate base reward, and gamma=1. It therefore targets expected finishing position with an undiscounted fixed-horizon return. The points-based objective and a scaled paper-style reward are also supported by `EnvConfig`; these are separate objectives and must not be compared as a shaping-only ablation.

Potential is negative estimated remaining race time under a fixed stay-out continuation, scaled by 0.001. It uses current state and frozen calibration only, and is zero at every terminal state. Shaping is exactly `gamma * Phi(next) - Phi(current)`. Tests verify the discounted telescoping identity for legal and invalid terminations. This preserves the base objective under the theorem's assumptions; it does not guarantee faster convergence for a finite recurrent function approximator. The potential is deliberately simple and may provide weak guidance.

Training cycles through circuits evenly and varies starting compound. Exploration favors staying out (92% when available); uniform exploratory actions exhausted tyre inventory in early development runs. Both ablation arms use the same exploration prior, initialization seeds, model architecture, circuit allocation and scenario seeds. The latest run has 600 episodes per checkpoint, 200 per circuit, 3 independent training seeds, both shaping modes, and 194,400 total environment steps. Full episodes reconstruct recurrent hidden state from reset for both online and target networks; padding is excluded from losses and priorities. PER uses importance weights and anneals beta toward 1.

Evaluation uses 20 common scenario seeds per circuit, distinct from training and validation seeds. Fixed strategy is the best one-stop plan on calibration pace; greedy compares immediate pitting with an eight-lap pace window; recorded strategy replays actual stint transitions in the same twin. This is not a counterfactual reconstruction of the real race, whose incidents and car failures are absent. Baseline outcomes are reused for pairing but not counted as additional independent observations across training seeds.

Bootstrap intervals resample training seeds and shared scenario columns. Exact two-sided sign-flip tests use training-seed mean paired differences, with Holm correction across reported comparisons. With only 3 training seeds the minimum exact two-sided p-value is 0.25. These are exploratory checks, not sufficient evidence for significance or superiority. Publication experiments need a prospective power/budget decision, more independent training seeds and a final untouched race holdout.

## Explanation protocol

Trees are distilled using iterative aggregation of oracle labels from oracle/tree-mixture rollouts. Q-value spread weights approximate VIPER's cost sensitivity. Balanced distillation additionally weights by inverse oracle-action frequency. Both use the same depth and sampling budget; this is a recurrent-policy adaptation, not a claim of reproducing the paper's exact tree implementation.

The teacher consumes full history; the tree sees current and previous observations. Episode seeds used for distillation and fidelity evaluation are disjoint. Both trees are scored on the same natural oracle-rollout evaluation data. Report four-class precision, recall, F1, support, confusion matrix and macro-F1. A zero-support action is explicitly unevaluable and contributes zero to four-class macro-F1. Primary labels include legal-action masking; an additional audit excludes compulsory final-lap tyre changes. Raw teacher preference and mask-induced changes are recorded in each displayed explanation.

TimeSHAP explains a chosen-action versus alternative-action Q margin using the full recurrent prefix, with feature and event coalitions. It is computed for selected decisions; the surrogate and action counterfactuals cover every displayed decision. A single observed training event is repeated as background. This is an initial background choice; stability across multiple backgrounds, event pruning sensitivity and reachable-history perturbations remain future validation work. Additivity is tested and exported, but does not prove causality or explanation stability.

Counterfactuals clone the complete simulator and recurrent context, intervene on the current feasible action, then follow the original agent with identical future random draws. They are action/outcome counterfactuals, not nearest tree-input edits. One seed is illustrative, not an uncertainty estimate. The dashboard explicitly flags when the counterfactual continuation is better than the agent's selected action.

## Paper corrections and comparison boundary

Reference: Thomas et al., *Explainable Reinforcement Learning for Formula One Race Strategy*, SAC 2025, supplied as `acm.pdf`.

- P5.33 is RSRL; P5.63 is the fixed strategy; P5.86 is Mercedes' SOTA.
- Table 4 has 58 soft-pit examples, not 55: the row is `[55, 0, 1, 2]`. Soft recall is 0/58, medium recall 6/61, hard recall 39/223.
- Recomputed four-class metrics from the complete confusion matrix are included for context. An improvement claim must compare ordinary and balanced distillation on the same new oracle and test episodes, not compare our percentages directly against their matrix.
- A lower position number in our simulator cannot demonstrate beating RSRL's proprietary simulator result. A comparable claim requires an independently implemented RSRL-style reference policy trained and evaluated in the same open twin.

## Development history and remaining work

`initial-20260918` and `research-20260918` preserve unsuccessful early runs (different drivers/budgets, terminal points reward, gamma=.99, stronger potential scale, uniform epsilon exploration, and no compulsory final-stop mask). They are not controls for the current shaping ablation. Legacy artifacts lack complete environment metadata and cannot establish reproducibility; use the new commands and current checkpoints as the starting point.

After inspecting training failure, the constrained experiment changed the base objective, exploration distribution, potential scale and legality handling. Those changes apply identically to both arms. The 2023 data were inspected during development, so they remain held out from calibration but must not be described as an untouched final test set. Reserve a new season/event split before making confirmatory claims.

Current findings: the agent does not outperform the fixed baseline; forced late stops dominate; ordinary and balanced trees tie, with no medium-pit support. The project has not achieved strategy superiority, balanced-XAI improvement or faster convergence. Clean-lap MAE is 1.041/1.901/0.512 s for Bahrain/Silverstone/Monza; any 0.8 s threshold fails on the first two. Stint-level residual behavior and pit/field dynamics need additional held-out validation.

Next scientific work: improve credit assignment/optimization using training-only validation; compare an RSRL-style reference on the same twin; validate circuit/driver/compound pace and stint bias; benchmark stronger multi-stop baselines; expand independent seeds; validate explanations on genuinely learned rare actions. For the stretch experiment, use `--train-circuits Bahrain Silverstone` and a fresh run name, and report Monza as unseen by RL but seen by twin calibration. Vary total budget separately from per-circuit budget.

Method references: [potential-based shaping](https://ai.stanford.edu/~ang/papers/shaping-icml99.pdf), [TimeSHAP implementation](https://github.com/feedzai/timeshap), [FastF1](https://github.com/theOehrly/Fast-F1).

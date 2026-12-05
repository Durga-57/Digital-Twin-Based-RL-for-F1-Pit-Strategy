# F1 strategy backend: diagnosed and retrained Double DQN

The frontend is unchanged. The current export is the versioned **20-feature**
Double DQN selected in the validation study, not the archived seven-feature
checkpoint. Do not pass the old seven-element vectors to the new model.

## Artifacts and measured results

- `models/f1_dqn_model.pth`: one deployment checkpoint, selected by validation
  before opening the final scenarios. It is not an ensemble.
- `models/shap_explainer.joblib`: a dictionary containing the Kernel SHAP
  explainer, actual training background, feature order, normalization, Q units
  and matching checkpoint SHA-256.
- `models/evaluation.json`: five-seed group results, per-seed raw paired outcomes,
  original-checkpoint outcomes, and separate development/final simulator sets.
- `models/training_metadata.json`: exported model's training seed, selected
  episode, full training budget, reward/state configuration and replay-age audit.
- `models/manifest.json`: artifact hashes and verification information.
- `models/archive/seven-feature-seed42/`: preserved original artifacts.
- `output/rl-diagnosis/REPORT.md`: step-by-step diagnosis, ablations, numbers and
  limitations. Curves, compressed final lap logs, protocol and all five final
  checkpoints are retained beside it.

DQN spreads are sample SDs of five independent training-seed mean finishing
positions, not SDs or standard errors over laps. Each reported development and
final set contains 50 common simulator scenarios per circuit for every method.
The development set includes 16 tuning scenarios; the final 50 were unused until
configuration and checkpoints were locked. These are **simulator scenario
holdouts**, not real-race, calibration-season or unseen-circuit validation.

## Current observation/action contract

Order is stored in checkpoint `feature_names`; construct observations using
`ResearchF1Env`, rather than rebuilding normalization in a client.

| Indices (zero based) | Feature | Scaling |
|---|---|---|
| 0 | Completed lap fraction | Completed / scheduled |
| 1 | Compound | Soft 0, medium 0.5, hard 1 |
| 2 | Legacy wear proxy | Age / calibrated compound maximum age, clipped |
| 3 | Assumed remaining fuel | Remaining / 105 kg, linear burn |
| 4â€“5 | Gap ahead/behind | Seconds / 60, capped; absent neighbor is 1 |
| 6 | Position | (Position âˆ’ 1) / (field size âˆ’ 1) |
| 7 | Actual tyre age fraction | Age / scheduled laps |
| 8 | Laps remaining fraction | Remaining / scheduled laps |
| 9â€“11 | Soft/medium/hard used | Binary flags |
| 12â€“14 | Remaining soft/medium/hard sets | Sets / 2 |
| 15 | Mandatory compound rule met | Two distinct compounds used |
| 16 | Green pit loss | Seconds / 60 |
| 17â€“19 | Bahrain/Silverstone/Monza ID | One-hot |

All features are float32 in [0,1]. The wear and fuel channels are proxies, not
measured F1 sensors. Circuit identity is explicit in the selected model. The
17-feature no-ID and seven-feature ablations are retained in the study only.
The extended observation still omits private rival state; it is not a proof of a
fully observed or physically validated simulator.

Actions remain 0 stay out, 1 pit soft, 2 pit medium, 3 pit hard. Masks apply to
exploration, inference and Double-DQN target action selection. Opening lap is
stay-out only. Inventory starts at two sets per compound including the starting
set. A valid dry finish requires two distinct compounds. Same-compound refitting
is legal when a fresh set exists. The final-lap mask enforces the compound rule.
The legacy API retains a defensive invalid-action penalty; new training asserts
that actions are legal and never learns from invalid-action penalties.

## Reward and training

For the selected shaped reward: +1 per completed lap, +5 times the position gain
on that lap, and terminal reward `100 * (20 - final_position)`. With gamma=1,
start P7 and a complete race, episode return is exactly:

```
laps + 100 * (20 - final_position) + 5 * (7 - final_position)
```

Position cycles cannot create net shaping reward. Every finishing position has a
distinct value, and maximizing expected return minimizes expected final position
for a fixed configuration. The old points reward's P11â€“P20 tie is removed.
Q-values use configured reward divided by 2000; raw environment/evaluation
returns retain the above units.

Architecture: 20â†’128 ReLUâ†’128 ReLUâ†’4, masked Double DQN, five-step targets, Huber
loss, Adam at 3e-4, gradient clipping 10, batch 128, updates every four simulator
steps, target-network copy every 250 gradient updates, uniform 200k ring replay.
Five-step replay is an uncorrected off-policy approximation. Training exploration
assigns 92% to stay out and 8% total to legal pits; epsilon decays over 180k steps
to 0.03. Evaluation epsilon is always zero.

Final runs use seeds 11/22/33/44/55, at least 8000 and at most 20000 episodes,
validation every 500 episodes, and five-check patience for a 0.02-position
improvement. Mean position is affine to the selected reward, so this is equivalent
to validation-reward stopping. The best validation checkpoint is exported;
training's last weights are not automatically selected. A plateau is local to
these fixed validation scenarios, not a proof of optimality.

The calibrated dynamics are unchanged. Pooled 2022/2023 FastF1 race files supply
pace/compound-age/driver fits and pit-loss estimates. Original race lengths are
used for fuel correction. No 2024 observations are used in fitting or training.
RL samples the simulator; logged historical laps are not labelled as outcomes of
actions the real driver never took. Rival dynamics and traffic remain assumptions.

## Load and run inference

Run from the project root with the existing Python environment:

```python
import json
import joblib
import numpy as np
from engine.train_rl import load_model, config_for
from engine.research_env import ResearchF1Env
from engine.robust_rl import masked_argmax
from engine.explainability import shap_values

predictor, metadata = load_model('models/f1_dqn_model.pth')
models = json.load(open('models/calibration.json'))['models']
env = ResearchF1Env(models[0], config_for(models[0]), state=metadata['state_mode'],
                    reward=metadata['reward_mode'])
obs, info = env.reset(seed=310000000)  # demo only; not an additional benchmark
q = predictor(obs[None])[0]
action = int(masked_argmax(q, env.action_masks()))
next_obs, reward, terminated, truncated, info = env.step(action)

bundle = joblib.load('models/shap_explainer.joblib')
phi = shap_values(bundle['explainer'], obs[None])  # [batch, 20, 4]
reconstructed_q = bundle['explainer'].expected_value + phi.sum(axis=1)
np.testing.assert_allclose(reconstructed_q[0], q, atol=1e-6, rtol=0)
```

Kernel SHAP explains raw Q outputs, not the external legality mask or causal
strategy effects. Reconstruction is tested below 1e-6, including a fresh-process
reload. This does not establish attribution stability: marginal feature
substitutions can create unreachable combinations, particularly with correlated
inputs and one-hot circuit IDs. Background observations come from training only.
SHAP reference: https://shap.readthedocs.io/en/stable/generated/shap.KernelExplainer.html

## Reproduce an independent training run

Existing run directories are protected from overwrite. Use a new directory and
an unused training seed, with the saved final protocol:

```powershell
myenv/Scripts/python.exe -m engine.robust_rl --output models/runs/new-seed-66 --seed 66 --config output/rl-diagnosis/configs/final.json
myenv/Scripts/python.exe -m engine.explainability --model-dir models/runs/new-seed-66
```

`engine/train_rl.py` retains the original seven-feature trainer and serves as a
backward-compatible checkpoint loader. Use `engine.robust_rl` for current
training. Exact source snapshots and hashes are saved per run. Do not tune
against the already-opened final scenario set; reserve a new set for future work.

## Verification

```powershell
myenv/Scripts/python.exe -m pytest tests/test_engine.py tests/test_research.py tests/test_historical_product.py tests/test_planning.py tests/test_rl_improvements.py -q -p no:cacheprovider --basetemp tmp/pytest-rl-verification
```

The original 27 checks and eight added checks cover the old API, new state,
masking, reward identity/order, multi-step terminal handling, replay replacement,
checkpoint schema, scenario separation and SHAP export/reload. Dependencies are
listed in `engine/requirements.txt`.

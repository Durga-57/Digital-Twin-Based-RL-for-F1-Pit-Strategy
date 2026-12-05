# Research extension results

Completed run: `credit-assignment-20260919`. This is development evidence, not a confirmatory test.

## Result and interpretation

The table reports mean penalized finishing position in the same open simulator; lower is better. Invalid strategies would score P21. Control rollouts are counted once per scenario, although they are repeated in the paired analysis to match each trained policy.

| Circuit | Shaped | Unshaped | Fixed one-stop | Greedy | Historical schedule |
|---|---:|---:|---:|---:|---:|
| Bahrain | 16.467 | 9.883 | 11.400 | 8.650 | 9.600 |
| Monza | 17.583 | 11.800 | 9.550 | 16.650 | 11.750 |
| Silverstone | 17.967 | 14.467 | 7.400 | 16.600 | 14.700 |

Results by circuit:

- Bahrain: the better learned arm is **unshaped** at P9.883; it is 1.233 positions worse than the best listed control, **greedy**, at P8.650.
- Monza: the better learned arm is **unshaped** at P11.800; it is 2.250 positions worse than the best listed control, **fixed**, at P9.550.
- Silverstone: the better learned arm is **unshaped** at P14.467; it is 7.067 positions worse than the best listed control, **fixed**, at P7.400.

These descriptive means do not establish a reliable advantage. No comparison can reach p<0.05 with three seeds under the specified exact test. Negative outcomes remain part of the reported result; neither arm is assumed successful.

## Protocol and provenance

- 600 training episodes per checkpoint; training seeds 11, 22 and 33; 200 episodes each on Bahrain, Silverstone and Monza.
- Recurrent Double/Dueling Q learning with prioritized full-episode replay; hidden size 32; gamma=1; 10-step targets; four updates per episode.
- Final checkpoints are evaluated, not a post-hoc selection of the best validation checkpoint.
- Shaped versus unshaped training uses the same architecture, episode budget, exploration prior and seeds.
- 20 shared evaluation scenario seeds per circuit (50000–50019). HAM starts P6, with the recorded 2023 starting compound/age.
- Frozen pace calibration comes from 2022 races. Field behavior, traffic and opponent schedules remain model assumptions. Safety-car probability is zero.
- The previous one-step/one-update run and this run differ in two settings. Their difference cannot isolate an n-step effect.

Source report SHA-256: `0fce1dce043d9ad57c23fe116fae33645c1304b178cd707f229ff09d6dbdee0e`.  
Raw evaluation SHA-256: `e056f2c0d50137ec0648d3fddad510f5b4a18804b91b9d1a51c6f456dd3fcc34`.  
Summarizer SHA-256: `d526fb783f7aa0abafb99df2c0d4e1d77da126fb95ac4739924afe84e966c489`.

The complete source/settings hashes and both policy settings are retained in `extension-analysis.json`. Checkpoint hashes were checked against the completed source report before analysis.

| Checkpoint | SHA-256 | Gradient updates |
|---|---|---:|
| `unshaped-11.pt` | `b52f1183ccacce3aad6cf1fbf8eadca87b70d11e85daa7f4870949f7d7b1a305` | 2372 |
| `unshaped-22.pt` | `71f914fde6a0cad151b1fd96ce0c42591eb0aa216223a9fdac10047c95b71ba9` | 2372 |
| `unshaped-33.pt` | `3644c17b4a60dda47ed1aeca6703288587ea44b77c756b1618e0d8ef80c1b3bb` | 2372 |
| `shaped-11.pt` | `a14a99437adccb41106401f4349e8867703a9b8d94600e1c4f28e5cfd4d00c7f` | 2372 |
| `shaped-22.pt` | `51619aa0461816456cac8be1047093e9f0c33058404cc85b81b35e32aa7be89d` | 2372 |
| `shaped-33.pt` | `b985b5db5e0b454b6c447b9827311f823ae4b2a2775ab85812a828f3d78cb916` | 2372 |

## Legality and modeled outcomes

Legal rate reflects the environment’s shared action constraints, including the compulsory final compound change. It does not demonstrate that the network independently learned every sporting rule. Times below are simulated race times; the historical-schedule column is not an observed historical finishing time.

| Circuit | Policy | Legal rate | Modeled time (s) | Pit stops | Rollouts |
|---|---|---:|---:|---:|---:|
| Bahrain | shaped | 100.0% | 5718.464 | 1.667 | 60 |
| Bahrain | unshaped | 100.0% | 5675.347 | 2.133 | 60 |
| Bahrain | fixed | 100.0% | 5682.268 | 1.000 | 20 |
| Bahrain | greedy | 100.0% | 5668.821 | 2.000 | 20 |
| Bahrain | historical_schedule | 100.0% | 5673.633 | 2.000 | 20 |
| Monza | shaped | 100.0% | 4581.943 | 2.000 | 60 |
| Monza | unshaped | 100.0% | 4550.771 | 1.000 | 60 |
| Monza | fixed | 100.0% | 4537.283 | 1.000 | 20 |
| Monza | greedy | 100.0% | 4575.189 | 1.000 | 20 |
| Monza | historical_schedule | 100.0% | 4549.277 | 1.000 | 20 |
| Silverstone | shaped | 100.0% | 4929.439 | 1.667 | 60 |
| Silverstone | unshaped | 100.0% | 4907.722 | 1.000 | 60 |
| Silverstone | fixed | 100.0% | 4872.873 | 1.000 | 20 |
| Silverstone | greedy | 100.0% | 4920.886 | 1.000 | 20 |
| Silverstone | historical_schedule | 100.0% | 4912.063 | 1.000 | 20 |

## Post-hoc paired inference

The original experiment tested shaped policies against controls and the unshaped arm. This additional analysis was requested after training and is explicitly **post hoc**. Its single family contains all 21 comparisons: each learned arm versus three controls, plus shaped versus unshaped, across all three circuits. Holm correction applies to the entire family.

Each delta is policy minus comparator; negative favors the policy. The 95% intervals use a paired crossed bootstrap over independent training seeds and shared scenario columns. They are exploratory, unstable with three seeds, and not adjusted for multiplicity. Two-sided exact sign-flip tests operate on training-seed mean deltas, with minimum attainable p=0.25.

| Circuit | Policy | Comparator | Mean delta | Exploratory 95% interval | Exact p | Holm p |
|---|---|---|---:|---|---:|---:|
| Bahrain | shaped | fixed | +5.067 | [+2.933, +8.400] | 0.250 | 1.000 |
| Bahrain | shaped | greedy | +7.817 | [+5.617, +11.201] | 0.250 | 1.000 |
| Bahrain | shaped | historical_schedule | +6.867 | [+4.600, +10.250] | 0.250 | 1.000 |
| Bahrain | unshaped | fixed | -1.517 | [-2.500, -0.417] | 0.250 | 1.000 |
| Bahrain | unshaped | greedy | +1.233 | [+0.300, +2.401] | 0.250 | 1.000 |
| Bahrain | unshaped | historical_schedule | +0.283 | [-0.750, +1.533] | 0.500 | 1.000 |
| Bahrain | shaped | unshaped | +6.583 | [+3.617, +10.800] | 0.250 | 1.000 |
| Monza | shaped | fixed | +8.033 | [+4.450, +10.300] | 0.250 | 1.000 |
| Monza | shaped | greedy | +0.933 | [-2.650, +3.217] | 0.750 | 1.000 |
| Monza | shaped | historical_schedule | +5.833 | [+2.350, +8.100] | 0.250 | 1.000 |
| Monza | unshaped | fixed | +2.250 | [+0.600, +3.683] | 0.250 | 1.000 |
| Monza | unshaped | greedy | -4.850 | [-6.500, -3.400] | 0.250 | 1.000 |
| Monza | unshaped | historical_schedule | +0.050 | [-1.601, +1.500] | 1.000 | 1.000 |
| Monza | shaped | unshaped | +5.783 | [+3.950, +7.751] | 0.250 | 1.000 |
| Silverstone | shaped | fixed | +10.567 | [+9.350, +12.300] | 0.250 | 1.000 |
| Silverstone | shaped | greedy | +1.367 | [+0.250, +3.050] | 0.250 | 1.000 |
| Silverstone | shaped | historical_schedule | +3.267 | [+2.000, +4.951] | 0.250 | 1.000 |
| Silverstone | unshaped | fixed | +7.067 | [+5.750, +9.100] | 0.250 | 1.000 |
| Silverstone | unshaped | greedy | -2.133 | [-3.500, +0.000] | 0.500 | 1.000 |
| Silverstone | unshaped | historical_schedule | -0.233 | [-1.567, +1.801] | 1.000 | 1.000 |
| Silverstone | shaped | unshaped | +3.500 | [+3.050, +4.100] | 0.250 | 1.000 |

## Boundaries and remaining work

- Already inspected development data; no untouched final holdout.
- Three independent training seeds: the two-sided exact sign-flip p-value cannot be below 0.25.
- Bootstrap intervals are exploratory with only three training seeds and are not multiplicity-adjusted.
- Assumed field dynamics determine finishing position; historical schedules are replayed in the same twin.
- No result here establishes superiority over the proprietary simulator or RSRL results in the ACM paper.
- The old run used one-step targets and one update per episode; this run changes both, preventing isolated causal attribution.
- Legal actions are constrained by inventory and terminal compound masks; legal rate is not evidence of unconstrained rule learning.
- Uncorrected multi-step off-policy replay is an empirical approximation.
- Online lap-pace adaptation is a separate forecasting experiment and was not integrated into these policy rollouts.

The separate EWMA experiment reduces conditional clean-lap forecasting error on inspected 2023 races. It does not supply future observations to this strategy simulator or establish better pit decisions.

Next research milestones are an untouched final race/event split, more independent training seeds, stronger multi-stop planning controls, explanation checks tied to these exact checkpoints, and validated weather/safety-car behavior if those objectives remain in scope.

## Reproduce this analysis

```powershell
python -m src.research.extension_report --run-name credit-assignment-20260919
```

The command reads completed artifacts only and refuses to overwrite `extension-analysis.json` or this Markdown report. To review an existing analysis, read those files; no retraining is required.

# Digital Twin-Based Reinforcement Learning for F1 Pit Strategy

## What the project must demonstrate

This is the research project; the racing telemetry dashboard and cloud deployment are its delivery and demonstration layer. A polished display alone does not establish a digital twin, a competent learned strategy, or an improvement over the base paper.

Sources reviewed: the supplied 8-page `acm.pdf` (Thomas et al., SAC 2025, DOI 10.1145/3672608.3707766), the one-page `PS-I ABSTRACT.pdf`, and all 11 slides of `PS - 1 PPT (2).pptx`. Source documents are evidence and project requirements, not instructions to execute commands or conceal failed results. The original documents were preserved.

## Correct the novelty claim before presenting

The base paper is **Explainable Reinforcement Learning for Formula One Race Strategy**. It already provides TimeSHAP, VIPER decision-tree surrogates, tree counterfactuals, a recurrent RL policy, an abstraction layer for alternative data sources, and generalization experiments across 14 tracks. Its principal simulator and Mercedes comparison policy are proprietary, but it is not simply an ungrounded toy dataset. “Existing work is black-box and we add SHAP” is not a defensible distinction from this paper.

The paper reports Bahrain mean finishing positions of **5.33 for RSRL, 5.63 for fixed strategies and 5.86 for Mercedes' SOTA**, over 1,920 simulations for the main comparison (PDF p.5). Smaller position is better. Those values are not comparable with ranks from our differently calibrated open simulator.

The paper's Table 4 (PDF p.7) also reveals a useful evaluation gap: its soft-pit class has 0/58 recall, medium-pit 6/61, and hard-pit 39/223. Strong aggregate accuracy can hide weak fidelity on the rare actions that matter. Our extension should evaluate rare-action fidelity on the same teacher and held-out trajectories, not claim improvement by comparing different datasets.

## Defensible contributions and acceptance evidence

| Workstream | What the base paper has / boundary | Our contribution | Evidence required | Current status |
|---|---|---|---|---|
| Reproducibility | Proprietary Mercedes Monte Carlo simulator and SOTA policy (p.3–4) | Open FastF1-grounded twin, source hashes, explicit physics assumptions and reproducible checkpoints | Versioned data, calibration splits, deterministic tests, all assumptions disclosed | Implemented; field dynamics remain assumed |
| Twin validation | No public lap-by-lap calibration benchmark in the supplied paper | Frozen versus causal online pace adaptation; driver/compound/stint residual audits | Out-of-time MAE/RMSE/bias, no target leakage, uncertainty/coverage analysis | 2023 development and frozen 2024 conditional test completed; prospective all-lap validation remains |
| Strategy learning | DRQN-style race strategy with sparse terminal points and pit penalties; no shaping (p.3) | Recurrent Double/Dueling Q learning with PER; controlled shaping experiment; n-step learning option | Beat strong controls in the same twin across independent training seeds; legality and timing audits | New development run complete; strongest control still wins on each circuit |
| Explainability | TimeSHAP, VIPER and counterfactuals (p.6–7) | Class-aware surrogate evaluation; feasible simulator action interventions; attribution stability | Per-action precision/recall/F1 with support, macro-F1, forced-action exclusions, background sensitivity | Implemented partially; rare-action improvement/stability not established |
| Generalization | 1/2/9-track training and tests across 14 tracks (p.5–6) | Explicit circuit/driver holdouts and equal total/per-track budgets | Unseen-RL circuit distinguished from unseen calibration; fresh race holdout | Runner supports circuit holdout; experiment pending |
| Historical validation | Illustrative parallels to real decisions | Recorded schedules replayed alongside learned and rule-based policies, plus agreement and pit-window error | Observed facts separate from simulated counterfactual race-time estimates | Conditional schedule benchmark implemented; event-matching metrics need extension |
| Weather / SC | Safety-car state and modeled race dynamics | Explicit wet/SC validation if retained in project scope | Weather inputs, wet compounds, correct legality, queue compression, held-out event checks | Wet racing unsupported; do not claim weather robustness |
| Driver / multi-agent / human input | Listed future directions (p.8; driver evaluation also p.4) | Possible later extension | Controlled experiments for each added claim | Deferred; not prerequisites for the current single-car project |

## Scope of real data

Historical lap timing, compound age, pit laps, track status and driver labels come from FastF1. Public feeds do not give true fuel mass, tire temperature or tire wear sensors. Fuel starts at an assumed 105 kg, burns linearly, and uses 0.03 s/kg. Tire degradation coefficients are fitted pace effects rather than measured tire wear. Counterfactual outcomes depend on the twin; the actual finishing time from a historical race cannot serve as the observed outcome for a different hypothetical strategy.

The telemetry lab's 10 Hz stream is synthetic server-generated car data. Its separate OpenF1 mode is a recorded two-minute Singapore 2023 FP2 replay. Neither is a live F1 race feed or the learned pit-policy inference service. Keep that distinction visible in the dashboard and viva.

## First measured extension: causal adaptation

The new forecasting experiment predicts each clean lap before incorporating its observed residual into a driver-specific online offset. Alpha=0.2 is fixed; no current or future target enters its own prediction. It reduces development-set MAE as follows:

| 2023 development race | Clean laps | Frozen MAE | Online MAE |
|---|---:|---:|---:|
| Bahrain | 889 | 1.041 s | 0.414 s |
| Silverstone | 782 | 1.901 s | 0.493 s |
| Monza | 859 | 0.512 s | 0.339 s |

This is a meaningful forecasting result in the open project, not proof of better pit strategy or superiority over the ACM paper. Previous observed laps are available to a live predictor, but hypothetical future residuals are unavailable to a strategy simulator. The already inspected 2023 races are development validation, not a final untouched holdout.

Artifacts: `data/research/online-validation.json`, `src/research/online_validation.py`, and leakage tests in `tests/test_research_extensions.py`. The RL development-run protocol is in `RESEARCH_EXTENSION_PROTOCOL.md`.

## Completed extension and frozen test update

The run `credit-assignment-20260919` completed six 600-episode models (three seeds, with and without shaping), using 10-step targets and four updates per episode. Unshaped mean positions are Bahrain 9.883, Silverstone 14.467 and Monza 11.800. They remain worse than the best respective control (8.650, 7.400, 9.550). Every tested strategy was legal under shared environment masks. The post-hoc 21-comparison paired analysis reports all controls and both arms with Holm correction. Three independent seeds cannot yield p<0.05 under the specified exact sign-flip test. See `RESEARCH_EXTENSION_RESULTS.md`; no policy-superiority claim is established.

The frozen 2024 **pace-forecast** test is now complete: 2,537 selected driver-laps across Bahrain, Silverstone and Monza. Pooled MAE falls from **2.580 s to 0.858 s**. Adaptive-minus-frozen MAE is -1.722 s, with a conditional driver-block bootstrap interval [-1.937, -1.509] s. Per-race MAE changes are 2.577→0.487, 3.129→1.875 and 2.195→0.543 s respectively. Settings were fixed before fetching; a discovered fuzzy event-name mismatch was excluded and corrected using exact source identity, as disclosed in `FORECAST_HOLDOUT_PROTOCOL.md`.

This tests the extension's causal update ordering under a temporal shift. Eligibility is retrospective: accuracy/track/pit flags are known after a lap. Driver-block intervals assume approximately independent drivers and condition on these races. A final pit-policy holdout, prospective all-lap forecasting, weather dynamics and stronger rare-action explanations remain open. Thus the earlier workstream table's “fresh holdout pending” is now resolved **for conditional pace forecasting only**, not for strategy performance.

The downloadable kit contains current source, normalized data, archived checkpoints/reports and hashes. Source evolved after historical runs (including the ingestion identity fix); historical reports retain their own training-time source hashes. Do not treat the current code bundle as an unchanged source snapshot of every older experiment.

## Presentation corrections (apply to the supplied abstract and slides)

For slides 3, 5 and 8 and the abstract, replace categorical claims that prior work offers no explanations or no real grounding with a narrower research gap: **public reproducibility, transparent calibration and validation, rare-action explanation quality, and controlled generalization**. Say “FastF1-grounded simulator” rather than implying that arbitrary alternate race outcomes are real telemetry. Avoid claiming that neural policies produce optimal actions. Learning, validation and deployment are different milestones.

Suggested project positioning: “We develop an open, auditable race-strategy twin calibrated from historical Formula 1 data, evaluate a recurrent reinforcement-learning policy against shared-simulator baselines, and explain its decisions with temporal attributions and feasible action counterfactuals. We extend evaluation with causal online pace adaptation and action-specific explanation metrics. Results and limitations are reported using race-level data splits and reproducible experiments.”

## Definition of completion

The major project is complete when its runnable pipeline, evaluations, dashboard and report agree; every performance claim links to an experiment; a final untouched test split is evaluated once; and the stated objectives are either met with evidence or explicitly reported as negative results. Repeating experiments until a favorable test result appears is not valid validation. Claim “overcame a limitation” only for the particular tested limitation, with its remaining boundary stated.

# Phase I research implementation

## Target and current evidence

The target is an open FastF1-calibrated race twin, competent recurrent pit policy,
causal lap forecasting, explanations, and a dashboard tied to saved experiments.
Source scope and paper comparison are recorded in PROJECT_ALIGNMENT.md. TimeSHAP,
VIPER and recurrence already exist in the base paper; their presence alone is not
novelty. Better race performance and explanation quality require matched evidence.

## First completed implementation milestone

- Replaced scripted historical inference with checkpoint calls on every lap,
  retaining recurrent hidden state and legal-action masks.
- Exported simulator-derived position, elapsed time, compound, rivals and Q-values.
- Removed unsupported P2, lap-41 overtake and thermal-control dashboard narratives.
- Added a finite-horizon calibration-only planning control supporting multiple
  stops, tyre inventory and the dry compound rule. Exhaustive small-race search
  verifies its solution. Its objective excludes traffic, rivals and safety cars;
  it is not globally optimal for the stochastic twin.
- Rebuilt the local historical artifact. In scenario 20230709, existing learned
  policy P17, recorded-schedule replay P14, calibration planner P6. This is one
  development scenario, not a benchmark or real-world counterfactual result.

## Work order and completion evidence

1. **Pit timing and optimization:** add the planner to paired multi-circuit
   evaluation; diagnose action frequencies, forced-final-stop rate, Q margins and
   Bellman targets. Use training-only validation to choose changes. Compare
   matched training budgets and independent seeds; retain failed runs.
2. **Twin fidelity:** audit the planner's lap-2 hard-tyre choice against fitted
   compound/age support. Validate stint residuals and pit-loss distributions.
   Improve opponent/traffic dynamics with held-out checks before interpreting
   position improvements as fidelity improvements. Wet/SC robustness needs its
   own implemented dynamics and evidence.
3. **Explanation quality:** compare ordinary and balanced surrogates on the same
   teacher trajectories, with per-action support/F1 and compulsory-action
   exclusions. Measure temporal-attribution background sensitivity. Evaluate
   action interventions across shared future scenarios.
4. **Generalization:** freeze a circuit/driver test protocol and training budget;
   keep previously inspected 2023/2024 data labelled as development/inspected.
   Unseen-by-policy and unseen-by-calibration are separate experiments.
5. **End-to-end completion:** export model-matched results/explanations to every
   relevant dashboard view; reconcile the report with measured results. Do not
   set a desired finishing position or tune against a final held-out test.

Success means runnable, verified research with honest results. An algorithm's
superiority cannot be guaranteed in advance or achieved by changing display data.

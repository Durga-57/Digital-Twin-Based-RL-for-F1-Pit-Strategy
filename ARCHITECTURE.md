# PITWALL — Explainable open F1 strategy research

## Current scope — 18 September 2026

The user's clarified objective supersedes the workstation expansion below. Build an open FastF1-calibrated Gym twin, D3RQN-PER, matched-budget potential-based shaping experiments, paired multi-circuit benchmarks, and TimeSHAP/class-balanced VIPER/counterfactual explanations. The movie references specify visual presentation only. CFD and a general race-engineering platform are not project deliverables.

The implemented architecture is:

```mermaid
flowchart LR
  F[FastF1 race data] --> C[Train-only pace and pit-loss calibration]
  C --> G[Open Gym race twin]
  G <--> R[D3RQN-PER]
  R --> B[Paired baselines and shaping ablations]
  R --> X[TimeSHAP / balanced VIPER / counterfactuals]
  B --> A[Versioned research artifacts]
  X --> A
  A --> U[Workstation-style research dashboard]
```

See [RESEARCH.md](RESEARCH.md) for the authoritative implementation, protocol and remaining limitations, and [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md) for initial measured results. Current experiments do not establish the research success criteria.

---

## Archived proposal — superseded, not the implementation plan

Status: proposed target architecture, revised 15 September 2026. This document records the expanded product direction; it does not claim the capabilities below are implemented.

## Product intent

Build a synchronized engineering workstation for race observation, telemetry analysis, alternative strategy evaluation, car-system inspection and aerodynamic experiments. The supplied F1 movie screenshots are visual and workflow references, not evidence of actual team software, sensor availability or validated physics.

Workspaces:

1. Race Control: classification, intervals, sectors, circuit position, stints, weather and race-control events.
2. Telemetry: synchronized speed, throttle, brake state, gear and RPM; driver/lap overlays by session time or lap distance.
3. Strategy: branch from a selected instant; compare pit windows, compounds, rival responses, neutralization and weather scenarios.
4. Car Systems: selectable components in a 3D car, channel history, model estimates and source availability.
5. Aero Lab: geometry, mesh, boundary conditions, solver jobs, pressure/velocity fields, streamlines and scenario comparison.

## System boundaries

```mermaid
flowchart TD
  Sources[Historical feeds / live adapters / simulator imports] --> Ingest[Validate, normalize, timestamp]
  Ingest --> Log[Immutable event and telemetry store]
  Log --> State[Session clock and state reconstruction]
  State --> API[API and streaming gateway]
  API <--> UI[Dockable engineering workstation]
  State --> Branch[Scenario snapshot]
  Branch --> Jobs[Durable computation jobs]
  Jobs --> Race[Race and vehicle simulation workers]
  Race --> Strategy[Search and uncertainty evaluation]
  Strategy --> Results[Versioned results and explanations]
  Results --> API
  Geometry[Geometry and boundary conditions] --> CFD[Offline CFD workers]
  CFD --> Fields[Field artifacts and validated response maps]
  Fields --> API
  Fields -. calibrated compatible maps .-> Race
```

The API, race workers and CFD workers have independent lifecycles. Heavy computation must not block replay or user interaction. Begin with one backend codebase and explicit module boundaries; deploy additional workers when measured load requires them.

## Data and synchronization contract

Every observation has session ID, car/channel ID, source, source timestamp, ingestion timestamp, sequence/revision, units and quality. Values distinguish observed, estimated, assumed and unavailable. Interpolation is tracked separately from source observations.

Use one session clock across panels and windows. Preserve each channel's native sampling rate. Rendering at 60 frames per second does not create 60 Hz measurements. Interpolate continuous position only across bounded valid gaps; use discrete updates for flags, compounds and pit events. Show stale or missing channels explicitly.

Normalize coordinates and validate start/finish, lap wrapping, pit-lane routing and missing-position behavior. Define interval semantics separately from differences between same-lap completion timestamps. Never silently merge provider conflicts; record source precedence and discrepancies.

Historical replay is immutable. A changed pit decision creates a new scenario ID and simulated future. A blind evaluation exposes only information available by its decision timestamp; hindsight experiments are explicitly separate. Calibration data must respect that cutoff too.

## Core objects

- SessionManifest: event identity, circuit version, entrants, source coverage and season-specific rules version.
- TelemetryChunk and RaceEvent: normalized observations and discrete changes.
- RaceSnapshot: all car states at a session instant, including estimates and uncertainty.
- ScenarioSpec: parent snapshot, interventions, objective, tyre inventory and rival/weather assumptions.
- SimulationRun: scenario, simulator/model versions, seeds, status and artifact references.
- DecisionResult: candidate actions, legal-action mask, paired outcome comparisons, uncertainty and reasons.
- AeroCase: geometry hash, mesh, physical models, boundary conditions, solver version and convergence evidence.

## Simulation and optimization

Use multiple levels of detail:

- Event/sector race model for full-field strategy ensembles: driver pace, tyre degradation, pit transit/service, traffic, neutralization, lapped cars and rival behavior.
- Lap-distance vehicle model for supported setup, fuel/energy and tyre sensitivity experiments. Parameters require provenance and calibration; unsupported variables remain assumptions.
- Offline CFD for aerodynamic experiments. Solver fields belong to the supplied geometry and boundary conditions. A generic car cannot establish the aerodynamic behavior of a current team car.

The strategy engine first enumerates or searches feasible pit windows and compound sequences. Compare candidates using common random scenarios for lower-noise comparisons. Recompute as observations arrive. Add learned policies only after they outperform meaningful search and rule baselines on unseen races and robustness tests.

Use constraints to exclude invalid actions. Model single-car elapsed time first; promote position and team-points objectives after validating field interactions. Double-stacking needs a shared team pit resource. Future rival stops and safety-car onset must never leak into blind policy inputs.

Explanations should emphasize counterfactual outcome differences, sensitivity and constraints. Policy attribution is supplementary and must match the exact model and state. Narrative generation consumes structured results and cannot invent numerical advantages.

## Technology decisions

- Retain React/TypeScript for workspace composition, commands and layout. Rewrite tightly coupled prototype screens around shared state and panel contracts.
- Use Canvas/WebGL for dense telemetry and moving circuit overlays; Three.js for interactive car geometry and field presentation. Keep animation outside React's per-frame render cycle.
- Use Python/FastAPI for APIs and domain orchestration; retain scientific Python for calibration. Start with vectorized CPU simulation; select native kernels or GPU batching only after profiling representative scenarios.
- Store immutable datasets and result arrays as versioned columnar/file artifacts. Use PostgreSQL for sessions, scenarios, jobs and decision metadata. Use a durable queue with retries, cancellation, idempotency and worker heartbeats.
- Use OpenFOAM for the initial CFD toolchain and ParaView for scientific inspection/export. Run CFD on a separate Linux worker environment with explicit CPU/RAM quotas.
- Keep trained policies and models in a registry with input schema, training split, metrics, calibration domain and content hashes.

## Data sources and limitations

FastF1 remains an initial historical analysis adapter. Add OpenF1 for documented telemetry, position and event endpoints, with capability checks per session. Their overlap is not automatically independent corroboration.

OpenF1 documents approximately 3.7 Hz car data and a binary brake channel. Historical data from 2023 is available without authentication; live access requires a subscription. Its stated intended uses are educational/noncommercial; commercial distribution requires a suitable data arrangement.

The inspected public feed schemas do not supply the complete internal channels needed for exact fuel mass, battery state, tyre carcass temperature, pressure, suspension loads or aero fields. Support these through simulator imports, explicitly parameterized models, or appropriately obtained engineering data. Do not infer their availability from the movie screens.

## Delivery and acceptance

1. Synchronized Race Control + Telemetry: real session-time playback, seek, driver selection, circuit markers and trace cursors. Acceptance: repeatable seek, correct discrete event timing, bounded interpolation and no future data in blind playback.
2. Strategy workbench: branch at a decision instant, compare legal alternatives, save results. Acceptance: correct elapsed-time accounting, seed reproducibility and useful comparisons against baselines.
3. Car Systems: interactive geometry and channel binding. Acceptance: each visible quantity resolves to a source, estimate or explicit unavailable state.
4. Aero Lab: one documented geometry and solved case, then controlled parameter sweeps. Acceptance: mesh sensitivity, convergence and force/field checks; no decorative lines presented as computed flow.
5. Broader validation and live adapters: unseen sessions/circuits, reconnect handling and source-specific access. Acceptance: publish error by condition, empirical interval coverage, stale-data behavior and measured latency.

Proposed performance targets, to benchmark rather than claim: 60 fps on an agreed workstation; cached seek under 250 ms at p95; an initial bounded strategy comparison within 2 seconds with progressive refinement. CFD completion time is case-dependent and asynchronous.

The existing dashboard, replay exporter and pilot models are useful references. Consolidate their contracts and retire duplicate production paths after comparison; preserve pilots as reproducible experiments. The next implementation slice is synchronized historical timing, circuit position and telemetry through one clock.

## Sources checked 15 September 2026

- FastF1: https://github.com/theOehrly/Fast-F1
- OpenF1 data schemas: https://openf1.org/docs/
- OpenF1 access and intended use: https://openf1.org/
- Three.js rendering APIs: https://threejs.org/docs/
- OpenFOAM CFD: https://openfoam.org/
- ParaView scientific visualization: https://www.paraview.org/

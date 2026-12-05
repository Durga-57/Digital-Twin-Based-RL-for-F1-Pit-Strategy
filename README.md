# F1 Strategy Implementation - Explainable Digital Twin for Pit Stop Optimization

> **Historical race product (29 October 2026):** Run `npm run race` from `src/dashboard`, then open http://127.0.0.1:3001/. Follow Hamilton at Silverstone 2023 with recorded timing alongside fresh verified-model inference: actual P3, simulated P17. Includes playback, strategy comparison, model provenance and evidence download. See [HISTORICAL_RACE.md](HISTORICAL_RACE.md) for reproducibility and model limitations.

> **Latest project work (20 September 2026):** Start with [PROJECT_ALIGNMENT.md](PROJECT_ALIGNMENT.md), [RESEARCH_EXTENSION_RESULTS.md](RESEARCH_EXTENSION_RESULTS.md) and [FORECAST_HOLDOUT_RESULTS.md](FORECAST_HOLDOUT_RESULTS.md). The current APEX research/telemetry site is in [telemetry-cloud](telemetry-cloud/README.md). It shows recorded research evidence, live synthetic SSE telemetry and real historical OpenF1 replay. Forecast adaptation improved on the frozen 2024 test; the learned pit policies still fail to beat the strongest controls on every circuit. The original prototype below remains available.

> **Current research implementation (18 September 2026):** See [RESEARCH.md](RESEARCH.md) for the D3RQN-PER pipeline, reproducible commands and exact scope, and [RESEARCH_RESULTS.md](RESEARCH_RESULTS.md) for initial results. The dashboard now opens the research console. The older PPO/DQN prototype instructions below are retained for reference and are not the current research protocol.

This project implements an explainable digital twin with reinforcement learning for F1 pit stop strategy optimization, featuring a 3-screen cinematic React dashboard.

## Project Structure

```
FORMULA1/
├── src/
│   ├── data/              # Data pipeline
│   │   ├── bulk_fetcher.py
│   │   ├── preprocessor.py
│   │   ├── episode_builder.py
│   │   └── exporter.py
│   ├── twin/              # Digital twin engine
│   │   ├── degradation_fitter.py
│   │   ├── fuel_model.py
│   │   ├── digital_twin.py
│   │   └── validator.py
│   ├── agent/             # RL agents
│   │   ├── f1_env.py
│   │   ├── rule_based_agent.py
│   │   ├── trainer.py
│   │   └── evaluator.py
│   ├── explainability/    # XAI layer
│   │   ├── shap_explainer.py
│   │   ├── narrative_generator.py
│   │   └── evaluator.py
│   └── dashboard/         # React dashboard
│       ├── src/
│       │   ├── components/screens/
│       │   ├── components/panels/
│       │   ├── components/modals/
│       │   └── components/charts/
│       ├── package.json
│       └── vite.config.ts
├── requirements.txt
└── Makefile
```

## Setup Instructions

### 1. Python Backend Setup

```bash
# Install Python dependencies
pip install -r requirements.txt

# Fetch training data (25-35 races from 2022-2023)
python -m src.data.bulk_fetcher

# Preprocess data
python -m src.data.preprocessor
python -m src.data.episode_builder

# Build digital twin
python -m src.twin.degradation_fitter
python -m src.twin.fuel_model
python -m src.twin.validator

# Train RL agent
python -m src.agent.trainer

# Evaluate
python -m src.agent.evaluator

# Generate explanations
python -m src.explainability.shap_explainer
python -m src.explainability.evaluator

# Export data for dashboard
python -m src.data.exporter
```

### 2. React Dashboard Setup

```bash
cd src/dashboard
npm install
npm run dev
```

The dashboard will be available at `http://localhost:3000`

### 3. Build for Production

```bash
# Build dashboard
cd src/dashboard
npm run build

# The static files will be in dist/ directory
# Open dist/index.html in browser for offline demo
```

## Quick Start with Makefile

```bash
# Install Python dependencies
make setup

# Install frontend dependencies
make setup-frontend

# Run full pipeline
make fetch-data build-twin train eval explain export-data

# Start dashboard
make dashboard
```

## Key Features

### Digital Twin Engine
- Fuel-corrected degradation curves per (compound, circuit)
- Cliff lap detection via 2× median delta method
- Linear fuel burn/time correction
- 9-feature normalized state vector

### RL Strategy Agent
- DQN with custom Q-network architecture
- Rule-based baseline for comparison
- Regulation-compliant reward function
- Training on 25-35 races (2022-2023 seasons)

### Explainability Layer
- SHAP KernelExplainer for feature importance
- Plain-English narrative generation
- Quality metrics: Jaccard, cosine, ablation, sign sanity
- Target: Jaccard ≥ 0.75, Cosine ≥ 0.90

### 3-Screen Dashboard
1. **Configurator**: Circuit, driver, conditions selection
2. **Briefing**: Strategy preview with risk timeline
3. **Live Race**: Real-time simulation with 3 panels

## Target Metrics

| Metric | Target |
|--------|--------|
| Digital Twin MAE | < 0.8s |
| RL vs Real Agreement | ≥ Baseline Agreement |
| Jaccard Consistency | ≥ 0.75 |
| Cosine Consistency | ≥ 0.90 |
| Sign Sanity | ≥ 85% |

## Validation Races

- 2023 British GP (Silverstone) - Flagship, high degradation
- 2023 Bahrain GP - High degradation circuit
- 2023 Italian GP (Monza) - Low degradation circuit

## Technology Stack

**Python Backend:**
- fastf1, gymnasium, stable-baselines3
- torch, shap, scikit-learn
- pandas, numpy, matplotlib

**Frontend:**
- React 18 + Vite + TypeScript
- Tailwind CSS + shadcn/ui
- Plotly.js for visualizations

## License

MIT License

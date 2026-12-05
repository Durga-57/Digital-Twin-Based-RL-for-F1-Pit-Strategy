# Frozen 2024 temporal holdout results

The predictor and analysis were fixed in `FORECAST_HOLDOUT_PROTOCOL.md` before these races were fetched. This is conditional retrospective scoring of clean laps, using causal predict-before-update ordering. It does not establish better pit strategy or an operational all-lap live forecasting service.

| Race | Laps | Frozen MAE (s) | Adaptive MAE (s) | MAE difference (s) | Driver-block 95% interval |
|---|---:|---:|---:|---:|---|
| 2024-Bahrain | 987 | 2.577 | 0.487 | -2.090 | [-2.447, -1.755] |
| 2024-Silverstone | 643 | 3.129 | 1.875 | -1.254 | [-1.478, -1.042] |
| 2024-Monza | 907 | 2.195 | 0.543 | -1.652 | [-1.907, -1.401] |
| Pooled fixed races | 2537 | 2.580 | 0.858 | -1.722 | [-1.937, -1.509] |

Negative differences favor adaptation. Intervals condition on these three races and assume approximate independence of driver blocks; common team/weather/race shocks remain. They are not simultaneous intervals or a population claim across all tracks. Pooled resampling retains each driver across every race.

| Race | Frozen RMSE / bias (s) | Adaptive RMSE / bias (s) | Drivers absent from calibration |
|---|---:|---:|---|
| 2024-Bahrain | 2.777 / +2.569 | 0.710 / +0.306 | PIA, SAR |
| 2024-Silverstone | 3.556 / +2.222 | 2.844 / +0.342 | ALB, HUL, PIA, RUS, SAR, ZHO |
| 2024-Monza | 2.343 / +2.170 | 0.744 / +0.241 | ALB, COL, HUL, PIA |

## Interpretation and scope

- Settings stayed fixed: 2022 calibration; alpha=0.2; offsets reset for each driver/race; original clean-lap filter.
- Eligibility uses post-lap track status, accuracy and pit flags. No current lap time is used in its own prediction, but scoring is conditional on hindsight eligibility.
- Silverstone 2024 includes changing wet conditions. Retained slick/green laps are included as specified; this does not validate a weather model.
- Previously observed residuals are available for online adaptation but not for hypothetical counterfactual future laps.
- RL checkpoints and pit-policy comparisons were not evaluated on these races; this holdout applies only to pace forecasting.
- Public data freshness is established within this workspace, not as a claim that public races were never seen elsewhere.

## Provenance

Calibration SHA-256: `883d24cf757d8ef5640fe76fe2443787e429db375da57bee17a89adeb3b4fa53`.
Protocol SHA-256: `5c55a50f0f6e5774ed56fd63eabf03af9cbdda85cb02e1ca9cecd07e465837be`.
Full forecasts, RMSE/bias, per-driver/compound/stint metrics, source/model hashes and input failures are retained in `data/research/forecast-holdout-2024.json`. The original 2023 development report was verified unchanged.

Reproduce from a clean workspace with the locked inputs: `python -m src.research.forecast_holdout`. The runner refuses to overwrite recorded results. Review existing evidence without rerunning the test.

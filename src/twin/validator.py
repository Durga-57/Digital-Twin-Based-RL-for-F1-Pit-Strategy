"""
Validator - Validates digital twin accuracy with MAE/RMSE per validation race
Reports metrics separately for each of the 3 validation races
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass
import pickle
import glob
import logging

from .digital_twin import DigitalTwin, TwinState
from .degradation_fitter import load_degradation_models
from .fuel_model import load_fuel_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EPISODES_DIR = Path("data/episodes")
VALIDATION_RACES = [
    ("2023", "Great Britain"),  # Flagship - Silverstone, high deg
    ("2023", "Bahrain"),        # High degradation circuit
    ("2023", "Italy"),          # Monza, low degradation circuit
]


@dataclass
class ValidationMetrics:
    """Validation metrics for a single race"""
    year: int
    race_name: str
    circuit: str
    driver: str
    
    mae: float  # Mean Absolute Error
    rmse: float  # Root Mean Square Error
    mape: float  # Mean Absolute Percentage Error
    within_05s: float  # % of predictions within 0.5s
    within_1s: float  # % of predictions within 1.0s
    
    total_laps: int
    predictions: List[Tuple[int, float, float]]  # (lap, predicted, actual)


def validate_episode(twin: DigitalTwin, episode, driver: str) -> ValidationMetrics:
    """
    Validate digital twin against a single episode
    """
    from src.data.episode_builder import RaceEpisode
    
    if not isinstance(episode, RaceEpisode):
        raise TypeError("episode must be a RaceEpisode")
    
    # Initialize twin state from episode
    state = twin.initialize_from_episode(episode, driver)
    
    predictions = []
    actual_lap_times = []
    predicted_lap_times = []
    
    # Iterate through laps
    for lap in episode.laps:
        if lap.driver != driver:
            continue
        
        # Get actual lap time
        actual_time = lap.lap_time
        
        # Predict lap time using twin
        predicted_time = twin.predict_lap_time(state)
        
        predictions.append((lap.lap_number, predicted_time, actual_time))
        actual_lap_times.append(actual_time)
        predicted_lap_times.append(predicted_time)
        
        # Step the twin forward (stay out action)
        state = twin.step(state, action=0)
    
    # Calculate metrics
    actual_arr = np.array(actual_lap_times)
    predicted_arr = np.array(predicted_lap_times)
    
    errors = np.abs(actual_arr - predicted_arr)
    mae = np.mean(errors)
    rmse = np.sqrt(np.mean((actual_arr - predicted_arr) ** 2))
    mape = np.mean(errors / actual_arr) * 100
    
    within_05s = np.mean(errors <= 0.5) * 100
    within_1s = np.mean(errors <= 1.0) * 100
    
    return ValidationMetrics(
        year=episode.year,
        race_name=episode.race_name,
        circuit=episode.circuit,
        driver=driver,
        mae=mae,
        rmse=rmse,
        mape=mape,
        within_05s=within_05s,
        within_1s=within_1s,
        total_laps=len(predictions),
        predictions=predictions
    )


def validate_all_races() -> Dict[str, List[ValidationMetrics]]:
    """
    Validate digital twin on all validation races
    Returns dict keyed by race identifier
    """
    from src.data.episode_builder import RaceEpisode
    
    # Initialize twin
    twin = DigitalTwin()
    
    # Load validation episodes
    validation_episodes = {}
    for year, race_name in VALIDATION_RACES:
        episode_files = glob.glob(str(EPISODES_DIR / "test" / f"{year}_{race_name.replace(' ', '_')}_*.pkl"))
        episodes = []
        for file_path in episode_files:
            with open(file_path, 'rb') as f:
                episode = pickle.load(f)
                episodes.append(episode)
        validation_episodes[f"{year}_{race_name}"] = episodes
    
    # Validate each race
    results = {}
    for race_key, episodes in validation_episodes.items():
        race_results = []
        for episode in episodes:
            # Validate for each driver in the episode
            for lap in episode.laps:
                driver = lap.driver
                # Only validate once per driver
                if any(m.driver == driver for m in race_results):
                    continue
                
                try:
                    metrics = validate_episode(twin, episode, driver)
                    race_results.append(metrics)
                    logger.info(f"Validated {race_key} {driver}: MAE={metrics.mae:.3f}s")
                except Exception as e:
                    logger.error(f"Error validating {race_key} {driver}: {e}")
        
        results[race_key] = race_results
    
    return results


def print_validation_report(results: Dict[str, List[ValidationMetrics]]):
    """Print validation report"""
    print("\n" + "="*80)
    print("DIGITAL TWIN VALIDATION REPORT")
    print("="*80)
    
    for race_key, metrics_list in results.items():
        print(f"\n{race_key}")
        print("-" * 80)
        
        if not metrics_list:
            print("No validation results available")
            continue
        
        # Aggregate metrics across drivers
        maes = [m.mae for m in metrics_list]
        rmses = [m.rmse for m in metrics_list]
        mapes = [m.mape for m in metrics_list]
        within_05s = [m.within_05s for m in metrics_list]
        within_1s = [m.within_1s for m in metrics_list]
        
        print(f"Drivers validated: {len(metrics_list)}")
        print(f"MAE:  {np.mean(maes):.3f}s ± {np.std(maes):.3f}s")
        print(f"RMSE: {np.mean(rmses):.3f}s ± {np.std(rmses):.3f}s")
        print(f"MAPE: {np.mean(mapes):.2f}% ± {np.std(mapes):.2f}%")
        print(f"Within 0.5s: {np.mean(within_05s):.1f}%")
        print(f"Within 1.0s: {np.mean(within_1s):.1f}%")
        
        # Per-driver breakdown
        print("\nPer-driver breakdown:")
        print(f"{'Driver':<15} {'MAE (s)':<10} {'RMSE (s)':<10} {'MAPE (%)':<10} {'±0.5s':<10} {'±1.0s':<10}")
        print("-" * 80)
        for m in metrics_list:
            print(f"{m.driver:<15} {m.mae:<10.3f} {m.rmse:<10.3f} {m.mape:<10.2f} {m.within_05s:<10.1f} {m.within_1s:<10.1f}")
    
    print("\n" + "="*80)
    print("TARGET METRICS: MAE < 0.8s")
    print("="*80)


def save_validation_results(results: Dict[str, List[ValidationMetrics]]):
    """Save validation results to file"""
    from pathlib import Path
    import json
    
    output_dir = Path("data/validation")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Convert to serializable format
    serializable_results = {}
    for race_key, metrics_list in results.items():
        serializable_results[race_key] = [
            {
                'year': m.year,
                'race_name': m.race_name,
                'circuit': m.circuit,
                'driver': m.driver,
                'mae': m.mae,
                'rmse': m.rmse,
                'mape': m.mape,
                'within_05s': m.within_05s,
                'within_1s': m.within_1s,
                'total_laps': m.total_laps
            }
            for m in metrics_list
        ]
    
    output_path = output_dir / "validation_results.json"
    with open(output_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    logger.info(f"Saved validation results to {output_path}")


def main():
    """Main validation pipeline"""
    logger.info("Starting digital twin validation...")
    
    # Validate all races
    results = validate_all_races()
    
    # Print report
    print_validation_report(results)
    
    # Save results
    save_validation_results(results)
    
    logger.info("Validation complete!")


if __name__ == "__main__":
    main()

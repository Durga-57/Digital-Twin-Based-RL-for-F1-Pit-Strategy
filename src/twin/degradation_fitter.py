"""
Degradation Fitter - Fits fuel-corrected degradation curves per (compound, circuit)
Excludes stints with R² < 0.4
Detects cliff laps via 2× median delta
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Tuple, Optional
from dataclasses import dataclass
from scipy import stats
from scipy.optimize import curve_fit
import pickle
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EPISODES_DIR = Path("data/episodes")
MODELS_DIR = Path("data/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def linear_degradation_model(tyre_life: np.ndarray, a: float, b: float) -> np.ndarray:
    """
    Linear degradation model: deg_rate = a + b * tyre_life
    """
    return a + b * tyre_life


def exponential_degradation_model(tyre_life: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """
    Exponential degradation model: deg_rate = a * exp(b * tyre_life) + c
    """
    return a * np.exp(b * tyre_life) + c


def fit_degradation_curve(tyre_lives: np.ndarray, deg_rates: np.ndarray) -> Tuple[str, Dict, float]:
    """
    Fit degradation curve to stint data
    Returns (model_type, params, r_squared)
    """
    if len(tyre_lives) < 5:
        # Not enough data points
        return 'linear', {'a': 0.0, 'b': 0.0}, 0.0
    
    # Try linear fit first
    try:
        params_linear, _ = curve_fit(linear_degradation_model, tyre_lives, deg_rates, 
                                     p0=[0.0, 0.01], maxfev=10000)
        pred_linear = linear_degradation_model(tyre_lives, *params_linear)
        r2_linear = stats.linregress(deg_rates, pred_linear).rvalue ** 2
    except:
        r2_linear = -1.0
        params_linear = {'a': 0.0, 'b': 0.0}
    
    # Try exponential fit
    try:
        params_exp, _ = curve_fit(exponential_degradation_model, tyre_lives, deg_rates,
                                  p0=[0.01, 0.01, 0.0], maxfev=10000)
        pred_exp = exponential_degradation_model(tyre_lives, *params_exp)
        r2_exp = stats.linregress(deg_rates, pred_exp).rvalue ** 2
    except:
        r2_exp = -1.0
        params_exp = {'a': 0.0, 'b': 0.0, 'c': 0.0}
    
    # Choose best model
    if r2_exp > r2_linear and r2_exp > 0.4:
        return 'exponential', {'a': params_exp[0], 'b': params_exp[1], 'c': params_exp[2]}, r2_exp
    elif r2_linear > 0.4:
        return 'linear', {'a': params_linear[0], 'b': params_linear[1]}, r2_linear
    else:
        # Poor fit, return linear with zero coefficients
        return 'linear', {'a': 0.0, 'b': 0.0}, 0.0


def detect_cliff_lap(tyre_lives: np.ndarray, deg_rates: np.ndarray) -> Optional[int]:
    """
    Detect cliff lap using 2× median delta method
    Cliff lap is where deg_rate exceeds 2× median of the stint
    """
    if len(deg_rates) < 5:
        return None
    
    median_deg = np.median(deg_rates)
    cliff_threshold = 2.0 * median_deg
    
    # Find first lap where deg_rate exceeds threshold
    for i, (life, deg) in enumerate(zip(tyre_lives, deg_rates)):
        if deg > cliff_threshold and i > 2:  # Require at least 3 laps before cliff
            return int(life)
    
    return None


@dataclass
class DegradationModel:
    """Degradation model for a specific compound-circuit combination"""
    circuit: str
    compound: str
    model_type: str
    params: Dict
    r_squared: float
    cliff_lap: Optional[int] = None
    
    def predict_deg_rate(self, tyre_life: int) -> float:
        """Predict degradation rate at given tyre life"""
        if self.model_type == 'linear':
            return linear_degradation_model(np.array([tyre_life]), 
                                           self.params['a'], self.params['b'])[0]
        elif self.model_type == 'exponential':
            return exponential_degradation_model(np.array([tyre_life]),
                                                self.params['a'], self.params['b'], self.params['c'])[0]
        else:
            return 0.0


def fit_degradation_for_stint(stint_laps: list) -> Optional[DegradationModel]:
    """
    Fit degradation model for a single stint
    """
    if len(stint_laps) < 5:
        return None
    
    tyre_lives = np.array([lap.tyre_life for lap in stint_laps])
    deg_rates = np.array([lap.deg_rate for lap in stint_laps])
    
    # Remove outliers (deg_rate > 3 std)
    mean_deg = np.mean(deg_rates)
    std_deg = np.std(deg_rates)
    mask = np.abs(deg_rates - mean_deg) < 3 * std_deg
    tyre_lives = tyre_lives[mask]
    deg_rates = deg_rates[mask]
    
    if len(tyre_lives) < 5:
        return None
    
    # Fit curve
    model_type, params, r_squared = fit_degradation_curve(tyre_lives, deg_rates)
    
    # Detect cliff
    cliff_lap = detect_cliff_lap(tyre_lives, deg_rates)
    
    return DegradationModel(
        circuit='',  # Will be filled by caller
        compound=stint_laps[0].compound,
        model_type=model_type,
        params=params,
        r_squared=r_squared,
        cliff_lap=cliff_lap
    )


def aggregate_degradation_models(models: list, circuit: str, compound: str) -> DegradationModel:
    """
    Aggregate multiple stint models into a single circuit-compound model
    Uses weighted average based on R²
    """
    valid_models = [m for m in models if m.r_squared > 0.4]
    
    if not valid_models:
        # Return default model
        return DegradationModel(
            circuit=circuit,
            compound=compound,
            model_type='linear',
            params={'a': 0.01, 'b': 0.005},
            r_squared=0.0,
            cliff_lap=None
        )
    
    # Weight by R²
    weights = np.array([m.r_squared for m in valid_models])
    weights = weights / weights.sum()
    
    # Average cliff lap (weighted)
    cliff_laps = [m.cliff_lap for m in valid_models if m.cliff_lap is not None]
    if cliff_laps:
        avg_cliff_lap = int(np.average(cliff_laps, weights=weights[:len(cliff_laps)]))
    else:
        avg_cliff_lap = None
    
    # For linear models, average parameters
    linear_models = [m for m in valid_models if m.model_type == 'linear']
    if linear_models:
        avg_a = np.average([m.params['a'] for m in linear_models], 
                          weights=weights[:len(linear_models)])
        avg_b = np.average([m.params['b'] for m in linear_models],
                          weights=weights[:len(linear_models)])
        avg_r2 = np.average([m.r_squared for m in linear_models],
                           weights=weights[:len(linear_models)])
        
        return DegradationModel(
            circuit=circuit,
            compound=compound,
            model_type='linear',
            params={'a': avg_a, 'b': avg_b},
            r_squared=avg_r2,
            cliff_lap=avg_cliff_lap
        )
    else:
        # Fallback to exponential
        exp_models = [m for m in valid_models if m.model_type == 'exponential']
        avg_a = np.average([m.params['a'] for m in exp_models],
                          weights=weights[:len(exp_models)])
        avg_b = np.average([m.params['b'] for m in exp_models],
                          weights=weights[:len(exp_models)])
        avg_c = np.average([m.params['c'] for m in exp_models],
                          weights=weights[:len(exp_models)])
        avg_r2 = np.average([m.r_squared for m in exp_models],
                           weights=weights[:len(exp_models)])
        
        return DegradationModel(
            circuit=circuit,
            compound=compound,
            model_type='exponential',
            params={'a': avg_a, 'b': avg_b, 'c': avg_c},
            r_squared=avg_r2,
            cliff_lap=avg_cliff_lap
        )


def fit_all_degradation_models(episodes: list) -> Dict[Tuple[str, str], DegradationModel]:
    """
    Fit degradation models for all circuit-compound combinations
    Returns dict keyed by (circuit, compound)
    """
    from src.data.episode_builder import RaceEpisode
    
    # Group stints by circuit and compound
    stint_groups: Dict[Tuple[str, str], list] = {}
    
    for episode in episodes:
        for stint in episode.stints:
            key = (episode.circuit, stint.compound)
            if key not in stint_groups:
                stint_groups[key] = []
            
            # Fit model for this stint
            stint_model = fit_degradation_for_stint(stint.laps)
            if stint_model is not None:
                stint_groups[key].append(stint_model)
    
    # Aggregate models
    degradation_models = {}
    for (circuit, compound), models in stint_groups.items():
        aggregated = aggregate_degradation_models(models, circuit, compound)
        degradation_models[(circuit, compound)] = aggregated
        logger.info(f"Fitted degradation model for {circuit} {compound}: R²={aggregated.r_squared:.3f}")
    
    return degradation_models


def save_degradation_models(models: Dict[Tuple[str, str], DegradationModel]):
    """Save degradation models to pickle"""
    output_path = MODELS_DIR / "degradation_models.pkl"
    with open(output_path, 'wb') as f:
        pickle.dump(models, f)
    logger.info(f"Saved degradation models to {output_path}")


def load_degradation_models() -> Dict[Tuple[str, str], DegradationModel]:
    """Load degradation models from pickle"""
    output_path = MODELS_DIR / "degradation_models.pkl"
    if not output_path.exists():
        logger.warning(f"Degradation models not found at {output_path}")
        return {}
    
    with open(output_path, 'rb') as f:
        models = pickle.load(f)
    logger.info(f"Loaded degradation models from {output_path}")
    return models


def main():
    """Fit degradation models from all episodes"""
    from src.data.episode_builder import RaceEpisode
    import glob
    
    logger.info("Fitting degradation models...")
    
    # Load all episodes
    episodes = []
    for split in ['train']:
        episode_files = glob.glob(str(EPISODES_DIR / split / "*.pkl"))
        for file_path in episode_files:
            with open(file_path, 'rb') as f:
                episode = pickle.load(f)
                episodes.append(episode)
    
    logger.info(f"Loaded {len(episodes)} episodes")
    
    # Fit models
    models = fit_all_degradation_models(episodes)
    
    # Save
    save_degradation_models(models)
    
    logger.info(f"Fitted {len(models)} degradation models")


if __name__ == "__main__":
    main()

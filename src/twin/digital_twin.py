"""
Digital Twin - Core digital twin engine
TwinState dataclass, step(), get_state_vector()
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
from pathlib import Path
import pickle
import logging

from .fuel_model import FuelModel, load_fuel_model
from .degradation_fitter import DegradationModel, load_degradation_models

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS_DIR = Path("data/models")


@dataclass
class TwinState:
    """Digital twin state for a single car at a given lap"""
    # Race context
    circuit: str
    driver: str
    lap_number: int
    total_laps: int
    
    # Tyre state
    compound: str
    compound_encoded: int
    tyre_life: int  # laps on current tyres
    tyre_temp: float  # Celsius
    tyre_pressure: float  # psi
    
    # Fuel state
    fuel_kg: float
    
    # Track conditions
    track_temp: float
    air_temp: float
    rainfall: bool
    
    # Performance
    current_lap_time: float
    predicted_lap_time: float
    deg_rate: float
    
    # Position
    position: int
    
    # Derived state
    stint_laps_remaining: int = 0
    cliff_proximity: float = 0.0  # 0-1, 1 = at cliff
    fuel_laps_remaining: int = 0
    
    def get_state_vector(self) -> np.ndarray:
        """
        Get normalized state vector (9 features)
        Features: [lap_frac, tyre_life_norm, compound, tyre_temp_norm, 
                   track_temp_norm, fuel_norm, deg_rate_norm, cliff_prox, position_norm]
        """
        # Normalize features to [0, 1]
        lap_frac = self.lap_number / self.total_laps
        tyre_life_norm = min(self.tyre_life / 50.0, 1.0)  # Assume max 50 laps per stint
        compound_norm = self.compound_encoded / 4.0  # 5 compounds max
        tyre_temp_norm = (self.tyre_temp - 80) / 60  # 80-140°C range
        track_temp_norm = (self.track_temp - 20) / 50  # 20-70°C range
        fuel_norm = self.fuel_kg / 110.0  # Max 110kg
        deg_rate_norm = np.clip(self.deg_rate / 0.5, 0, 1)  # Assume max 0.5s/lap degradation
        cliff_prox = self.cliff_proximity
        position_norm = (20 - self.position) / 19.0  # P1=1.0, P20=0.0
        
        return np.array([
            lap_frac,
            tyre_life_norm,
            compound_norm,
            tyre_temp_norm,
            track_temp_norm,
            fuel_norm,
            deg_rate_norm,
            cliff_prox,
            position_norm
        ], dtype=np.float32)
    
    def clone(self) -> 'TwinState':
        """Create a deep copy of the state"""
        return TwinState(
            circuit=self.circuit,
            driver=self.driver,
            lap_number=self.lap_number,
            total_laps=self.total_laps,
            compound=self.compound,
            compound_encoded=self.compound_encoded,
            tyre_life=self.tyre_life,
            tyre_temp=self.tyre_temp,
            tyre_pressure=self.tyre_pressure,
            fuel_kg=self.fuel_kg,
            track_temp=self.track_temp,
            air_temp=self.air_temp,
            rainfall=self.rainfall,
            current_lap_time=self.current_lap_time,
            predicted_lap_time=self.predicted_lap_time,
            deg_rate=self.deg_rate,
            position=self.position,
            stint_laps_remaining=self.stint_laps_remaining,
            cliff_proximity=self.cliff_proximity,
            fuel_laps_remaining=self.fuel_laps_remaining
        )


class DigitalTwin:
    """Digital twin engine for predicting lap times and tyre degradation"""
    
    def __init__(self):
        self.fuel_model = load_fuel_model()
        self.degradation_models = load_degradation_models()
        logger.info(f"Loaded {len(self.degradation_models)} degradation models")
    
    def get_degradation_model(self, circuit: str, compound: str) -> DegradationModel:
        """Get degradation model for circuit-compound combination"""
        key = (circuit, compound)
        if key in self.degradation_models:
            return self.degradation_models[key]
        
        # Fallback to default model
        logger.warning(f"No degradation model for {circuit} {compound}, using default")
        return DegradationModel(
            circuit=circuit,
            compound=compound,
            model_type='linear',
            params={'a': 0.01, 'b': 0.005},
            r_squared=0.0,
            cliff_lap=None
        )
    
    def predict_lap_time(self, state: TwinState) -> float:
        """
        Predict lap time given current state
        Uses degradation model + fuel correction
        """
        # Get base lap time from degradation model
        deg_model = self.get_degradation_model(state.circuit, state.compound)
        deg_rate = deg_model.predict_deg_rate(state.tyre_life)
        
        # Estimate base lap time (circuit-specific average)
        # This would ideally come from historical data
        base_lap_time = self._get_base_lap_time(state.circuit)
        
        # Apply degradation
        degraded_time = base_lap_time + deg_rate * state.tyre_life
        
        # Apply fuel correction
        fuel_corrected = self.fuel_model.correct_lap_time(degraded_time, state.lap_number)
        
        # Apply weather effects
        weather_adjusted = self._apply_weather_effects(fuel_corrected, state)
        
        return weather_adjusted
    
    def _get_base_lap_time(self, circuit: str) -> float:
        """Get base lap time for circuit (fallback averages)"""
        # Circuit-specific base lap times (in seconds)
        base_times = {
            'Silverstone': 92.0,
            'Bahrain': 96.0,
            'Monza': 80.0,
            'Monaco': 108.0,
            'Spa': 108.0,
            'Barcelona': 90.0,
            'Suzuka': 95.0,
            'Interlagos': 75.0,
            'Austin': 95.0,
            'Abu Dhabi': 96.0
        }
        return base_times.get(circuit, 90.0)  # Default 90s
    
    def _apply_weather_effects(self, lap_time: float, state: TwinState) -> float:
        """Apply weather-based adjustments to lap time"""
        adjusted = lap_time
        
        # Rain effect
        if state.rainfall:
            adjusted += 5.0  # 5s penalty for rain
        
        # Track temperature effect (hotter = faster)
        temp_effect = (state.track_temp - 35) * 0.02  # 0.02s per degree from 35°C
        adjusted -= temp_effect
        
        return adjusted
    
    def step(self, state: TwinState, action: int, new_compound: Optional[str] = None) -> TwinState:
        """
        Advance the twin state by one lap
        Action: 0 = stay out, 1 = pit for soft, 2 = pit for medium, 3 = pit for hard
        """
        new_state = state.clone()
        
        # Handle pit action
        if action > 0:
            compound_map = {1: 'SOFT', 2: 'MEDIUM', 3: 'HARD'}
            new_state.compound = compound_map[action]
            new_state.compound_encoded = action - 1
            new_state.tyre_life = 0
            new_state.tyre_temp = 90.0  # Fresh tyres
            new_state.tyre_pressure = 28.0
            # Add pit stop time penalty (typically ~25s)
            new_state.current_lap_time += 25.0
        else:
            # Stay out - advance tyre life
            new_state.tyre_life += 1
        
        # Advance lap
        new_state.lap_number += 1
        
        # Update fuel
        new_state.fuel_kg = self.fuel_model.get_fuel_load(new_state.lap_number)
        new_state.fuel_laps_remaining = int(new_state.fuel_kg / self.fuel_model.fuel_burn_per_lap)
        
        # Update tyre temperature (simple model)
        target_temp = state.track_temp + 40  # Tyres run hotter than track
        new_state.tyre_temp = 0.7 * state.tyre_temp + 0.3 * target_temp
        
        # Predict lap time
        new_state.predicted_lap_time = self.predict_lap_time(new_state)
        
        # Update degradation rate
        deg_model = self.get_degradation_model(new_state.circuit, new_state.compound)
        new_state.deg_rate = deg_model.predict_deg_rate(new_state.tyre_life)
        
        # Update cliff proximity
        if deg_model.cliff_lap is not None:
            new_state.cliff_proximity = min(new_state.tyre_life / deg_model.cliff_lap, 1.0)
        else:
            new_state.cliff_proximity = 0.0
        
        # Estimate stint laps remaining (simple heuristic)
        if deg_model.cliff_lap is not None:
            new_state.stint_laps_remaining = max(0, deg_model.cliff_lap - new_state.tyre_life)
        else:
            new_state.stint_laps_remaining = 30 - new_state.tyre_life  # Default 30 lap stint
        
        return new_state
    
    def initialize_from_episode(self, episode, driver: str) -> TwinState:
        """
        Initialize twin state from race episode
        """
        from src.data.episode_builder import RaceEpisode
        
        if not isinstance(episode, RaceEpisode):
            raise TypeError("episode must be a RaceEpisode")
        
        # Get first lap data for driver
        first_lap = None
        for lap in episode.laps:
            if lap.driver == driver:
                first_lap = lap
                break
        
        if first_lap is None:
            raise ValueError(f"Driver {driver} not found in episode")
        
        state = TwinState(
            circuit=episode.circuit,
            driver=driver,
            lap_number=1,
            total_laps=episode.total_laps,
            compound=first_lap.compound,
            compound_encoded=first_lap.compound_encoded,
            tyre_life=first_lap.tyre_life,
            tyre_temp=90.0,
            tyre_pressure=28.0,
            fuel_kg=self.fuel_model.get_fuel_load(1),
            track_temp=first_lap.track_temp,
            air_temp=first_lap.air_temp,
            rainfall=first_lap.rainfall,
            current_lap_time=first_lap.lap_time,
            predicted_lap_time=self.predict_lap_time_from_lap(first_lap, episode.circuit),
            deg_rate=first_lap.deg_rate,
            position=first_lap.position
        )
        
        # Update derived state
        deg_model = self.get_degradation_model(state.circuit, state.compound)
        if deg_model.cliff_lap is not None:
            state.cliff_proximity = min(state.tyre_life / deg_model.cliff_lap, 1.0)
            state.stint_laps_remaining = max(0, deg_model.cliff_lap - state.tyre_life)
        state.fuel_laps_remaining = int(state.fuel_kg / self.fuel_model.fuel_burn_per_lap)
        
        return state
    
    def predict_lap_time_from_lap(self, lap, circuit: str) -> float:
        """Predict lap time from lap data"""
        base_time = self._get_base_lap_time(circuit)
        deg_time = base_time + lap.deg_rate * lap.tyre_life
        fuel_corrected = self.fuel_model.correct_lap_time(deg_time, lap.lap_number)
        
        state = TwinState(
            circuit=circuit,
            driver=lap.driver,
            lap_number=lap.lap_number,
            total_laps=100,
            compound=lap.compound,
            compound_encoded=lap.compound_encoded,
            tyre_life=lap.tyre_life,
            tyre_temp=90.0,
            tyre_pressure=28.0,
            fuel_kg=lap.fuel_kg,
            track_temp=lap.track_temp,
            air_temp=lap.air_temp,
            rainfall=lap.rainfall,
            current_lap_time=lap.lap_time,
            predicted_lap_time=0.0,
            deg_rate=lap.deg_rate,
            position=lap.position
        )
        
        return self._apply_weather_effects(fuel_corrected, state)


def main():
    """Test digital twin"""
    logger.info("Initializing digital twin...")
    twin = DigitalTwin()
    logger.info("Digital twin initialized successfully")


if __name__ == "__main__":
    main()

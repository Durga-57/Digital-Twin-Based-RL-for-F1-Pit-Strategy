"""
Fuel Model - Linear fuel burn/time correction
F1 standard: ~2.5kg fuel burn per lap, ~0.03s time penalty per kg
"""

import numpy as np
from dataclasses import dataclass
import pickle
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS_DIR = Path("data/models")


@dataclass
class FuelModel:
    """Linear fuel model parameters"""
    fuel_burn_per_lap: float = 2.5  # kg per lap
    time_penalty_per_kg: float = 0.03  # seconds per kg
    starting_fuel: float = 110.0  # kg
    
    def get_fuel_load(self, lap_number: int) -> float:
        """Get fuel load at given lap number"""
        fuel_burned = (lap_number - 1) * self.fuel_burn_per_lap
        return max(0.0, self.starting_fuel - fuel_burned)
    
    def get_fuel_correction(self, lap_number: int) -> float:
        """Get fuel correction time for given lap"""
        fuel_load = self.get_fuel_load(lap_number)
        return fuel_load * self.time_penalty_per_kg
    
    def correct_lap_time(self, lap_time: float, lap_number: int) -> float:
        """Apply fuel correction to lap time"""
        correction = self.get_fuel_correction(lap_number)
        return lap_time - correction
    
    def uncorrect_lap_time(self, corrected_time: float, lap_number: int) -> float:
        """Remove fuel correction from lap time"""
        correction = self.get_fuel_correction(lap_number)
        return corrected_time + correction


def fit_fuel_model(lap_times: list, lap_numbers: list) -> FuelModel:
    """
    Fit fuel model from lap time data
    Estimates fuel burn rate from lap time progression
    """
    if len(lap_times) < 10:
        # Not enough data, return default
        return FuelModel()
    
    # Simple linear regression on lap time vs lap number
    # to estimate fuel effect
    lap_numbers = np.array(lap_numbers)
    lap_times = np.array(lap_times)
    
    # Fit linear trend (lap time should decrease as fuel burns)
    coeffs = np.polyfit(lap_numbers, lap_times, 1)
    slope = coeffs[0]  # Should be negative (faster as fuel decreases)
    
    # Estimate fuel burn from slope
    # slope ≈ -fuel_burn_per_lap * time_penalty_per_kg
    estimated_fuel_burn = abs(slope) / 0.03
    
    # Clamp to reasonable bounds
    estimated_fuel_burn = np.clip(estimated_fuel_burn, 1.5, 3.5)
    
    return FuelModel(fuel_burn_per_lap=estimated_fuel_burn)


def save_fuel_model(model: FuelModel):
    """Save fuel model to pickle"""
    output_path = MODELS_DIR / "fuel_model.pkl"
    with open(output_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"Saved fuel model to {output_path}")


def load_fuel_model() -> FuelModel:
    """Load fuel model from pickle"""
    output_path = MODELS_DIR / "fuel_model.pkl"
    if not output_path.exists():
        logger.warning(f"Fuel model not found at {output_path}, using default")
        return FuelModel()
    
    with open(output_path, 'rb') as f:
        model = pickle.load(f)
    logger.info(f"Loaded fuel model from {output_path}")
    return model


def main():
    """Create and save default fuel model"""
    logger.info("Creating fuel model...")
    model = FuelModel()
    save_fuel_model(model)
    logger.info(f"Fuel model: burn={model.fuel_burn_per_lap}kg/lap, penalty={model.time_penalty_per_kg}s/kg")


if __name__ == "__main__":
    main()

"""
Unit tests for Digital Twin modules (fuel_model, degradation_fitter, digital_twin, validator).
"""

import pytest
import numpy as np
import pandas as pd
from src.twin.fuel_model import FuelModel
from src.twin.degradation_fitter import (
    linear_degradation_model,
    exponential_degradation_model,
    fit_degradation_curve,
    detect_cliff_lap
)
from src.twin.digital_twin import DigitalTwin, TwinState


def test_fuel_model():
    model = FuelModel(time_penalty_per_kg=0.03, fuel_burn_per_lap=2.5, starting_fuel=110.0)
    # Test lap time correction
    fuel_load = model.get_fuel_load(1)
    assert fuel_load == 110.0
    correction = model.get_fuel_correction(1)
    assert pytest.approx(correction) == 3.3
    assert model.get_fuel_load(11) == 85.0


def test_linear_degradation_model():
    tyre_lives = np.array([0, 5, 10, 15, 20])
    deg = linear_degradation_model(tyre_lives, a=0.05, b=0.02)
    expected = np.array([0.05, 0.15, 0.25, 0.35, 0.45])
    np.testing.assert_allclose(deg, expected)


def test_exponential_degradation_model():
    tyre_lives = np.array([0, 5, 10])
    deg = exponential_degradation_model(tyre_lives, a=0.01, b=0.1, c=0.0)
    expected = 0.01 * np.exp(0.1 * tyre_lives)
    np.testing.assert_allclose(deg, expected)


def test_detect_cliff_lap():
    tyre_lives = np.arange(1, 20)
    # Deg rates normal around 0.1, then spikes at lap 15 to 0.8
    deg_rates = np.array([0.1]*14 + [0.8]*5)
    cliff_lap = detect_cliff_lap(tyre_lives, deg_rates)
    assert cliff_lap == 15


def test_twin_state_vector():
    state = TwinState(
        circuit="Silverstone",
        driver="VER",
        lap_number=10,
        total_laps=52,
        compound="MEDIUM",
        compound_encoded=1,
        tyre_life=9,
        tyre_temp=95.0,
        tyre_pressure=21.5,
        fuel_kg=85.0,
        track_temp=35.0,
        air_temp=22.0,
        rainfall=False,
        current_lap_time=90.5,
        predicted_lap_time=90.4,
        deg_rate=0.05,
        position=1,
        stint_laps_remaining=15,
        cliff_proximity=0.2,
        fuel_laps_remaining=42
    )

    vec = state.get_state_vector()
    assert isinstance(vec, np.ndarray)
    assert len(vec) == 9
    assert 0.0 <= vec[0] <= 1.0


def test_digital_twin_predict_lap_time():
    twin = DigitalTwin()
    state = TwinState(
        circuit="Silverstone",
        driver="VER",
        lap_number=10,
        total_laps=52,
        compound="MEDIUM",
        compound_encoded=1,
        tyre_life=9,
        tyre_temp=95.0,
        tyre_pressure=21.5,
        fuel_kg=85.0,
        track_temp=35.0,
        air_temp=22.0,
        rainfall=False,
        current_lap_time=90.5,
        predicted_lap_time=90.4,
        deg_rate=0.05,
        position=1
    )
    predicted_time = twin.predict_lap_time(state)
    assert isinstance(predicted_time, float)
    assert predicted_time > 0.0

"""
Unit tests for Agent components (RuleBasedAgent).
"""

import pytest
from src.twin.digital_twin import TwinState
from src.agent.rule_based_agent import RuleBasedAgent


def test_rule_based_agent_init():
    agent = RuleBasedAgent(cliff_threshold=0.7, deg_threshold=0.15)
    assert agent.cliff_threshold == 0.7
    assert agent.deg_threshold == 0.15


def test_rule_based_agent_select_action_fresh_tyres():
    agent = RuleBasedAgent()
    state = TwinState(
        circuit="Silverstone",
        driver="VER",
        lap_number=5,
        total_laps=52,
        compound="MEDIUM",
        compound_encoded=1,
        tyre_life=4,
        tyre_temp=95.0,
        tyre_pressure=21.5,
        fuel_kg=90.0,
        track_temp=35.0,
        air_temp=22.0,
        rainfall=False,
        current_lap_time=90.0,
        predicted_lap_time=90.0,
        deg_rate=0.02,
        position=5,
        stint_laps_remaining=20,
        cliff_proximity=0.1,
        fuel_laps_remaining=47
    )
    action = agent.select_action(state)
    # With fresh tyres and low deg, should stay out (action 0)
    assert action == 0

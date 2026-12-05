"""
Unit tests for Explainability components (NarrativeGenerator).
"""

import pytest
import numpy as np
from src.explainability.narrative_generator import NarrativeGenerator


def test_narrative_generator_stay_out():
    gen = NarrativeGenerator()
    state_vector = np.array([0.5, 0.3, 1, 0.4, 0.4, 0.6, 0.1, 0.2, 0.7])
    shap_values = np.array([0.1, -0.4, 0.05, 0.01, 0.02, -0.05, -0.2, 0.3, 0.0])

    explanation = gen.generate_explanation(
        state_vector=state_vector,
        action=0,
        shap_values=shap_values,
        cliff_laps_remaining=10
    )
    assert isinstance(explanation, str)
    assert len(explanation) > 0
    assert "Stay out" in explanation or "Continue" in explanation or "No pit" in explanation


def test_narrative_generator_pit():
    gen = NarrativeGenerator()
    state_vector = np.array([0.6, 0.8, 1, 0.6, 0.4, 0.4, 0.7, 0.9, 0.5])
    shap_values = np.array([0.1, -0.8, 0.05, 0.01, 0.02, -0.05, -0.6, 0.9, 0.0])

    explanation = gen.generate_explanation(
        state_vector=state_vector,
        action=2, # pit medium
        shap_values=shap_values,
        cliff_laps_remaining=2
    )
    assert isinstance(explanation, str)
    assert len(explanation) > 0
    assert "Medium" in explanation or "Pit" in explanation

"""
Narrative Generator - Plain-English explanation templates
Converts SHAP values and state information into human-readable explanations
"""

import numpy as np
from typing import Dict, List, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

FEATURE_NAMES = [
    'lap_frac', 'tyre_life_norm', 'compound', 'tyre_temp_norm',
    'track_temp_norm', 'fuel_norm', 'deg_rate_norm', 'cliff_prox', 'position_norm'
]

FEATURE_DESCRIPTIONS = {
    'lap_frac': 'race progress',
    'tyre_life_norm': 'tyre wear',
    'compound': 'tyre compound',
    'tyre_temp_norm': 'tyre temperature',
    'track_temp_norm': 'track temperature',
    'fuel_norm': 'fuel load',
    'deg_rate_norm': 'tyre degradation rate',
    'cliff_prox': 'tyre cliff proximity',
    'position_norm': 'race position'
}

ACTION_NAMES = {
    0: 'stay out',
    1: 'pit for Soft compound',
    2: 'pit for Medium compound',
    3: 'pit for Hard compound'
}


class NarrativeGenerator:
    """Generates plain-English explanations for strategy decisions"""
    
    def __init__(self):
        self.templates = self._load_templates()
    
    def _load_templates(self) -> Dict:
        """Load explanation templates"""
        return {
            'stay_out': [
                "Stay out recommended. {reason}",
                "Continue on current tyres. {reason}",
                "No pit needed. {reason}"
            ],
            'pit': [
                "Pit {compound} recommended. {reason}",
                "Time to pit for {compound}. {reason}",
                "Pit stop advised for {compound}. {reason}"
            ],
            'cliff_warning': [
                "Tyre cliff approaching in {laps} laps",
                "Tyres near cliff point",
                "Degradation accelerating"
            ],
            'fuel_situation': [
                "Fuel load {fuel}kg, {laps} laps remaining",
                "Light fuel load advantage",
                "Heavy fuel load affecting pace"
            ],
            'position_context': [
                "Currently in position {pos}",
                "Fighting for position",
                "Managing gap to competitors"
            ]
        }
    
    def generate_explanation(
        self,
        state_vector: np.ndarray,
        action: int,
        shap_values: np.ndarray,
        cliff_laps_remaining: Optional[int] = None
    ) -> str:
        """
        Generate plain-English explanation for a decision
        
        Args:
            state_vector: Current state (9 features)
            action: Recommended action
            shap_values: SHAP values for features
            cliff_laps_remaining: Laps until tyre cliff (if known)
        
        Returns:
            Plain-English explanation
        """
        # Identify top features
        top_features = self._get_top_features(shap_values, n=3)
        
        # Build explanation
        if action == 0:
            explanation = self._generate_stay_out_explanation(
                state_vector, top_features, cliff_laps_remaining
            )
        else:
            compound = ['Soft', 'Medium', 'Hard'][action - 1]
            explanation = self._generate_pit_explanation(
                state_vector, compound, top_features, cliff_laps_remaining
            )
        
        return explanation
    
    def _get_top_features(self, shap_values: np.ndarray, n: int = 3) -> List[tuple]:
        """Get top n features by absolute SHAP value"""
        indices = np.argsort(np.abs(shap_values))[::-1][:n]
        return [(FEATURE_NAMES[i], shap_values[i]) for i in indices]
    
    def _generate_stay_out_explanation(
        self,
        state_vector: np.ndarray,
        top_features: List[tuple],
        cliff_laps_remaining: Optional[int]
    ) -> str:
        """Generate explanation for stay out action"""
        reasons = []
        
        # Check tyre life
        tyre_life = state_vector[1] * 50  # Denormalize
        if tyre_life < 20:
            reasons.append(f"tyres have {tyre_life:.0f} laps of life remaining")
        
        # Check cliff proximity
        cliff_prox = state_vector[7]
        if cliff_prox < 0.7:
            reasons.append("tyres not yet near cliff point")
        elif cliff_laps_remaining and cliff_laps_remaining > 5:
            reasons.append(f"{cliff_laps_remaining} laps before cliff")
        
        # Check fuel
        fuel = state_vector[5] * 110
        if fuel < 30:
            reasons.append("low fuel load maximizing pace")
        
        # Check position
        position = 20 - int(state_vector[8] * 19)
        if position <= 3:
            reasons.append("managing lead position")
        elif position >= 15:
            reasons.append("limited overtaking opportunities")
        
        # Add feature-specific reasons from SHAP
        for feature, value in top_features:
            if feature == 'deg_rate_norm' and value < 0:
                reasons.append("degradation rate is low")
            elif feature == 'track_temp_norm' and value > 0:
                reasons.append("track temperature optimal")
        
        if not reasons:
            reasons.append("current strategy optimal")
        
        reason_text = ". ".join(reasons).capitalize()
        return f"Stay out recommended. {reason_text}."
    
    def _generate_pit_explanation(
        self,
        state_vector: np.ndarray,
        compound: str,
        top_features: List[tuple],
        cliff_laps_remaining: Optional[int]
    ) -> str:
        """Generate explanation for pit action"""
        reasons = []
        
        # Check tyre life
        tyre_life = state_vector[1] * 50
        if tyre_life > 30:
            reasons.append(f"tyres worn after {tyre_life:.0f} laps")
        
        # Check cliff proximity
        cliff_prox = state_vector[7]
        if cliff_prox > 0.8:
            reasons.append("approaching tyre cliff")
        elif cliff_laps_remaining and cliff_laps_remaining <= 3:
            reasons.append(f"only {cliff_laps_remaining} laps before cliff")
        
        # Check degradation
        deg_rate = state_vector[6] * 0.5
        if deg_rate > 0.2:
            reasons.append("degradation rate accelerating")
        
        # Add compound-specific reasoning
        if compound == 'Soft':
            reasons.append("Soft compound for maximum pace")
        elif compound == 'Medium':
            reasons.append("Medium compound for balance")
        elif compound == 'Hard':
            reasons.append("Hard compound for longevity")
        
        # Add feature-specific reasons from SHAP
        for feature, value in top_features:
            if feature == 'tyre_life_norm' and value > 0:
                reasons.append("tyre wear critical")
            elif feature == 'deg_rate_norm' and value > 0:
                reasons.append("high degradation rate")
        
        if not reasons:
            reasons.append("strategic pit window")
        
        reason_text = ". ".join(reasons).capitalize()
        return f"Pit for {compound} recommended. {reason_text}."
    
    def generate_risk_assessment(
        self,
        state_vector: np.ndarray,
        cliff_laps_remaining: Optional[int]
    ) -> str:
        """Generate risk assessment for current situation"""
        cliff_prox = state_vector[7]
        tyre_life = state_vector[1] * 50
        
        if cliff_prox > 0.9:
            return "CRITICAL: Tyre cliff imminent, pit immediately"
        elif cliff_prox > 0.7:
            return "HIGH: Approaching cliff, pit within 3-5 laps"
        elif cliff_prox > 0.5:
            return "MODERATE: Tyre degradation increasing, monitor closely"
        elif tyre_life > 25:
            return "LOW: Tyres in good condition"
        else:
            return "VERY LOW: Fresh tyres, optimal performance"
    
    def generate_counterfactual_explanation(
        self,
        state_vector: np.ndarray,
        current_action: int,
        alternative_action: int,
        q_values: np.ndarray
    ) -> str:
        """Generate explanation for counterfactual scenario"""
        current_q = q_values[current_action]
        alt_q = q_values[alternative_action]
        q_diff = alt_q - current_q
        
        if q_diff > 0:
            return f"{ACTION_NAMES[alternative_action].capitalize()} would be better by {q_diff:.2f} Q-value"
        else:
            return f"{ACTION_NAMES[current_action].capitalize()} is {abs(q_diff):.2f} Q-value better than {ACTION_NAMES[alternative_action]}"
    
    def generate_full_race_summary(
        self,
        actions: List[int],
        pit_laps: List[int],
        compounds: List[str],
        total_time: float
    ) -> str:
        """Generate summary of complete race strategy"""
        summary = f"Race strategy: {len(pit_laps)} pit stops at laps {pit_laps}. "
        summary += f"Compounds used: {', '.join(compounds)}. "
        summary += f"Total race time: {total_time:.2f}s. "
        
        if len(pit_laps) == 2:
            summary += "Standard two-stop strategy."
        elif len(pit_laps) == 1:
            summary += "Aggressive one-stop strategy."
        elif len(pit_laps) >= 3:
            summary += "Conservative three-stop strategy."
        
        return summary


def main():
    """Test narrative generator"""
    generator = NarrativeGenerator()
    
    # Test with sample data
    state_vector = np.array([0.5, 0.6, 0.5, 0.5, 0.5, 0.5, 0.3, 0.8, 0.3])
    shap_values = np.array([0.1, 0.3, 0.05, 0.02, 0.01, 0.05, 0.2, 0.15, 0.02])
    
    explanation = generator.generate_explanation(
        state_vector, action=0, shap_values=shap_values, cliff_laps_remaining=5
    )
    
    print("Sample explanation:")
    print(explanation)
    
    risk = generator.generate_risk_assessment(state_vector, cliff_laps_remaining=5)
    print(f"\nRisk assessment: {risk}")


if __name__ == "__main__":
    main()

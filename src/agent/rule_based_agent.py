"""
Rule-Based Agent - Threshold-based baseline agent
Uses simple heuristics: cliff proximity, pace-loss threshold, two-compound rule
"""

import numpy as np
from typing import List, Dict, Optional
import logging

from src.twin.digital_twin import DigitalTwin, TwinState
from src.twin.degradation_fitter import load_degradation_models
from src.data.episode_builder import RaceEpisode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RuleBasedAgent:
    """
    Rule-based pit stop strategy agent
    
    Rules:
    1. Cliff proximity: Pit when tyre_life > 0.7 * cliff_lap
    2. Pace loss threshold: Pit when deg_rate > threshold
    3. Two-compound rule: Must use at least 2 different compounds
    4. Strategic window: Prefer pitting between laps 15-30
    """
    
    def __init__(self, cliff_threshold: float = 0.7, deg_threshold: float = 0.15):
        """
        Args:
            cliff_threshold: Pit when tyre_life / cliff_lap > this value
            deg_threshold: Pit when deg_rate > this value (s/lap)
        """
        self.cliff_threshold = cliff_threshold
        self.deg_threshold = deg_threshold
        self.twin = DigitalTwin()
        
        # Track compounds used
        self.compounds_used = set()
    
    def select_action(self, state: TwinState, compounds_available: List[str] = None) -> int:
        """
        Select action based on rules
        
        Args:
            state: Current TwinState
            compounds_available: List of available compounds (default: all)
        
        Returns:
            action: 0=stay out, 1=pit soft, 2=pit medium, 3=pit hard
        """
        if compounds_available is None:
            compounds_available = ['SOFT', 'MEDIUM', 'HARD']
        
        # Get degradation model for current compound
        deg_model = self.twin.get_degradation_model(state.circuit, state.compound)
        
        # Rule 1: Cliff proximity
        if deg_model.cliff_lap is not None:
            cliff_ratio = state.tyre_life / deg_model.cliff_lap
            if cliff_ratio > self.cliff_threshold:
                return self._select_pit_compound(state, compounds_available)
        
        # Rule 2: Pace loss threshold
        if state.deg_rate > self.deg_threshold:
            return self._select_pit_compound(state, compounds_available)
        
        # Rule 3: Two-compound rule (enforced at end)
        # If near end of race and haven't used 2 compounds, force pit
        if state.lap_number > state.total_laps - 15 and len(self.compounds_used) < 2:
            return self._select_pit_compound(state, compounds_available)
        
        # Rule 4: Strategic window (prefer pitting in optimal window)
        if 15 <= state.tyre_life <= 30 and 15 <= state.lap_number <= state.total_laps - 20:
            # Small probability to pit in strategic window
            if np.random.random() < 0.3:
                return self._select_pit_compound(state, compounds_available)
        
        # Default: stay out
        return 0
    
    def _select_pit_compound(self, state: TwinState, compounds_available: List[str]) -> int:
        """
        Select which compound to pit for based on simple heuristics
        """
        # Remove current compound from options
        available = [c for c in compounds_available if c != state.compound]
        
        if not available:
            return 0  # Stay out if no other compounds available
        
        # Simple heuristic:
        # - Early race: prefer harder compound
        # - Late race: prefer softer compound for speed
        if state.lap_number < state.total_laps / 2:
            # Early race: prefer harder
            if 'HARD' in available:
                return 3
            elif 'MEDIUM' in available:
                return 2
            else:
                return 1
        else:
            # Late race: prefer softer
            if 'SOFT' in available:
                return 1
            elif 'MEDIUM' in available:
                return 2
            else:
                return 3
    
    def run_episode(self, episode: RaceEpisode, driver: str) -> Dict:
        """
        Run a complete episode using rule-based strategy
        
        Returns:
            dict with episode metrics
        """
        # Initialize
        state = self.twin.initialize_from_episode(episode, driver)
        self.compounds_used = set()
        self.compounds_used.add(state.compound)
        
        actions = []
        lap_times = []
        pit_laps = []
        
        # Run through race
        for lap_num in range(1, episode.total_laps + 1):
            # Select action
            action = self.select_action(state)
            actions.append(action)
            
            # Track pit stops
            if action > 0:
                pit_laps.append(lap_num)
                compound_map = {1: 'SOFT', 2: 'MEDIUM', 3: 'HARD'}
                self.compounds_used.add(compound_map[action])
            
            # Record lap time
            lap_times.append(state.current_lap_time)
            
            # Step environment
            state = self.twin.step(state, action)
        
        total_time = sum(lap_times)
        
        return {
            'driver': driver,
            'circuit': episode.circuit,
            'total_laps': episode.total_laps,
            'pit_stops': len(pit_laps),
            'pit_laps': pit_laps,
            'compounds_used': list(self.compounds_used),
            'total_time': total_time,
            'avg_lap_time': total_time / episode.total_laps,
            'actions': actions
        }
    
    def get_strategy_summary(self, results: Dict) -> str:
        """Get human-readable summary of strategy"""
        summary = f"Rule-based strategy for {results['driver']} at {results['circuit']}:\n"
        summary += f"  Pit stops: {results['pit_stops']} at laps {results['pit_laps']}\n"
        summary += f"  Compounds used: {', '.join(results['compounds_used'])}\n"
        summary += f"  Total time: {results['total_time']:.2f}s\n"
        summary += f"  Avg lap time: {results['avg_lap_time']:.2f}s\n"
        return summary


def compare_with_real_strategy(rule_results: Dict, episode: RaceEpisode, driver: str) -> Dict:
    """
    Compare rule-based strategy with actual race strategy
    """
    # Get actual strategy from episode
    actual_pit_laps = []
    current_compound = None
    for lap in episode.laps:
        if lap.driver != driver:
            continue
        if lap.compound != current_compound:
            if current_compound is not None:
                actual_pit_laps.append(lap.lap_number)
            current_compound = lap.compound
    
    # Calculate agreement metrics
    rule_pit_set = set(rule_results['pit_laps'])
    actual_pit_set = set(actual_pit_laps)
    
    # Pit lap agreement (within ±2 laps)
    agreement_count = 0
    for rule_lap in rule_results['pit_laps']:
        for actual_lap in actual_pit_laps:
            if abs(rule_lap - actual_lap) <= 2:
                agreement_count += 1
                break
    
    pit_agreement = agreement_count / max(len(rule_results['pit_laps']), len(actual_pit_laps), 1)
    
    # Compound match
    rule_compounds = set(rule_results['compounds_used'])
    actual_compounds = set()
    for lap in episode.laps:
        if lap.driver == driver:
            actual_compounds.add(lap.compound)
    
    compound_match = len(rule_compounds & actual_compounds) / max(len(rule_compounds), len(actual_compounds), 1)
    
    return {
        'rule_pit_laps': rule_results['pit_laps'],
        'actual_pit_laps': actual_pit_laps,
        'pit_agreement': pit_agreement,
        'rule_compounds': list(rule_compounds),
        'actual_compounds': list(actual_compounds),
        'compound_match': compound_match,
        'rule_total_time': rule_results['total_time'],
        'actual_total_time': episode.total_race_time
    }


def main():
    """Test rule-based agent"""
    import pickle
    import glob
    from pathlib import Path
    
    # Load a test episode
    episodes_dir = Path("data/episodes/test")
    episode_files = list(episodes_dir.glob("*.pkl"))
    
    if not episode_files:
        logger.error("No test episodes found. Run data pipeline first.")
        return
    
    # Load first episode
    with open(episode_files[0], 'rb') as f:
        episode = pickle.load(f)
    
    # Get first driver
    driver = episode.laps[0].driver
    
    # Create agent
    agent = RuleBasedAgent()
    
    # Run episode
    results = agent.run_episode(episode, driver)
    logger.info(agent.get_strategy_summary(results))
    
    # Compare with actual strategy
    comparison = compare_with_real_strategy(results, episode, driver)
    logger.info(f"\nComparison with actual strategy:")
    logger.info(f"  Pit agreement: {comparison['pit_agreement']:.2%}")
    logger.info(f"  Compound match: {comparison['compound_match']:.2%}")
    logger.info(f"  Rule pits: {comparison['rule_pit_laps']}")
    logger.info(f"  Actual pits: {comparison['actual_pit_laps']}")


if __name__ == "__main__":
    main()

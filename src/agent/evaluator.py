"""
Evaluator - Compares DQN vs Rule-Based vs Real Team on 3 validation races
Evaluates on the 3 held-out validation races separately
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional
import pickle
import glob
import logging
from dataclasses import dataclass

from stable_baselines3 import DQN
from .f1_env import F1PitStrategyEnv, create_env
from .rule_based_agent import RuleBasedAgent, compare_with_real_strategy
from src.twin.digital_twin import DigitalTwin
from src.data.episode_builder import RaceEpisode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EPISODES_DIR = Path("data/episodes/test")
MODELS_DIR = Path("data/models")
RESULTS_DIR = Path("data/evaluation")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_RACES = [
    ("2023", "Great Britain"),  # Flagship - Silverstone, high deg
    ("2023", "Bahrain"),        # High degradation circuit
    ("2023", "Italy"),          # Monza, low degradation circuit
]


@dataclass
class EvaluationResult:
    """Evaluation result for a single driver-race combination"""
    year: int
    race_name: str
    circuit: str
    driver: str
    
    # DQN results
    dqn_pit_stops: int
    dqn_pit_laps: List[int]
    dqn_compounds: List[str]
    dqn_total_time: float
    dqn_reward: float
    
    # Rule-based results
    rule_pit_stops: int
    rule_pit_laps: List[int]
    rule_compounds: List[str]
    rule_total_time: float
    
    # Real team results
    real_pit_stops: int
    real_pit_laps: List[int]
    real_compounds: List[str]
    real_total_time: float
    
    # Agreement metrics
    dqn_vs_real_pit_agreement: float
    dqn_vs_real_compound_match: float
    rule_vs_real_pit_agreement: float
    rule_vs_real_compound_match: float


def load_validation_episodes() -> Dict[str, List[RaceEpisode]]:
    """Load validation episodes grouped by race"""
    episodes_by_race = {}
    
    for year, race_name in VALIDATION_RACES:
        race_key = f"{year}_{race_name}"
        episode_files = glob.glob(str(EPISODES_DIR / f"{year}_{race_name.replace(' ', '_')}_*.pkl"))
        
        episodes = []
        for file_path in episode_files:
            with open(file_path, 'rb') as f:
                episode = pickle.load(f)
                episodes.append(episode)
        
        episodes_by_race[race_key] = episodes
        logger.info(f"Loaded {len(episodes)} episodes for {race_key}")
    
    return episodes_by_race


def evaluate_dqn(model: DQN, episode: RaceEpisode, driver: str) -> Dict:
    """Evaluate DQN agent on a single episode"""
    env = create_env(episode, driver)
    
    obs, _ = env.reset()
    done = False
    total_reward = 0.0
    pit_laps = []
    compounds_used = set([env.unwrapped.state.compound])
    
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        
        if action > 0:
            pit_laps.append(env.unwrapped.state.lap_number)
            compound_map = {1: 'SOFT', 2: 'MEDIUM', 3: 'HARD'}
            compounds_used.add(compound_map[action])
        
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    
    total_time = info.get('total_lap_time', 0.0)
    
    env.close()
    
    return {
        'pit_stops': len(pit_laps),
        'pit_laps': pit_laps,
        'compounds': list(compounds_used),
        'total_time': total_time,
        'reward': total_reward
    }


def evaluate_rule_based(agent: RuleBasedAgent, episode: RaceEpisode, driver: str) -> Dict:
    """Evaluate rule-based agent on a single episode"""
    results = agent.run_episode(episode, driver)
    
    return {
        'pit_stops': results['pit_stops'],
        'pit_laps': results['pit_laps'],
        'compounds': results['compounds_used'],
        'total_time': results['total_time']
    }


def get_real_strategy(episode: RaceEpisode, driver: str) -> Dict:
    """Extract real team strategy from episode"""
    pit_laps = []
    compounds_used = set()
    current_compound = None
    
    for lap in episode.laps:
        if lap.driver != driver:
            continue
        
        if lap.compound != current_compound:
            if current_compound is not None:
                pit_laps.append(lap.lap_number)
            current_compound = lap.compound
        
        compounds_used.add(lap.compound)
    
    return {
        'pit_stops': len(pit_laps),
        'pit_laps': pit_laps,
        'compounds': list(compounds_used),
        'total_time': episode.total_race_time
    }


def calculate_pit_agreement(predicted_pits: List[int], actual_pits: List[int], tolerance: int = 2) -> float:
    """Calculate pit lap agreement within tolerance"""
    if not predicted_pits and not actual_pits:
        return 1.0
    if not predicted_pits or not actual_pits:
        return 0.0
    
    agreement_count = 0
    for pred_lap in predicted_pits:
        for actual_lap in actual_pits:
            if abs(pred_lap - actual_lap) <= tolerance:
                agreement_count += 1
                break
    
    return agreement_count / max(len(predicted_pits), len(actual_pits))


def calculate_compound_match(predicted_compounds: List[str], actual_compounds: List[str]) -> float:
    """Calculate compound set match"""
    pred_set = set(predicted_compounds)
    actual_set = set(actual_compounds)
    
    if not pred_set and not actual_set:
        return 1.0
    if not pred_set or not actual_set:
        return 0.0
    
    intersection = pred_set & actual_set
    return len(intersection) / max(len(pred_set), len(actual_set))


def evaluate_all(model_path: str) -> Dict[str, List[EvaluationResult]]:
    """
    Evaluate DQN, rule-based, and real strategies on all validation races
    
    Args:
        model_path: Path to trained DQN model
    
    Returns:
        Dict of evaluation results keyed by race
    """
    logger.info("Starting evaluation...")
    
    # Load DQN model
    logger.info(f"Loading DQN model from {model_path}")
    model = DQN.load(model_path)
    
    # Load validation episodes
    episodes_by_race = load_validation_episodes()
    
    # Create rule-based agent
    rule_agent = RuleBasedAgent()
    
    # Evaluate each race
    all_results = {}
    
    for race_key, episodes in episodes_by_race.items():
        race_results = []
        
        for episode in episodes:
            # Get unique drivers
            drivers = list(set([lap.driver for lap in episode.laps]))
            
            for driver in drivers:
                try:
                    # Evaluate DQN
                    dqn_results = evaluate_dqn(model, episode, driver)
                    
                    # Evaluate rule-based
                    rule_results = evaluate_rule_based(rule_agent, episode, driver)
                    
                    # Get real strategy
                    real_results = get_real_strategy(episode, driver)
                    
                    # Calculate agreement metrics
                    dqn_pit_agreement = calculate_pit_agreement(
                        dqn_results['pit_laps'], real_results['pit_laps']
                    )
                    dqn_compound_match = calculate_compound_match(
                        dqn_results['compounds'], real_results['compounds']
                    )
                    rule_pit_agreement = calculate_pit_agreement(
                        rule_results['pit_laps'], real_results['pit_laps']
                    )
                    rule_compound_match = calculate_compound_match(
                        rule_results['compounds'], real_results['compounds']
                    )
                    
                    result = EvaluationResult(
                        year=episode.year,
                        race_name=episode.race_name,
                        circuit=episode.circuit,
                        driver=driver,
                        dqn_pit_stops=dqn_results['pit_stops'],
                        dqn_pit_laps=dqn_results['pit_laps'],
                        dqn_compounds=dqn_results['compounds'],
                        dqn_total_time=dqn_results['total_time'],
                        dqn_reward=dqn_results['reward'],
                        rule_pit_stops=rule_results['pit_stops'],
                        rule_pit_laps=rule_results['pit_laps'],
                        rule_compounds=rule_results['compounds'],
                        rule_total_time=rule_results['total_time'],
                        real_pit_stops=real_results['pit_stops'],
                        real_pit_laps=real_results['pit_laps'],
                        real_compounds=real_results['compounds'],
                        real_total_time=real_results['total_time'],
                        dqn_vs_real_pit_agreement=dqn_pit_agreement,
                        dqn_vs_real_compound_match=dqn_compound_match,
                        rule_vs_real_pit_agreement=rule_pit_agreement,
                        rule_vs_real_compound_match=rule_compound_match
                    )
                    
                    race_results.append(result)
                    logger.info(f"Evaluated {race_key} {driver}: "
                              f"DQN agreement={dqn_pit_agreement:.2%}, "
                              f"Rule agreement={rule_pit_agreement:.2%}")
                
                except Exception as e:
                    logger.error(f"Error evaluating {race_key} {driver}: {e}")
        
        all_results[race_key] = race_results
    
    return all_results


def print_evaluation_report(results: Dict[str, List[EvaluationResult]]):
    """Print comprehensive evaluation report"""
    print("\n" + "="*100)
    print("F1 STRATEGY EVALUATION REPORT")
    print("="*100)
    
    for race_key, race_results in results.items():
        print(f"\n{race_key}")
        print("-" * 100)
        
        if not race_results:
            print("No results available")
            continue
        
        # Aggregate metrics
        dqn_pit_agreements = [r.dqn_vs_real_pit_agreement for r in race_results]
        dqn_compound_matches = [r.dqn_vs_real_compound_match for r in race_results]
        rule_pit_agreements = [r.rule_vs_real_pit_agreement for r in race_results]
        rule_compound_matches = [r.rule_vs_real_compound_match for r in race_results]
        
        dqn_times = [r.dqn_total_time for r in race_results]
        rule_times = [r.rule_total_time for r in race_results]
        real_times = [r.real_total_time for r in race_results]
        
        print(f"Drivers evaluated: {len(race_results)}")
        print(f"\nAgreement with Real Team Strategy:")
        print(f"  DQN Pit Agreement:   {np.mean(dqn_pit_agreements):.2%} ± {np.std(dqn_pit_agreements):.2%}")
        print(f"  DQN Compound Match:  {np.mean(dqn_compound_matches):.2%} ± {np.std(dqn_compound_matches):.2%}")
        print(f"  Rule Pit Agreement:   {np.mean(rule_pit_agreements):.2%} ± {np.std(rule_pit_agreements):.2%}")
        print(f"  Rule Compound Match:  {np.mean(rule_compound_matches):.2%} ± {np.std(rule_compound_matches):.2%}")
        
        print(f"\nProjected Race Times:")
        print(f"  DQN:  {np.mean(dqn_times):.2f}s ± {np.std(dqn_times):.2f}s")
        print(f"  Rule: {np.mean(rule_times):.2f}s ± {np.std(rule_times):.2f}s")
        print(f"  Real: {np.mean(real_times):.2f}s ± {np.std(real_times):.2f}s")
        
        print(f"\nPer-Driver Breakdown:")
        print(f"{'Driver':<15} {'DQN Pits':<10} {'Rule Pits':<10} {'Real Pits':<10} "
              f"{'DQN Agree':<10} {'Rule Agree':<10}")
        print("-" * 100)
        for r in race_results:
            print(f"{r.driver:<15} {r.dqn_pit_stops:<10} {r.rule_pit_stops:<10} {r.real_pit_stops:<10} "
                  f"{r.dqn_vs_real_pit_agreement:<10.2%} {r.rule_vs_real_pit_agreement:<10.2%}")
    
    print("\n" + "="*100)
    print("TARGET: RL agreement ≥ baseline agreement")
    print("="*100)


def save_evaluation_results(results: Dict[str, List[EvaluationResult]]):
    """Save evaluation results to file"""
    import json
    
    serializable_results = {}
    for race_key, race_results in results.items():
        serializable_results[race_key] = [
            {
                'year': r.year,
                'race_name': r.race_name,
                'circuit': r.circuit,
                'driver': r.driver,
                'dqn_pit_stops': r.dqn_pit_stops,
                'dqn_pit_laps': r.dqn_pit_laps,
                'dqn_compounds': r.dqn_compounds,
                'dqn_total_time': r.dqn_total_time,
                'dqn_reward': r.dqn_reward,
                'rule_pit_stops': r.rule_pit_stops,
                'rule_pit_laps': r.rule_pit_laps,
                'rule_compounds': r.rule_compounds,
                'rule_total_time': r.rule_total_time,
                'real_pit_stops': r.real_pit_stops,
                'real_pit_laps': r.real_pit_laps,
                'real_compounds': r.real_compounds,
                'real_total_time': r.real_total_time,
                'dqn_vs_real_pit_agreement': r.dqn_vs_real_pit_agreement,
                'dqn_vs_real_compound_match': r.dqn_vs_real_compound_match,
                'rule_vs_real_pit_agreement': r.rule_vs_real_pit_agreement,
                'rule_vs_real_compound_match': r.rule_vs_real_compound_match
            }
            for r in race_results
        ]
    
    output_path = RESULTS_DIR / "evaluation_results.json"
    with open(output_path, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    logger.info(f"Saved evaluation results to {output_path}")


def main():
    """Main evaluation pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate DQN agent')
    parser.add_argument('--model', type=str, default=str(MODELS_DIR / "dqn_f1_strategy_final.zip"),
                       help='Path to trained DQN model')
    
    args = parser.parse_args()
    
    # Evaluate
    results = evaluate_all(args.model)
    
    # Print report
    print_evaluation_report(results)
    
    # Save results
    save_evaluation_results(results)
    
    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()

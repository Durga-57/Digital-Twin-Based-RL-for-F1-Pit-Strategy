"""
F1 Environment - Gymnasium environment for F1 pit stop strategy
Observation space: 9 normalized features from TwinState
Action space: 4 actions (stay out, pit soft, pit medium, pit hard)
Reward: lap time + pit cost + cliff penalty + regulation-compliance penalty + finish bonus
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Tuple, Dict, Optional, Any
import logging

from src.twin.digital_twin import DigitalTwin, TwinState
from src.twin.degradation_fitter import load_degradation_models
from src.twin.fuel_model import load_fuel_model
from src.data.episode_builder import RaceEpisode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class F1PitStrategyEnv(gym.Env):
    """
    Gymnasium environment for F1 pit stop strategy optimization
    
    Action Space:
        0: Stay out
        1: Pit for Soft
        2: Pit for Medium
        3: Pit for Hard
    
    Observation Space:
        9 normalized features from TwinState:
        - lap_frac: fraction of race completed
        - tyre_life_norm: normalized tyre life
        - compound: encoded compound (0-4)
        - tyre_temp_norm: normalized tyre temperature
        - track_temp_norm: normalized track temperature
        - fuel_norm: normalized fuel load
        - deg_rate_norm: normalized degradation rate
        - cliff_prox: proximity to tyre cliff (0-1)
        - position_norm: normalized position (P1=1.0, P20=0.0)
    """
    
    metadata = {'render_modes': []}
    
    def __init__(self, episode: RaceEpisode, driver: str):
        super().__init__()
        
        self.episode = episode
        self.driver = driver
        self.twin = DigitalTwin()
        
        # Initialize state
        self.state = self.twin.initialize_from_episode(episode, driver)
        self.initial_state = self.state.clone()
        
        # Action space: 4 discrete actions
        self.action_space = spaces.Discrete(4)
        
        # Observation space: 9 continuous features in [0, 1]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(9,), dtype=np.float32
        )
        
        # Track episode metrics
        self.pit_stops = 0
        self.total_lap_time = 0.0
        self.pit_penalty_time = 0.0
        self.cliff_penalties = 0
        self.regulation_penalties = 0
        
        # Regulation compliance tracking
        self.compounds_used = set()
        self.min_tyre_life = 1000
        
        logger.info(f"Initialized F1PitStrategyEnv for {episode.circuit} {driver}")
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        self.state = self.initial_state.clone()
        self.pit_stops = 0
        self.total_lap_time = 0.0
        self.pit_penalty_time = 0.0
        self.cliff_penalties = 0
        self.regulation_penalties = 0
        self.compounds_used = set()
        self.min_tyre_life = 1000
        
        observation = self.state.get_state_vector()
        info = {}
        
        return observation, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment
        
        Args:
            action: 0=stay out, 1=pit soft, 2=pit medium, 3=pit hard
        
        Returns:
            observation: next state
            reward: reward for this step
            terminated: episode ended (race finished)
            truncated: episode truncated (not used)
            info: additional information
        """
        # Validate action
        if action < 0 or action > 3:
            raise ValueError(f"Invalid action: {action}")
        
        # Track pit stops
        if action > 0:
            self.pit_stops += 1
            compound_map = {1: 'SOFT', 2: 'MEDIUM', 3: 'HARD'}
            self.compounds_used.add(compound_map[action])
        
        # Step the twin
        prev_state = self.state.clone()
        self.state = self.twin.step(self.state, action)
        
        # Calculate reward
        reward = self._calculate_reward(prev_state, self.state, action)
        
        # Track metrics
        self.total_lap_time += self.state.current_lap_time
        if action > 0:
            self.pit_penalty_time += 25.0  # Pit stop time penalty
        
        # Track minimum tyre life for regulation compliance
        self.min_tyre_life = min(self.min_tyre_life, prev_state.tyre_life)
        
        # Check if race is finished
        terminated = self.state.lap_number >= self.state.total_laps
        
        # Additional regulation penalty at end if needed
        if terminated:
            reward += self._calculate_finish_bonus()
        
        observation = self.state.get_state_vector()
        info = {
            'lap_number': self.state.lap_number,
            'pit_stops': self.pit_stops,
            'total_lap_time': self.total_lap_time,
            'current_lap_time': self.state.current_lap_time,
            'position': self.state.position,
            'tyre_life': self.state.tyre_life,
            'compound': self.state.compound
        }
        
        return observation, reward, terminated, False, info
    
    def _calculate_reward(self, prev_state: TwinState, new_state: TwinState, action: int) -> float:
        """
        Calculate reward for a single step
        
        Reward components:
        1. Lap time (negative, minimize time)
        2. Pit cost (penalty for pit stops)
        3. Cliff penalty (penalty for running tyres past cliff)
        4. Regulation compliance penalty (penalty for violating rules)
        """
        # Base reward: negative lap time (we want to minimize time)
        reward = -new_state.current_lap_time
        
        # Pit cost: 25s penalty for pit stop
        if action > 0:
            reward -= 25.0
        
        # Cliff penalty: heavy penalty if past cliff
        if new_state.cliff_proximity > 1.0:
            cliff_penalty = -10.0 * (new_state.cliff_proximity - 1.0)
            reward += cliff_penalty
            self.cliff_penalties += 1
        
        # Regulation compliance: penalty for using same compound for too long
        # F1 rule: must use at least 2 different compounds in dry race
        if prev_state.tyre_life > 40:  # Arbitrary threshold
            reward -= 5.0  # Penalty for overusing compound
            self.regulation_penalties += 1
        
        # Small bonus for strategic pitting (not too early, not too late)
        if action > 0 and 15 <= prev_state.tyre_life <= 30:
            reward += 2.0  # Bonus for well-timed pit
        
        return reward
    
    def _calculate_finish_bonus(self) -> float:
        """Calculate finish bonus/penalty"""
        # Regulation compliance: must use at least 2 compounds
        if len(self.compounds_used) < 2:
            return -100.0  # Heavy penalty for regulation violation
        
        # Bonus for finishing with reasonable strategy
        if self.pit_stops >= 2 and self.pit_stops <= 3:
            return 10.0  # Bonus for typical 2-3 stop strategy
        
        return 0.0
    
    def get_actual_strategy(self) -> list:
        """Get actual pit strategy from episode data"""
        strategy = []
        current_compound = None
        pit_laps = []
        
        for lap in self.episode.laps:
            if lap.driver != self.driver:
                continue
            
            if lap.compound != current_compound:
                if current_compound is not None:
                    pit_laps.append(lap.lap_number)
                current_compound = lap.compound
        
        return pit_laps
    
    def render(self, mode='human'):
        """Render environment state (not implemented for this text-based env)"""
        pass


def create_env(episode: RaceEpisode, driver: str) -> F1PitStrategyEnv:
    """Factory function to create F1PitStrategyEnv"""
    env = F1PitStrategyEnv(episode, driver)
    
    # Verify environment
    from gymnasium.utils.env_checker import check_env
    try:
        check_env(env, warn=True)
        logger.info("Environment check passed")
    except Exception as e:
        logger.warning(f"Environment check warning: {e}")
    
    return env


def main():
    """Test the environment"""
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
    
    # Create environment
    env = create_env(episode, driver)
    
    # Run a test episode
    obs, info = env.reset()
    logger.info(f"Starting test episode: {episode.circuit} {driver}")
    
    total_reward = 0.0
    done = False
    
    while not done:
        # Random action for testing
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
    
    logger.info(f"Test episode complete. Total reward: {total_reward:.2f}")
    logger.info(f"Pit stops: {env.pit_stops}, Total time: {env.total_lap_time:.2f}s")


if __name__ == "__main__":
    main()

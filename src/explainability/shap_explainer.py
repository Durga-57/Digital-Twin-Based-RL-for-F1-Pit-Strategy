"""
SHAP Explainer - KernelExplainer wrapping DQN's Q-network
Computes SHAP values for feature importance explanation
"""

import numpy as np
import shap
import torch
from typing import Dict, List, Optional, Tuple
import pickle
from pathlib import Path
import logging

from stable_baselines3 import DQN
from src.agent.f1_env import F1PitStrategyEnv, create_env
from src.data.episode_builder import RaceEpisode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODELS_DIR = Path("data/models")
EXPLANATIONS_DIR = Path("data/explanations")
EXPLANATIONS_DIR.mkdir(parents=True, exist_ok=True)


class DQNExplainer:
    """
    SHAP explainer for DQN Q-network
    Uses KernelExplainer to compute feature importance for action recommendations
    """
    
    def __init__(self, model: DQN):
        """
        Args:
            model: Trained DQN model
        """
        self.model = model
        self.explainer = None
        self.background_data = None
        
        logger.info("Initialized DQNExplainer")
    
    def _q_function(self, states: np.ndarray, action: int) -> np.ndarray:
        """
        Q-function wrapper for SHAP
        Returns Q-values for a specific action given states
        """
        states_tensor = torch.FloatTensor(states).to(self.model.device)
        
        with torch.no_grad():
            q_values = self.model.q_net(states_tensor)
            action_q_values = q_values[:, action].cpu().numpy()
        
        return action_q_values
    
    def fit_background_data(self, episodes: List[RaceEpisode], n_samples: int = 100):
        """
        Fit background data for SHAP explainer
        Samples random states from episodes
        """
        import torch
        
        logger.info(f"Fitting background data from {len(episodes)} episodes...")
        
        # Sample random states
        all_states = []
        for episode in episodes:
            for lap in episode.laps[:min(20, len(episode.laps))]:  # Sample first 20 laps
                # Create state vector
                from src.twin.digital_twin import DigitalTwin
                twin = DigitalTwin()
                state = twin.initialize_from_episode(episode, lap.driver)
                state_vector = state.get_state_vector()
                all_states.append(state_vector)
        
        # Subsample to n_samples
        if len(all_states) > n_samples:
            indices = np.random.choice(len(all_states), n_samples, replace=False)
            all_states = [all_states[i] for i in indices]
        
        self.background_data = np.array(all_states)
        logger.info(f"Background data shape: {self.background_data.shape}")
        
        # Initialize explainer for each action
        self.explainers = {}
        for action in range(4):
            self.explainers[action] = shap.KernelExplainer(
                lambda x: self._q_function(x, action),
                self.background_data
            )
        
        logger.info("SHAP explainers initialized for all actions")
    
    def explain_state(self, state_vector: np.ndarray, action: int) -> np.ndarray:
        """
        Compute SHAP values for a single state and action
        
        Args:
            state_vector: State vector (9 features)
            action: Action to explain
        
        Returns:
            SHAP values for each feature
        """
        if self.explainers is None or action not in self.explainers:
            raise ValueError("Explainer not fitted. Call fit_background_data first.")
        
        shap_values = self.explainers[action].shap_values(state_vector.reshape(1, -1))
        return shap_values[0]
    
    def explain_episode(self, episode: RaceEpisode, driver: str) -> Dict[int, List[np.ndarray]]:
        """
        Compute SHAP values for all laps in an episode
        
        Args:
            episode: RaceEpisode
            driver: Driver to explain
        
        Returns:
            Dict mapping lap number to SHAP values
        """
        from src.twin.digital_twin import DigitalTwin
        
        twin = DigitalTwin()
        shap_values_by_lap = {}
        
        for lap in episode.laps:
            if lap.driver != driver:
                continue
            
            state = twin.initialize_from_episode(episode, driver)
            state_vector = state.get_state_vector()
            
            # Get recommended action
            action = self.model.predict(state_vector.reshape(1, -1), deterministic=True)[0][0]
            
            # Compute SHAP values
            shap_values = self.explain_state(state_vector, action)
            shap_values_by_lap[lap.lap_number] = shap_values
        
        logger.info(f"Computed SHAP values for {len(shap_values_by_lap)} laps")
        return shap_values_by_lap
    
    def get_feature_importance(self, shap_values: np.ndarray) -> Dict[str, float]:
        """
        Get feature importance from SHAP values
        Returns absolute SHAP values per feature
        """
        feature_names = [
            'lap_frac', 'tyre_life_norm', 'compound', 'tyre_temp_norm',
            'track_temp_norm', 'fuel_norm', 'deg_rate_norm', 'cliff_prox', 'position_norm'
        ]
        
        importance = {}
        for i, name in enumerate(feature_names):
            importance[name] = float(np.abs(shap_values[i]))
        
        return importance


def compute_shap_for_validation_races(model_path: str, output_dir: Path = EXPLANATIONS_DIR):
    """
    Compute SHAP values for all validation races
    
    Args:
        model_path: Path to trained DQN model
        output_dir: Directory to save SHAP values
    """
    import glob
    import torch
    
    # Load model
    logger.info(f"Loading DQN model from {model_path}")
    model = DQN.load(model_path)
    
    # Load validation episodes
    episodes_dir = Path("data/episodes/test")
    episode_files = list(episodes_dir.glob("*.pkl"))
    
    episodes = []
    for file_path in episode_files:
        with open(file_path, 'rb') as f:
            episode = pickle.load(f)
            episodes.append(episode)
    
    logger.info(f"Loaded {len(episodes)} validation episodes")
    
    # Create explainer
    explainer = DQNExplainer(model)
    
    # Fit background data
    explainer.fit_background_data(episodes, n_samples=100)
    
    # Compute SHAP values for each episode
    for episode in episodes:
        # Get unique drivers
        drivers = list(set([lap.driver for lap in episode.laps]))
        
        for driver in drivers:
            try:
                shap_values = explainer.explain_episode(episode, driver)
                
                # Save SHAP values
                output_file = output_dir / f"{episode.year}_{episode.race_name.replace(' ', '_')}_{driver}_shap.pkl"
                with open(output_file, 'wb') as f:
                    pickle.dump(shap_values, f)
                
                logger.info(f"Saved SHAP values to {output_file}")
            
            except Exception as e:
                logger.error(f"Error computing SHAP for {episode.race_name} {driver}: {e}")
    
    logger.info("SHAP computation complete!")


def load_shap_values(race_key: str, driver: str) -> Optional[Dict]:
    """Load SHAP values for a specific race and driver"""
    shap_file = EXPLANATIONS_DIR / f"{race_key.replace(' ', '_')}_{driver}_shap.pkl"
    
    if not shap_file.exists():
        logger.warning(f"SHAP file not found: {shap_file}")
        return None
    
    with open(shap_file, 'rb') as f:
        shap_values = pickle.load(f)
    
    return shap_values


def main():
    """Main SHAP computation pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Compute SHAP values for DQN model')
    parser.add_argument('--model', type=str, default=str(MODELS_DIR / "dqn_f1_strategy_final.zip"),
                       help='Path to trained DQN model')
    
    args = parser.parse_args()
    
    # Compute SHAP values
    compute_shap_for_validation_races(args.model)


if __name__ == "__main__":
    import torch
    main()

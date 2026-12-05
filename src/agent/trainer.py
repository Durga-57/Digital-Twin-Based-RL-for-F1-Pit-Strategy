"""
Trainer - DQN training on 25-35 races with TensorBoard logging
Starts with modest timestep budget, checks convergence before extending
"""

import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import glob
import pickle
from pathlib import Path
import logging
from typing import List, Optional

from .f1_env import F1PitStrategyEnv, create_env
from src.data.episode_builder import RaceEpisode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

EPISODES_DIR = Path("data/episodes/train")
MODELS_DIR = Path("data/models")
LOGS_DIR = Path("data/logs")
MODELS_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR.mkdir(parents=True, exist_ok=True)


class TensorBoardCallback(BaseCallback):
    """Custom callback for TensorBoard logging"""
    
    def __init__(self, verbose: int = 0):
        super().__init__(verbose)
    
    def _on_step(self) -> bool:
        if self.n_calls % 1000 == 0:
            logger.info(f"Training step {self.num_timesteps}")
        return True


class QNetwork(nn.Module):
    """Custom Q-network for DQN"""
    
    def __init__(self, input_dim: int = 9, output_dim: int = 4, hidden_dim: int = 128):
        super(QNetwork, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        return self.net(x)


def load_training_episodes(split='train') -> List[RaceEpisode]:
    """Load all training episodes"""
    episode_files = sorted(EPISODES_DIR.parent.joinpath(split).glob("*.pkl"))
    episodes = []
    
    for file_path in episode_files:
        with open(file_path, 'rb') as f:
            episode = pickle.load(f)
            if episode.split != split:
                raise ValueError(f'Split mismatch: {file_path}')
            episodes.append(episode)
    
    logger.info(f"Loaded {len(episodes)} training episodes")
    return episodes


class CyclingEpisodeEnv(gym.Wrapper):
    """Visit every assigned historical driver episode before repeating."""
    def __init__(self, episodes):
        if not episodes:
            raise ValueError('No episodes')
        self.episodes = episodes
        self.cursor = 0
        super().__init__(F1PitStrategyEnv(episodes[0], episodes[0].driver))

    def reset(self, **kwargs):
        episode = self.episodes[self.cursor % len(self.episodes)]
        self.cursor += 1
        self.env.close()
        self.env = F1PitStrategyEnv(episode, episode.driver)
        return self.env.reset(**kwargs)


def create_training_env(episodes: List[RaceEpisode]) -> DummyVecEnv:
    """Create vectorized training environment"""
    
    if not episodes:
        raise ValueError('No training episodes')
    n_envs = min(4, len(episodes))  # Use up to 4 parallel environments
    env = DummyVecEnv([lambda subset=episodes[i::n_envs]: Monitor(CyclingEpisodeEnv(subset))
                       for i in range(n_envs)])
    
    return env


def train_dqn(
    total_timesteps: int = 400000,
    learning_rate: float = 3e-4,
    batch_size: int = 64,
    buffer_size: int = 100000,
    learning_starts: int = 1000,
    target_update_interval: int = 1000,
    gamma: float = 0.99,
    exploration_fraction: float = 0.1,
    exploration_initial_eps: float = 1.0,
    exploration_final_eps: float = 0.05,
    save_path: Optional[str] = None
) -> DQN:
    """
    Train DQN agent on F1 pit strategy environment
    
    Args:
        total_timesteps: Total training timesteps (start with 200k-400k)
        learning_rate: Learning rate for optimizer
        batch_size: Batch size for training
        buffer_size: Replay buffer size
        learning_starts: Timesteps before learning starts
        target_update_interval: Frequency of target network updates
        gamma: Discount factor
        exploration_fraction: Fraction of training for exploration
        exploration_initial_eps: Initial epsilon for epsilon-greedy
        exploration_final_eps: Final epsilon for epsilon-greedy
        save_path: Path to save trained model
    
    Returns:
        Trained DQN model
    """
    logger.info("Starting DQN training...")
    
    # Load training episodes
    episodes = load_training_episodes()
    if not episodes:
        logger.error("No training episodes found. Run data pipeline first.")
        raise ValueError('No training episodes; run preprocessing and episode builder')
    
    # Create environment
    env = create_training_env(episodes)
    logger.info(f"Created training environment with {env.num_envs} parallel envs")
    
    # Define policy kwargs for custom network
    policy_kwargs = dict(
        net_arch=[128, 128, 128],
        activation_fn=torch.nn.ReLU,
    )
    
    # Create DQN model
    model = DQN(
        "MlpPolicy",
        env,
        policy_kwargs=policy_kwargs,
        learning_rate=learning_rate,
        batch_size=batch_size,
        buffer_size=buffer_size,
        learning_starts=learning_starts,
        target_update_interval=target_update_interval,
        gamma=gamma,
        exploration_fraction=exploration_fraction,
        exploration_initial_eps=exploration_initial_eps,
        exploration_final_eps=exploration_final_eps,
        verbose=1,
        tensorboard_log=LOGS_DIR,
        device='auto'
    )
    
    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=50000,
        save_path=MODELS_DIR,
        name_prefix="dqn_f1_strategy"
    )
    
    tensorboard_callback = TensorBoardCallback()
    
    # Train
    logger.info(f"Training for {total_timesteps} timesteps...")
    model.learn(
        total_timesteps=total_timesteps,
        callback=[checkpoint_callback, tensorboard_callback],
        progress_bar=True
    )
    
    # Save final model
    if save_path is None:
        save_path = MODELS_DIR / "dqn_f1_strategy_final"
    
    model.save(str(save_path))
    logger.info(f"Saved model to {save_path}")
    
    # Close environment
    env.close()
    
    return model


def evaluate_model(model: DQN, episodes: List[RaceEpisode], n_eval_episodes: int = 10) -> dict:
    """
    Evaluate trained model on test episodes
    
    Args:
        model: Trained DQN model
        episodes: List of test episodes
        n_eval_episodes: Number of episodes to evaluate
    
    Returns:
        Evaluation metrics
    """
    logger.info(f"Evaluating model on {n_eval_episodes} episodes...")
    
    total_rewards = []
    total_times = []
    pit_counts = []
    
    for i in range(min(n_eval_episodes, len(episodes))):
        episode = episodes[i]
        driver = episode.driver
        
        env = F1PitStrategyEnv(episode, driver)
        
        obs, _ = env.reset()
        done = False
        episode_reward = 0.0
        info = {}
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            episode_reward += reward
            done = terminated or truncated
        
        total_rewards.append(episode_reward)
        pit_counts.append(info.get('pit_stops', 0))
        
        env.close()
    
    return {
        'mean_reward': np.mean(total_rewards),
        'std_reward': np.std(total_rewards),
        'mean_pit_stops': np.mean(pit_counts),
        'std_pit_stops': np.std(pit_counts)
    }


def main():
    """Main training pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Train DQN agent for F1 pit strategy')
    parser.add_argument('--timesteps', type=int, default=400000, 
                       help='Total training timesteps')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to resume training from checkpoint')
    
    args = parser.parse_args()
    
    # Load training episodes
    episodes = load_training_episodes()
    if not episodes:
        logger.error("No training episodes found. Run data pipeline first.")
        raise ValueError('No training episodes; run preprocessing and episode builder')
    
    # Train or resume
    if args.resume:
        logger.info(f"Resuming training from {args.resume}")
        model = DQN.load(args.resume)
        model.set_env(create_training_env(episodes))
        model.learn(total_timesteps=args.timesteps, callback=TensorBoardCallback())
        model.save(str(MODELS_DIR / 'dqn_f1_strategy_final'))
    else:
        model = train_dqn(total_timesteps=args.timesteps)
    
    # Evaluate
    test_episodes = load_training_episodes('test')
    if not test_episodes:
        raise ValueError('No held-out episodes; cannot claim validation')
    training_races = {(e.year,e.race_name) for e in episodes}
    if training_races & {(e.year,e.race_name) for e in test_episodes}:
        raise ValueError('Training and evaluation races overlap')
    metrics = evaluate_model(model, test_episodes, n_eval_episodes=len(test_episodes))
    logger.info(f"Evaluation metrics: {metrics}")


if __name__ == "__main__":
    main()

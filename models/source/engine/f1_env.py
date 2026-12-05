"""Gymnasium adapter around the existing FastF1-calibrated open race twin."""
from __future__ import annotations

from dataclasses import replace
import numpy as np
import gymnasium as gym
from gymnasium import spaces

from src.research.env import EnvConfig, OpenRaceEnv

FEATURE_NAMES = ['lap_fraction', 'compound_encoded', 'tyre_wear_scaled',
                 'fuel_load_scaled', 'gap_ahead_scaled', 'gap_behind_scaled',
                 'position_scaled']
POSITION_REWARDS = [2500, 1800, 1500, 1200, 1000, 800, 600, 400, 200, 100] + [0]*10
NORMALIZATION = dict(lap='completed / scheduled', compound='soft=0, medium=0.5, hard=1',
                     tyre='age / calibrated compound maximum age, clipped to [0,1]; wear proxy',
                     fuel='remaining assumed fuel / 105 kg', gap='seconds / 60, clipped to [0,1]',
                     position='(position - 1) / (field size - 1), or zero for solo field')


class F1Env(gym.Env):
    """Seven observed features and four actions, with optional legal-action masks.

    Tyre wear and fuel are proxies, not public sensor measurements. Inventory and
    used compounds are hidden by the requested seven-feature interface, so this
    is partially observed. Masks are supplied separately, never as an eighth input.
    """
    metadata = {'render_modes': []}

    def __init__(self, model, config=None):
        config = config or EnvConfig(laps=model['totalLaps'])
        self.twin = OpenRaceEnv(model, replace(config, shaping=False))
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0., 1., (7,), dtype=np.float32)

    def observation(self):
        e = self.twin
        ahead = e.elapsed-e.rivals[e.rivals < e.elapsed]
        behind = e.rivals[e.rivals >= e.elapsed]-e.elapsed
        age_limit = max(1., e.model['ageRanges'][['SOFT','MEDIUM','HARD'][e.compound]][1])
        values = [e.lap/e.config.laps, e.compound/2, e.age/age_limit,
                  1-e.lap/e.config.laps, min(ahead, default=60.)/60,
                  min(behind, default=60.)/60,
                  (e.position-1)/max(1,e.config.field_size-1)]
        return np.clip(values, 0, 1).astype(np.float32)

    def action_masks(self):
        return self.twin.action_mask()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        _, info = self.twin.reset(seed=seed, options=options)
        return self.observation(), info

    def step(self, action):
        before = self.twin.lap
        _, _, terminated, truncated, info = self.twin.step(action)
        completed = self.twin.lap > before
        reward = float(completed)
        if self.twin.invalid:
            reward -= 1000.
        elif terminated:
            reward += POSITION_REWARDS[self.twin.position-1]
        info.update(invalid_action=self.twin.invalid, lap_completed=completed,
                    terminal_position_reward=POSITION_REWARDS[self.twin.position-1]
                    if terminated and not self.twin.invalid else 0)
        return self.observation(), reward, terminated, truncated, info

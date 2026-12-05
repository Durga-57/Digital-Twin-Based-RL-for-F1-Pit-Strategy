"""Lap-boundary open twin. Calibrated pace; explicitly assumed field dynamics."""
from __future__ import annotations

from dataclasses import dataclass
import copy

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .data import COMPOUNDS, CIRCUITS, predict

ACTIONS = ['Stay out', 'Pit soft', 'Pit medium', 'Pit hard']
FEATURES = ['Race progress', 'Tyre age', 'Soft fitted', 'Medium fitted', 'Hard fitted',
            'Soft used', 'Medium used', 'Hard used', 'Soft inventory', 'Medium inventory',
            'Hard inventory', 'Position', 'Gap ahead', 'Gap behind', 'Gap to leader',
            'Last lap / reference', 'Estimated degradation', 'Current safety car',
            'Pit loss', 'Bahrain', 'Silverstone', 'Monza']
POINTS = np.array([25,18,15,12,10,8,6,4,2,1]+[0]*10)


@dataclass(frozen=True)
class EnvConfig:
    laps: int = 52
    driver: str = 'HAM'
    starting_compound: int = 1
    starting_age: int = 0
    starting_position: int = 6
    field_size: int = 20
    gamma: float = 1.
    shaping: bool = True
    potential_scale: float = .001
    stochastic: bool = True
    safety_car_probability: float = 0.
    reward_mode: str = 'sparse_position'


class OpenRaceEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, model, config=None):
        self.model = copy.deepcopy(model)
        self.config = config or EnvConfig(laps=model['totalLaps'])
        c = self.config
        if c.laps < 3 or not 1 <= c.field_size <= 20 or not 1 <= c.starting_position <= c.field_size:
            raise ValueError('Invalid race length or field')
        if not 0 <= c.gamma <= 1 or c.starting_compound not in range(3) or c.starting_age < 0:
            raise ValueError('Invalid gamma or starting tyre')
        if c.reward_mode not in ('sparse_position', 'sparse_points', 'paper'):
            raise ValueError('Unknown reward mode')
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(0., 2., shape=(len(FEATURES),), dtype=np.float32)
        self.reset(seed=0)

    def pace(self, compound, age, lap, driver=None):
        return predict(self.model, dict(compound=COMPOUNDS[compound], age=age, lap=lap,
                                        driver=driver or self.config.driver), self.config.laps)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        c = self.config
        self.lap, self.age, self.compound = 0, c.starting_age, c.starting_compound
        self.used = {self.compound}
        self.inventory = np.full(3, 2, dtype=int)
        self.inventory[self.compound] -= 1
        self.elapsed = (c.starting_position-1)*1.5
        self.rivals = np.delete(np.arange(c.field_size)*1.5, c.starting_position-1)
        self.initial_elapsed = self.elapsed
        self.last_lap = self.pace(self.compound, self.age+1, 1)
        self.pits, self.done, self.invalid = 0, False, False
        self.factor = float(self.np_random.uniform(.9, 1.1)) if c.stochastic else 1.
        self.noise = self.np_random.normal(0, .15, (c.laps, c.field_size)) if c.stochastic else np.zeros((c.laps, c.field_size))
        # Field pace, stop windows and SC onset are assumptions, not extracted future test data.
        self.rival_offsets = np.linspace(-.65, .65, c.field_size-1)
        self.rival_pit_laps = self.np_random.integers(max(2, int(c.laps*.35)), max(3, int(c.laps*.65)), c.field_size-1)
        self.rival_ages = np.zeros(c.field_size-1, dtype=int)
        self.sc_start = c.laps+1
        if c.stochastic and self.np_random.random() < c.safety_car_probability:
            self.sc_start = int(self.np_random.integers(2, c.laps-1))
        return self.observation(), {'action_mask': self.action_mask()}

    @property
    def safety_car(self):
        return self.sc_start <= self.lap < self.sc_start+3

    @property
    def position(self):
        return 1+int(np.sum(self.rivals < self.elapsed))

    def action_mask(self):
        mask = np.r_[True, self.inventory > 0]
        if self.lap == 0:
            mask[1:] = False
        if self.lap == self.config.laps-1 and len(self.used)<2:
            # A legal dry finish is a hard constraint for every policy. This mask
            # is part of the MDP, identical in shaped and unshaped experiments.
            mask[0] = False
            for compound in self.used:
                mask[compound+1] = False
        if self.done:
            mask[:] = False
            mask[0] = True  # Terminal bootstrap is separately zeroed.
        return mask.astype(bool)

    def observation(self):
        ahead = self.elapsed-self.rivals[self.rivals < self.elapsed]
        behind = self.rivals[self.rivals >= self.elapsed]-self.elapsed
        leader = min(self.elapsed, float(self.rivals.min())) if len(self.rivals) else self.elapsed
        ref = self.pace(1, 1, max(1, self.lap))
        values = [self.lap/self.config.laps, self.age/self.config.laps,
                  *[float(self.compound==i) for i in range(3)],
                  *[float(i in self.used) for i in range(3)], *(self.inventory/2),
                  (self.position-1)/19, min(ahead, default=60.)/60,
                  min(behind, default=60.)/60, (self.elapsed-leader)/120,
                  self.last_lap/ref, self.model['coefficients'][3+self.compound]*self.age/20,
                  float(self.safety_car), self.model['pitLoss']/60,
                  *[float(self.model['circuit']==name) for name in CIRCUITS]]
        return np.clip(values, 0, 2).astype(np.float32)

    def potential(self):
        if self.done:
            return 0.
        # Fixed remaining-time estimator under staying out; no future noise or rival schedule.
        remaining = self.config.laps-self.lap
        predicted = sum(self.pace(self.compound, self.age+k, self.lap+k) for k in range(1,remaining+1))
        return -self.config.potential_scale*predicted

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset after episode termination')
        if not self.action_space.contains(action):
            raise ValueError('Action must be 0..3')
        previous_phi = self.potential()
        was_valid = len(self.used) >= 2
        if not self.action_mask()[action]:
            self.done, self.invalid = True, True
            base, lap_time = (-.4 if self.config.reward_mode == 'paper' else -100.), 0.
        else:
            sc = self.safety_car
            pit_loss = self.model['pitLoss']*(.55 if sc else 1.) if action else 0.
            if action:
                self.compound = int(action)-1
                self.inventory[self.compound] -= 1
                self.used.add(self.compound)
                self.age = 0
                self.pits += 1
            self.age += 1
            self.lap += 1
            degradation = self.model['coefficients'][3+self.compound]*self.age
            # Simple traffic sensitivity; no claim of validated passing/lapped-car physics.
            gaps = self.elapsed+pit_loss-self.rivals
            gap = min(gaps[gaps>0], default=60.)
            traffic = 0. if sc else max(0., 1.5-gap)*.5
            lap_time = (self.pace(self.compound, self.age, self.lap)
                        + (self.factor-1)*degradation + self.noise[self.lap-1, 0])
            if sc:
                lap_time = max(lap_time, 125.)
            lap_time += pit_loss+traffic
            self.elapsed += lap_time
            self.last_lap = lap_time
            for i in range(len(self.rivals)):
                pit = self.lap == self.rival_pit_laps[i]
                if pit:
                    self.rival_ages[i] = 0
                self.rival_ages[i] += 1
                compound = 2 if self.lap >= self.rival_pit_laps[i] else 1
                pace = self.pace(compound, self.rival_ages[i], self.lap)+self.rival_offsets[i]+self.noise[self.lap-1, i+1]
                self.rivals[i] += (max(125.,pace) if sc else pace)+(self.model['pitLoss']*(.55 if sc else 1.) if pit else 0.)
            self.done = self.lap == self.config.laps
            self.invalid = self.done and len(self.used)<2
            if self.config.reward_mode == 'paper':
                if self.invalid:
                    base = -.4
                elif action and was_valid:
                    base = -.004
                elif self.done:
                    base = float(POINTS[self.position-1])/25.
                else:
                    base = .0004
            elif self.done:
                base = (-100. if self.invalid else
                        (1.-self.position/20. if self.config.reward_mode=='sparse_position'
                         else float(POINTS[self.position-1])/25.))
            else:
                base = 0.
        shaping = self.config.gamma*self.potential()-previous_phi if self.config.shaping else 0.
        info = dict(lap=self.lap, action=int(action), actionName=ACTIONS[action],
                    compound=COMPOUNDS[self.compound], age=self.age, position=self.position,
                    lapTime=lap_time, totalTime=self.elapsed-self.initial_elapsed,
                    legal=not self.invalid and len(self.used)>=2, pitStops=self.pits,
                    baseReward=base, shapingReward=shaping, action_mask=self.action_mask(),
                    outsideCalibratedAge=self.age>self.model['ageRanges'][COMPOUNDS[self.compound]][1])
        return self.observation(), float(base+shaping), self.done, False, info

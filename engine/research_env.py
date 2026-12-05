"""Versioned state/reward repair; the original seven-feature API stays available."""
from dataclasses import replace
import numpy as np
from gymnasium import spaces

from engine.f1_env import F1Env, FEATURE_NAMES as LEGACY_FEATURES, POSITION_REWARDS
from src.research.data import CIRCUITS

FEATURE_NAMES = LEGACY_FEATURES + ['tyre_age_fraction', 'laps_remaining_fraction',
    'soft_used','medium_used','hard_used','soft_inventory','medium_inventory','hard_inventory',
    'mandatory_compound_met','pit_loss_scaled','circuit_bahrain','circuit_silverstone','circuit_monza']
NORMALIZATION = dict(all_inputs='[0,1]',tyre_age='age / race laps',laps_remaining='remaining / race laps',
                     inventory='remaining sets / 2',used='binary per compound',mandatory='two compounds used',
                     pit_loss='green pit loss / 60 seconds',circuit='one-hot; optional ablation removes last three',
                     first_seven='same ordering/scaling as legacy F1Env')


def shaped_position_reward(previous, current, terminal, completed=True):
    """Gamma=1: sum = laps + 100*(20-final) + 5*(initial-final).

    All positions have a distinct score. Position cycles cannot earn net shaping
    reward. For fixed initial position, greater total return means lower final
    position, exactly, including outside the points positions.
    """
    return float(completed) + 5.*(previous-current) + (100.*(20-current) if terminal else 0.)


class ResearchF1Env(F1Env):
    def __init__(self, model, config=None, state='full', reward='shaped'):
        if state not in ('full','no_circuit','legacy') or reward not in ('shaped','linear','original'):
            raise ValueError('Unknown state/reward version')
        self.state_mode,self.reward_mode=state,reward
        super().__init__(model,config)
        # Parent twin is unshaped. Skip its unused O(remaining laps) potential
        # calculation; this does not change its dynamics, base reward or RNG.
        self.twin.potential=lambda:0.
        self.feature_names=LEGACY_FEATURES if state=='legacy' else FEATURE_NAMES[:(-3 if state=='no_circuit' else None)]
        self.observation_space=spaces.Box(0.,1.,(len(self.feature_names),),dtype=np.float32)

    def observation(self):
        original=super().observation()
        if self.state_mode=='legacy':
            return original
        e=self.twin
        additions=[e.age/e.config.laps,1-e.lap/e.config.laps,
                   *[float(c in e.used) for c in range(3)],*(e.inventory/2),
                   float(len(e.used)>=2),e.model['pitLoss']/60,
                   *[float(e.model['circuit']==c) for c in CIRCUITS]]
        obs=np.clip(np.r_[original,additions],0,1).astype(np.float32)
        return obs[:-3] if self.state_mode=='no_circuit' else obs

    def step(self, action):
        previous=self.twin.position
        _,original,terminal,truncated,info=super().step(action)
        position=self.twin.position
        if self.reward_mode=='original' or self.twin.invalid:
            reward=original
        elif self.reward_mode=='linear':
            reward=float(info['lap_completed'])+(100.*(20-position) if terminal else 0.)
        else:
            reward=shaped_position_reward(previous,position,terminal,info['lap_completed'])
        info.update(original_reward=original,position_shaping=5.*(previous-position)
                    if self.reward_mode=='shaped' and not self.twin.invalid else 0.)
        return self.observation(),reward,terminal,truncated,info

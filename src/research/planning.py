"""Calibration-only finite-horizon dry strategy control.

Optimizes additive fitted pace plus green-flag pit loss, with the same tyre
inventory and compound-use constraint as OpenRaceEnv. No future scenario noise,
rival stops, or evaluation observations enter planning. Traffic and field
interactions are deliberately absent: this is not an optimal policy for the twin.
"""
from functools import lru_cache

from .env import OpenRaceEnv


def planned_schedule(model, config):
    env = OpenRaceEnv(model, config)
    inventory = tuple(int(v) for v in env.inventory)

    @lru_cache(None)
    def solve(lap, compound, age, inventory, used):
        if lap > config.laps:
            return (0., ()) if used.bit_count() >= 2 else (float('inf'), ())
        best = (float('inf'), ())
        for action in range(4):
            if action and (lap == 1 or inventory[action-1] == 0):
                continue
            tyre = action-1 if action else compound
            next_age = 1 if action else age+1
            stock = list(inventory)
            if action:
                stock[tyre] -= 1
            future, path = solve(lap+1, tyre, next_age, tuple(stock), used | (1 << tyre))
            cost = env.pace(tyre, next_age, lap) + (model['pitLoss'] if action else 0.) + future
            if cost < best[0]:
                best = cost, (action,) + path
        return best

    cost, actions = solve(1, config.starting_compound, config.starting_age,
                          inventory, 1 << config.starting_compound)
    if len(actions) != config.laps:
        raise ValueError('No feasible dry strategy for this configuration')
    return dict(schedule={lap: action for lap, action in enumerate(actions, 1) if action},
                predictedTime=cost, objective='fitted pace plus green pit loss',
                usesFutureScenario=False)

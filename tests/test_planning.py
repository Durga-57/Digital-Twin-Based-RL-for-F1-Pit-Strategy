from dataclasses import replace
from itertools import product

import pytest

from src.research.env import EnvConfig, OpenRaceEnv
from src.research.planning import planned_schedule


def test_planner_matches_exhaustive_legal_schedule_search():
    model = dict(circuit='Silverstone', trainRaceId='2022-Silverstone', totalLaps=5,
                 drivers=['HAM'], coefficients=[85.,-.7,.5,.6,.3,.1], pitLoss=2.,
                 ageRanges={c:[1,40] for c in ['SOFT','MEDIUM','HARD']})
    config = EnvConfig(laps=5, field_size=1, starting_position=1, stochastic=False)
    plan = planned_schedule(model, config)
    best = float('inf')
    for actions in product(range(4), repeat=4):
        env = OpenRaceEnv(model, config)
        env.step(0)
        for action in actions:
            if not env.action_mask()[action]:
                break
            env.step(action)
        if env.done and not env.invalid:
            best = min(best, env.elapsed)
    assert plan['predictedTime'] == pytest.approx(best)
    env = OpenRaceEnv(model, config)
    while not env.done:
        action = plan['schedule'].get(env.lap+1, 0)
        assert env.action_mask()[action]
        env.step(action)
    assert env.elapsed == pytest.approx(best)
    assert planned_schedule(model, replace(config, stochastic=True)) == plan

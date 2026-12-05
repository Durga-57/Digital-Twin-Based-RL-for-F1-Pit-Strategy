"""Reproduce the selected Silverstone pit decision from the audit's seed-22 weights."""
import json

import numpy as np
import torch

from .agent import Learner
from .data import COMPOUNDS, DATA, ROOT, fingerprint
from .env import ACTIONS, EnvConfig, OpenRaceEnv
from .experiment import historical_schedule, rollout
from .explain import alternatives, temporal_explanation
from .verified_training import REGISTRY, atomic_json, sha


OUTPUT = ROOT / 'src/dashboard/public/data/pit-review.json'
RUN = REGISTRY / 'audit-20261016'
CHECKPOINT = 'experiment/shaped-22.pt'
SCENARIO = 20230709
DECISION_LAP = 31


def build(*, explain=False):
    torch.set_num_threads(1)
    audit = json.loads((RUN / 'verified.json').read_text())
    for name in ('calibration.json', CHECKPOINT):
        expected = next((value for path, value in audit['artifacts'].items()
                         if path.replace('\\', '/') == name), None)
        if expected != sha(RUN / name):
            raise ValueError(f'Audit fingerprint mismatch for {name}')
    agent, metadata = Learner.load(RUN / CHECKPOINT)
    calibration = json.loads((RUN / 'calibration.json').read_text())
    if metadata['calibrationHash'] != fingerprint(calibration) or metadata['seed'] != 22:
        raise ValueError('Wrong review checkpoint or calibration')
    race = json.loads((DATA / 'races/2023-Silverstone.json').read_text())
    official = json.loads((DATA / 'races/2023-Silverstone-official.json').read_text(encoding='utf8'))
    start, age, _ = historical_schedule(race, 'HAM')
    config = EnvConfig(laps=race['totalLaps'], starting_position=official['race']['grid'],
                       starting_compound=start, starting_age=age, shaping=False)
    model = calibration['models']['Silverstone']
    env = OpenRaceEnv(model, config)
    obs, _ = env.reset(seed=SCENARIO)
    hidden, prefix, stops = None, [], []
    decision = None
    while not env.done:
        lap = env.lap + 1
        mask = env.action_mask()
        action, hidden, q = agent.action(obs, mask, hidden)
        prefix.append(obs.copy())
        if lap == DECISION_LAP:
            if action == 0 or not mask[0] or action != int(np.argmax(q)):
                raise ValueError('Review decision is no longer a voluntary pit call')
            decision = dict(lap=lap, position=env.position, tyreAge=env.age, compound=COMPOUNDS[env.compound],
                            action=action, qValues=q.tolist(), legalActions=mask.tolist(),
                            alternatives=alternatives(env, agent, hidden))
            if explain:
                _, reference = rollout(OpenRaceEnv(model, config), 20000, agent=agent)
                decision['timeSHAP'] = temporal_explanation(agent, prefix, reference['obs'][0], action, 0)
        if action:
            stops.append(dict(lap=lap, actionName=ACTIONS[action]))
        obs, _, _, _, info = env.step(action)
    if not decision or not info['legal']:
        raise ValueError('Review did not complete a legal race with the selected decision')
    chosen = next(row for row in decision['alternatives'] if row['action'] == decision['action'])
    if chosen['totalTime'] != info['totalTime'] or chosen['position'] != info['position']:
        raise ValueError('Executed strategy differs from its counterfactual branch')
    return dict(runId=audit['runId'], checkpointSha256=sha(RUN / CHECKPOINT),
                trainingSeed=metadata['seed'], episodes=metadata['episodes'], scenarioSeed=SCENARIO,
                position=info['position'], totalTime=info['totalTime'], stops=stops, decision=decision)


def execute():
    fresh = build()
    saved = json.loads(OUTPUT.read_text(encoding='utf8'))
    attribution = saved['decision'].pop('timeSHAP')
    if fresh != saved:
        raise ValueError('Fresh pit review differs from the saved decision evidence')
    fresh['decision']['timeSHAP'] = attribution
    return fresh


if __name__ == '__main__':
    atomic_json(OUTPUT, build(explain=True))

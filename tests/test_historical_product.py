"""Product-level evidence and inference tests; no network or training required."""
import json
import hashlib

import pytest

from src.research.data import ROOT
from src.research.env import EnvConfig
from src.research.historical_product import simulate
from src.research.agent import Learner


@pytest.fixture(scope='module')
def product():
    return json.loads((ROOT/'src/dashboard/public/data/historical-product.json').read_text())


def test_complete_historical_race_and_official_result(product):
    assert product['race']['grid'] == 7
    assert product['race']['actualPosition'] == 3
    frames = product['actual']
    assert [f['lap'] for f in frames] == list(range(1, 53))
    ham = [next(r for r in f['drivers'] if r['driver']=='HAM') for f in frames]
    assert ham[-1]['position'] == 3
    assert [i+1 for i,r in enumerate(ham) if r['pit']] == [33]
    assert all(a['elapsed'] < b['elapsed'] for a,b in zip(ham,ham[1:]))
    # FastF1 timing is not exact official classification timing; preserve both.
    assert abs(ham[-1]['elapsed']-product['race']['actualRaceTime']) < 1
    assert ham[0]['lapTime'] is None  # Never invent missing first-lap timing.


def test_model_artifact_is_fresh_deterministic_inference(product):
    import torch
    torch.set_num_threads(1)
    directory = ROOT/'data/research/verified/audit-20261016'
    checkpoint = directory/'experiment/shaped-11.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==product['provenance']['checkpointSha256']
    agent,_ = Learner.load(checkpoint)
    model=json.loads((directory/'calibration.json').read_text())['models']['Silverstone']
    config=EnvConfig(**product['provenance']['config'])
    # The inference function takes no historical race observations or results.
    replay=simulate(model,config,agent,product['provenance']['scenarioSeed'])
    assert replay == product['predicted']
    assert len(replay)==52 and replay[-1]['legal']
    assert replay[-1]['position']==1+sum(t<replay[-1]['elapsed'] for t in replay[-1]['rivals'])
    assert all(r['legalActions'][r['action']] for r in replay)


def test_comparison_does_not_relabel_simulation_as_actual(product):
    assert product['historicalStrategyInTwin']['legal']
    assert len(product['historicalStrategyInTwin']['laps'])==52
    assert len(product['variation']['positions'])==40
    assert product['variation']['min']==min(product['variation']['positions'])
    assert product['variation']['max']==max(product['variation']['positions'])
    last=product['predicted'][-1]
    assert 1 <= last['position'] <= 20
    assert last['position'] == 1 + sum(t < last['elapsed'] for t in last['rivals'])
    assert any('synthetic rivals' in text for text in product['limitations'])
    assert product['calibrationPlanInTwin']['legal']
    assert not product['calibrationPlan']['usesFutureScenario']


def test_simulate_calls_policy_and_preserves_recurrent_state():
    import numpy as np
    model = dict(circuit='Silverstone', trainRaceId='2022-Silverstone', totalLaps=8,
                 drivers=['HAM'], coefficients=[85.,-.7,.5,.1,.06,.03], pitLoss=22.,
                 ageRanges={c:[1,40] for c in ['SOFT','MEDIUM','HARD']})
    class Policy:
        def __init__(self, pit_lap):
            self.calls = 0
            self.pit_lap = pit_lap
        def action(self, obs, mask, hidden, epsilon=0.):
            assert hidden == (None if self.calls == 0 else self.calls)
            self.calls += 1
            q = np.array([1., 0., 0., 0.])
            if self.calls == self.pit_lap:
                q[3] = 2.
            action = int(np.argmax(np.where(mask, q, -np.inf)))
            return action, self.calls, q
    a, b = Policy(3), Policy(5)
    config = EnvConfig(laps=8, stochastic=False)
    first = simulate(model, config, a, 4)
    second = simulate(model, config, b, 4)
    assert a.calls == b.calls == 8
    assert [r['lap'] for r in first if r['action']] == [3]
    assert [r['lap'] for r in second if r['action']] == [5]
    assert first[2]['qValues'] == [1., 0., 0., 2.]
    assert first[-1]['elapsed'] != second[-1]['elapsed']

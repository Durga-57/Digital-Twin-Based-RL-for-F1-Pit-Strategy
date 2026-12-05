import json
import numpy as np
import pytest
from src.agent.traffic_pilot import TrafficPitEnv,run
from src.agent.calibration_pilot import ROOT
@pytest.fixture
def cal():return json.loads((ROOT/'twin-calibration.json').read_text())

def test_no_future_sc_or_rival_schedule_in_observation(cal):
    env=TrafficPitEnv(cal,scenario='sc35');env.reset(seed=1)
    before=env.observation().copy();env.sc_start=40;env.rival_pits[:]=45
    np.testing.assert_array_equal(env.observation(),before)

def test_safety_car_pit_loss_and_traffic(cal):
    env=TrafficPitEnv(cal,scenario='sc35');env.reset(seed=1);env.lap=34
    assert env.safety_car()
    assert env.pit_loss()==pytest.approx(cal['pitLoss']*.55)
    _,_,_,_,info=env.step(3)
    assert info['pitLoss']==pytest.approx(cal['pitLoss']*.55)
    assert info['trafficPenalty']==0

def test_age_extrapolation_increases_pace_cost(cal):
    env=TrafficPitEnv(cal,scenario='green')
    assert env.pace(0,40,40)>env.pace(0,20,40)

def test_seeded_comparison_and_elapsed_accounting(cal):
    policy=lambda obs,e:3 if e.lap==25 else 0
    a=run(cal,policy,'sc35',42);b=run(cal,policy,'sc35',42)
    assert a==b and a['legal']
    assert sum(r['elapsedDelta'] for r in a['laps'])==pytest.approx(a['totalTime'])
    env=TrafficPitEnv(cal);obs,_=env.reset(seed=42)
    for i in range(52):
        obs,_,done,_,_=env.step(3 if i==25 else 0)
        assert env.observation_space.contains(obs)
    assert done

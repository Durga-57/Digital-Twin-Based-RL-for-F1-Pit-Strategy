import json
from pathlib import Path
import numpy as np
import pytest
from src.agent.calibration_pilot import CalibratedPitEnv,features,COMPOUNDS

@pytest.fixture
def calibration():
    return json.loads(Path('src/dashboard/public/data/twin-calibration.json').read_text())

def test_pit_loss_charged_once_and_starting_compound_counts(calibration):
    env=CalibratedPitEnv(calibration)
    env.step(0)
    _,_,_,_,info=env.step(3)
    expected=features('HARD',1,2)@np.array(calibration['coefficients'])+calibration['pitLoss']
    assert info['lapTime']==pytest.approx(expected)
    assert env.used=={1,2}
    assert env.age==1

def test_finish_reset_and_observation_bounds(calibration):
    env=CalibratedPitEnv(calibration)
    for lap in range(52):
        obs,reward,done,_,info=env.step(3 if lap==25 else 0)
        assert env.observation_space.contains(obs)
    assert done and info['legal'] and env.lap==52
    with pytest.raises(RuntimeError):env.step(0)
    env.reset(seed=1)
    assert env.total==0 and env.age==0 and env.used=={1}

def test_fit_temporal_split_and_nonnegative_degradation(calibration):
    assert all(r['lap']<=28 for r in calibration['predictions'] if r['split']=='fit')
    assert all(r['lap']>28 for r in calibration['predictions'] if r['split']=='validation')
    assert min(calibration['coefficients'][3:6])>=0
    assert calibration['pitSamples']>0

def test_opening_lap_cannot_switch_compound(calibration):
    env=CalibratedPitEnv(calibration)
    _,_,_,_,info=env.step(3)
    assert info['action']==0 and env.used=={1}
    assert info['compound']=='MEDIUM'

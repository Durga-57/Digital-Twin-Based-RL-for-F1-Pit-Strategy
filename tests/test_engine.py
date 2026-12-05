from pathlib import Path
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from engine.f1_env import F1Env, FEATURE_NAMES, POSITION_REWARDS
from engine.train_rl import QNetwork, QPredictor, load_model
from src.research.env import EnvConfig
from engine.calibration import calibrate_training_races
from engine.train_rl import prepare


@pytest.fixture
def model():
    return dict(circuit='Silverstone',trainRaceId='2022-Silverstone',totalLaps=5,
                drivers=['HAM'],coefficients=[85.,-.7,.5,.1,.06,.03],pitLoss=22.,
                ageRanges={c:[1,40] for c in ['SOFT','MEDIUM','HARD']})


def test_gym_seven_features_and_normalization(model):
    env=F1Env(model)
    check_env(env)
    obs,info=env.reset(seed=8)
    assert obs.shape==(7,) and obs.dtype==np.float32
    assert obs[0]==0 and obs[1]==.5 and obs[3]==1
    obs,reward,done,_,info=env.step(0)
    assert obs[0]==pytest.approx(.2) and obs[3]==pytest.approx(.8)
    assert reward==1 and not done
    assert info['action_mask'].shape==(4,)


def test_invalid_pit_penalty_and_termination(model):
    env=F1Env(model)
    env.reset(seed=3)
    _,reward,done,_,info=env.step(1)  # opening lap is stay-out only
    assert reward==-1000 and done and info['invalid_action']
    with pytest.raises(RuntimeError):
        env.step(0)


def test_terminal_reward_exact_and_two_compound_rule(model):
    env=F1Env(model,EnvConfig(laps=5,field_size=1,starting_position=1,stochastic=False))
    env.reset(seed=3)
    rewards=[]
    for action in [0,3,0,0,0]:
        _,reward,done,_,info=env.step(action)
        rewards.append(reward)
    assert done and sum(rewards)==2505 and rewards[-1]==2501
    assert info['terminal_position_reward']==2500
    assert POSITION_REWARDS[9]==100 and POSITION_REWARDS[10]==0


def test_inventory_exhaustion_and_compulsory_final_pit(model):
    env=F1Env(model)
    env.reset(seed=3)
    for action in [0,2]:
        env.step(action)
    assert not env.action_masks()[2]
    _,reward,done,_,_=env.step(2)
    assert reward==-1000 and done
    env.reset(seed=3)
    for _ in range(4):
        env.step(0)
    assert env.action_masks().tolist()==[False,True,False,True]


def test_checkpoint_predictions_roundtrip(tmp_path):
    model=QNetwork()
    states=np.random.default_rng(2).random((4,7)).astype(np.float32)
    p=tmp_path/'model.pth'
    torch.save(dict(weights=model.state_dict(),feature_names=FEATURE_NAMES,
                    architecture='DoubleDQN-7x128x128x4'),p)
    loaded,_=load_model(p)
    np.testing.assert_allclose(loaded(states),QPredictor(model)(states),atol=1e-7)
    with pytest.raises(ValueError):
        loaded(np.ones((2,8)))


def test_pooled_training_sources_have_real_compound_coverage():
    models,sources=prepare([2022,2023])
    assert len(models)==3 and len(sources)==6
    assert all(min(m['compoundSamples'].values())>=5 for m in models)
    assert all('2024' not in s['race_id'] for s in sources)
    assert all(len(m['trainRaceIds'])==2 and m['pitSamples']>0 for m in models)
    with pytest.raises(ValueError):
        prepare([2022,2022])
    with pytest.raises(ValueError):
        calibrate_training_races([])


def test_shap_export_reloads_and_reconstructs_all_q_outputs(tmp_path):
    from engine.explainability import export
    from engine.f1_env import NORMALIZATION
    model=QNetwork()
    torch.save(dict(weights=model.state_dict(),feature_names=FEATURE_NAMES,
                    normalization=NORMALIZATION,q_units='test',
                    architecture='DoubleDQN-7x128x128x4'),tmp_path/'f1_dqn_model.pth')
    np.save(tmp_path/'training_background.npy',np.random.default_rng(3).random((20,7)).astype(np.float32))
    bundle=export(tmp_path,background_size=8,samples=2)
    assert (tmp_path/'shap_explainer.joblib').exists()
    assert bundle['background'].shape==(8,7)
    with pytest.raises(FileExistsError):
        export(tmp_path)

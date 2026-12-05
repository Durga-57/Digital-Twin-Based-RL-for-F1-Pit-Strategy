from collections import deque
from dataclasses import replace
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from engine.f1_env import F1Env
from engine.research_env import ResearchF1Env, FEATURE_NAMES, shaped_position_reward
from engine.robust_rl import Replay,add_nstep,masked_argmax,exploration_action
from src.research.env import EnvConfig


@pytest.fixture
def model():
    return dict(circuit='Silverstone',trainRaceId='2022-Silverstone',totalLaps=8,
                drivers=['HAM'],coefficients=[85.,-.7,.5,.1,.06,.03],pitLoss=22.,
                ageRanges={c:[1,40] for c in ['SOFT','MEDIUM','HARD']})


def test_extended_state_and_masks(model):
    env=ResearchF1Env(model); check_env(env)
    obs,_=env.reset(seed=9)
    assert obs.shape==(20,)
    def value(name): return obs[FEATURE_NAMES.index(name)]
    assert value('medium_used')==1 and value('mandatory_compound_met')==0
    assert value('medium_inventory')==.5 and value('soft_inventory')==1
    assert value('circuit_silverstone')==1 and value('circuit_bahrain')==0
    assert value('laps_remaining_fraction')==1
    env.step(0); obs,_,_,_,_=env.step(3)
    assert value('hard_used')==1 and value('mandatory_compound_met')==1
    assert value('tyre_age_fraction')==pytest.approx(1/8)
    assert ResearchF1Env(model,state='no_circuit').observation().shape==(17,)
    assert ResearchF1Env(model,state='legacy').observation().shape==(7,)


def test_extended_adapter_preserves_original_physics(model):
    a=F1Env(model); b=ResearchF1Env(model)
    a.reset(seed=15); b.reset(seed=15)
    for action in [0,0,3,0,0,0,0,0]:
        a.step(action); b.step(action)
        np.testing.assert_array_equal(a.twin.rivals,b.twin.rivals)
        assert a.twin.elapsed==b.twin.elapsed and a.twin.position==b.twin.position


def test_timing_rollouts_honor_windows_and_reuse_simulator(model):
    from engine.pit_timing import make_env, run_cases, valid_windows
    from engine.robust_rl import rollout

    def prefer_staying_out(observations):
        return np.tile([2., 0., 0., 1.], (len(observations), 1))

    def prefer_pitting(observations):
        return np.tile([1., 0., 0., 2.], (len(observations), 1))

    env = make_env(model)
    seeds = [15, 16, 15]
    windows = ((3, 5, 3),)
    assert valid_windows(windows, 8)
    assert not valid_windows(((3, 5, 3), (5, 6, 3)), 8)
    for predictor, lap in [(prefer_staying_out, 5), (prefer_pitting, 3)]:
        rows = run_cases(model, predictor, env, seeds, windows=windows)
        expected = [rollout(model, None, seed, method='planner', schedule={lap: 3}) for seed in seeds]
        assert rows == expected
        assert all(row['legal'] for row in rows)


def test_position_shaping_no_cycle_profit_and_reward_order():
    def total(path):
        return sum(shaped_position_reward(a,b,i==len(path)-2) for i,(a,b) in enumerate(zip(path,path[1:])))
    assert total([7,4,10,7])==total([7,7,7,7])
    assert total([7,4,10,5])==3+100*(20-5)+5*(7-5)
    returns=[shaped_position_reward(7,p,True) for p in range(1,21)]
    assert all(a>b for a,b in zip(returns,returns[1:]))


def test_masking_blocks_illegal_high_q_and_exploration():
    mask=np.array([True,False,True,False])
    assert masked_argmax([1.,999.,2.,9999.],mask)==2
    rng=np.random.default_rng(4)
    choices=[exploration_action(mask,rng) for _ in range(10000)]
    assert set(choices)=={0,2}
    assert .90<np.mean(np.array(choices)==0)<.94
    with pytest.raises(ValueError): masked_argmax(np.ones(4),np.zeros(4,bool))


def test_nstep_flush_terminal_and_ring_replacement():
    replay=Replay(3,2); queue=deque()
    for i in range(3):
        queue.append((np.ones(2)*i,0,float(i+1),np.ones(2)*(i+1),i==2,np.ones(4,bool)))
        add_nstep(replay,queue,5,1.,flush=i==2)
    assert len(queue)==0 and replay.size==3
    np.testing.assert_allclose(replay.rewards,[6,5,3])
    np.testing.assert_allclose(replay.discounts,0.)
    replay.add(np.ones(2)*9,1,4.,np.ones(2)*10,1.,np.ones(4,bool))
    assert replay.size==3 and replay.writes==4 and replay.obs[0,0]==9
    indices,batch=replay.sample(np.random.default_rng(3),100)
    assert set(indices)=={0,1,2}
    assert batch[0].shape==(100,2)


def test_nstep_nonterminal_bootstraps_at_correct_state():
    replay=Replay(5,1); queue=deque()
    for i in range(2):
        queue.append((np.array([i]),0,1.,np.array([i+1]),False,np.ones(4,bool)))
    add_nstep(replay,queue,2,.9)
    assert replay.rewards[0]==pytest.approx(1.9)
    assert replay.discounts[0]==pytest.approx(.81)
    assert replay.next_obs[0,0]==2 and len(queue)==1


def test_expanded_checkpoint_and_shap_export(tmp_path):
    import torch
    from engine.robust_rl import Network,load_checkpoint
    from engine.research_env import NORMALIZATION
    from engine.explainability import export
    metadata=dict(architecture='DoubleDQN-v2-20x128x128x4',state_mode='full',
                  feature_names=FEATURE_NAMES,normalization=NORMALIZATION,q_units='test')
    checkpoint=tmp_path/'f1_dqn_model.pth'
    torch.save(dict(weights=Network(20).state_dict(),**metadata),checkpoint)
    np.save(tmp_path/'training_background.npy',np.random.default_rng(5).random((24,20)).astype(np.float32))
    bundle=export(tmp_path,background_size=8,samples=2)
    assert bundle['feature_names']==FEATURE_NAMES
    import json
    assert json.loads((tmp_path/'shap_verification.json').read_text())['max_additivity_error']<1e-6
    metadata['feature_names']=list(reversed(FEATURE_NAMES))
    torch.save(dict(weights=Network(20).state_dict(),**metadata),checkpoint)
    with pytest.raises(ValueError): load_checkpoint(checkpoint)


def test_frozen_protocol_disjoint_scenarios():
    import json
    from src.research.data import ROOT
    protocol=json.loads((ROOT/'output/rl-diagnosis/protocol.json').read_text())
    validation=set(protocol['validation_seeds']); final=set(protocol['final_scenario_seeds'])
    assert len(final)>=50 and validation.isdisjoint(final)
    assert len(protocol['final_training_seeds'])>=5
    for seed in protocol['final_training_seeds']+[protocol['tuning_training_seed']]:
        training=set(range(seed*1000000,seed*1000000+20000))
        assert training.isdisjoint(final) and training.isdisjoint(validation)

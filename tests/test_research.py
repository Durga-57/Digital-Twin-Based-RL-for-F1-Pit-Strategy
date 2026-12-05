from dataclasses import replace
import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from src.research.env import OpenRaceEnv, EnvConfig, FEATURES
from src.research.agent import D3RQN, Learner, AgentConfig, EpisodeReplay
from src.research.data import validate
from src.research.experiment import rollout, paired_inference, holm


@pytest.fixture
def model():
    return dict(circuit='Silverstone',trainRaceId='2022-Silverstone',totalLaps=8,
                drivers=['NOR'],coefficients=[85.,-.7,.5,.1,.06,.03],pitLoss=22.,
                ageRanges={c:[1,40] for c in ['SOFT','MEDIUM','HARD']})


def test_gym_and_seed_determinism(model):
    config=EnvConfig(laps=8)
    check_env(OpenRaceEnv(model,config))
    a,_=rollout(OpenRaceEnv(model,config),42,policy=lambda e:3 if e.lap==3 else 0,store=True)
    b,_=rollout(OpenRaceEnv(model,config),42,policy=lambda e:3 if e.lap==3 else 0,store=True)
    assert a==b
    assert a['legal'] and a['pitStops']==1 and len(a['laps'])==8


@pytest.mark.parametrize('gamma',[1.,.99,.8])
def test_shaping_telescopes_and_base_rewards_unchanged(model,gamma):
    config=EnvConfig(laps=8,gamma=gamma,stochastic=False)
    env=OpenRaceEnv(model,config)
    phi=env.potential()
    _,a=rollout(env,3,policy=lambda e:3 if e.lap==3 else 0)
    _,b=rollout(OpenRaceEnv(model,replace(config,shaping=False)),3,policy=lambda e:3 if e.lap==3 else 0)
    difference=sum(gamma**t*(x-y) for t,(x,y) in enumerate(zip(a['rewards'],b['rewards'])))
    assert difference==pytest.approx(-phi,abs=1e-8)
    assert env.potential()==0


def test_invalid_action_also_zeros_terminal_potential(model):
    env=OpenRaceEnv(model,EnvConfig(laps=8))
    before=env.potential()
    _,r,done,_,info=env.step(1)
    assert done and not info['legal'] and env.potential()==0
    assert r-info['baseReward']==pytest.approx(-before)
    with pytest.raises(RuntimeError):env.step(0)


def test_pit_charge_inventory_age_and_same_compound_stop(model):
    env=OpenRaceEnv(model,EnvConfig(laps=8,field_size=1,starting_position=1,stochastic=False))
    env.step(0)
    _,_,_,_,info=env.step(2)
    assert env.inventory[1]==0 and len(env.used)==1 and env.age==1
    assert info['lapTime']==pytest.approx(env.pace(1,1,2)+22.)
    assert not env.action_mask()[2]
    env.step(3)
    assert len(env.used)==2


def test_final_compound_constraint_is_shared_and_observable(model):
    for shaping in (False,True):
        env=OpenRaceEnv(model,EnvConfig(laps=8,shaping=shaping))
        for _ in range(7):env.step(0)
        assert env.action_mask().tolist()==[False,True,False,True]
        _,_,done,_,info=env.step(3)
        assert done and info['legal']


def test_counterfactuals_preserve_origin_and_pair_noise(model):
    from src.research.explain import alternatives
    agent=Learner(AgentConfig(features=len(FEATURES),hidden=8),seed=4)
    env=OpenRaceEnv(model,EnvConfig(laps=8))
    obs,_=env.reset(seed=8)
    _,hidden,_=agent.action(obs,env.action_mask())
    obs,*_=env.step(0)
    action,hidden,_=agent.action(obs,env.action_mask(),hidden)
    before=env.elapsed
    result=alternatives(env,agent,hidden)
    assert env.lap==1 and env.elapsed==before
    assert len(result)==4
    selected=next(r for r in result if r['action']==action)
    obs,_,_,_,info=env.step(action)
    while not env.done:
        a,hidden,_=agent.action(obs,env.action_mask(),hidden)
        obs,_,_,_,info=env.step(a)
    assert selected['totalTime']==pytest.approx(info['totalTime'])


def test_recurrent_full_sequence_matches_incremental():
    torch.manual_seed(1)
    net=D3RQN(len(FEATURES),16).eval()
    x=torch.randn(1,7,len(FEATURES))
    full,_=net(x)
    hidden=None
    outputs=[]
    for t in range(7):
        q,hidden=net(x[:,t:t+1],hidden)
        outputs.append(q)
    assert torch.allclose(full,torch.cat(outputs,1),atol=1e-6)


def test_per_updates_and_checkpoint_roundtrip(model,tmp_path):
    torch.set_num_threads(1)
    agent=Learner(AgentConfig(features=len(FEATURES),hidden=16,batch_size=2,target_interval=1),seed=7)
    for seed in range(3):
        _,episode=rollout(OpenRaceEnv(model,EnvConfig(laps=8)),seed,policy=lambda e:3 if e.lap==3 else 0)
        agent.replay.add(episode)
    assert np.isfinite(agent.update())
    for a,b in zip(agent.online.parameters(),agent.target.parameters()):
        assert torch.equal(a,b)
    path=tmp_path/'model.pt'
    agent.save(path,dict(seed=7))
    loaded,meta=Learner.load(path)
    assert meta['seed']==7
    obs=OpenRaceEnv(model,EnvConfig(laps=8)).observation()
    assert np.allclose(agent.action(obs,[1,0,0,0])[2],loaded.action(obs,[1,0,0,0])[2])


def test_replay_importance_weights():
    replay=EpisodeReplay(2,alpha=1.,seed=3)
    replay.add(dict(obs=[0,1],actions=[0]))
    replay.add(dict(obs=[0,1],actions=[0]))
    replay.priorities=[1.,9.]
    indices,_,weights=replay.sample(1000,1.)
    assert np.mean(indices==1)>.8
    assert np.all(weights<=1.)
    assert weights[indices==1][0]==pytest.approx(1/9)


def test_validation_rejects_calibration_race(model):
    with pytest.raises(ValueError,match='calibration'):
        validate(model,dict(id='2022-Silverstone'))


def test_statistics_pairing_and_multiple_testing():
    result=paired_inference([[2,3],[2,3],[2,3]],[[4,5],[4,5],[4,5]])
    assert result['meanDelta']==-2 and result['ci95']==[-2.,-2.]
    assert result['pValue']==.25  # Three training seeds cannot establish p<.05.
    same=paired_inference([[1,2],[1,2]],[[1,2],[1,2]])
    assert same['pValue']==1.
    with pytest.raises(ValueError):paired_inference([[1]],[[1,2]])
    comparisons=[dict(pValue=.01),dict(pValue=.03),dict(pValue=.2)]
    holm(comparisons)
    assert [c['holmPValue'] for c in comparisons]==pytest.approx([.03,.06,.2])


def test_paper_matrix_and_rare_class_metrics():
    from src.research.explain import paper_metrics,metrics
    paper=paper_metrics()
    assert paper['perClass'][1]['support']==58
    assert paper['perClass'][1]['recall']==0
    assert paper['perClass'][2]['recall']==pytest.approx(6/61)
    assert paper['macroF1']<.5
    collapsed=metrics([0,0,0,0],[0,0,0,0])
    assert collapsed['accuracy']==1 and collapsed['macroF1']==.25
    assert not collapsed['perClass'][1]['evaluable']


def test_timeshap_reconstructs_recurrent_margin(model):
    pytest.importorskip('timeshap')
    from src.research.explain import temporal_explanation
    agent=Learner(AgentConfig(features=len(FEATURES),hidden=8),seed=1)
    env=OpenRaceEnv(model,EnvConfig(laps=8))
    obs,_=env.reset(seed=3)
    prefix=[obs]
    for action in (0,0,3):
        obs,*_=env.step(action)
        prefix.append(obs)
    result=temporal_explanation(agent,prefix,prefix[0],3,0,samples=64)
    assert result['featureAdditivityError']<1e-5
    assert result['eventAdditivityError']<1e-5

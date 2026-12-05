import numpy as np
import pytest
import torch
from src.research.agent import recurrent_targets
from src.research.online_validation import causal_forecasts
import copy


def test_n_step_targets_stop_at_terminal_and_padding():
    rewards=torch.tensor([[1.,2.,3.,999.],[4.,5.,6.,7.]])
    dones=torch.tensor([[False,False,True,True],[False,False,False,True]])
    states=torch.tensor([[10.,20.,30.,40.,999.],[10.,20.,30.,40.,50.]])
    targets=recurrent_targets(rewards,dones,states,torch.tensor([3,4]),.5,2)
    assert targets.tolist()==[[9.5,3.5,3.,0.],[14.,18.,9.5,7.]]


def test_one_step_matches_double_dqn_target_and_full_return():
    rewards=torch.tensor([[1.,2.,3.]])
    dones=torch.tensor([[False,False,True]])
    states=torch.tensor([[0.,10.,20.,999.]])
    assert torch.allclose(recurrent_targets(rewards,dones,states,torch.tensor([3]),.9,1),
                          rewards+.9*~dones*states[:,1:])
    assert recurrent_targets(rewards,dones,states,torch.tensor([3]),1.,10).tolist()==[[6.,5.,3.]]
    with pytest.raises(ValueError):recurrent_targets(rewards,dones,states,torch.tensor([3]),1.,0)


def test_online_adaptation_has_no_current_or_future_target_leakage():
    model=dict(trainRaceId='2022-test',drivers=['HAM'],coefficients=[85.,0.,0.,.1,.1,.1])
    race=dict(id='2023-test',totalLaps=10,rows=[dict(driver='HAM',lap=i,compound='MEDIUM',age=i,
        time=90.+i*.1,stint=1,status='1',accurate=True,pitIn=False,pitOut=False) for i in range(3,9)])
    a=causal_forecasts(model,race)
    changed=copy.deepcopy(race);changed['rows'][3]['time']+=10
    b=causal_forecasts(model,changed)
    assert [r['adaptive'] for r in a[:4]]==[r['adaptive'] for r in b[:4]]
    assert a[4]['adaptive']!=b[4]['adaptive']
    assert a[0]['adaptive']==a[0]['frozen'] and a[0]['priorCleanLaps']==0
    assert a==causal_forecasts(model,race)  # offsets reset for each race
    with pytest.raises(ValueError):causal_forecasts(model,dict(race,id='2022-test'))

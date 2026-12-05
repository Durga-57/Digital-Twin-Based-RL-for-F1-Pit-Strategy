"""Validation-selected Double DQN experiments; explicit disjoint scenario splits."""
from __future__ import annotations
import argparse
from collections import deque
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import time
import importlib.metadata

import numpy as np
import torch
from torch import nn

from engine.research_env import ResearchF1Env, NORMALIZATION
from engine.train_rl import config_for
from engine.diagnose import reference_action, plot_curve
from src.research.data import ROOT, write_json, fingerprint
from src.research.planning import planned_schedule


class Network(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(features,128),nn.ReLU(),nn.Linear(128,128),nn.ReLU(),nn.Linear(128,4))
    def forward(self,x):
        return self.layers(x)


class Predictor:
    def __init__(self,model):
        self.model=model.cpu().eval()
    def __call__(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=self.model.layers[0].in_features or not np.isfinite(x).all():
            raise ValueError('State shape/values do not match checkpoint')
        with torch.no_grad():
            return self.model(torch.from_numpy(x)).numpy()


def load_checkpoint(path):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    from engine.research_env import FEATURE_NAMES as FULL_NAMES
    from engine.f1_env import FEATURE_NAMES as OLD_NAMES
    expected={'full':FULL_NAMES,'no_circuit':FULL_NAMES[:-3],'legacy':OLD_NAMES}[saved['state_mode']]
    if saved['feature_names']!=expected or saved['architecture']!=f'DoubleDQN-v2-{len(expected)}x128x128x4':
        raise ValueError('Checkpoint observation schema mismatch')
    model=Network(len(saved['feature_names']))
    model.load_state_dict(saved['weights'])
    return Predictor(model),saved


def masked_argmax(q, masks):
    q,masks=np.asarray(q),np.asarray(masks,dtype=bool)
    if q.shape!=masks.shape or not masks.any(axis=-1).all():
        raise ValueError('Expected matching Q-values/masks with a legal action')
    return np.argmax(np.where(masks,q,-np.inf),axis=-1)


def exploration_action(mask,rng,stay_probability=.92):
    legal=np.flatnonzero(mask)
    if not len(legal):
        raise ValueError('No legal actions')
    if 0 not in legal or len(legal)==1:
        return int(rng.choice(legal))
    weights=np.array([stay_probability if a==0 else (1-stay_probability)/(len(legal)-1) for a in legal])
    return int(rng.choice(legal,p=weights))


class Replay:
    """O(1) ring writes; uniform vectorized sampling with age diagnostics."""
    def __init__(self,capacity,features):
        self.capacity=capacity; self.size=0; self.writes=0
        self.obs=np.empty((capacity,features),np.float32); self.next_obs=np.empty_like(self.obs)
        self.actions=np.empty(capacity,np.int64); self.rewards=np.empty(capacity,np.float32)
        self.discounts=np.empty(capacity,np.float32); self.masks=np.empty((capacity,4),bool)
        self.timestamps=np.empty(capacity,np.int64)
    def add(self,obs,action,reward,nxt,discount,mask):
        i=self.writes%self.capacity
        self.obs[i]=obs; self.actions[i]=action; self.rewards[i]=reward
        self.next_obs[i]=nxt; self.discounts[i]=discount; self.masks[i]=mask
        self.timestamps[i]=self.writes; self.writes+=1; self.size=min(self.capacity,self.size+1)
    def sample(self,rng,size):
        indices=rng.integers(self.size,size=size)
        return indices,tuple(torch.from_numpy(v[indices]) for v in
                            (self.obs,self.actions,self.rewards,self.next_obs,self.discounts,self.masks))


def add_nstep(replay,queue,n_step,gamma,flush=False):
    while queue and (len(queue)>=n_step or flush):
        prefix=list(queue)[:n_step]
        reward=sum(gamma**i*t[2] for i,t in enumerate(prefix))
        last=prefix[-1]
        replay.add(queue[0][0],queue[0][1],reward,last[3],0. if last[4] else gamma**len(prefix),last[5])
        queue.popleft()


@dataclass
class TrainConfig:
    state:str='full'
    reward:str='shaped'
    learning_rate:float=.0003
    target_interval:int=250
    capacity:int=200000
    n_step:int=5
    gamma:float=1.
    batch_size:int=128
    update_every:int=4
    epsilon_decay_steps:int=180000
    min_episodes:int=6000
    max_episodes:int=18000
    validation_every:int=500
    patience:int=5
    min_improvement:float=.02


def rollout(model,predictor,seed,method='dqn',state='full',reward='shaped',schedule=None,trace=False,
            *, env=None, action_policy=None):
    if env is None:
        env=ResearchF1Env(model,config_for(model),state,reward)
    obs,_=env.reset(seed=seed)
    rng=np.random.default_rng(seed+700000000)
    total=0.; pits=[]; rows=[]
    while not env.twin.done:
        mask=env.action_masks()
        q = None
        if action_policy is not None:
            action = action_policy(env, obs, mask)
        elif method=='dqn':
            q=predictor(obs[None])[0]
            action=int(masked_argmax(q,mask))
        elif method=='planner':
            action=schedule.get(env.twin.lap+1,0)
        else:
            action=reference_action(env,method,rng)
        if not mask[action]:
            raise AssertionError('Policy selected an illegal action')
        if trace:
            rows.append(dict(lap=env.twin.lap+1,age=env.twin.age,compound=env.twin.compound,
                             action=action,state=obs.tolist(),mask=mask.tolist(),
                             q_values=q.tolist() if q is not None else None))
        if action:
            pits.append(env.twin.lap+1)
        obs,r,_,_,info=env.step(action); total+=r
    return dict(seed=int(seed),position=env.twin.position,return_raw=total,total_time=info['totalTime'],
                legal=not env.twin.invalid,pit_laps=pits,trace=rows if trace else None)


def score(models,predictor,seeds,state,reward,trace=False):
    rows={m['circuit']:[rollout(m,predictor,s,state=state,reward=reward,trace=trace) for s in seeds] for m in models}
    means={c:float(np.mean([r['position'] for r in records])) for c,records in rows.items()}
    return dict(mean_position=float(np.mean(list(means.values()))),means=means,rows=rows)


def train(output,seed,config,models,validation_seeds):
    output=Path(output); output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1); torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    env=ResearchF1Env(models[0],state=config.state,reward=config.reward)
    names=env.feature_names
    online=Network(len(names)); target=Network(len(names)); target.load_state_dict(online.state_dict())
    optimizer=torch.optim.Adam(online.parameters(),lr=config.learning_rate)
    replay=Replay(config.capacity,len(names))
    best=float('inf'); best_weights=None; best_episode=0; stale=0
    history=[]; validations=[]; background=[]; sampled_ages=[]
    steps=0; updates=0; started=time.perf_counter()
    write_json(output/'protocol.json',dict(config=asdict(config),seed=seed,validation_seeds=validation_seeds,
               calibration_hash=fingerprint(models),training_scenario_seed_namespace=f'{seed} * 1000000 + episode'))
    write_json(output/'calibration.json',dict(models=models))
    source_hashes={}
    for name in ('engine/robust_rl.py','engine/research_env.py','engine/f1_env.py',
                 'engine/diagnose.py','engine/train_rl.py','src/research/env.py','src/research/data.py'):
        content=(ROOT/name).read_bytes(); destination=output/'source'/name
        destination.parent.mkdir(parents=True,exist_ok=True); destination.write_bytes(content)
        source_hashes[name]=hashlib.sha256(content).hexdigest()
    for ep in range(config.max_episodes):
        model=models[ep%len(models)]
        env=ResearchF1Env(model,config_for(model,(ep//len(models))%3),config.state,config.reward)
        obs,_=env.reset(seed=seed*1000000+ep)
        pending=deque(); total=0.; losses=[]; counts=[0]*4
        while not env.twin.done:
            epsilon=max(.03,1.-steps/config.epsilon_decay_steps)
            mask=env.action_masks()
            if rng.random()<epsilon:
                action=exploration_action(mask,rng)
            else:
                with torch.no_grad(): q=online(torch.from_numpy(obs)).numpy()
                action=int(masked_argmax(q,mask))
            assert mask[action]
            nxt,r,done,_,info=env.step(action)
            pending.append((obs.copy(),action,r/2000.,nxt.copy(),done,env.action_masks().copy()))
            add_nstep(replay,pending,config.n_step,config.gamma,flush=done)
            if len(background)<2048:
                background.append(obs.copy())
            else:
                j=int(rng.integers(steps+1))
                if j<len(background): background[j]=obs.copy()
            obs=nxt; total+=r; steps+=1; counts[action]+=1
            if replay.size>=2048 and steps%config.update_every==0:
                indices,(s,a,rewards,ns,discounts,masks)=replay.sample(rng,config.batch_size)
                values=online(s).gather(1,a[:,None]).squeeze(1)
                with torch.no_grad():
                    actions=online(ns).masked_fill(~masks,-torch.inf).argmax(1)
                    future=target(ns).gather(1,actions[:,None]).squeeze(1)
                    targets=rewards+discounts*future
                loss=nn.functional.smooth_l1_loss(values,targets)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(online.parameters(),10.)
                optimizer.step(); updates+=1; losses.append(float(loss.detach()))
                if updates%config.target_interval==0: target.load_state_dict(online.state_dict())
                if updates%100==0:
                    sampled_ages.append(float(np.mean(replay.writes-1-replay.timestamps[indices])))
        history.append(dict(episode=ep+1,steps=steps,return_raw=total,position=env.twin.position,
                            epsilon=epsilon,race=model['circuit'],actions=counts,
                            loss=float(np.mean(losses)) if losses else None))
        if (ep+1)%config.validation_every==0:
            validation=score(models,Predictor(online),validation_seeds,config.state,config.reward)
            value=validation['mean_position']
            improved=value<best-config.min_improvement
            if improved:
                best=value; best_episode=ep+1; stale=0
                best_weights={k:v.detach().clone() for k,v in online.state_dict().items()}
            else:
                stale+=1
            validations.append(dict(episode=ep+1,steps=steps,mean_position=value,means=validation['means'],
                                    validation_reward=float(np.mean([r['return_raw'] for records in validation['rows'].values() for r in records])),
                                    best=best,stale=stale))
            write_json(output/'validation.json',validations)
            write_json(output/'training_history.json',history)
            print(json.dumps(dict(run=output.name,seed=seed,episode=ep+1,steps=steps,
                  validation=value,best=best,stale=stale,seconds=round(time.perf_counter()-started,1))),flush=True)
            if ep+1>=config.min_episodes and stale>=config.patience:
                break
    if best_weights is None: raise RuntimeError('No validation checkpoint')
    online.load_state_dict(best_weights)
    metadata=dict(architecture=f'DoubleDQN-v2-{len(names)}x128x128x4',feature_names=names,
                  normalization=NORMALIZATION,seed=seed,config=asdict(config),episodes=ep+1,steps=steps,updates=updates,
                  best_episode=best_episode,validation_mean_position=best,source_hashes=source_hashes,
                  state_mode=config.state,reward_mode=config.reward,reward_scale=2000.,
                  q_units='expected configured undiscounted simulator return / 2000',
                  calibration_hash=fingerprint(models),
                  package_versions={p:importlib.metadata.version(p) for p in
                                    ('torch','numpy','gymnasium','scipy','fastf1')},
                  stop_reason='validation plateau' if stale>=config.patience else 'maximum budget; plateau not established',
                  replay=dict(capacity=config.capacity,size=replay.size,writes=replay.writes,
                              oldest_age=int(replay.writes-1-replay.timestamps[:replay.size].min()),
                              mean_sampled_age=float(np.mean(sampled_ages)),
                              replacement='ring buffer, uniform fresh indices each update'),
                  nstep_note='Uncorrected multi-step off-policy Double DQN approximation, not an invariance guarantee')
    torch.save(dict(weights=online.state_dict(),**metadata),output/'f1_dqn_model.pth')
    write_json(output/'training_metadata.json',metadata)
    np.save(output/'training_background.npy',np.array(background,np.float32))
    predictor,loaded=load_checkpoint(output/'f1_dqn_model.pth')
    with torch.no_grad():
        np.testing.assert_allclose(predictor(np.array(background[:8])),online(torch.tensor(np.array(background[:8]))).numpy(),atol=1e-7)
    plot_curve(history,output/'training-reward.png',title=f'{output.name}: training reward')
    fig_validation(validations,output/'validation-position.png')
    return metadata


def fig_validation(rows,target):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4))
    ax.plot([r['episode'] for r in rows],[r['mean_position'] for r in rows],marker='o')
    ax.set(xlabel='Episode',ylabel='Validation mean finishing position (lower better)')
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(target,dpi=150); plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True); parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--config',required=True); parser.add_argument('--circuits',nargs='+')
    args=parser.parse_args()
    protocol=json.loads(Path(args.config).read_text())
    models=json.loads((ROOT/'models/calibration.json').read_text())['models']
    if args.circuits: models=[m for m in models if m['circuit'] in args.circuits]
    train(args.output,args.seed,TrainConfig(**protocol['config']),models,protocol['validation_seeds'])

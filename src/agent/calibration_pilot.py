"""Silverstone calibration pilot; within-race temporal validation, not race generalization."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import lsq_linear
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
COMPOUNDS=['SOFT','MEDIUM','HARD']
ACTIONS=['Stay out','Pit soft','Pit medium','Pit hard']
ROOT=Path('src/dashboard/public/data')

def features(compound,age,lap):
    return np.array([1,float(compound=='SOFT'),float(compound=='HARD'),age if compound=='SOFT' else 0,age if compound=='MEDIUM' else 0,age if compound=='HARD' else 0,105-(lap-1)*1.92])

def calibrate(data):
    # Exclude starts, pit in/out laps and non-green status; hold out the final portion.
    pit_pairs={(r['driver'],f['lap']+offset) for f in data['frames'] for r in f['drivers'] if r['pit'] for offset in [0,1]}
    clean=[(f['lap'],r) for f in data['frames'] for r in f['drivers'] if f['lap']>2 and r['lapTime'] is not None and r['age'] is not None and r['compound'] in COMPOUNDS and r['trackStatus']=='1' and (r['driver'],f['lap']) not in pit_pairs and 85<r['lapTime']<105]
    train=[(lap,r) for lap,r in clean if lap<=28]
    test=[(lap,r) for lap,r in clean if lap>28]
    x=np.array([features(r['compound'],r['age'],lap) for lap,r in train]);y=np.array([r['lapTime'] for lap,r in train])
    # Fuel sensitivity fixed to an assumption: age and race lap are confounded.
    fuel_coef=.03
    fitted=lsq_linear(x[:,:6],y-x[:,6]*fuel_coef,bounds=([80,-4,-4,0,0,0],[100,4,4,.5,.5,.5]))
    beta=np.r_[fitted.x,fuel_coef]
    supported={c:sum(r['compound']==c for _,r in train) for c in COMPOUNDS}
    if min(supported.values())<5: raise ValueError(f'Insufficient compound coverage: {supported}')
    errors=np.array([float(features(r['compound'],r['age'],lap)@beta)-r['lapTime'] for lap,r in test])
    # Single pit cost estimated from clean-status pit-in + out pairs versus fitted pace.
    losses=[]
    lookup={(r['driver'],f['lap']):r for f in data['frames'] for r in f['drivers']}
    for f in data['frames']:
        if f['lap']>27: continue
        for r in f['drivers']:
            nxt=lookup.get((r['driver'],f['lap']+1))
            if r['pit'] and nxt and all(t['trackStatus']=='1' and t['lapTime'] and t['age'] is not None and t['compound'] in COMPOUNDS for t in [r,nxt]):
                loss=sum(t['lapTime']-float(features(t['compound'],t['age'],f['lap']+i)@beta) for i,t in enumerate([r,nxt]))
                if 10<loss<45: losses.append(loss)
    pit_loss=float(np.median(losses)) if losses else 23.0
    return dict(coefficients=beta.tolist(),pitLoss=pit_loss,pitLossSource='median green pit-in/out excess time' if losses else '23-second assumption; no usable training pit pairs',pitSamples=len(losses),trainSamples=len(train),validationSamples=len(test),mae=float(np.mean(np.abs(errors))),rmse=float(np.sqrt(np.mean(errors**2))),compoundSamples=supported,validation='Same-race temporal split: fit laps 3–28, validate laps 29–52, green clean laps only',limitations='Pooled driver pace; fixed fuel sensitivity 0.03 s/kg and burn 1.92 kg/lap. No weather, traffic, safety-car dynamics, tyre inventory or measured temperature. Silverstone is exposed in this calibration pilot; this is not cross-race evaluation.',predictions=[dict(lap=lap,driver=r['driver'],actual=r['lapTime'],predicted=float(features(r['compound'],r['age'],lap)@beta),split='fit' if lap<=28 else 'validation') for lap,r in clean])

class CalibratedPitEnv(gym.Env):
    def __init__(self,calibration,randomize=False):
        self.calibration=calibration;self.randomize=randomize
        self.action_space=spaces.Discrete(4);self.observation_space=spaces.Box(0,1,(6,),dtype=np.float32)
        self.reset()
    def observation(self):
        return np.array([self.lap/52,min(self.age/52,1),self.compound/2,*[float(i in self.used) for i in range(3)]],dtype=np.float32)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self.lap=0;self.age=0;self.compound=1;self.used={1};self.total=0.;self.done=False
        self.factor=float(self.np_random.uniform(.85,1.15)) if self.randomize else 1.
        return self.observation(),{}
    def step(self,action):
        if self.done: raise RuntimeError('Reset after termination')
        if not self.action_space.contains(action):raise ValueError('Invalid action')
        # No pit before completing the opening lap; execute an initial stay-out.
        requested_action=int(action)
        if self.lap==0:action=0
        was_legal=len(self.used)>=2
        if action:self.compound=int(action)-1;self.age=0;self.used.add(self.compound)
        self.lap+=1;self.age+=1
        b=np.array(self.calibration['coefficients']);b[3:6]*=self.factor
        time=float(features(COMPOUNDS[self.compound],self.age,self.lap)@b)+(self.calibration['pitLoss'] if action else 0)
        self.total+=time;self.done=self.lap==52
        reward=92-time+(50 if not was_legal and len(self.used)>=2 else 0)-(1000 if self.done and len(self.used)<2 else 0)
        return self.observation(),reward,self.done,False,dict(action=int(action),requestedAction=requested_action,actionName=ACTIONS[int(action)],lap=self.lap,age=self.age,compound=COMPOUNDS[self.compound],lapTime=time,totalTime=self.total,legal=len(self.used)>=2)

def rollout(calibration,policy):
    env=CalibratedPitEnv(calibration);obs,_=env.reset(seed=42);rows=[]
    while not env.done:
        action=int(policy(obs,env));obs,_,_,_,info=env.step(action);rows.append(dict(**info))
    return dict(totalTime=env.total,legal=len(env.used)>=2,pits=[r['lap'] for r in rows if r['action']],laps=rows)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--timesteps',type=int,default=30000);args=parser.parse_args()
    data=json.loads((ROOT/'silverstone-2023.json').read_text());calibration=calibrate(data)
    check_env(CalibratedPitEnv(calibration),warn=True)
    Path('data/models').mkdir(parents=True,exist_ok=True)
    (ROOT/'twin-calibration.json').write_text(json.dumps(calibration,allow_nan=False))
    model=PPO('MlpPolicy',CalibratedPitEnv(calibration,randomize=True),seed=42,gamma=1.0,n_steps=1024,batch_size=64,n_epochs=5,learning_rate=3e-4,policy_kwargs=dict(net_arch=[64,64]),device='cpu',verbose=0)
    model.learn(total_timesteps=args.timesteps);model.save('data/models/ppo_silverstone_pilot')
    ppo=rollout(calibration,lambda obs,env:model.predict(obs,deterministic=True)[0])
    baseline=rollout(calibration,lambda obs,env:3 if env.lap==25 else 0)
    # Replay NOR historical compound transitions in the same green-only twin.
    history={f['lap']:next((r for r in f['drivers'] if r['driver']=='NOR'),None) for f in data['frames']}
    historical=rollout(calibration,lambda obs,env:COMPOUNDS.index(history[env.lap+1]['compound'])+1 if env.lap>0 and history[env.lap+1]['stint']!=history[env.lap]['stint'] else 0)
    result=dict(model='ppo_silverstone_pilot',seed=42,timesteps=model.num_timesteps,mode='green-only calibration pilot; agent rollout is separate from historical replay',ppo=ppo,baseline=baseline,historicalNOR=historical,deltaVsBaseline=ppo['totalTime']-baseline['totalTime'],limitations=calibration['limitations'])
    (ROOT/'strategy-pilot.json').write_text(json.dumps(result,allow_nan=False))
    print(json.dumps({k:v for k,v in calibration.items() if k not in ['predictions','coefficients']}))
    print(f'PPO {ppo["totalTime"]:.2f}s legal={ppo["legal"]} pits={ppo["pits"]}; baseline {baseline["totalTime"]:.2f}s')
if __name__=='__main__':main()

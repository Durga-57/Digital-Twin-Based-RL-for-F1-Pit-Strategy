"""Traffic/SC sensitivity pilot. Scripted rivals and physical assumptions, not race generalization."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from src.agent.calibration_pilot import features,COMPOUNDS,ACTIONS,ROOT

class TrafficPitEnv(gym.Env):
    def __init__(self,calibration,randomize=False,scenario='random'):
        self.calibration=calibration;self.randomize=randomize;self.scenario=scenario
        self.action_space=spaces.Discrete(4);self.observation_space=spaces.Box(0,1,(10,),dtype=np.float32)
        self.reset(seed=42)
    def reset(self,seed=None,options=None):
        super().reset(seed=seed);self.lap=0;self.age=0;self.compound=1;self.used={1};self.total=0.;self.done=False
        self.factor=float(self.np_random.uniform(.85,1.15)) if self.randomize else 1.
        self.sc_start=int(self.np_random.integers(20,44)) if self.scenario=='random' and self.np_random.random()<.65 else 100
        self.sc_duration=int(self.np_random.integers(3,7))
        if self.scenario=='sc35':self.sc_start=35;self.sc_duration=5
        if self.scenario=='green':self.sc_start=100
        self.rivals=np.arange(1,13,dtype=float)*1.8-11
        self.rival_offsets=self.np_random.uniform(-.4,.4,12)
        self.rival_pits=self.np_random.integers(18,37,12)
        self.rival_ages=np.zeros(12,dtype=int);self.rival_compounds=np.ones(12,dtype=int)
        return self.observation(),{}
    def safety_car(self):return self.sc_start<=self.lap+1<self.sc_start+self.sc_duration
    def pit_loss(self):return self.calibration['pitLoss']*(.55 if self.safety_car() else 1.)
    def gap_ahead(self,total=None):
        deltas=(self.total if total is None else total)-self.rivals
        ahead=deltas[deltas>0]
        return float(ahead.min()) if len(ahead) else 30.
    def observation(self):
        return np.array([self.lap/52,min(self.age/52,1),self.compound/2,*[float(i in self.used) for i in range(3)],float(self.safety_car()),min(self.gap_ahead()/30,1),min(self.gap_ahead(self.total+self.pit_loss())/30,1),min(self.age/[20,32,40][self.compound],1)],dtype=np.float32)
    def pace(self,compound,age,lap):
        beta=np.array(self.calibration['coefficients']);beta[3:6]*=self.factor
        # Explicit sensitivity assumption beyond nominal tyre-age range, not fitted cliff physics.
        beyond=max(0,age-[20,32,40][compound])
        return float(features(COMPOUNDS[compound],age,lap)@beta)+.035*beyond*beyond
    def step(self,action):
        if self.done:raise RuntimeError('Reset after termination')
        if not self.action_space.contains(action):raise ValueError('Invalid action')
        previous_total=self.total
        requested=int(action);action=0 if self.lap==0 else int(action);sc=self.safety_car();loss=self.pit_loss();was_legal=len(self.used)>=2
        gap=self.gap_ahead(self.total+(loss if action else 0))
        traffic=0. if sc else max(0.,1.5-gap)*.8
        if action:self.compound=action-1;self.age=0;self.used.add(self.compound)
        self.lap+=1;self.age+=1
        neutral=self.pace(1,1,self.lap)
        own_pace=125. if sc else self.pace(self.compound,self.age,self.lap)
        time=own_pace+traffic+(loss if action else 0);self.total+=time
        for i in range(12):
            pit=self.lap==self.rival_pits[i]
            if pit:self.rival_compounds[i]=2;self.rival_ages[i]=0
            self.rival_ages[i]+=1
            self.rivals[i]+=(125. if sc else self.pace(self.rival_compounds[i],self.rival_ages[i],self.lap)+self.rival_offsets[i])+(loss if pit else 0)
        # Approximate queue compression, no passing physics or lapped-car handling.
        if sc:
            order=np.argsort(np.r_[self.total,self.rivals]);times=np.r_[self.total,self.rivals];leader=float(times[order[0]])
            for rank,index in enumerate(order):times[index]=leader+rank*1.2
            self.total=float(times[0]);self.rivals=times[1:]
        self.done=self.lap==52
        elapsed_delta=self.total-previous_total
        reward=(125. if sc else neutral)-elapsed_delta+(50 if not was_legal and len(self.used)>=2 else 0)-(1000 if self.done and len(self.used)<2 else 0)
        return self.observation(),float(reward),self.done,False,dict(lap=self.lap,action=action,requestedAction=requested,actionName=ACTIONS[action],compound=COMPOUNDS[self.compound],age=self.age,lapTime=time,elapsedDelta=elapsed_delta,totalTime=self.total,safetyCar=sc,pitLoss=loss if action else 0,availablePitLoss=loss,gapAhead=gap,trafficPenalty=traffic,legal=len(self.used)>=2,position=int(np.sum(self.rivals<self.total))+1)

def run(calibration,policy,scenario,seed):
    env=TrafficPitEnv(calibration,scenario=scenario);obs,_=env.reset(seed=seed);rows=[]
    while not env.done:
        obs,_,_,_,info=env.step(int(policy(obs,env)));rows.append(info)
    return dict(totalTime=env.total,legal=len(env.used)>=2,pits=[r['lap'] for r in rows if r['action']],laps=rows,position=rows[-1]['position'])

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--timesteps',type=int,default=150000);args=parser.parse_args()
    cal=json.loads((ROOT/'twin-calibration.json').read_text());env=TrafficPitEnv(cal,randomize=True);check_env(env)
    model=PPO('MlpPolicy',env,seed=42,gamma=1.,n_steps=1024,batch_size=64,n_epochs=5,ent_coef=.025,policy_kwargs=dict(net_arch=[64,64]),device='cpu',verbose=0)
    model.learn(total_timesteps=args.timesteps);path=Path('data/models/ppo_traffic_pilot.zip');model.save(path)
    cases=[]
    for scenario in ['green','sc35']:
        ppo=run(cal,lambda obs,e:model.predict(obs,deterministic=True)[0],scenario,42)
        fixed=run(cal,lambda obs,e:3 if e.lap==25 else 0,scenario,42)
        reactive=run(cal,lambda obs,e:3 if len(e.used)<2 and (e.safety_car() and e.age>=15 or e.age>=30) else 0,scenario,42)
        cases.append(dict(scenario=scenario,ppo=ppo,fixed=fixed,reactive=reactive,deltaVsFixed=ppo['totalTime']-fixed['totalTime']))
    # Independent scenario seeds, not independent real races.
    samples=[run(cal,lambda obs,e:model.predict(obs,deterministic=True)[0],'random',s) for s in range(100,120)]
    result=dict(model=path.stem,modelSha256=hashlib.sha256(path.read_bytes()).hexdigest(),timesteps=model.num_timesteps,seed=42,features=['Race progress','Tyre age','Compound','Soft used','Medium used','Hard used','Current safety car','Gap ahead','Estimated pit rejoin gap','Tyre age range proximity'],cases=cases,scenarioEvaluation=dict(count=20,legalRate=sum(r['legal'] for r in samples)/20,meanTime=float(np.mean([r['totalTime'] for r in samples])),stdTime=float(np.std([r['totalTime'] for r in samples]))),assumptions='Synthetic 12-car field; scripted rival stops; 1.5 s traffic threshold; 0.8 s/s traffic penalty; SC pace 125 s/lap; SC pit loss 55% of green loss; queue compression to 1.2 s; nominal age ranges 20/32/40 laps, quadratic extrapolation 0.035 s/lap². No future SC onset or rival pit schedule is in observations.',limitations='Sensitivity pilot only; these dynamics are not calibrated race physics. Same-race base pace calibration; no wet tyres, inventory, lapped cars, passing or responsive rivals. Times are queue-adjusted elapsed times; compare only within identical seeded scenarios. Previous SHAP export explains the earlier six-input policy, not this model.')
    (ROOT/'traffic-strategy.json').write_text(json.dumps(result,allow_nan=False))
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))
    for case in cases:print(case['scenario'],case['ppo']['pits'],case['ppo']['legal'],case['deltaVsFixed'])
if __name__=='__main__':main()

"""Kernel SHAP on PPO action probabilities, using reachable simulated backgrounds."""
import hashlib
import json
from pathlib import Path
import numpy as np
import shap
import torch
from stable_baselines3 import PPO
from src.agent.calibration_pilot import CalibratedPitEnv,ACTIONS,ROOT
FEATURES=['Race progress','Tyre age','Current compound','Soft already used','Medium already used','Hard already used']
MODEL=Path('data/models/ppo_silverstone_pilot.zip')

def policy_probabilities(model,states):
    tensor=torch.as_tensor(np.asarray(states),dtype=torch.float32,device=model.device)
    with torch.no_grad():return model.policy.get_distribution(tensor).distribution.probs.cpu().numpy().astype(float)

def background_states(calibration):
    rng=np.random.default_rng(42);env=CalibratedPitEnv(calibration);states=[]
    for episode in range(20):
        obs,_=env.reset(seed=episode)
        while not env.done:
            states.append(obs.copy())
            # Mostly stay out, interspersed with compound changes.
            action=int(rng.integers(1,4)) if rng.random()<.07 else 0
            obs,*_=env.step(action)
    return np.asarray(states)[rng.choice(len(states),64,replace=False)]

def main():
    np.random.seed(42)
    calibration=json.loads((ROOT/'twin-calibration.json').read_text());pilot=json.loads((ROOT/'strategy-pilot.json').read_text())
    model=PPO.load(MODEL,device='cpu');background=background_states(calibration)
    env=CalibratedPitEnv(calibration);obs,_=env.reset(seed=42);states=[];decisions=[]
    while not env.done:
        states.append(obs.copy());requested=int(model.predict(obs,deterministic=True)[0]);obs,*_,info=env.step(requested);decisions.append(info)
    if [d['action'] for d in decisions]!=[d['action'] for d in pilot['ppo']['laps']]:raise ValueError('Saved model and pilot rollout differ; rerun calibration pilot')
    probability=lambda x:policy_probabilities(model,x)
    explainer=shap.KernelExplainer(probability,background,feature_names=FEATURES,link='identity')
    values=np.asarray(explainer.shap_values(np.asarray(states),nsamples=64,l1_reg=0,silent=True))
    outputs=probability(states);bases=np.asarray(explainer.expected_value)
    residuals=np.abs(bases+values.sum(axis=1)-outputs)
    if residuals.max()>1e-5:raise ValueError(f'Additivity failed: {residuals.max()}')
    rows=[]
    for i,d in enumerate(decisions):
        chosen=int(np.argmax(outputs[i]));rival=int(np.argsort(outputs[i])[-2]);contributions=values[i,:,chosen]-values[i,:,rival]
        ranked=sorted(zip(FEATURES,contributions),key=lambda x:abs(x[1]),reverse=True)
        narrative='; '.join(f'{name} {"supports" if v>0 else "opposes"} {ACTIONS[chosen].lower()} versus {ACTIONS[rival].lower()} ({v*100:+.2f} percentage points)' for name,v in ranked[:3])
        rows.append(dict(lap=d['lap'],requestedAction=chosen,executedAction=d['action'],actionName=ACTIONS[chosen],executedActionName=ACTIONS[d['action']],comparisonAction=rival,comparisonName=ACTIONS[rival],state=states[i].astype(float).tolist(),probabilities=outputs[i].tolist(),baseValues=bases.tolist(),shap=values[i].tolist(),margin=float(outputs[i,chosen]-outputs[i,rival]),marginBase=float(bases[chosen]-bases[rival]),marginContributions=contributions.tolist(),additivityError=float(residuals[i].max()),narrative=narrative,override=d['action']!=chosen))
    fingerprint=hashlib.sha256(MODEL.read_bytes()).hexdigest()
    payload=dict(model=MODEL.stem,modelSha256=fingerprint,method='shap.KernelExplainer',shapVersion=shap.__version__,output='PPO categorical action probabilities; contributions explain chosen versus runner-up probability margin',featureNames=FEATURES,background=dict(source='64 reachable states from 20 randomly controlled green-only pilot episodes',seed=42,count=64,states=background.astype(float).tolist()),maxAdditivityError=float(residuals.max()),limitations='Interventional masking can combine features into unreachable states. Attributions depend on background; they are not causal effects or calibrated confidence. This policy receives no fuel, rival gap, safety-car or temperature inputs. Opening-lap simulator overrides are labelled separately.',decisions=rows)
    (ROOT/'ppo-explanations.json').write_text(json.dumps(payload,allow_nan=False))
    pilot['modelSha256']=fingerprint;(ROOT/'strategy-pilot.json').write_text(json.dumps(pilot,allow_nan=False))
    print(f'Explained {len(rows)} decisions; max reconstruction error {residuals.max():.2e}; model SHA256 {fingerprint}')
if __name__=='__main__':main()

"""Read-only audit of the original seven-feature checkpoint and training history."""
from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from engine.f1_env import F1Env
from engine.train_rl import config_for, load_model
from src.research.data import ROOT, write_json
from src.research.planning import planned_schedule


def reference_action(env, method, rng, threshold=20):
    twin = env.twin
    mask = env.action_masks()
    legal = np.flatnonzero(mask)
    if method == 'random':
        return int(rng.choice(legal))
    if mask[0] and twin.age < threshold:
        return 0
    choices = [a for a in legal if a and a-1 != twin.compound]
    if not choices:
        return 0 if mask[0] else int(legal[0])
    return min(choices,key=lambda a:sum(twin.pace(a-1,k,twin.lap+k)
               for k in range(1,min(10,twin.config.laps-twin.lap)+1)))


def plot_curve(history, target, window=100, key='return_raw', title='Training return'):
    values = np.array([r[key] for r in history])
    fig,ax=plt.subplots(figsize=(11,4.5))
    ax.plot(np.arange(1,len(values)+1),values,alpha=.2,lw=.6,label='Episode')
    if len(values)>=window:
        ax.plot(np.arange(window,len(values)+1),np.convolve(values,np.ones(window)/window,'valid'),
                label=f'{window}-episode moving average',lw=1.8)
    ax.set(xlabel='Training episode',ylabel=key,title=title)
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(target,dpi=160); plt.close(fig)


def main():
    torch.set_num_threads(1)
    directory=ROOT/'models'
    output=ROOT/'output/rl-diagnosis/step1'
    output.mkdir(parents=True,exist_ok=False)
    predictor,metadata=load_model(directory/'f1_dqn_model.pth')
    models=json.loads((directory/'calibration.json').read_text())['models']
    history=json.loads((directory/'training_history.json').read_text())
    plot_curve(history,output/'original-training-reward.png')
    width=250
    first=float(np.mean([r['return_raw'] for r in history[-2*width:-width]]))
    last=float(np.mean([r['return_raw'] for r in history[-width:]]))
    seeds=list(range(5201500,5201550))
    results=[]; traces=[]
    for model in models:
        schedule=planned_schedule(model,config_for(model))['schedule']
        methods={}
        for method in ('dqn','planner','random','rule'):
            rows=[]
            for seed in seeds:
                env=F1Env(model,config_for(model)); obs,_=env.reset(seed=seed)
                rng=np.random.default_rng(seed+700000000)
                pits=[]; sensitivity=[]
                while not env.twin.done:
                    mask=env.action_masks()
                    if method=='dqn':
                        q=predictor(obs[None])[0]
                        action=int(np.argmax(np.where(mask,q,-np.inf)))
                        # Local model sensitivity only; this is not a causal test.
                        alternatives=[]
                        for wear in (0.,.5,1.):
                            changed=obs.copy(); changed[2]=wear
                            alternatives.append(int(np.argmax(np.where(mask,predictor(changed[None])[0],-np.inf))))
                        sensitivity.append(len(set(alternatives))>1)
                        traces.append(dict(circuit=model['circuit'],seed=seed,lap=env.twin.lap+1,
                                           age=env.twin.age,compound=env.twin.compound,position=env.twin.position,
                                           action=action,q_values=q.tolist(),state=obs.tolist(),mask=mask.tolist(),
                                           wear_sensitivity=len(set(alternatives))>1))
                    elif method=='planner':
                        action=schedule.get(env.twin.lap+1,0)
                    else:
                        action=reference_action(env,method,rng)
                    if action:
                        pits.append(env.twin.lap+1)
                    obs,_,_,_,info=env.step(action)
                rows.append(dict(seed=seed,position=env.twin.position,legal=not env.twin.invalid,
                                 pit_laps=pits,wear_sensitivity_rate=float(np.mean(sensitivity)) if sensitivity else None))
            methods[method]=dict(mean_position=float(np.mean([r['position'] for r in rows])),
                 scenario_std=float(np.std([r['position'] for r in rows],ddof=1)),
                 pit_count_distribution=dict(Counter(len(r['pit_laps']) for r in rows)),
                 pit_lap_distribution=dict(sorted(Counter(l for r in rows for l in r['pit_laps']).items())),
                 rows=rows)
        results.append(dict(circuit=model['circuit'],methods=methods))
    write_json(output/'original-diagnostics.json',dict(epsilon=0.,seeds=seeds,rule_age_threshold=20,
               scenario_config='identical model/config/seed per circuit and method; method RNG separate from simulator',
               previous_250_return=first,last_250_return=last,delta=last-first,
               reward_note='Training returns include exploration and changing initial compounds; not validation convergence',
               results=results))
    write_json(output/'original-lap-traces.json',traces)
    with (output/'original-lap-traces.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(traces[0])); writer.writeheader(); writer.writerows(traces)
    print(json.dumps(dict(previous_250_return=first,last_250_return=last,delta=last-first,
                         results=[dict(circuit=r['circuit'],means={k:v['mean_position'] for k,v in r['methods'].items()},
                                       pit_counts=r['methods']['dqn']['pit_count_distribution'],
                                       pit_laps=r['methods']['dqn']['pit_lap_distribution'],
                                       wear_sensitivity=float(np.mean([t['wear_sensitivity'] for t in traces if t['circuit']==r['circuit']])))
                                  for r in results])),flush=True)


if __name__=='__main__':
    main()

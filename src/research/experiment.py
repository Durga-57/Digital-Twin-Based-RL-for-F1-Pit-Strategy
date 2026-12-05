"""Train, run paired benchmarks and export a dashboard report.

python -m src.research.experiment --episodes 1000 --seeds 11 22 33 44 55
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import itertools
import json
import platform
import time

import numpy as np
import torch

from .agent import AgentConfig, Learner
from .data import DATA, ROOT, COMPOUNDS, fingerprint, write_json
from .env import OpenRaceEnv, EnvConfig, FEATURES


def fixed_schedule(model, config):
    """Best one-stop schedule on calibration pace only; frozen before evaluation."""
    env = OpenRaceEnv(model, replace(config, stochastic=False, shaping=False))
    initial = config.starting_compound
    best = (float('inf'), {})
    for pit in range(2, config.laps+1):
        for compound in range(3):
            if compound == initial:
                continue
            cost = sum(env.pace(initial, config.starting_age+l, l) for l in range(1,pit))
            cost += model['pitLoss']+sum(env.pace(compound,l-pit+1,l) for l in range(pit,config.laps+1))
            if cost < best[0]:
                best = cost, {pit:compound+1}
    return best[1]


def greedy(env):
    if env.lap == 0:
        return 0
    left = env.config.laps-env.lap
    if left == 1 and len(env.used)<2:
        choices = [a for a in range(1,4) if env.action_mask()[a] and a-1 not in env.used]
        return min(choices, key=lambda a:env.pace(a-1,1,env.lap+1)) if choices else 0
    horizon = min(left, 8)
    costs = [sum(env.pace(env.compound,env.age+k,env.lap+k) for k in range(1,horizon+1))]
    costs += [env.model['pitLoss']+sum(env.pace(c,k,env.lap+k) for k in range(1,horizon+1)) for c in range(3)]
    return int(np.argmin(np.where(env.action_mask(), costs, np.inf)))


def historical_schedule(race, driver):
    rows = sorted([r for r in race['rows'] if r['driver']==driver], key=lambda r:r['lap'])
    if not rows or rows[0]['compound'] not in COMPOUNDS or rows[0]['lap'] != 1:
        raise ValueError(f'Missing dry starting tyre: {race["id"]}/{driver}')
    schedule = {}
    for previous, current in zip(rows,rows[1:]):
        if current['stint'] != previous['stint'] and current['compound'] in COMPOUNDS:
            schedule[current['lap']] = COMPOUNDS.index(current['compound'])+1
    return COMPOUNDS.index(rows[0]['compound']), max(0,int(rows[0]['age'] or 1)-1), schedule


def rollout(env, seed, agent=None, policy=None, epsilon=0., store=False):
    obs, info = env.reset(seed=seed)
    episode = dict(obs=[obs.copy()], masks=[info['action_mask'].copy()], actions=[], rewards=[], dones=[])
    hidden, rows, base_return = None, [], 0.
    while not env.done:
        q = None
        if agent is not None:
            action, hidden, q = agent.action(obs, env.action_mask(), hidden, epsilon)
        else:
            action = int(policy(env))
        before = obs.copy()
        obs, reward, done, _, info = env.step(action)
        base_return += info['baseReward']
        episode['actions'].append(action)
        episode['rewards'].append(reward)
        episode['dones'].append(done)
        episode['obs'].append(obs.copy())
        episode['masks'].append(info['action_mask'].copy())
        if store:
            rows.append({k:v for k,v in info.items() if k!='action_mask'} | dict(state=before.tolist(), qValues=None if q is None else q.tolist()))
    result = dict(seed=int(seed), totalTime=info['totalTime'], position=info['position'],
                  penalizedPosition=info['position'] if info['legal'] else 21,
                  legal=info['legal'], pitStops=info['pitStops'], baseReturn=base_return)
    if store:
        result['laps'] = rows
    return result, episode


def paired_inference(agent_runs, baseline_runs, seed=7):
    """Training seeds are independent clusters; scenarios are paired within them."""
    a, b = np.asarray(agent_runs,float), np.asarray(baseline_runs,float)
    if a.shape != b.shape or a.ndim != 2:
        raise ValueError('Expected matched training-seed x scenario arrays')
    differences = a-b
    clusters = differences.mean(1)
    if len(clusters)<2:
        return dict(meanDelta=float(clusters.mean()), ci95=None, pValue=None, trainingSeeds=len(clusters))
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(2000):
        selected = rng.integers(0,len(clusters),len(clusters))
        # Evaluation scenarios are shared across training seeds: resample the
        # scenario columns jointly, preserving that crossed dependence.
        columns=rng.integers(0,a.shape[1],a.shape[1])
        boot.append(float(differences[np.ix_(selected,columns)].mean()))
    if len(clusters)<=16:
        signs = np.array(list(itertools.product([-1,1],repeat=len(clusters))))
        p = float(np.mean(np.abs((signs*clusters).mean(1)) >= abs(clusters.mean())-1e-12))
    else:
        signs = rng.choice([-1,1],(10000,len(clusters)))
        p = float((1+np.sum(np.abs((signs*clusters).mean(1)) >= abs(clusters.mean())))/10001)
    return dict(meanDelta=float(clusters.mean()), ci95=np.quantile(boot,[.025,.975]).tolist(),
                pValue=p, trainingSeeds=len(clusters), scenariosPerSeed=a.shape[1],
                method='Paired crossed bootstrap over training seeds and shared scenarios; two-sided sign-flip test of seed means')


def holm(comparisons):
    valid = sorted([c for c in comparisons if c.get('pValue') is not None],key=lambda c:c['pValue'])
    running = 0.
    for i,c in enumerate(valid):
        running = max(running,min(1.,c['pValue']*(len(valid)-i)))
        c['holmPValue'] = running


def train(manifest, circuits, episodes, seed, shaped, output, hidden=64, n_step=1, updates_per_episode=1, progress=None):
    config = AgentConfig(features=len(FEATURES), hidden=hidden, n_step=n_step)
    agent = Learner(config,seed)
    curve, steps = [], 0
    started = time.perf_counter()
    for i in range(episodes):
        circuit = circuits[i % len(circuits)]
        model = manifest['models'][circuit]
        env_config = EnvConfig(laps=model['totalLaps'], gamma=config.gamma, shaping=shaped,
                               starting_compound=(i//len(circuits))%3)
        env = OpenRaceEnv(model,env_config)
        epsilon = max(.05,1.-i/max(1,episodes*.8))
        _, episode = rollout(env,seed*100000+i,agent=agent,epsilon=epsilon)
        steps += len(episode['actions'])
        agent.replay.add(episode)
        loss = None
        for _ in range(updates_per_episode):
            loss = agent.update(beta=.4+.6*i/max(1,episodes-1))
        if progress:
            progress(seed=seed, shaping=shaped, episode=i+1, episodes=episodes,
                     environmentSteps=steps, gradientUpdates=agent.updates, loss=loss)
        if (i+1)%max(1,episodes//10)==0 or i+1==episodes:
            scores = []
            for name in circuits:
                m = manifest['models'][name]
                for validation_seed in (10001,10002,10003):
                    result,_ = rollout(OpenRaceEnv(m,EnvConfig(laps=m['totalLaps'],shaping=False)),validation_seed,agent=agent)
                    scores.append(result['penalizedPosition'])
            curve.append(dict(episode=i+1, environmentSteps=steps, meanValidationPosition=float(np.mean(scores)), loss=loss))
            print(f'seed={seed} shaped={shaped} episode={i+1}/{episodes} validation={np.mean(scores):.2f}',flush=True)
    metadata = dict(seed=seed, shaping=shaped, episodes=episodes, environmentSteps=steps,
                    episodesPerCircuit={c:sum(j%len(circuits)==k for j in range(episodes)) for k,c in enumerate(circuits)},
                    trainingCircuits=circuits, calibrationHash=fingerprint(manifest), featureNames=FEATURES,
                    seconds=time.perf_counter()-started, agent='D3RQN-PER',
                    replay='Full episodes, exact recurrent context, episode-level prioritized replay',
                    driver='HAM', startingPosition=6, startingInventory=[2,2,2],
                    envConfig=asdict(env_config),
                    sourceHashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'src/research').glob('*.py')},
                    config=asdict(config), updatesPerEpisode=updates_per_episode,
                    gradientUpdates=agent.updates,
                    torchVersion=str(torch.__version__), pythonVersion=platform.python_version())
    path = output/f'{"shaped" if shaped else "unshaped"}-{seed}.pt'
    agent.save(path, metadata)
    write_json(path.with_suffix('.json'),metadata|dict(curve=curve))
    return agent, metadata, curve, str(path)


def run(args):
    if args.episodes<1 or args.eval_seeds<2 or len(set(args.seeds))!=len(args.seeds):
        raise ValueError('Use positive episodes, >=2 evaluation scenarios and unique training seeds')
    if getattr(args,'n_step',1)<1 or getattr(args,'updates_per_episode',1)<1:
        raise ValueError('Return horizon and update count must be positive')
    torch.set_num_threads(1)
    manifest = getattr(args, 'manifest', None) or json.loads((DATA/'calibration.json').read_text())
    circuits = args.train_circuits or list(manifest['models'])
    if not set(circuits)<=set(manifest['models']):
        raise ValueError('Unknown training circuit')
    output = getattr(args, 'output', None) or DATA/'runs'/args.run_name
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'{output} already contains a run; choose a new --run-name')
    output.mkdir(parents=True,exist_ok=True)
    models, training = {}, []
    for shaped in (False,True):
        for seed in args.seeds:
            agent, metadata, curve, path = train(manifest,circuits,args.episodes,seed,shaped,output,args.hidden,
                                                getattr(args,'n_step',1),getattr(args,'updates_per_episode',1),
                                                getattr(args,'progress',None))
            models[shaped,seed] = agent
            training.append(metadata|dict(curve=curve,checkpoint=path,
                             sha256=hashlib.sha256(open(path,'rb').read()).hexdigest()))
    if getattr(args, 'stage', None):
        args.stage('evaluating', 'Paired strategy benchmarks on separate simulation seeds')
    benchmark, comparisons, decisions = [], [], []
    raw = []
    for circuit,model in manifest['models'].items():
        race = json.loads((DATA/'races'/f'2023-{circuit}.json').read_text())
        start, age, history = historical_schedule(race,'HAM')
        config = EnvConfig(laps=race['totalLaps'],starting_compound=start,starting_age=age,shaping=False)
        fixed = fixed_schedule(model,config)
        methods = {'fixed':lambda e:fixed.get(e.lap+1,0), 'greedy':greedy,
                   'historical_schedule':lambda e:history.get(e.lap+1,0)}
        results = {name:[] for name in ['shaped','unshaped',*methods]}
        for training_seed in args.seeds:
            per_seed = {name:[] for name in results}
            for scenario in range(50000,50000+args.eval_seeds):
                for name in results:
                    agent = models[name=='shaped',training_seed] if name in ('shaped','unshaped') else None
                    record = scenario==50000 and training_seed==args.seeds[0] and name=='shaped'
                    result,_ = rollout(OpenRaceEnv(model,config),scenario,agent=agent,
                                       policy=methods.get(name),store=record)
                    per_seed[name].append(result['penalizedPosition'])
                    raw.append(result|dict(circuit=circuit,method=name,trainingSeed=training_seed))
                    if record:
                        decisions.append(dict(circuit=circuit,driver='HAM',trainingSeed=training_seed,**result))
            for name,values in per_seed.items():
                results[name].append(values)
        for name,values in results.items():
            records = [r for r in raw if r['circuit']==circuit and r['method']==name]
            descriptive = values if name in ('shaped','unshaped') else values[:1]
            benchmark.append(dict(circuit=circuit,method=name,mean=float(np.mean(values)),
                                  std=float(np.std(descriptive,ddof=1)),legalRate=float(np.mean([r['legal'] for r in records])),
                                  seenCircuit=circuit in circuits, trainingSeeds=len(args.seeds) if name in ('shaped','unshaped') else 0,
                                  scenarios=args.eval_seeds, independentRollouts=int(np.size(descriptive))))
        for baseline in ('fixed','greedy','historical_schedule','unshaped'):
            comparisons.append(dict(circuit=circuit,baseline=baseline,
                                    **paired_inference(results['shaped'],results[baseline])))
    holm(comparisons)
    report = dict(schemaVersion=1,runId=args.run_name, status='Initial experiment; success criteria not established',
                  featureNames=FEATURES,calibration=manifest,training=training,benchmark=benchmark,
                  comparisons=comparisons,decisions=decisions,
                  limitations=['Finishing positions use an assumed field model, not validated race dynamics.',
                               'Historical strategy is its recorded tyre schedule replayed in the same twin, not observed race time.',
                               'Ranks from this simulator cannot establish superiority over proprietary RSRL.',
                               'Invalid dry-race strategies score P21; legal rate is reported separately.',
                               'All circuits have pace calibration. Unseen means unseen by RL training, not unseen by the twin.',
                               'Short runs are pipeline checks; confidence intervals and p-values are exploratory.'])
    write_json(output/'raw-evaluation.json',raw)
    write_json(output/'report.json',report)
    if not getattr(args,'no_export',False):
        write_json(ROOT/'src/dashboard/public/data/research-report.json',report)
    plot_curves(training,output/'convergence.png')
    return report


def plot_curves(training,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(9,4.5),layout='constrained')
    for shaped,color in ((False,'#a176d2'),(True,'#168b80')):
        runs = [t['curve'] for t in training if t['shaping']==shaped]
        ys = np.array([[r['meanValidationPosition'] for r in run] for run in runs])
        xs = [r['environmentSteps'] for r in runs[0]]
        ax.plot(xs,ys.mean(0),label='Shaped' if shaped else 'Unshaped',color=color)
        if len(runs)>1:
            ax.fill_between(xs,ys.mean(0)-ys.std(0,ddof=1),ys.mean(0)+ys.std(0,ddof=1),alpha=.15,color=color)
    ax.set(xlabel='Training environment steps',ylabel='Validation position (invalid = 21)',
           title='Matched-budget ablation — mean ± SD across training seeds')
    ax.legend();ax.grid(alpha=.2)
    fig.savefig(path,dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--episodes',type=int,default=1000)
    p.add_argument('--seeds',type=int,nargs='+',default=[11,22,33,44,55])
    p.add_argument('--eval-seeds',type=int,default=50)
    p.add_argument('--train-circuits',nargs='+')
    p.add_argument('--hidden',type=int,default=64)
    p.add_argument('--n-step',type=int,default=1)
    p.add_argument('--updates-per-episode',type=int,default=1)
    p.add_argument('--no-export',action='store_true',help='Keep exploratory runs separate from published dashboard artifacts')
    p.add_argument('--run-name',default='research-v1')
    result = run(p.parse_args())
    print(json.dumps(result['benchmark'],indent=2))

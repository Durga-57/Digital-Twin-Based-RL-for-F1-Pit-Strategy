"""Train/evaluate a masked Double DQN on historical-data-calibrated simulations.

python -m engine.train_rl --episodes 1500 --seed 42
"""
from __future__ import annotations
import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import time
import importlib.metadata

import numpy as np
import torch
from torch import nn

from engine.f1_env import F1Env, FEATURE_NAMES, NORMALIZATION, POSITION_REWARDS
from engine.calibration import calibrate_training_races
from src.research.data import ROOT, DATA, CIRCUITS, fetch, fingerprint, write_json
from src.research.env import EnvConfig
from src.research.experiment import fixed_schedule, greedy
from src.research.planning import planned_schedule


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(7,128), nn.ReLU(),
                                    nn.Linear(128,128), nn.ReLU(), nn.Linear(128,4))

    def forward(self, x):
        return self.layers(x)


class QPredictor:
    """Pickleable CPU callable used by SHAP and inference clients."""
    def __init__(self, model):
        self.model = model.cpu().eval()

    def __call__(self, states):
        states = np.asarray(states, dtype=np.float32)
        if states.ndim != 2 or states.shape[1] != 7 or not np.isfinite(states).all():
            raise ValueError('Expected finite [batch, 7] normalized states')
        with torch.no_grad():
            return self.model(torch.from_numpy(states)).numpy()


def load_model(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved['architecture'].startswith('DoubleDQN-v2-'):
        from engine.robust_rl import load_checkpoint
        return load_checkpoint(path)
    if saved['feature_names'] != FEATURE_NAMES or saved['architecture'] != 'DoubleDQN-7x128x128x4':
        raise ValueError('Unsupported checkpoint schema')
    model = QNetwork()
    model.load_state_dict(saved['weights'])
    return QPredictor(model), saved


def prepare(years, fetch_missing=False):
    if not years or len(set(years))!=len(years):
        raise ValueError('Provide nonempty unique training years')
    models, sources = [], []
    races_by_circuit = {c:[] for c in CIRCUITS}
    for year in years:
        for circuit in CIRCUITS:
            path = DATA/'races'/f'{year}-{circuit}.json'
            if not path.exists():
                if not fetch_missing:
                    raise FileNotFoundError(f'{path}; pass --fetch-missing')
                fetch(year, circuit)
            race = json.loads(path.read_text(encoding='utf8'))
            if (race['id'],race['year'],race['circuit']) != (f'{year}-{circuit}',year,circuit):
                raise ValueError(f'Race identity mismatch: {path}')
            if (race.get('sourceEventName') not in (None,CIRCUITS[circuit])
                    or race.get('source') != 'FastF1'):
                raise ValueError(f'Unverified historical source: {path}')
            races_by_circuit[circuit].append(race)
            sources.append(dict(race_id=race['id'], sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                rows=len(race['rows']), source_version=race.get('sourceVersion'),
                                event_identity='exact source name' if race.get('sourceEventName')
                                else 'legacy normalized ID/year/circuit; event name absent'))
    models = [calibrate_training_races(races_by_circuit[c]) for c in CIRCUITS]
    return models, sources


def config_for(model, compound=1):
    return EnvConfig(laps=model['totalLaps'], starting_compound=compound,
                     starting_position=7, shaping=False, safety_car_probability=0.)


def episode(model, predictor, seed, method='agent'):
    config = config_for(model)
    env = F1Env(model, config)
    obs, _ = env.reset(seed=seed)
    schedule = None
    if method == 'fixed':
        schedule = fixed_schedule(model,config)
    if method == 'planner':
        schedule = planned_schedule(model,config)['schedule']
    reward_sum, actions, masks_changed = 0., [], 0
    while not env.twin.done:
        mask = env.action_masks()
        if schedule is not None:
            action = schedule.get(env.twin.lap+1,0)
        elif method == 'greedy':
            action = greedy(env.twin)
        else:
            q = predictor(obs[None])[0]
            action = int(np.argmax(np.where(mask,q,-np.inf)))
            masks_changed += int(action != np.argmax(q))
        obs, reward, _, _, info = env.step(action)
        reward_sum += reward
        actions.append(action)
    return dict(seed=seed, position=env.twin.position, total_time=info['totalTime'],
                legal=not env.twin.invalid, return_raw=reward_sum, pit_laps=[i+1 for i,a in enumerate(actions) if a],
                final_lap_only_stop=bool(sum(a>0 for a in actions)==1 and actions[-1]>0),
                mask_changed_choices=masks_changed)


def evaluate(models, predictor, seeds):
    results = []
    for model in models:
        methods = {}
        for method in ('agent','fixed','greedy','planner'):
            rows = [episode(model,predictor,seed,method) for seed in seeds]
            methods[method] = dict(rows=rows, mean_position=float(np.mean([r['position'] for r in rows])),
                                   legal_rate=float(np.mean([r['legal'] for r in rows])),
                                   final_lap_only_stop_rate=float(np.mean([r['final_lap_only_stop'] for r in rows])))
        paired = {}
        for method in ('fixed','greedy','planner'):
            differences = [a['position']-b['position'] for a,b in
                           zip(methods['agent']['rows'],methods[method]['rows'])]
            paired[method] = dict(agent_minus_control_positions=differences,
                                 mean_delta=float(np.mean(differences)),
                                 meaning='Negative favors agent; scenarios are not independent training seeds')
        results.append(dict(calibration_race=model['trainRaceId'],methods=methods,paired=paired))
    return dict(scope='New simulator scenarios on training-calibrated races; not a held-out real-race test',
                independent_training_seeds=1, results=results)


def train(args):
    if args.episodes < 1 or args.eval_scenarios < 1:
        raise ValueError('Episodes and evaluation scenarios must be positive')
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f'Refusing to overwrite nonempty output: {output}')
    source_names = ('engine/train_rl.py','engine/f1_env.py','engine/calibration.py',
                    'src/research/env.py','src/research/data.py')
    source_hashes = {}
    for name in source_names:
        content = (ROOT/name).read_bytes()
        snapshot = output/'source'/name
        snapshot.parent.mkdir(parents=True,exist_ok=True)
        snapshot.write_bytes(content)
        source_hashes[name] = hashlib.sha256(content).hexdigest()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    random.seed(args.seed)
    models, sources = prepare(args.years,args.fetch_missing)
    write_json(output/'calibration.json',dict(models=models,sources=sources))
    online, target = QNetwork(), QNetwork()
    target.load_state_dict(online.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(online.parameters(),lr=3e-4)
    replay = deque(maxlen=100000)
    background = []
    curves, steps, updates = [], 0, 0
    started = time.perf_counter()
    # gamma=1 preserves undiscounted finishing reward; scale only Bellman targets.
    reward_scale, gamma = 2500., 1.
    for ep in range(args.episodes):
        model = models[ep % len(models)]
        env = F1Env(model, config_for(model,(ep // len(models)) % 3))
        obs,_ = env.reset(seed=args.seed*100000+ep)
        epsilon = max(.05, 1.-ep/max(1,args.episodes*.8))
        total, losses, action_counts = 0., [], [0]*4
        while not env.twin.done:
            mask = env.action_masks()
            if rng.random() < epsilon:
                legal = np.flatnonzero(mask)
                weights = np.array([.92 if a==0 else .08 for a in legal])
                action = int(rng.choice(legal,p=weights/weights.sum()))
            else:
                with torch.no_grad():
                    q = online(torch.from_numpy(obs)).numpy()
                action = int(np.argmax(np.where(mask,q,-np.inf)))
            nxt,reward,done,truncated,info = env.step(action)
            replay.append((obs.copy(),action,reward/reward_scale,nxt.copy(),done,env.action_masks().copy()))
            # Reservoir sampling keeps only actual training-trajectory observations.
            if len(background)<2048:
                background.append(obs.copy())
            else:
                index = int(rng.integers(steps+1))
                if index<len(background):
                    background[index]=obs.copy()
            total += reward
            action_counts[action] += 1
            obs = nxt
            steps += 1
            if len(replay)>=512 and steps%4==0:
                batch = random.sample(replay,128)
                states,actions,rewards,next_states,dones,masks = map(np.array,zip(*batch))
                states = torch.as_tensor(states,dtype=torch.float32)
                next_states = torch.as_tensor(next_states,dtype=torch.float32)
                values = online(states).gather(1,torch.as_tensor(actions)[:,None]).squeeze(1)
                with torch.no_grad():
                    choices = online(next_states).masked_fill(~torch.as_tensor(masks),-torch.inf).argmax(1)
                    future = target(next_states).gather(1,choices[:,None]).squeeze(1)
                    y = torch.as_tensor(rewards,dtype=torch.float32)+gamma*~torch.as_tensor(dones)*future
                loss = nn.functional.smooth_l1_loss(values,y)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(online.parameters(),10.)
                optimizer.step()
                updates += 1
                losses.append(float(loss.detach()))
                if updates%250==0:
                    target.load_state_dict(online.state_dict())
        curves.append(dict(episode=ep+1,race=model['trainRaceId'],return_raw=total,
                           position=env.twin.position,epsilon=epsilon,actions=action_counts,
                           loss=float(np.mean(losses)) if losses else None))
        if (ep+1)%100==0 or ep+1==args.episodes:
            print(json.dumps(dict(episode=ep+1,steps=steps,updates=updates,
                                  elapsed_seconds=round(time.perf_counter()-started,1),last=curves[-1])),flush=True)
    metadata = dict(architecture='DoubleDQN-7x128x128x4',feature_names=FEATURE_NAMES,
                    normalization=NORMALIZATION,position_rewards=POSITION_REWARDS,
                    seed=args.seed,episodes=args.episodes,steps=steps,updates=updates,
                    reward_scale=reward_scale,gamma=gamma,years=args.years,
                    calibration_hash=fingerprint(models),source_files=sources,
                    env_config=asdict(config_for(models[0])),created_at=datetime.now(timezone.utc).isoformat(),
                    q_units='expected undiscounted reward / 2500',masking=True,
                    package_versions={p:importlib.metadata.version(p) for p in
                                      ('torch','numpy','gymnasium','fastf1','scipy')},
                    source_hashes=source_hashes,
                    limitations=['Seven features omit tyre inventory, used compounds and circuit identity.',
                                 'Wear and fuel are assumed proxies; field/traffic dynamics remain unvalidated.',
                                 'Historical data calibrate simulator dynamics; RL learns from simulated interactions.'])
    checkpoint = output/'f1_dqn_model.pth'
    torch.save(dict(weights=online.state_dict(),**metadata),checkpoint)
    predictor,saved = load_model(checkpoint)
    probe = np.array(background[:16],dtype=np.float32)
    with torch.no_grad():
        np.testing.assert_allclose(predictor(probe),online(torch.from_numpy(probe)).numpy(),atol=1e-7)
    np.save(output/'training_background.npy',np.array(background,dtype=np.float32))
    write_json(output/'training_history.json',curves)
    write_json(output/'training_metadata.json',metadata)
    eval_start = args.seed*100000+args.episodes+1000000
    metrics = evaluate(models,predictor,list(range(eval_start,eval_start+args.eval_scenarios)))
    metrics['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    write_json(output/'evaluation.json',metrics)
    print(json.dumps(dict(checkpoint=str(checkpoint),evaluation=str(output/'evaluation.json'))),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episodes',type=int,default=1500)
    parser.add_argument('--seed',type=int,default=42)
    parser.add_argument('--years',type=int,nargs='+',default=[2022,2023])
    parser.add_argument('--eval-scenarios',type=int,default=20)
    parser.add_argument('--fetch-missing',action='store_true')
    parser.add_argument('--output',default=str(ROOT/'models'))
    train(parser.parse_args())


if __name__=='__main__':
    main()

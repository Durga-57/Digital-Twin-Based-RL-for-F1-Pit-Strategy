"""Test planner demonstrations as training data for an independent D3RQN-PER policy."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from .agent import AgentConfig, Learner
from .data import DATA, ROOT, fingerprint, write_json
from .env import EnvConfig, FEATURES, OpenRaceEnv
from .experiment import fixed_schedule, historical_schedule, rollout
from .planning import planned_schedule


REFERENCE = DATA / 'verified/audit-20261016'
TRAINING_SEEDS = (11, 22, 33, 44, 55)
VALIDATION_SEEDS = range(82100, 82112)
TEST_SEEDS = range(82400, 82450)


def schedule_policy(schedule):
    return lambda env: schedule.get(env.lap + 1, 0)


def cases():
    manifest = json.loads((REFERENCE / 'calibration.json').read_text())
    result = {}
    for circuit, model in manifest['models'].items():
        race = json.loads((DATA / 'races' / f'2023-{circuit}.json').read_text())
        compound, age, recorded = historical_schedule(race, 'HAM')
        config = EnvConfig(laps=model['totalLaps'], starting_compound=compound,
                           starting_age=age, shaping=False)
        result[circuit] = (model, config, {
            'planner': planned_schedule(model, config)['schedule'],
            'fixed': fixed_schedule(model, config),
            'recorded': recorded,
        })
    return manifest, result


def episode_batch(episodes):
    observations = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(np.asarray(e['obs'][:-1])) for e in episodes], batch_first=True)
    actions = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(e['actions']) for e in episodes], batch_first=True, padding_value=-1)
    masks = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(np.asarray(e['masks'][:-1])) for e in episodes], batch_first=True, padding_value=True)
    return observations, actions, masks


def demonstration_update(agent, batch, strength):
    observations, actions, masks = batch
    q, _ = agent.online(observations)
    valid = actions >= 0
    weights = torch.where(actions[valid] == 0, 1., 12.)
    losses = cross_entropy(q[valid].masked_fill(~masks[valid], -1e9), actions[valid], reduction='none')
    loss = strength * (losses * weights).sum() / weights.sum()
    agent.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(agent.online.parameters(), 10.)
    agent.optimizer.step()


def measure(cases_by_circuit, seeds, agent=None, method=None):
    rows = {}
    for circuit, (model, config, schedules) in cases_by_circuit.items():
        env = OpenRaceEnv(model, config)
        policy = schedule_policy(schedules[method]) if method else None
        rows[circuit] = []
        for seed in seeds:
            result, _ = rollout(env, seed, agent=agent, policy=policy, store=True)
            laps = result.pop('laps')
            result['pits'] = [row['lap'] for row in laps if row['action']]
            result['forcedStop'] = result['pits'] == [config.laps]
            rows[circuit].append(result)
    return rows


def score(rows):
    return (float(mean(row['penalizedPosition'] for circuit in rows.values() for row in circuit)),
            float(mean(row['totalTime'] for circuit in rows.values() for row in circuit)))


def train_one(task):
    seed, output = task
    torch.set_num_threads(1)
    manifest, scenarios = cases()
    agent = Learner(AgentConfig(features=len(FEATURES), n_step=10), seed)
    rng = np.random.default_rng(seed)
    environments = [OpenRaceEnv(model, config) for model, config, _ in scenarios.values()]
    demonstrations = []
    for env, (_, _, schedules) in zip(environments, scenarios.values()):
        for _ in range(18):
            _, episode = rollout(env, int(rng.integers(100000, 200000)),
                                 policy=schedule_policy(schedules['planner']))
            demonstrations.append(episode)
            agent.replay.add(episode)

    def batch():
        return episode_batch([demonstrations[i] for i in rng.choice(len(demonstrations), 16, replace=False)])

    for _ in range(320):
        demonstration_update(agent, batch(), 1.)
    agent.target.load_state_dict(agent.online.state_dict())
    print(f'Seed {seed}: planner demonstration warm start complete', flush=True)

    best = (float('inf'), float('inf'))
    validation = []
    checkpoint = output / f'd3rqn-pit-credit-{seed}.pt'
    for i in range(120):
        env = environments[i % len(environments)]
        _, episode = rollout(env, int(rng.integers(200000, 300000)), agent=agent, epsilon=.15)
        agent.replay.add(episode)
        for _ in range(2):
            agent.update(beta=.4+.6*i/119)
        demonstration_update(agent, batch(), .2)
        if (i+1) % 40 == 0:
            value = score(measure(scenarios, VALIDATION_SEEDS, agent=agent))
            validation.append({'episodes': i+1, 'meanPosition': value[0], 'meanTime': value[1]})
            if value < best:
                best = value
                agent.save(checkpoint, dict(
                    agent='D3RQN-PER', experiment='planner demonstrations and online fine-tuning',
                    seed=seed, calibrationHash=fingerprint(manifest), featureNames=FEATURES,
                    episodes=i+1, gradientUpdates=agent.updates, validation=validation[-1],
                    configs={name: asdict(config) for name, (_, config, _) in scenarios.items()},
                ))
            print(f'Seed {seed}: {i+1} fine-tune episodes, validation P{value[0]:.3f}', flush=True)
    return seed, validation


def summarize(runs, circuit):
    records = [run[circuit] for run in runs]
    positions = [mean(row['penalizedPosition'] for row in series) for series in records]
    rows = [row for series in records for row in series]
    return dict(
        position=mean(positions), seedSd=stdev(positions) if len(positions) > 1 else None,
        seconds=mean(row['totalTime'] for row in rows), legalRate=mean(row['legal'] for row in rows),
        forcedStopRate=mean(row['forcedStop'] for row in rows),
        closeStopRate=mean(any(b-a <= 4 for a, b in zip(row['pits'], row['pits'][1:])) for row in rows),
    )


def evaluate(output, scenarios, validation):
    results = {
        method: [measure(scenarios, TEST_SEEDS, method=method)] for method in ('planner', 'fixed', 'recorded')
    }
    results['original'] = [
        measure(scenarios, TEST_SEEDS, agent=Learner.load(REFERENCE/'experiment'/f'shaped-{seed}.pt')[0])
        for seed in TRAINING_SEEDS[:3]
    ]
    results['candidate'] = [
        measure(scenarios, TEST_SEEDS, agent=Learner.load(output/f'd3rqn-pit-credit-{seed}.pt')[0])
        for seed in TRAINING_SEEDS
    ]
    summary = {circuit: {name: summarize(runs, circuit) for name, runs in results.items()}
               for circuit in scenarios}
    write_json(output/'evaluation.json', dict(
        validation=validation, validationSeeds=list(VALIDATION_SEEDS), testSeeds=list(TEST_SEEDS),
        trainingSeeds=list(TRAINING_SEEDS), originalSeeds=list(TRAINING_SEEDS[:3]),
        summary=summary, results=results,
    ))
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'output/pit-credit')
    parser.add_argument('--workers', type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    _, scenarios = cases()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        validation = dict(pool.map(train_one, [(seed, args.output) for seed in TRAINING_SEEDS]))
    evaluate(args.output, scenarios, validation)


if __name__ == '__main__':
    main()

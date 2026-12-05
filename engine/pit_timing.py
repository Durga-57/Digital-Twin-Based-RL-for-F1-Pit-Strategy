"""Fit a timing layer over the existing DQN and evaluate it on new scenarios."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from engine.research_env import ResearchF1Env
from engine.robust_rl import load_checkpoint, masked_argmax, rollout
from engine.train_rl import config_for
from src.research.data import ROOT, fingerprint, write_json
from src.research.planning import planned_schedule


PREVIOUS = ROOT / 'output/rl-diagnosis'
DEFAULT_OUTPUT = ROOT / 'output/pit-timing'
TRAINING_SEEDS = (11, 22, 33, 44, 55)
TARGET_CIRCUITS = ('Bahrain', 'Monza')


def timing_action(windows, predictor, env, observation, mask):
    """Apply a learned window using the current lap and completed stops."""
    stop = env.twin.pits
    if stop >= len(windows):
        return 0
    first, last, action = windows[stop]
    lap = env.twin.lap + 1
    if lap < first:
        return 0
    if not mask[action]:
        raise ValueError('Timing policy does not match the current tyre inventory')
    if lap >= last or not mask[0]:
        return action
    values = predictor(observation[None])[0]
    return action if values[action] > values[0] else 0


def valid_windows(windows, laps):
    return all(2 <= first <= last <= laps for first, last, _ in windows) and all(
        left[1] < right[0] for left, right in zip(windows, windows[1:])
    )


def checkpoint(seed):
    return PREVIOUS / 'final' / f'seed-{seed}' / 'f1_dqn_model.pth'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_env(model):
    env = ResearchF1Env(model, config_for(model))
    # Pace is a deterministic function of the arguments and frozen calibration.
    # A local cache avoids recomputing rival pace across candidate rollouts.
    env.twin.pace = lru_cache(maxsize=None)(env.twin.pace)
    return env


def run_cases(model, predictor, env, seeds, *, windows=None, schedule=None):
    policy = None
    if windows is not None:
        def policy(current_env, observation, mask):
            return timing_action(windows, predictor, current_env, observation, mask)

    return [rollout(model, predictor, seed, env=env, action_policy=policy,
                    method='planner' if schedule is not None else 'dqn',
                    schedule=schedule) for seed in seeds]


def means(rows):
    return {
        'position': float(np.mean([row['position'] for row in rows])),
        'seconds': float(np.mean([row['total_time'] for row in rows])),
    }


def rank(result):
    return result['position'], result['seconds']


def fit_windows(model, predictor, schedule, fit_seeds, validation_seeds):
    env = make_env(model)
    start = tuple((lap, lap, action) for lap, action in sorted(schedule.items()))
    scores = {}

    def measure(windows):
        if windows not in scores:
            scores[windows] = means(run_cases(model, predictor, env, fit_seeds, windows=windows))
        return rank(scores[windows])

    current = start
    for offsets, widths in (((-4, -2, 0, 2, 4), (0, 2, 4)), ((-1, 0, 1), (0, 2, 4))):
        for index, (first, last, action) in enumerate(current):
            center = (first + last) // 2
            candidates = [current]
            for offset in offsets:
                for width in widths:
                    opening = center + offset - width // 2
                    window = (opening, opening + width, action)
                    candidate = current[:index] + (window,) + current[index + 1:]
                    if valid_windows(candidate, model['totalLaps']):
                        candidates.append(candidate)
            current = min(candidates, key=measure)

    # Let validation compare the best fixed and adaptive timings with the raw DQN.
    shortlist = [None, start]
    for adaptive in (False, True):
        candidates = [windows for windows in scores
                      if any(first < last for first, last, _ in windows) == adaptive]
        shortlist.extend(sorted(candidates, key=measure)[:3])
    validation = []
    for windows in dict.fromkeys(shortlist):
        result = means(run_cases(model, predictor, env, validation_seeds, windows=windows))
        validation.append({'windows': windows, **result})
    selected = min(validation, key=rank)
    return {
        'selected': selected,
        'validation': validation,
        'fit_candidates': [{'windows': windows, **result} for windows, result in scores.items()],
    }


def fit_seed(task):
    seed, models, schedules, protocol, output = task
    torch.set_num_threads(1)
    predictor, _ = load_checkpoint(checkpoint(seed))
    results = {}
    for model in models:
        circuit = model['circuit']
        if circuit in TARGET_CIRCUITS:
            results[circuit] = fit_windows(model, predictor, schedules[circuit],
                                          protocol['fit_seeds'][str(seed)], protocol['validation_seeds'])
            print(seed, circuit, results[circuit]['selected'], flush=True)
    write_json(output / f'seed-{seed}.json', results)


def fit(output, models, workers):
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        'training_seeds': list(TRAINING_SEEDS),
        'fit_seeds': {str(seed): list(range(410000000 + seed * 10000, 410000032 + seed * 10000))
                      for seed in TRAINING_SEEDS},
        'validation_seeds': list(range(420000000, 420000064)),
        'held_out_seeds': list(range(430000000, 430000100)),
        'target_circuits': list(TARGET_CIRCUITS),
        'selection': 'Lowest mean finishing position, then lowest mean elapsed time',
        'base_checkpoint_sha256': {str(seed): digest(checkpoint(seed)) for seed in TRAINING_SEEDS},
        'calibration_hash': fingerprint(models),
        'source_sha256': {name: digest(ROOT / name) for name in (
            'engine/pit_timing.py', 'engine/robust_rl.py', 'engine/research_env.py',
            'engine/f1_env.py', 'src/research/env.py', 'src/research/planning.py')},
    }
    previous = json.loads((PREVIOUS / 'final-lock.json').read_text())
    if protocol['base_checkpoint_sha256'] != previous['checkpoints']:
        raise ValueError('The original five checkpoints differ from the previous study')
    write_json(output / 'protocol.json', protocol)
    schedules = {model['circuit']: planned_schedule(model, config_for(model))['schedule'] for model in models}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(fit_seed, ((seed, models, schedules, protocol, output) for seed in TRAINING_SEEDS)))
    write_json(output / 'lock.json', {
        'protocol_sha256': digest(output / 'protocol.json'),
        'timing_sha256': {str(seed): digest(output / f'seed-{seed}.json') for seed in TRAINING_SEEDS},
    })


def evaluate(output, models):
    torch.set_num_threads(1)
    if (output / 'evaluation.json').exists():
        raise FileExistsError('This held-out evaluation already exists')
    lock = json.loads((output / 'lock.json').read_text())
    protocol = json.loads((output / 'protocol.json').read_text())
    if lock['protocol_sha256'] != digest(output / 'protocol.json') or protocol['calibration_hash'] != fingerprint(models):
        raise ValueError('Protocol or calibration changed after fitting')
    for name, expected in protocol['source_sha256'].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f'Source changed after fitting: {name}')
    checkpoints = {}
    for seed in TRAINING_SEEDS:
        timing_path = output / f'seed-{seed}.json'
        if (digest(timing_path) != lock['timing_sha256'][str(seed)] or
                digest(checkpoint(seed)) != protocol['base_checkpoint_sha256'][str(seed)]):
            raise ValueError(f'Policy changed after fitting: {seed}')
        predictor, _ = load_checkpoint(checkpoint(seed))
        checkpoints[seed] = (predictor, json.loads(timing_path.read_text()))

    seeds = protocol['held_out_seeds']
    circuits = []
    for model in models:
        circuit = model['circuit']
        env = make_env(model)
        schedule = planned_schedule(model, config_for(model))['schedule']
        planner = run_cases(model, None, env, seeds, schedule=schedule)
        runs = []
        for seed, (predictor, fitted) in checkpoints.items():
            windows = fitted[circuit]['selected']['windows'] if circuit in fitted else None
            original = run_cases(model, predictor, env, seeds)
            corrected = original if windows is None else run_cases(model, predictor, env, seeds, windows=windows)
            runs.append({'training_seed': seed, 'windows': windows, 'original': original, 'corrected': corrected})
        summary = {'planner': means(planner)}
        for method in ('original', 'corrected'):
            positions = [means(run[method])['position'] for run in runs]
            summary[method] = {
                'position': float(np.mean(positions)), 'seed_sd': float(np.std(positions, ddof=1)),
                'seconds': float(np.mean([means(run[method])['seconds'] for run in runs])),
            }
        gap = summary['corrected']['position'] - summary['planner']['position']
        summary['corrected_minus_planner_position'] = gap
        summary['beats_planner_by_more_than_seed_sd'] = -gap > summary['corrected']['seed_sd']
        if not all(row['legal'] for run in runs for method in ('original', 'corrected') for row in run[method]):
            raise AssertionError('Evaluation recorded an illegal finish')
        circuits.append({'circuit': circuit, 'summary': summary, 'planner_schedule': schedule,
                         'planner': planner, 'runs': runs})
        print(circuit, summary, flush=True)
    write_json(output / 'evaluation.json', {'scope': 'Held-out simulator scenarios', 'epsilon': 0,
              'protocol': protocol, 'circuits': circuits})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'evaluate'))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    calibration = json.loads((ROOT / 'models/calibration.json').read_text())['models']
    if args.stage == 'fit':
        fit(args.output, calibration, args.workers)
    else:
        evaluate(args.output, calibration)

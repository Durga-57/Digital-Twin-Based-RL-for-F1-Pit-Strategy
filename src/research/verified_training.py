"""Auditable local training; immutable runs and fail-closed artifact loading.

python -m src.research.verified_training --episodes 600 --seeds 11 22 33
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np
import torch

from .agent import Learner
from .data import DATA, ROOT, CIRCUITS, calibrate, clean_rows, fingerprint, predict, validate, write_json
from .env import FEATURES, EnvConfig, OpenRaceEnv
from .experiment import run as experiment, rollout
from .online_validation import causal_forecasts

REGISTRY = DATA / 'verified'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    write_json(temp, value)
    temp.replace(path)


def scores(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    error = predicted-actual
    denominator = float(np.sum((actual-actual.mean())**2))
    return dict(n=len(actual), mae=float(np.abs(error).mean()),
                rmse=float(np.sqrt(np.mean(error**2))),
                r2=1-float(np.sum(error**2))/denominator if denominator else None)


def inventory():
    import pyarrow.parquet as pq
    files = []
    for path in sorted((ROOT/'data/raw').rglob('*.parquet')):
        table = pq.read_table(path)
        dates = table.column('LapStartDate').to_pandas().dropna()
        files.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path),
                          rows=table.num_rows, columns=table.column_names,
                          firstLapDate=str(dates.min()), lastLapDate=str(dates.max())))
    from src.data.bulk_fetcher import get_training_races, VALIDATION_RACES
    missing = []
    for split, races in [('train', get_training_races()), ('test', VALIDATION_RACES)]:
        for year, race in races:
            path = ROOT/'data/raw'/split/f'{year}_{race.replace(" ", "_")}.parquet'
            if not path.exists():
                missing.append(str(path))
    return dict(files=files, rows=sum(f['rows'] for f in files),
                bytes=sum(f['bytes'] for f in files), missingLegacyFiles=missing,
                scope='Legacy raw inventory, not the research calibration input; overlapping races must not be double-counted.')


def prepare(output):
    races, entries = {}, []
    for year in (2022, 2023, 2024):
        for circuit in CIRCUITS:
            path = DATA/'races'/f'{year}-{circuit}.json'
            race = json.loads(path.read_text())
            if (race['id'], race['year'], race['circuit']) != (f'{year}-{circuit}', year, circuit):
                raise ValueError(f'Race identity mismatch: {path}')
            if race.get('sourceEventName') and race['sourceEventName'] != CIRCUITS[circuit]:
                raise ValueError(f'Event mismatch: {path}')
            races[race['id']] = race
            entries.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path),
                                rows=len(race['rows']), eligibleRows=len(clean_rows(race)),
                                columns=sorted(set().union(*(r.keys() for r in race['rows']))),
                                year=year, sourceEventDate=race.get('sourceEventDate'),
                                split={2022:'train',2023:'validation',2024:'test'}[year],
                                compounds=dict(Counter(r['compound'] for r in clean_rows(race)))))
    manifest = dict(schemaVersion=1, models={}, validation=[],
                    sourceHashes={k:fingerprint(v) for k,v in races.items()})
    for circuit in CIRCUITS:
        model = calibrate(races[f'2022-{circuit}'])
        manifest['models'][circuit] = model
        manifest['validation'].append(validate(model, races[f'2023-{circuit}']))
    manifest['calibrationRaces'] = [m['trainRaceId'] for m in manifest['models'].values()]
    manifest['evaluationRaces'] = [v['raceId'] for v in manifest['validation']]
    dataset = dict(files=entries, version=fingerprint(entries),
                   rows=sum(e['rows'] for e in entries), bytes=sum(e['bytes'] for e in entries),
                   eligibleBySplit={s:sum(e['eligibleRows'] for e in entries if e['split']==s)
                                    for s in ('train','validation','test')},
                   paceFeatures=['intercept','soft','hard','soft_age','medium_age','hard_age','driver indicators'],
                   paceTarget='lap time seconds minus assumed fuel penalty',
                   policyFeatures=FEATURES,
                   policyTarget='Double-DQN Bellman return in calibrated simulator; no historical action labels',
                   selection='All eligible rows from all nine research race files; no sampling. 2024 is previously inspected, not a new prospective holdout.')
    write_json(output/'dataset.json', dataset)
    write_json(output/'legacy-inventory.json', inventory())
    write_json(output/'calibration.json', manifest)
    return races, manifest, dataset


def pace_evaluation(races, manifest):
    results = []
    for circuit, model in manifest['models'].items():
        train_rows = clean_rows(races[f'2022-{circuit}'])
        mean = float(np.mean([r['time'] for r in train_rows]))
        for year in (2022, 2023, 2024):
            race = races[f'{year}-{circuit}']
            rows = clean_rows(race)
            actual = [r['time'] for r in rows]
            result = dict(raceId=race['id'], split={2022:'train',2023:'validation',2024:'test'}[year],
                          frozen=scores(actual,[predict(model,r,race['totalLaps']) for r in rows]),
                          trainMeanBaseline=scores(actual,[mean]*len(rows)))
            if year != 2022:
                forecasts = causal_forecasts(model,race,.2)
                result['adaptive'] = scores([f['observed'] for f in forecasts],[f['adaptive'] for f in forecasts])
            results.append(result)
    return results


class Job:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.started = time.perf_counter()
        self.state = dict(runId=self.output.name, state='queued', ready=False, startedAt=now(),
                          origin='new training', elapsedSeconds=0., stage='Awaiting execution')
        self.update('queued', 'Awaiting execution')

    def update(self, state, stage, **extra):
        self.state.update(state=state, stage=stage, updatedAt=now(),
                          elapsedSeconds=time.perf_counter()-self.started, **extra)
        atomic_json(self.output/'status.json', self.state)
        with (self.output/'events.jsonl').open('a',encoding='utf8') as stream:
            stream.write(json.dumps(self.state,allow_nan=False)+'\n')
        print(f"{self.state['updatedAt']} {state}: {stage}", flush=True)

    def execute(self, episodes=600, seeds=(11,22,33), eval_seeds=20):
        try:
            if episodes < 8 or eval_seeds < 2 or not seeds or len(set(seeds)) != len(seeds):
                raise ValueError('Need >=8 episodes, >=2 evaluation seeds, unique nonempty training seeds')
            self.update('training', 'Preprocessing all research races and fitting 2022 calibration from scratch')
            races, manifest, dataset = prepare(self.output)
            def progress(**p):
                if p['episode'] % 25 == 0 or p['episode'] == p['episodes']:
                    self.update('training', 'Fitting D3RQN-PER from scratch', **p)
            args = SimpleNamespace(episodes=episodes, seeds=list(seeds), eval_seeds=eval_seeds,
                                   train_circuits=None, hidden=64, n_step=5, updates_per_episode=4,
                                   run_name=self.output.name, output=self.output/'experiment',
                                   manifest=manifest, progress=progress, stage=self.update, no_export=True)
            report = experiment(args)
            self.update('evaluating', 'Scoring temporal pace splits and checking saved policy predictions')
            metrics = pace_evaluation(races,manifest)
            verification = []
            for training in report['training']:
                agent, metadata = Learner.load(training['checkpoint'])
                if metadata['gradientUpdates'] <= 0 or metadata['featureNames'] != FEATURES:
                    raise ValueError('Checkpoint has no updates or incompatible features')
                if metadata['calibrationHash'] != fingerprint(manifest):
                    raise ValueError('Calibration/checkpoint mismatch')
                # Compare serialized inference with recorded in-memory decisions for shaped seed 1.
                if metadata['shaping'] and metadata['seed'] == seeds[0]:
                    for decision in report['decisions']:
                        from .experiment import historical_schedule
                        race = races[f"2023-{decision['circuit']}"]
                        start, age, _ = historical_schedule(race, 'HAM')
                        env = OpenRaceEnv(manifest['models'][decision['circuit']],
                                          EnvConfig(laps=race['totalLaps'], starting_compound=start,
                                                    starting_age=age,shaping=False))
                        loaded, _ = rollout(env,50000,agent=agent,store=True)
                        if loaded['laps'] != decision['laps']:
                            raise ValueError('Reload changed policy predictions')
                # Compare trained weights against the same seeded initialization.
                from .agent import AgentConfig
                initial = Learner(AgentConfig(**metadata['config']), metadata['seed'])
                delta = sum(float(torch.sum((v-initial.online.state_dict()[k])**2))
                            for k,v in agent.online.state_dict().items())**.5
                if not np.isfinite(delta) or delta <= 0:
                    raise ValueError('Weights did not change from initialization')
                verification.append(dict(path=training['checkpoint'],sha256=sha(training['checkpoint']),
                                         gradientUpdates=metadata['gradientUpdates'],weightDeltaL2=delta))
            write_json(self.output/'evaluation.json',dict(pace=metrics, policy=report['benchmark'],
                       reloadVerification=verification,
                       classification='Not applicable: pace regression and reward-based policy optimization; no ground-truth optimal pit labels.',
                       quality='Completion is not evidence of beating baselines. 2024 scoring reuses an already inspected temporal test.'))
            artifact_files = ['calibration.json','dataset.json','evaluation.json','experiment/report.json']
            artifact_files += [str(Path(v['path']).relative_to(self.output)) for v in verification]
            descriptor = dict(schemaVersion=1, runId=self.output.name, datasetVersion=dataset['version'],
                              featureNames=FEATURES, startedAt=self.state['startedAt'], completedAt=now(),
                              artifacts={name:sha(self.output/name) for name in artifact_files},
                              checkpoint=str(Path(report['training'][len(seeds)]['checkpoint']).relative_to(self.output)))
            write_json(self.output/'verified.json',descriptor)
            load_verified(self.output)
            self.update('completed','Artifact saved, reloaded and evaluated; model quality remains experimental',
                        ready=True, endedAt=now(), datasetVersion=dataset['version'])
            REGISTRY.mkdir(parents=True,exist_ok=True)
            atomic_json(REGISTRY/'active.json',dict(path=str(self.output.resolve())))
            return self.state
        except Exception as error:
            (self.output/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
            self.update('failed', str(error), ready=False, endedAt=now())
            raise


def load_verified(output):
    output = Path(output)
    descriptor = json.loads((output/'verified.json').read_text())
    if descriptor['featureNames'] != FEATURES:
        raise ValueError('Feature schema mismatch')
    for name, expected in descriptor['artifacts'].items():
        if sha(output/name) != expected:
            raise ValueError(f'Artifact integrity check failed: {name}')
    agent, metadata = Learner.load(output/descriptor['checkpoint'])
    manifest = json.loads((output/'calibration.json').read_text())
    if metadata['calibrationHash'] != fingerprint(manifest) or metadata['gradientUpdates'] < 1:
        raise ValueError('Unverified model/calibration pair')
    return agent, manifest, descriptor


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--episodes',type=int,default=600)
    parser.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    parser.add_argument('--eval-seeds',type=int,default=20)
    parser.add_argument('--run-name',default=datetime.now(timezone.utc).strftime('audit-%Y%m%dT%H%M%SZ'))
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name:
        raise ValueError('Run name must be a single path component')
    Job(REGISTRY/args.run_name).execute(args.episodes,args.seeds,args.eval_seeds)

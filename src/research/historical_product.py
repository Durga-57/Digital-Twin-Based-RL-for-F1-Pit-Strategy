"""Build the Silverstone/Hamilton product from cached timing and verified weights.

Run: myenv/Scripts/python -m src.research.historical_product
No training, network access, or historical outcome fitting is performed.
"""
from dataclasses import asdict
import hashlib
import json

import fastf1
import numpy as np
import pandas as pd
import torch

from .agent import Learner
from .data import ROOT, CIRCUITS, fingerprint, write_json
from .env import OpenRaceEnv, EnvConfig
from .experiment import historical_schedule, rollout
from .planning import planned_schedule


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def simulate(model, config, agent, seed):
    from .env import ACTIONS
    env = OpenRaceEnv(model, config)
    obs, _ = env.reset(seed=seed)
    hidden, rows = None, []
    
    while not env.done:
        mask = env.action_mask()
        state = obs.tolist()
        mandatory = env.lap == config.laps - 1 and len(env.used) < 2
        action, hidden, q = agent.action(obs, mask, hidden, epsilon=0.)
        raw = int(np.argmax(q))
        if not mask[action]:
            raise ValueError('Policy returned an unavailable action')
        obs, _, _, _, info = env.step(action)
        rows.append({k: v for k, v in info.items() if k != 'action_mask'} | {
            'qValues': q.tolist(), 'legalActions': mask.tolist(),
            'rawAction': raw, 'maskChangedChoice': raw != action,
            'state': state, 'mandatoryCompoundChange': mandatory,
            'safetyCar': bool(state[17]), 'rivals': env.rivals.tolist(), 'elapsed': float(env.elapsed),
        })
    return rows


def build(*, publish=True, recorded=None):
    torch.set_num_threads(1)
    directory = ROOT / 'data/research/verified/audit-20261016'
    descriptor = json.loads((directory / 'verified.json').read_text())
    checkpoint = directory / descriptor['checkpoint']
    for name in ('calibration.json', descriptor['checkpoint']):
        if sha(directory / name) != descriptor['artifacts'][name]:
            raise ValueError(f'Verified artifact changed: {name}')
    calibration = json.loads((directory / 'calibration.json').read_text())
    agent, metadata = Learner.load(checkpoint)
    if metadata['calibrationHash'] != fingerprint(calibration):
        raise ValueError('Checkpoint and calibration do not match')
    race_path = ROOT / 'data/research/races/2023-Silverstone.json'
    official_path = race_path.with_name('2023-Silverstone-official.json')
    official = json.loads(official_path.read_text(encoding='utf8'))
    race = json.loads(race_path.read_text())
    start, age, schedule = historical_schedule(race, 'HAM')
    event = official['race']
    config = EnvConfig(laps=race['totalLaps'], driver=event['driver'], starting_position=event['grid'],
                       starting_compound=start, starting_age=age, shaping=False)
    model = calibration['models']['Silverstone']
    seed = 20230709  # Fixed before inference; never select a favourable scenario.
    predicted = simulate(model, config, agent, seed)
    baseline, _ = rollout(OpenRaceEnv(model, config), seed,
                          policy=lambda e: schedule.get(e.lap+1, 0), store=True)
    plan = planned_schedule(model, config)
    planned, _ = rollout(OpenRaceEnv(model, config), seed,
                         policy=lambda e: plan['schedule'].get(e.lap+1, 0), store=True)

    def seconds(value):
        return None if pd.isna(value) else round(value.total_seconds(), 3)

    actual = recorded
    if actual is None:
        fastf1.Cache.enable_cache(str(ROOT / 'data/cache'))
        fastf1.Cache.offline_mode(True)
        session = fastf1.get_event(2023, CIRCUITS[event['circuit']], exact_match=True).get_session('R')
        session.load(telemetry=False, weather=False, messages=False)
        actual = []
        for lap, frame in session.laps.groupby('LapNumber'):
            leader = frame.Time.min()
            drivers = []
            for _, row in frame.iterrows():
                drivers.append(dict(driver=str(row.Driver),
                    position=None if pd.isna(row.Position) else int(row.Position),
                    lapTime=seconds(row.LapTime), elapsed=seconds(row.Time-session.session_start_time),
                    gap=seconds(row.Time-leader), compound=str(row.Compound),
                    age=None if pd.isna(row.TyreLife) else int(row.TyreLife),
                    pit=not pd.isna(row.PitInTime), status=str(row.TrackStatus),
                    sectors=[seconds(row.Sector1Time), seconds(row.Sector2Time), seconds(row.Sector3Time)]))
            actual.append(dict(lap=int(lap), drivers=sorted(drivers, key=lambda d:d['position'] or 99)))
    # Independent scenarios describe model variation, not real-world confidence.
    positions = []
    for scenario in range(40):
        scen_rows = simulate(model, config, agent, 91000 + scenario)
        positions.append(scen_rows[-1]['position'])
    payload = dict(schemaVersion=1, race=event, actual=actual, classification=official['classification'],
        predicted=predicted, historicalStrategyInTwin=baseline,
        calibrationPlanInTwin=planned, calibrationPlan=plan,
        variation=dict(positions=positions, median=float(np.median(positions)),
                       min=min(positions), max=max(positions)),
        provenance=dict(runId=descriptor['runId'], checkpointSha256=sha(checkpoint),
            calibrationSha256=sha(directory / 'calibration.json'), raceSha256=sha(race_path), officialSha256=sha(official_path),
            exporterSha256=sha(ROOT / 'src/research/historical_product.py'),
            environmentSha256=sha(ROOT / 'src/research/env.py'),
            trainingSeed=metadata['seed'], scenarioSeed=seed, config=asdict(config),
            calibrationRace=model['trainRaceId'], source='FastF1 cached race timing',
            fastf1Version=fastf1.__version__, policy='D3RQN–PER / shaped',
            inference='Reloaded verified weights; fresh recurrent inference for all 52 laps',
            sourceUrls=official['sourceUrls']),
        limitations=[
            'Retrospective simulation, not a forecast issued before the 2023 race. Silverstone was a policy-training circuit.',
            'The twin uses 19 synthetic rivals, assumed traffic and pit dynamics, and no historical safety car. Actual rivals are shown only in the recorded lane.',
            'Recorded safety-car flags appear only in the actual lane; policy inference uses the configured simulator state.',
            'Both lanes use elapsed race time. Motion between timing lines is interpolated on a schematic circuit, not measured GPS.',
            'Model variation across 40 scenarios is not a calibrated confidence interval for the real outcome.',
            'Hungary 2021 wet tyres and red-flag restarts are outside this model’s supported scope.'])
    target = ROOT / 'src/dashboard/public/data/historical-product.json'
    if publish:
        write_json(target, payload)
    print(json.dumps(dict(output=str(target), actual=payload['race']['actualPosition'],
        predicted=predicted[-1]['position'], simulatedHistorical=baseline['position'],
        actualPitLaps=[f['lap'] for f in actual if any(d['driver']=='HAM' and d['pit'] for d in f['drivers'])],
        modelPitLaps=[r['lap'] for r in predicted if r['action']], variation=payload['variation'])))
    return payload


if __name__ == '__main__':
    build()

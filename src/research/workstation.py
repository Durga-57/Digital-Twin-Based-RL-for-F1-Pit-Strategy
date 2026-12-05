"""Publish a coherent PITWALL bundle from the verified recurrent experiment."""
import json
from statistics import mean
from tempfile import TemporaryDirectory
from pathlib import Path

from .data import ROOT, DATA, clean_rows, predict, fingerprint
from .explain import explain_run
from .historical_product import build, sha
from .verified_training import REGISTRY, atomic_json, load_verified

RUN = REGISTRY / 'audit-20261016'
DASHBOARD = ROOT / 'src/dashboard'
BUNDLE = DASHBOARD / 'public/data/workstation.json'


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify_alignment(report, explanations, historical):
    provenance = historical['provenance']
    if (report['runId'] != provenance['runId'] or explanations['runId'] != report['runId'] or
            explanations['checkpointSha256'] != provenance['checkpointSha256']):
        raise ValueError('Workstation checkpoint or run mismatch')
    by_lap = {(row['circuit'], row['lap']): row for row in explanations['decisions']}
    for case in report['decisions']:
        for row in case['laps']:
            decision = by_lap[case['circuit'], row['lap']]
            if row['action'] != decision['action'] or row['qValues'] != decision['qValues']:
                raise ValueError(f"Explanation mismatch for {case['circuit']} lap {row['lap']}")
    silverstone = next(case for case in report['decisions'] if case['circuit'] == historical['race']['circuit'])
    if (silverstone['laps'] != historical['predicted'] or silverstone['seed'] != provenance['scenarioSeed'] or
            silverstone['trainingSeed'] != provenance['trainingSeed']):
        raise ValueError('Historical race and Decision Lab have different trajectories')


def export():
    _, calibration, descriptor = load_verified(RUN)
    report = read(RUN / 'experiment/report.json')
    if fingerprint(report['calibration']) != fingerprint(calibration):
        raise ValueError('Report calibration differs from verified checkpoint')
    historical = build(publish=False)
    # Keep the evaluated benchmark intact. The displayed case is a separate rollout.
    for case in report['decisions']:
        if case['circuit'] == historical['race']['circuit']:
            last = historical['predicted'][-1]
            case.update(config=historical['provenance']['config'], seed=historical['provenance']['scenarioSeed'],
                        laps=historical['predicted'], position=last['position'], totalTime=last['totalTime'],
                        legal=last['legal'], pitStops=last['pitStops'],
                        penalizedPosition=last['position'] if last['legal'] else 21,
                        baseReturn=sum(row['baseReward'] for row in historical['predicted']))
    raw = read(RUN / 'experiment/raw-evaluation.json')
    for row in report['benchmark']:
        cases = [case for case in raw if case['circuit'] == row['circuit'] and case['method'] == row['method']]
        row['meanLegalTime'] = mean(case['totalTime'] for case in cases if case['legal']) if any(
            case['legal'] for case in cases) else None
    context = read(DASHBOARD / 'workstation/context.json')
    context['runId'] = report['runId']
    for circuit, data in context['circuits'].items():
        race = read(DATA / 'races' / f'2023-{circuit}.json')
        model = calibration['models'][circuit]
        data['residuals'] = [dict(driver=row['driver'], lap=row['lap'], compound=row['compound'],
                                  observed=row['time'], predicted=predict(model, row, race['totalLaps']))
                             for row in clean_rows(race)]
    context['circuits'][historical['race']['circuit']]['frames'] = historical['actual']
    with TemporaryDirectory(dir=ROOT / 'tmp') as directory:
        explanations = explain_run(descriptor['runId'], output=Path(directory), report=report, publish=False)
    verify_alignment(report, explanations, historical)
    timing_path = ROOT / 'output/pit-timing/evaluation.json'
    timing = read(timing_path)
    bundle = dict(schemaVersion=1, report=report, context=context, explanations=explanations,
                  historical=historical, reportSha256=descriptor['artifacts']['experiment/report.json'],
                  timingStudy=dict(sourceSha256=sha(timing_path), scenarioCount=len(timing['protocol']['held_out_seeds']),
                                   trainingSeeds=timing['protocol']['training_seeds'],
                                   circuits=[{k: row[k] for k in ('circuit', 'summary')} for row in timing['circuits']]))
    atomic_json(BUNDLE, bundle)
    atomic_json(DASHBOARD / 'public/data/historical-product.json', historical)
    print(f'Published {BUNDLE}', flush=True)


def execute_replay():
    bundle = read(BUNDLE)
    historical = build(publish=False, recorded=bundle['historical']['actual'])
    verify_alignment(bundle['report'], bundle['explanations'], historical)
    return historical


def execute_bahrain_replay():
    import torch
    from .env import EnvConfig, OpenRaceEnv
    from .experiment import historical_schedule, rollout

    torch.set_num_threads(1)
    bundle = read(BUNDLE)
    agent, calibration, descriptor = load_verified(RUN)
    case = next(row for row in bundle['report']['decisions'] if row['circuit'] == 'Bahrain')
    checkpoint = descriptor['checkpoint']
    if (bundle['report']['runId'] != descriptor['runId'] or
            bundle['explanations']['checkpointSha256'] != sha(RUN / checkpoint)):
        raise ValueError('Bahrain replay checkpoint does not match the workstation evidence')
    race = read(DATA / 'races/2023-Bahrain.json')
    compound, age, _ = historical_schedule(race, case['driver'])
    config = EnvConfig(laps=race['totalLaps'], driver=case['driver'],
                       starting_compound=compound, starting_age=age, shaping=False)
    result, _ = rollout(OpenRaceEnv(calibration['models']['Bahrain'], config),
                        case['seed'], agent=agent, store=True)
    if any(value != case[key] for key, value in result.items()):
        raise ValueError('Fresh Bahrain replay differs from the saved lap trace')
    return dict(circuit='Bahrain', runId=descriptor['runId'], trainingSeed=case['trainingSeed'],
                scenarioSeed=case['seed'], position=result['position'])


if __name__ == '__main__':
    export()

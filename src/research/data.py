"""Race-level splits and auditable FastF1 calibration. No test-race fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/research'
CIRCUITS = {'Bahrain': 'Bahrain Grand Prix', 'Silverstone': 'British Grand Prix', 'Monza': 'Italian Grand Prix'}
COMPOUNDS = ['SOFT', 'MEDIUM', 'HARD']


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def fetch(year, circuit):
    import fastf1
    import pandas as pd
    cache = ROOT / 'data/cache'
    cache.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    # Fuzzy matching can silently choose another race (observed in 2024).
    event = fastf1.get_event(year, CIRCUITS[circuit], exact_match=True)
    if event is None or event['EventName'] != CIRCUITS[circuit] or event['EventDate'].year != year:
        raise ValueError(f'Exact event identity unavailable: {year}/{CIRCUITS[circuit]}')
    session = event.get_session('R')
    session.load(telemetry=False, weather=True, messages=False)
    rows = []
    for _, lap in session.laps.iterrows():
        if pd.isna(lap.LapNumber) or pd.isna(lap.Driver):
            continue
        def number(x):
            return None if pd.isna(x) else float(x)
        rows.append(dict(driver=str(lap.Driver), lap=int(lap.LapNumber),
                         time=None if pd.isna(lap.LapTime) else lap.LapTime.total_seconds(),
                         compound=str(lap.Compound), age=number(lap.TyreLife),
                         stint=number(lap.Stint), pitIn=not pd.isna(lap.PitInTime),
                         pitOut=not pd.isna(lap.PitOutTime), status=str(lap.TrackStatus),
                         accurate=bool(lap.IsAccurate) if not pd.isna(lap.IsAccurate) else False))
    race = dict(id=f'{year}-{circuit}', year=year, circuit=circuit,
                totalLaps=int(session.laps.LapNumber.max()), source='FastF1',
                sourceVersion=fastf1.__version__, sourceEventName=str(event['EventName']),
                sourceRound=int(event['RoundNumber']), sourceEventDate=event['EventDate'].isoformat(), rows=rows)
    write_json(DATA / 'races' / f'{race["id"]}.json', race)
    return race


def clean_rows(race):
    return [r for r in race['rows'] if r['lap'] > 2 and r['time'] is not None
            and r['age'] is not None and r['compound'] in COMPOUNDS
            and r['status'] == '1' and r['accurate']
            and not r['pitIn'] and not r['pitOut']]


def vector(row, laps, drivers):
    c = COMPOUNDS.index(row['compound'])
    return [1., float(c == 0), float(c == 2),
            *[row['age'] if c == i else 0. for i in range(3)],
            *[float(row['driver'] == d) for d in drivers[1:]]]


def fuel_penalty(lap, laps):
    # Fixed assumptions: public lap data cannot identify fuel and tyre effects independently.
    return max(0., 105. * (1. - (lap - 1) / laps)) * .03


def predict(model, row, laps):
    return float(np.dot(vector(row, laps, model['drivers']), model['coefficients'])
                 + fuel_penalty(row['lap'], laps))


def calibrate(race):
    rows = clean_rows(race)
    drivers = sorted({r['driver'] for r in rows})
    counts = {c: sum(r['compound'] == c for r in rows) for c in COMPOUNDS}
    if not drivers or min(counts.values()) < 5:
        raise ValueError(f'Insufficient compound coverage for {race["id"]}: {counts}')
    x = np.array([vector(r, race['totalLaps'], drivers) for r in rows])
    y = np.array([r['time'] - fuel_penalty(r['lap'], race['totalLaps']) for r in rows])
    low = [40., -8., -8., 0., 0., 0.] + [-8.] * (len(drivers)-1)
    high = [180., 8., 8., .8, .8, .8] + [8.] * (len(drivers)-1)
    fitted = lsq_linear(x, y, bounds=(low, high))
    if not fitted.success:
        raise RuntimeError(f'Calibration failed: {fitted.message}')
    model = dict(circuit=race['circuit'], trainRaceId=race['id'], trainHash=fingerprint(race),
                 drivers=drivers, coefficients=fitted.x.tolist(), compoundSamples=counts,
                 trainSamples=len(rows), totalLaps=race['totalLaps'],
                 ageRanges={c: [min(r['age'] for r in rows if r['compound']==c),
                                max(r['age'] for r in rows if r['compound']==c)] for c in COMPOUNDS})
    lookup = {(r['driver'], r['lap']): r for r in race['rows']}
    losses = []
    for r in race['rows']:
        nxt = lookup.get((r['driver'], r['lap']+1))
        if r['pitIn'] and nxt and all(t['time'] is not None and t['age'] is not None
                and t['status']=='1' and t['compound'] in COMPOUNDS for t in (r, nxt)):
            loss = sum(t['time'] - predict(model, t, race['totalLaps']) for t in (r, nxt))
            if 8 < loss < 60:
                losses.append(loss)
    if not losses:
        raise ValueError(f'No usable green pit-loss pairs in {race["id"]}; refusing silent fallback')
    model.update(pitLoss=float(np.median(losses)), pitSamples=len(losses),
                 residualStd=float(np.std(y-x@fitted.x)),
                 assumptions=['Fuel starts at 105 kg; linear burn over scheduled laps; 0.03 s/kg.',
                              'Linear compound-age degradation with driver intercepts.',
                              'Cross-year pace changes are not fitted from the test race.'])
    return model


def validate(model, race):
    if race['id'] == model['trainRaceId']:
        raise ValueError('Validation race was used for calibration')
    rows = clean_rows(race)
    if not rows:
        raise ValueError('No clean validation laps')
    errors = np.array([predict(model, r, race['totalLaps']) - r['time'] for r in rows])
    by_compound = {}
    for c in COMPOUNDS:
        e = errors[[r['compound'] == c for r in rows]]
        by_compound[c] = dict(n=len(e), mae=float(np.abs(e).mean()) if len(e) else None)
    return dict(raceId=race['id'], trainRaceId=model['trainRaceId'], n=len(rows),
                mae=float(np.abs(errors).mean()), rmse=float(np.sqrt(np.mean(errors**2))),
                bias=float(errors.mean()), perCompound=by_compound,
                scope='Held-out race, clean green laps only; pit/SC dynamics not validated',
                unseenDrivers=sorted({r['driver'] for r in rows}-set(model['drivers'])))


def prepare(fetch_missing=False):
    models, validation, races = {}, [], {}
    for circuit in CIRCUITS:
        for year in (2022, 2023):
            path = DATA / 'races' / f'{year}-{circuit}.json'
            if not path.exists():
                if not fetch_missing:
                    raise FileNotFoundError(f'{path}; run python -m src.research.data --fetch')
                fetch(year, circuit)
            race = json.loads(path.read_text(encoding='utf8'))
            if race['id'] != f'{year}-{circuit}' or race['circuit'] != circuit:
                raise ValueError(f'Race identity mismatch: {path}')
            races[race['id']] = race
        model = calibrate(races[f'2022-{circuit}'])
        models[circuit] = model
        validation.append(validate(model, races[f'2023-{circuit}']))
    manifest = dict(schemaVersion=1, calibrationRaces=[m['trainRaceId'] for m in models.values()],
                    evaluationRaces=[r['raceId'] for r in validation], models=models,
                    validation=validation, sourceHashes={k:fingerprint(v) for k,v in races.items()})
    write_json(DATA / 'calibration.json', manifest)
    return manifest


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--fetch', action='store_true')
    args = p.parse_args()
    print(json.dumps(prepare(args.fetch)['validation'], indent=2))

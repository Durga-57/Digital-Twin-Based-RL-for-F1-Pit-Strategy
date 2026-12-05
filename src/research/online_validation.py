"""Causal lap-pace adaptation on existing development races.

Predict a lap BEFORE updating the driver offset from that lap's observed time.
This evaluates online forecasting, not counterfactual strategy outcomes.
"""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
import numpy as np
from .data import DATA, ROOT, clean_rows, predict, fingerprint, write_json


def summarize(errors):
    e=np.asarray(errors,float)
    return dict(n=len(e),mae=float(np.abs(e).mean()),rmse=float(np.sqrt(np.mean(e**2))),bias=float(e.mean())) if len(e) else dict(n=0,mae=None,rmse=None,bias=None)


def causal_forecasts(model,race,alpha=.2):
    if not 0<alpha<=1:raise ValueError('alpha must be in (0,1]')
    if race['id']==model['trainRaceId']:raise ValueError('Forecast evaluation must exclude the calibration race')
    offsets,observed={},defaultdict(int)
    output=[]
    for row in sorted(clean_rows(race),key=lambda r:(r['lap'],r['driver'])):
        # The model cannot identify unseen driver effects; keep them visible.
        frozen=predict(model,row,race['totalLaps'])
        before=offsets.get(row['driver'],0.)
        estimate=frozen+before
        output.append(dict(driver=row['driver'],lap=row['lap'],compound=row['compound'],
                           stint=row['stint'],age=row['age'],observed=row['time'],
                           frozen=frozen,adaptive=estimate,priorCleanLaps=observed[row['driver']],
                           offsetBefore=before,knownDriver=row['driver'] in model['drivers']))
        residual=row['time']-frozen
        offsets[row['driver']]=before+alpha*(residual-before)
        observed[row['driver']]+=1
    return output


def evaluate(model,race,alpha=.2):
    rows=causal_forecasts(model,race,alpha)
    if not rows:raise ValueError('No clean laps')
    def stats(items):
        return {mode:summarize([r[mode]-r['observed'] for r in items]) for mode in ('frozen','adaptive')}
    groups={}
    for key in ('driver','compound'):
        groups[key]={value:stats([r for r in rows if r[key]==value]) for value in sorted({r[key] for r in rows})}
    stints={}
    for r in rows:stints.setdefault(f"{r['driver']}:{r['stint']}",[]).append(r)
    per_stint=[dict(stint=k,driver=v[0]['driver'],compound=v[0]['compound'],**stats(v)) for k,v in stints.items()]
    return dict(raceId=race['id'],trainRaceId=model['trainRaceId'],alpha=alpha,
                metrics=stats(rows),afterFivePriorCleanLaps=stats([r for r in rows if r['priorCleanLaps']>=5]),
                perDriver=groups['driver'],perCompound=groups['compound'],perStint=per_stint,
                unseenDrivers=sorted({r['driver'] for r in rows if not r['knownDriver']}),forecasts=rows,
                raceHash=fingerprint(race),modelHash=fingerprint(model))


def run(alpha=.2):
    calibration=json.loads((DATA/'calibration.json').read_text())
    results=[]
    for circuit,model in calibration['models'].items():
        race=json.loads((DATA/'races'/f'2023-{circuit}.json').read_text())
        results.append(evaluate(model,race,alpha))
    report=dict(schemaVersion=1,experiment='Causal online pace-offset adaptation',
                protocol=f'Predict first, then update a driver-specific EWMA residual; alpha fixed at {alpha:g} before this run.',
                splitStatus='2023 development validation; previously inspected, not an untouched final holdout',
                calibrationHash=fingerprint(calibration),results=results,
                limitations=['Clean green laps only: no claim about wet, pit, safety-car or full-race prediction accuracy.',
                             'Eligibility uses post-lap accuracy, status and pit flags; this is retrospective conditional scoring, not an operational all-lap predictor.',
                             'Observed previous laps are allowed online; their residuals are not available for hypothetical counterfactual futures.',
                             'This is a forecasting extension and does not establish that the RL policy is better.',
                             'Fuel and tyre degradation remain partially confounded; fuel is an assumed model quantity.',
                             'Alpha is an a priori diagnostic choice, not a hyperparameter optimized against this result.'])
    path=DATA/'online-validation.json'
    if path.exists():raise FileExistsError(f'{path} exists; keep the recorded experiment immutable')
    write_json(path,report)
    print(json.dumps([dict(race=r['raceId'],**r['metrics']) for r in results],indent=2))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--alpha',type=float,default=.2)
    run(p.parse_args().alpha)

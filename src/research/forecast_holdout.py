"""One frozen, prospectively specified 2024 conditional pace-forecast test."""
from __future__ import annotations
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .data import DATA, ROOT, CIRCUITS, fetch, fingerprint, write_json
from .online_validation import evaluate, summarize

CALIBRATION_SHA = '883d24cf757d8ef5640fe76fe2443787e429db375da57bee17a89adeb3b4fa53'
DEVELOPMENT_SHA = '0a3a9f2e84089cb470d031b9404b403a9d74462eb5e270e76816bf5364a1dcfb'

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def verify_frozen_inputs():
    for name, expected in [('calibration.json', CALIBRATION_SHA), ('online-validation.json', DEVELOPMENT_SHA)]:
        if digest(DATA/name) != expected:
            raise ValueError(f'Frozen input changed: {name}; do not evaluate under this protocol')

def metrics(rows):
    return {mode: summarize([r[mode]-r['observed'] for r in rows]) for mode in ('frozen','adaptive')}

def paired_driver_interval(rows, replicates=10000, seed=20240920):
    blocks=defaultdict(list)
    for r in rows:
        blocks[r['driver']].append(abs(r['adaptive']-r['observed'])-abs(r['frozen']-r['observed']))
    if not blocks:
        raise ValueError('No observations')
    values=[blocks[k] for k in sorted(blocks)]
    sums=np.array([sum(v) for v in values]); counts=np.array([len(v) for v in values])
    result=dict(deltaMae=float(sums.sum()/counts.sum()), drivers=len(values), replicates=replicates,
                ci95=None, method='Paired whole-driver block bootstrap; lap-weighted; fixed races')
    if len(values)<2:
        return result | dict(reason='Fewer than two driver blocks')
    rng=np.random.default_rng(seed)
    selected=rng.integers(0,len(values),(replicates,len(values)))
    deltas=sums[selected].sum(1)/counts[selected].sum(1)
    result['ci95']=np.quantile(deltas,[.025,.975]).tolist()
    return result

def render(report):
    lines=['# Frozen 2024 temporal holdout results','',
           'The predictor and analysis were fixed in `FORECAST_HOLDOUT_PROTOCOL.md` before these races were fetched. '
           'This is conditional retrospective scoring of clean laps, using causal predict-before-update ordering. '
           'It does not establish better pit strategy or an operational all-lap live forecasting service.','',
           '| Race | Laps | Frozen MAE (s) | Adaptive MAE (s) | MAE difference (s) | Driver-block 95% interval |',
           '|---|---:|---:|---:|---:|---|']
    for r in [*report['results'],dict(raceId='Pooled fixed races',metrics=report['pooled']['metrics'],uncertainty=report['pooled']['uncertainty'])]:
        m,u=r['metrics'],r['uncertainty']; ci=u['ci95']
        interval='Unavailable' if ci is None else f'[{ci[0]:.3f}, {ci[1]:.3f}]'
        lines.append(f"| {r['raceId']} | {m['frozen']['n']} | {m['frozen']['mae']:.3f} | {m['adaptive']['mae']:.3f} | {u['deltaMae']:+.3f} | {interval} |")
    lines += ['', 'Negative differences favor adaptation. Intervals condition on these three races and assume approximate '
              'independence of driver blocks; common team/weather/race shocks remain. They are not simultaneous intervals '
              'or a population claim across all tracks. Pooled resampling retains each driver across every race.', '',
              '| Race | Frozen RMSE / bias (s) | Adaptive RMSE / bias (s) | Drivers absent from calibration |',
              '|---|---:|---:|---|']
    for r in report['results']:
        f,a=r['metrics']['frozen'],r['metrics']['adaptive']
        lines.append(f"| {r['raceId']} | {f['rmse']:.3f} / {f['bias']:+.3f} | {a['rmse']:.3f} / {a['bias']:+.3f} | {', '.join(r['unseenDrivers']) or 'None'} |")
    lines += ['', '## Interpretation and scope', '',
              '- Settings stayed fixed: 2022 calibration; alpha=0.2; offsets reset for each driver/race; original clean-lap filter.',
              '- Eligibility uses post-lap track status, accuracy and pit flags. No current lap time is used in its own prediction, but scoring is conditional on hindsight eligibility.',
              '- Silverstone 2024 includes changing wet conditions. Retained slick/green laps are included as specified; this does not validate a weather model.',
              '- Previously observed residuals are available for online adaptation but not for hypothetical counterfactual future laps.',
              '- RL checkpoints and pit-policy comparisons were not evaluated on these races; this holdout applies only to pace forecasting.',
              '- Public data freshness is established within this workspace, not as a claim that public races were never seen elsewhere.', '',
              '## Provenance', '', f"Calibration SHA-256: `{report['inputs']['calibrationSha256']}`.",
              f"Protocol SHA-256: `{report['inputs']['protocolSha256']}`.",
              'Full forecasts, RMSE/bias, per-driver/compound/stint metrics, source/model hashes and input failures are retained '
              'in `data/research/forecast-holdout-2024.json`. The original 2023 development report was verified unchanged.', '',
              'Reproduce from a clean workspace with the locked inputs: `python -m src.research.forecast_holdout`. '
              'The runner refuses to overwrite recorded results. Review existing evidence without rerunning the test.', '']
    if report['failures']:
        lines += ['## Source failures','', *[f"- {r['raceId']}: {r['error']}" for r in report['failures']]]
    return '\n'.join(lines)

def run():
    output=DATA/'forecast-holdout-2024.json'; markdown=ROOT/'FORECAST_HOLDOUT_RESULTS.md'
    if output.exists() or markdown.exists():
        raise FileExistsError('Preserving the recorded holdout; outputs already exist')
    verify_frozen_inputs()
    calibration=json.loads((DATA/'calibration.json').read_text())
    protocol=ROOT/'FORECAST_HOLDOUT_PROTOCOL.md'
    if not protocol.exists(): raise FileNotFoundError('Record protocol before fetching data')
    results,failures,all_rows=[],[],[]
    for circuit in CIRCUITS:
        path=DATA/'races'/f'2024-{circuit}.json'
        try:
            race=json.loads(path.read_text()) if path.exists() else {}
            if race.get('sourceEventName') != CIRCUITS[circuit]:
                race=fetch(2024,circuit)
            if race['id'] != f'2024-{circuit}' or race['circuit'] != circuit:
                raise ValueError('Race identity mismatch')
            result=evaluate(calibration['models'][circuit],race,.2)
            result['uncertainty']=paired_driver_interval(result['forecasts'])
            results.append(result); all_rows.extend(result['forecasts'])
            print(json.dumps(dict(race=result['raceId'],metrics=result['metrics'])),flush=True)
        except Exception as exc:
            failures.append(dict(raceId=f'2024-{circuit}',error=f'{type(exc).__name__}: {exc}'))
    verify_frozen_inputs()
    if not all_rows:
        raise RuntimeError(f'No holdout observations available: {failures}')
    report=dict(schemaVersion=1,experiment='Frozen 2024 conditional pace forecast holdout',alpha=.2,
                results=results,failures=failures,pooled=dict(metrics=metrics(all_rows),uncertainty=paired_driver_interval(all_rows)),
                inputs=dict(calibrationSha256=CALIBRATION_SHA,developmentSha256=DEVELOPMENT_SHA,
                            protocolSha256=digest(protocol),
                            sourceHashes={name:digest(ROOT/'src/research'/name) for name in ['data.py','online_validation.py','forecast_holdout.py']}))
    write_json(output,report); markdown.write_text(render(report),encoding='utf8')
    print(json.dumps(report['pooled'],indent=2))
    return report

if __name__=='__main__':
    run()

"""Pool training races without borrowing evaluation targets or inventing compounds."""
import numpy as np
from scipy.optimize import lsq_linear
from src.research.data import COMPOUNDS, clean_rows, vector, fuel_penalty, predict, fingerprint


def calibrate_training_races(races):
    if not races or len({r['circuit'] for r in races})!=1:
        raise ValueError('Calibration requires training races from one circuit')
    selected=[(race,row) for race in races for row in clean_rows(race)]
    drivers=sorted({row['driver'] for _,row in selected})
    counts={c:sum(row['compound']==c for _,row in selected) for c in COMPOUNDS}
    if min(counts.values())<5:
        raise ValueError(f'Insufficient pooled compound coverage: {counts}')
    x=np.array([vector(row,race['totalLaps'],drivers) for race,row in selected])
    y=np.array([row['time']-fuel_penalty(row['lap'],race['totalLaps']) for race,row in selected])
    low=[40.,-8.,-8.,0.,0.,0.]+[-8.]*(len(drivers)-1)
    high=[180.,8.,8.,.8,.8,.8]+[8.]*(len(drivers)-1)
    fitted=lsq_linear(x,y,bounds=(low,high))
    if not fitted.success:
        raise RuntimeError(fitted.message)
    model=dict(circuit=races[0]['circuit'],trainRaceId='+'.join(r['id'] for r in races),
               trainRaceIds=[r['id'] for r in races],trainHash=fingerprint(races),
               totalLaps=races[-1]['totalLaps'],drivers=drivers,coefficients=fitted.x.tolist(),
               compoundSamples=counts,trainSamples=len(selected),
               residualStd=float(np.std(y-x@fitted.x)),
               ageRanges={c:[min(row['age'] for _,row in selected if row['compound']==c),
                             max(row['age'] for _,row in selected if row['compound']==c)] for c in COMPOUNDS})
    losses=[]
    for race in races:
        lookup={(row['driver'],row['lap']):row for row in race['rows']}
        for row in race['rows']:
            nxt=lookup.get((row['driver'],row['lap']+1))
            if row['pitIn'] and nxt and all(r['time'] is not None and r['age'] is not None
                    and r['status']=='1' and r['compound'] in COMPOUNDS for r in (row,nxt)):
                loss=sum(r['time']-predict(model,r,race['totalLaps']) for r in (row,nxt))
                if 8<loss<60:
                    losses.append(loss)
    if not losses:
        raise ValueError('No usable pit loss samples; refusing fallback')
    model.update(pitLoss=float(np.median(losses)),pitSamples=len(losses),
                 assumptions=['105 kg assumed starting fuel; linear burn; 0.03 s/kg fuel penalty.',
                              'Pooled compound-age slopes and driver intercepts; no year-specific car effects.',
                              'Tyre age is a wear proxy; opponent dynamics are simulator assumptions.'])
    return model

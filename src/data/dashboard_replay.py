"""Export a measured, lap-completion replay from FastF1 (no policy outputs)."""
import json
from pathlib import Path
import pandas as pd
import fastf1

def number(value):
    return None if pd.isna(value) else float(value)

def seconds(value):
    return None if pd.isna(value) else float(value.total_seconds())

def main():
    cache=Path('data/cache'); cache.mkdir(parents=True,exist_ok=True)
    fastf1.Cache.enable_cache(str(cache))
    session=fastf1.get_session(2023,'Great Britain','R')
    session.load(telemetry=False,weather=True,messages=False)
    frames=[]
    for lap in range(1,int(session.laps.LapNumber.max())+1):
        completed=session.laps[session.laps.LapNumber==lap].sort_values('Time')
        rows=[]
        leader_time=completed.iloc[0].Time if len(completed) else pd.NaT
        for _,r in completed.iterrows():
            rows.append(dict(driver=r.Driver,position=number(r.Position),lapTime=seconds(r.LapTime),gap=seconds(r.Time-leader_time),compound=r.Compound,age=number(r.TyreLife),stint=number(r.Stint),pit=not pd.isna(r.PitInTime),sectors=[seconds(r.Sector1Time),seconds(r.Sector2Time),seconds(r.Sector3Time)],trackStatus=str(r.TrackStatus)))
        frames.append(dict(lap=lap,drivers=rows))
    payload=dict(meta=dict(year=2023,race='British Grand Prix',circuit='Silverstone',source='FastF1',totalLaps=len(frames),mode='historical lap-completion replay',gapDefinition='Difference between completion timestamps for the same numbered lap; not live intervals'),frames=frames)
    out=Path('src/dashboard/public/data/silverstone-2023.json');out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(payload,allow_nan=False),encoding='utf-8')
    print(f'Exported {len(frames)} laps and {sum(len(f["drivers"]) for f in frames)} timing rows to {out}')
if __name__=='__main__': main()

"""Export offline FastF1 timing and held-out residuals for the new workstation.

Run from the repository root with: python -m src.dashboard.workstation.export_context
Does not modify the previous dashboard's datasets or research results.
"""
import json
from pathlib import Path
import fastf1
import pandas as pd
from src.research.data import CIRCUITS, clean_rows, predict

ROOT = Path(__file__).resolve().parents[3]


def main():
    fastf1.Cache.enable_cache(str(ROOT / 'data/cache'))
    fastf1.Cache.offline_mode(True)
    report = json.loads((ROOT / 'src/dashboard/public/data/research-report.json').read_text())
    result = {'runId': report['runId'], 'source': 'FastF1 cached session timing', 'circuits': {}}
    for name, event in CIRCUITS.items():
        session = fastf1.get_session(2023, event, 'R')
        session.load(telemetry=False, weather=False, messages=False)
        frames = []
        def seconds(value):
            return None if pd.isna(value) else round(value.total_seconds(), 3)
        for lap_number, frame in session.laps.groupby('LapNumber'):
            leader = frame.Time.min()
            drivers = []
            for _, row in frame.iterrows():
                drivers.append({'driver': str(row.Driver), 'position': None if pd.isna(row.Position) else int(row.Position),
                                'lapTime': seconds(row.LapTime), 'gap': seconds(row.Time - leader),
                                'compound': str(row.Compound), 'age': None if pd.isna(row.TyreLife) else int(row.TyreLife),
                                'pit': not pd.isna(row.PitInTime),
                                'sectors': [seconds(row.Sector1Time), seconds(row.Sector2Time), seconds(row.Sector3Time)]})
            frames.append({'lap': int(lap_number), 'drivers': sorted(drivers, key=lambda d: d['position'] or 99)})
        race = json.loads((ROOT / f'data/research/races/2023-{name}.json').read_text())
        model = report['calibration']['models'][name]
        residuals = [{'driver': row['driver'], 'lap': row['lap'], 'compound': row['compound'],
                      'observed': row['time'], 'predicted': predict(model, row, race['totalLaps'])}
                     for row in clean_rows(race)]
        result['circuits'][name] = {'frames': frames, 'residuals': residuals}
    destination = Path(__file__).parent / 'context.json'
    destination.write_text(json.dumps(result, allow_nan=False, separators=(',', ':')), encoding='utf8')
    print(f'Exported {destination}')


if __name__ == '__main__':
    main()

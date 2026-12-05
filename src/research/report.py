"""Rebuild statistical summaries from raw paired outcomes without retraining."""
import argparse
import json
import numpy as np
from .data import DATA, ROOT, write_json
from .experiment import paired_inference, holm


def summarize(run_name):
    output=DATA/'runs'/run_name
    report=json.loads((output/'report.json').read_text())
    raw=json.loads((output/'raw-evaluation.json').read_text())
    comparisons=[]
    seeds=sorted({r['trainingSeed'] for r in raw})
    scenarios=sorted({r['seed'] for r in raw})
    for circuit in report['calibration']['models']:
        arrays={}
        for method in ['shaped','unshaped','fixed','greedy','historical_schedule']:
            lookup={(r['trainingSeed'],r['seed']):r for r in raw if r['circuit']==circuit and r['method']==method}
            values=np.array([[lookup[s,t]['penalizedPosition'] for t in scenarios] for s in seeds])
            arrays[method]=values
            descriptive=values if method in ('shaped','unshaped') else values[:1]
            row=next(b for b in report['benchmark'] if b['circuit']==circuit and b['method']==method)
            row.update(std=float(descriptive.std(ddof=1)),independentRollouts=int(descriptive.size),
                       trainingSeeds=len(seeds) if method in ('shaped','unshaped') else 0)
        for baseline in ['fixed','greedy','historical_schedule','unshaped']:
            comparisons.append(dict(circuit=circuit,baseline=baseline,**paired_inference(arrays['shaped'],arrays[baseline])))
    holm(comparisons)
    report['comparisons']=comparisons
    write_json(output/'report.json',report)
    write_json(ROOT/'src/dashboard/public/data/research-report.json',report)
    lines=['# Initial research results', '', f'Run: `{run_name}`. Exploratory development run, not a confirmatory result.', '',
           'The field model uses sensitivity assumptions. These finishing positions cannot be compared directly with proprietary RSRL.', '',
           '| Circuit | Method | Mean position ± SD | Legal runs |', '|---|---|---:|---:|']
    for row in report['benchmark']:
        lines.append(f'| {row["circuit"]} | {row["method"]} | {row["mean"]:.2f} ± {row["std"]:.2f} | {row["legalRate"]:.0%} |')
    lines+=['','Baselines have one result per scenario; replicating them across agent seeds does not add independent samples.', '',
            '| Circuit | Baseline | Shaped minus baseline | 95% paired bootstrap CI | p | Holm p |',
            '|---|---|---:|---|---:|---:|']
    for row in comparisons:
        ci='unavailable' if row['ci95'] is None else f'[{row["ci95"][0]:.2f}, {row["ci95"][1]:.2f}]'
        lines.append(f'| {row["circuit"]} | {row["baseline"]} | {row["meanDelta"]:.2f} | {ci} | {row["pValue"]} | {row.get("holmPValue")} |')
    lines+=['','Negative differences favor the shaped agent. Three training seeds give a minimum exact two-sided sign-flip p-value of 0.25. Bootstrap intervals and the seed-level test answer differently conditioned questions and should not be treated as confirmatory with this sample size.','',
            '| Validation race | Clean laps | MAE (s) | RMSE (s) |', '|---|---:|---:|---:|']
    for row in report['calibration']['validation']:
        lines.append(f'| {row["raceId"]} | {row["n"]} | {row["mae"]:.3f} | {row["rmse"]:.3f} |')
    lines+=['','Current status: agent superiority, faster shaping convergence, improved balanced-surrogate fidelity and unseen-circuit generalization are **not established**.', '',
            'See `RESEARCH.md` for protocol changes, held-out data limitations and reproduction commands.']
    (ROOT/'RESEARCH_RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run-name',default='constrained-20260918')
    summarize(parser.parse_args().run_name)

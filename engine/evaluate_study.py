"""Lock validation choices, then evaluate the untouched simulator scenario set."""
from collections import Counter
from dataclasses import asdict
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from engine.robust_rl import load_checkpoint,rollout,score
from engine.train_rl import config_for,load_model
from engine.explainability import export
from src.research.data import ROOT,write_json,fingerprint
from src.research.planning import planned_schedule

STUDY=ROOT/'output/rl-diagnosis'


def select():
    protocol=json.loads((STUDY/'protocol.json').read_text())
    results=[]
    for name in protocol['candidate_names']:
        directory=STUDY/'sweep'/name
        metadata=json.loads((directory/'training_metadata.json').read_text())
        validations=json.loads((directory/'validation.json').read_text())
        record=next(r for r in validations if r['episode']==metadata['best_episode'])
        results.append(dict(name=name,mean_position=metadata['validation_mean_position'],
                            per_circuit=record['means'],best_episode=metadata['best_episode'],
                            trained_episodes=metadata['episodes'],steps=metadata['steps'],
                            stop_reason=metadata['stop_reason'],config=metadata['config']))
    best=results[0]
    for row in results[1:]:
        if row['mean_position']<best['mean_position']-.02:
            best=row
    result=dict(selected=best['name'],config=best['config'],candidates=results,
                rule='Lowest equal-circuit validation position; earlier candidate wins within .02')
    if (STUDY/'selection.json').exists(): raise FileExistsError('Selection already locked')
    write_json(STUDY/'selection.json',result)
    print(json.dumps(result),flush=True)


def evaluate():
    torch.set_num_threads(1)
    protocol=json.loads((STUDY/'protocol.json').read_text())
    selection=json.loads((STUDY/'selection.json').read_text())
    models=json.loads((ROOT/'models/calibration.json').read_text())['models']
    original_predictor,_=load_model(ROOT/'models/f1_dqn_model.pth')
    seeds=protocol['final_training_seeds']
    loaded=[]
    for seed in seeds:
        directory=STUDY/'final'/f'seed-{seed}'
        predictor,metadata=load_checkpoint(directory/'f1_dqn_model.pth')
        if metadata['calibration_hash']!=fingerprint(models):
            raise ValueError('Evaluation calibration differs from training')
        loaded.append((directory,predictor,metadata))
    # Deployment checkpoint chosen on validation only, before opening final data.
    selected=min(loaded,key=lambda x:x[2]['validation_mean_position'])
    lock=dict(selected_configuration=selection['selected'],representative_seed=selected[2]['seed'],
              criterion='lowest validation mean among the five final seeds, before final evaluation',
              checkpoints={str(m['seed']):hashlib.sha256((d/'f1_dqn_model.pth').read_bytes()).hexdigest() for d,p,m in loaded},
              final_scenario_seeds=protocol['final_scenario_seeds'])
    lock['original_checkpoint_sha256']=hashlib.sha256((ROOT/'models/f1_dqn_model.pth').read_bytes()).hexdigest()
    for _,_,metadata in loaded:
        training=set(range(metadata['seed']*1000000,metadata['seed']*1000000+metadata['episodes']))
        if training.intersection(protocol['final_scenario_seeds']) or training.intersection(protocol['validation_seeds']):
            raise ValueError('Training/evaluation seed overlap')
    if (STUDY/'final-lock.json').exists(): raise FileExistsError('Final scenarios have already been opened')
    write_json(STUDY/'final-lock.json',lock)
    sets=dict(development=list(range(100000000,100000050)),untouched=protocol['final_scenario_seeds'])
    output=dict(scope='Simulator scenarios on training-calibrated circuits, not real-race results',
                training_seeds=seeds,selection=selection,checkpoint_lock=lock,
                spread='Sample SD across five training-seed mean finishing positions; controls have no training-seed variance',
                evaluation_epsilon=0.,rule_age_threshold=20,sets={})
    traces=[]
    for split,scenario_seeds in sets.items():
        print(f'Evaluating {split}: {len(scenario_seeds)} scenarios per circuit',flush=True)
        circuits=[]
        for model in models:
            circuit=model['circuit']; methods={}; seed_means=[]; records=[]
            schedule=planned_schedule(model,config_for(model))['schedule']
            for directory,predictor,metadata in loaded:
                rows=[rollout(model,predictor,s,state=metadata['state_mode'],reward='shaped',trace=split=='untouched')
                      for s in scenario_seeds]
                seed_means.append(float(np.mean([r['position'] for r in rows])))
                for row in rows:
                    if row['trace'] is not None:
                        traces.append(dict(circuit=circuit,training_seed=metadata['seed'],scenario_seed=row['seed'],laps=row.pop('trace')))
                    else: row.pop('trace')
                    # Actual measured return must obey the strictly ranked identity.
                    expected=model['totalLaps']+100*(20-row['position'])+5*(7-row['position'])
                    if abs(row['return_raw']-expected)>1e-9: raise AssertionError('Reward does not rank final position')
                records.append(dict(training_seed=metadata['seed'],rows=rows))
            methods['dqn']=dict(mean=float(np.mean(seed_means)),seed_std=float(np.std(seed_means,ddof=1)),
                                seed_means=seed_means,runs=records,
                                pit_count_distribution=dict(Counter(len(r['pit_laps']) for run in records for r in run['rows'])),
                                pit_lap_distribution=dict(sorted(Counter(l for run in records for r in run['rows'] for l in r['pit_laps']).items())))
            for method in ('planner','random','rule'):
                rows=[rollout(model,None,s,method=method,schedule=schedule) for s in scenario_seeds]
                for r in rows: r.pop('trace')
                methods[method]=dict(mean=float(np.mean([r['position'] for r in rows])),
                    scenario_std=float(np.std([r['position'] for r in rows],ddof=1)),rows=rows)
            old_rows=[rollout(model,original_predictor,s,state='legacy') for s in scenario_seeds]
            for r in old_rows: r.pop('trace')
            methods['original_dqn']=dict(mean=float(np.mean([r['position'] for r in old_rows])),
                                        training_seeds=1,rows=old_rows)
            delta=methods['dqn']['mean']-methods['planner']['mean']
            circuits.append(dict(circuit=circuit,methods=methods,agent_minus_planner=delta,
                                superiority_criterion_met=bool(delta<0 and -delta>methods['dqn']['seed_std']),
                                all_legal=all(r['legal'] for run in records for r in run['rows'])))
            print(json.dumps(dict(split=split,circuit=circuit,dqn=methods['dqn']['mean'],
                  seed_std=methods['dqn']['seed_std'],planner=methods['planner']['mean'],
                  random=methods['random']['mean'],rule=methods['rule']['mean'])),flush=True)
        output['sets'][split]=dict(scenario_seeds=scenario_seeds,circuits=circuits,
            tuning_overlap=16 if split=='development' else 0)
    write_json(STUDY/'evaluation.json',output)
    with gzip.open(STUDY/'final-lap-traces.json.gz','wt',encoding='utf8') as f:
        json.dump(traces,f)
    # Archive all original root artifacts before publishing replacements.
    archive=ROOT/'models/archive/seven-feature-seed42'
    archive.mkdir(parents=True,exist_ok=False)
    for path in (ROOT/'models').iterdir():
        if path.is_file(): shutil.copy2(path,archive/path.name)
    if (ROOT/'models/source').exists(): shutil.copytree(ROOT/'models/source',archive/'source')
    directory=selected[0]
    for name in ('f1_dqn_model.pth','training_metadata.json','training_history.json','training_background.npy','validation.json'):
        shutil.copy2(directory/name,ROOT/'models'/name)
    shutil.copytree(directory/'source',ROOT/'models/source',dirs_exist_ok=True)
    write_json(ROOT/'models/evaluation.json',output)
    # Known single file, already archived; export refuses overwrite intentionally.
    (ROOT/'models/shap_explainer.joblib').unlink()
    export(ROOT/'models',background_size=32,samples=8)
    print(f'Published validation-selected seed {selected[2]["seed"]}',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('stage',choices=['select','evaluate'])
    args=parser.parse_args()
    select() if args.stage=='select' else evaluate()

"""Run independent local training processes without sharing RNG or replay."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
from pathlib import Path
import subprocess
import sys

from src.research.data import ROOT, write_json

STUDY=ROOT/'output/rl-diagnosis'


def job(name,seed,config,group):
    log=STUDY/'logs'/f'{group}-{name}.log'
    log.parent.mkdir(exist_ok=True)
    command=[sys.executable,'-m','engine.robust_rl','--output',str(STUDY/group/name),
             '--seed',str(seed),'--config',str(config)]
    with log.open('w') as stream:
        result=subprocess.run(command,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT)
    print(json.dumps(dict(run=name,group=group,exit_code=result.returncode,log=str(log))),flush=True)
    if result.returncode:
        raise RuntimeError(f'Training failed: {log}')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['remaining-sweep','final'])
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if args.stage=='remaining-sweep':
        names=['d_shaping','e_nstep','f_low_lr','g_slow_target','h_no_circuit']
        tasks=[(n,73,STUDY/'configs'/f'{n}.json','sweep') for n in names]
    else:
        protocol=json.loads((STUDY/'protocol.json').read_text())
        selection=json.loads((STUDY/'selection.json').read_text())
        config=selection['config'].copy()
        config.update(min_episodes=8000,max_episodes=20000,patience=5,epsilon_decay_steps=180000)
        path=STUDY/'configs/final.json'
        write_json(path,dict(config=config,validation_seeds=protocol['validation_seeds']))
        tasks=[(f'seed-{s}',s,path,'final') for s in protocol['final_training_seeds']]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda task:job(*task),tasks))


if __name__=='__main__':
    main()

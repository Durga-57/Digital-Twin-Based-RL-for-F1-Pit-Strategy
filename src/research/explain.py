"""Q-weighted DAGGER/VIPER distillation, TimeSHAP and simulator counterfactuals."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text

from .agent import Learner
from .data import DATA, ROOT, write_json, fingerprint
from .env import OpenRaceEnv, EnvConfig, FEATURES, ACTIONS
from .experiment import historical_schedule

TREE_FEATURES = FEATURES+[f'Previous {f.lower()}' for f in FEATURES]
PAPER_MATRIX = np.array([[4699,9,10,62],[55,0,1,2],[55,0,6,0],[180,4,0,39]])


def metrics(truth, prediction):
    labels = list(range(4))
    p,r,f,s = precision_recall_fscore_support(truth,prediction,labels=labels,zero_division=0)
    return dict(accuracy=float(np.mean(np.array(truth)==np.array(prediction))),
                macroF1=float(f1_score(truth,prediction,labels=labels,average='macro',zero_division=0)),
                confusion=confusion_matrix(truth,prediction,labels=labels).tolist(),
                perClass=[dict(action=ACTIONS[i],precision=float(p[i]),recall=float(r[i]),
                               f1=float(f[i]),support=int(s[i]),evaluable=bool(s[i])) for i in labels])


def paper_metrics():
    truth, predictions = [], []
    for i in range(4):
        for j in range(4):
            truth.extend([i]*int(PAPER_MATRIX[i,j]))
            predictions.extend([j]*int(PAPER_MATRIX[i,j]))
    return metrics(truth,predictions)


def tree_action(tree,x,mask):
    probabilities = np.zeros(4)
    probabilities[tree.classes_.astype(int)] = tree.predict_proba(x[None])[0]
    return int(np.argmax(np.where(mask,probabilities,-np.inf)))


def collect(agent,models,seeds,tree=None,mix=.5):
    x,y,w,groups,prefixes = [],[],[],[],[]
    rng=np.random.default_rng(91)
    for seed in seeds:
        for name,model in models.items():
            # Vary starting compound to expose rare decisions without relabeling test data.
            env=OpenRaceEnv(model,EnvConfig(laps=model['totalLaps'],starting_compound=seed%3,shaping=False))
            obs,_=env.reset(seed=int(seed));hidden=None;previous=obs.copy();prefix=[]
            while not env.done:
                mask=env.action_mask()
                oracle,hidden,q=agent.action(obs,mask,hidden)
                row=np.r_[obs,previous]
                prefix.append(obs.copy())
                x.append(row);y.append(oracle)
                # VIPER loss proxy: max Q minus minimum feasible Q.
                w.append(float(np.max(q[mask])-np.min(q[mask]))+1e-3)
                groups.append(f'{name}:{seed}')
                prefixes.append(np.array(prefix))
                action=tree_action(tree,row,mask) if tree is not None and rng.random()>mix else oracle
                previous=obs.copy()
                obs,_,_,_,_=env.step(action)
    return np.array(x),np.array(y),np.array(w),groups,prefixes


def distill(agent,models,balanced,iterations=4):
    all_x,all_y,all_w=[],[],[]
    tree=None
    for iteration in range(iterations):
        x,y,w,_,_=collect(agent,models,range(20000+iteration*6,20006+iteration*6),tree)
        all_x.extend(x);all_y.extend(y);all_w.extend(w)
        labels=np.array(all_y)
        weights=np.array(all_w)
        if balanced:
            counts=np.bincount(labels,minlength=4)
            weights=weights/np.maximum(1,counts[labels])
        weights=weights/weights.mean()
        tree=DecisionTreeClassifier(max_depth=5,min_samples_leaf=4,random_state=17)
        tree.fit(np.array(all_x),labels,sample_weight=weights)
    return tree, dict(iterations=iterations,samples=len(all_y),
                      classCounts=np.bincount(all_y,minlength=4).tolist(),balanced=balanced)


def temporal_explanation(agent,prefix,baseline,action,comparison,samples=128):
    # TimeSHAP 1.0.4 uses SHAP's pre-0.40 class name. Alias only that renamed
    # symbol; leave installed packages untouched. Covered by numerical tests.
    import shap.explainers._kernel as kernel
    if not hasattr(kernel,'Kernel'):
        kernel.Kernel=kernel.KernelExplainer
    from timeshap.explainer import local_event,local_feat
    def score(batch):
        with torch.no_grad():
            q,_=agent.online(torch.as_tensor(batch,dtype=torch.float32))
            return (q[:,-1,action]-q[:,-1,comparison]).numpy()[:,None]
    data=np.array(prefix)[None]
    base=np.array(baseline)[None]
    events=local_event(score,data,{'rs':17,'nsamples':samples},None,None,baseline=base,pruned_idx=0)
    features=local_feat(score,data,{'rs':17,'nsamples':samples,'feature_names':FEATURES},None,None,baseline=base,pruned_idx=0)
    base_score=float(score(np.repeat(base[None],len(prefix),axis=1))[0,0])
    value=float(score(data)[0,0])
    return dict(method='TimeSHAP 1.0.4 / full recurrent prefix, event and feature coalitions',
                action=action,comparison=comparison,output='Q(action) minus Q(alternative)',
                score=value,baseline=base_score,
                featureContributions=features.to_dict('records'),eventContributions=events.to_dict('records'),
                featureAdditivityError=abs(base_score+float(features['Shapley Value'].sum())-value),
                eventAdditivityError=abs(base_score+float(events['Shapley Value'].sum())-value),
                background='One simulator observation from a separate reference rollout, repeated across time',
                limitations='Coalition replacements may create unreachable histories. Attribution is not causality or confidence.')


def alternatives(env,agent,hidden_after_current):
    results=[]
    for action in np.flatnonzero(env.action_mask()):
        branch=copy.deepcopy(env)
        obs,_,_,_,info=branch.step(int(action))
        hidden=tuple(t.clone() for t in hidden_after_current)
        while not branch.done:
            next_action,hidden,_=agent.action(obs,branch.action_mask(),hidden)
            obs,_,_,_,info=branch.step(next_action)
        results.append(dict(action=int(action),actionName=ACTIONS[action],totalTime=info['totalTime'],
                            position=info['position'],legal=info['legal']))
    return results


def explain_run(run_name,iterations=4,samples=128,*,output=None,report=None,publish=True):
    torch.set_num_threads(1)
    output=output if output is not None else DATA/'runs'/run_name
    if report is None:
        report=json.loads((output/'report.json').read_text())
    # Fixed first seed, never select the best test-performing seed.
    checkpoint=next(t for t in report['training'] if t['shaping'])
    agent,meta=Learner.load(checkpoint['checkpoint'])
    if hashlib.sha256(open(checkpoint['checkpoint'],'rb').read()).hexdigest()!=checkpoint['sha256']:
        raise ValueError('Checkpoint content fingerprint mismatch')
    if meta['calibrationHash']!=fingerprint(report['calibration']):
        raise ValueError('Checkpoint/calibration mismatch')
    models={k:v for k,v in report['calibration']['models'].items() if k in meta['trainingCircuits']}
    ordinary,ordinary_fit=distill(agent,models,False,iterations)
    balanced,balanced_fit=distill(agent,models,True,iterations)
    x,y,_,groups,prefixes=collect(agent,models,range(30000,30012))
    ordinary_metrics=metrics(y,ordinary.predict(x))
    balanced_metrics=metrics(y,balanced.predict(x))
    # Separate final-lap constraint cases from ordinary policy decisions. A tree
    # reproducing a compulsory tyre change is not evidence of explaining learned
    # strategic timing.
    # Exact race-length test using group identity.
    forced=np.array([abs(float(prefix[-1,0])-(models[group.split(':')[0]]['totalLaps']-1)/models[group.split(':')[0]]['totalLaps'])<1e-6
                     and prefix[-1,5:8].sum()<2 for prefix,group in zip(prefixes,groups)])
    unconstrained_metrics=metrics(y[~forced],balanced.predict(x[~forced]))
    # Deployable tree action uses legality masks, but report raw fidelity so masks
    # cannot hide surrogate misclassification of rare classes.
    with open(output/'balanced-viper.pkl','wb') as f:
        pickle.dump(balanced,f)
    (output/'balanced-viper.txt').write_text(export_text(balanced,feature_names=TREE_FEATURES),encoding='utf8')
    baseline=collect(agent,models,[20000])[0][0,:len(FEATURES)]
    decisions=[]
    for case in report['decisions']:
        circuit=case['circuit']
        model=report['calibration']['models'][circuit]
        race=json.loads((DATA/'races'/f'2023-{circuit}.json').read_text())
        start,age,_=historical_schedule(race,case['driver'])
        config = (EnvConfig(**case['config']) if 'config' in case else
                  EnvConfig(laps=race['totalLaps'],driver=case['driver'],starting_compound=start,starting_age=age,shaping=False))
        env=OpenRaceEnv(model,config)
        obs,_=env.reset(seed=case['seed']);hidden=None;previous=obs.copy();prefix=[]
        temporal_count=0
        while not env.done:
            mask=env.action_mask()
            action,hidden,q=agent.action(obs,mask,hidden)
            raw_action=int(np.argmax(q))
            mandatory=env.lap==env.config.laps-1 and len(env.used)<2
            prefix.append(obs.copy())
            row=np.r_[obs,previous]
            predicted=int(balanced.predict(row[None])[0])
            alternatives_result=alternatives(env,agent,hidden)
            feasible=np.flatnonzero(mask)
            ranked=sorted(feasible,key=lambda i:q[i],reverse=True)
            temporal=None
            # Representative first pit plus one mid-race decision; avoid claiming all
            # laps have expensive TimeSHAP when only the surrogate covers all laps.
            if len(ranked)>1 and temporal_count<2 and (action>0 or env.lap==race['totalLaps']//2):
                temporal=temporal_explanation(agent,prefix,baseline,action,int(ranked[1]),samples)
                temporal_count+=1
            path=balanced.decision_path(row[None]).indices
            rules=[]
            for node in path:
                feature=int(balanced.tree_.feature[node])
                if feature>=0:
                    threshold=float(balanced.tree_.threshold[node])
                    rules.append(dict(feature=TREE_FEATURES[feature],value=float(row[feature]),
                                      operator='<=' if row[feature]<=threshold else '>',threshold=threshold))
            current=next(r for r in alternatives_result if r['action']==action)
            legal_results=[r for r in alternatives_result if r['legal']]
            best=min(legal_results,key=lambda r:r['totalTime']) if legal_results else None
            if mandatory:
                narrative=f'A different compound is compulsory to finish this dry-race simulation legally. Stay out is masked. Among the permitted compounds the agent selects {ACTIONS[action]}; this stop does not demonstrate learned strategic timing.'
            elif len(feasible)==1:
                narrative=f'{ACTIONS[action]} is the only permitted action at this decision boundary. No strategic preference can be inferred from this choice.'
            elif not current['legal']:
                narrative='This policy continuation does not complete a legal dry-race strategy. Do not treat it as a validated recommendation.'
            elif best and best['action']!=action:
                narrative=f'The agent selects {ACTIONS[action]}, but the same-seed simulation favors {best["actionName"]} by {current["totalTime"]-best["totalTime"]:.2f} s. This is evidence of policy weakness in this scenario.'
            else:
                narrative=f'The agent selects {ACTIONS[action]}. Its continuation is the fastest legal alternative tested in this single simulated scenario; robustness is not established.'
            decisions.append(dict(circuit=circuit,driver=case['driver'],lap=env.lap+1,action=action,
                                  actionName=ACTIONS[action],qValues=q.tolist(),legalActions=mask.tolist(),
                                  rawPolicyAction=raw_action,maskChangedChoice=raw_action!=action,mandatoryCompoundChange=mandatory,
                                  treeAction=predicted,treeAgrees=predicted==action,rules=rules,
                                  alternatives=alternatives_result,timeSHAP=temporal,narrative=narrative))
            previous=obs.copy()
            obs,_,_,_,_=env.step(action)
    explanation=dict(schemaVersion=1,runId=run_name,checkpointSha256=checkpoint['sha256'],
                     trainingSeed=meta['seed'],paperTable4=paper_metrics(),
                     ordinary=ordinary_metrics,balanced=balanced_metrics,
                     balancedWithoutForcedFinish=unconstrained_metrics,
                     ordinaryFit=ordinary_fit,balancedFit=balanced_fit,
                     evaluation=dict(episodes=len(set(groups)),states=len(y),split='Disjoint simulator seeds 30000..30011, oracle rollouts',
                                     forcedFinishStates=int(forced.sum()),
                                     absentClasses=[ACTIONS[i] for i in range(4) if not np.any(y==i)]),
                     treeFeatures=TREE_FEATURES,decisions=decisions,
                     limitations=['The tree sees current and previous observations; the teacher sees full history.',
                                  'Primary fidelity includes legal-action masking; forced final-lap stops are reported separately and do not establish learned pit timing.',
                                  'Zero-support classes are unevaluable, with zero included in four-class macro-F1.',
                                  'Class balance cannot manufacture rare actions missing from the teacher.',
                                  'Counterfactuals are feasible action interventions followed by the same policy, not minimal input edits.',
                                  'Counterfactual outcomes use one paired scenario; no causal real-race claim.',
                                  'Paper Table 4 is contextual; compare ordinary and balanced trees on this same oracle.'])
    write_json(output/'explanations.json',explanation)
    if publish:
        write_json(ROOT/'src/dashboard/public/data/research-explanations.json',explanation)
    print(json.dumps(dict(ordinary=ordinary_metrics,balanced=balanced_metrics),indent=2))
    return explanation


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--run-name',default='research-20260918')
    p.add_argument('--iterations',type=int,default=4)
    p.add_argument('--samples',type=int,default=128)
    args=p.parse_args()
    explain_run(args.run_name,args.iterations,args.samples)

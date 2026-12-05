"""Fresh-process verification and checksummed publication manifest."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import joblib
import numpy as np
import torch

from engine.train_rl import load_model
from engine.robust_rl import rollout
from engine.explainability import shap_values
from src.research.data import ROOT,write_json,fingerprint


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    directory=ROOT/'models'; study=ROOT/'output/rl-diagnosis'
    data=json.loads((directory/'evaluation.json').read_text())
    predictor,metadata=load_model(directory/'f1_dqn_model.pth')
    bundle=joblib.load(directory/'shap_explainer.joblib')
    shap_record=json.loads((directory/'shap_verification.json').read_text())
    assert bundle['checkpoint_sha256']==sha(directory/'f1_dqn_model.pth')
    assert bundle['feature_names']==metadata['feature_names']
    states=np.array(shap_record['states'],np.float32)
    q=predictor(states)
    np.testing.assert_allclose(bundle['explainer'].model.f(states),q,atol=1e-7,rtol=0.)
    values=shap_values(bundle['explainer'],states)
    error=float(np.max(np.abs(values.sum(axis=1)+bundle['explainer'].expected_value-q)))
    assert error<1e-6 and shap_record['max_additivity_error']<1e-6
    for name,expected in metadata['source_hashes'].items():
        assert sha(directory/'source'/name)==expected
    archive=directory/'archive/seven-feature-seed42'
    original_manifest=json.loads((archive/'manifest.json').read_text())
    for name,expected in original_manifest['files'].items():
        assert sha(archive/name)==expected
    assert sha(archive/'f1_dqn_model.pth')==data['checkpoint_lock']['original_checkpoint_sha256']
    for seed,expected in data['checkpoint_lock']['checkpoints'].items():
        assert sha(study/'final'/f'seed-{seed}'/'f1_dqn_model.pth')==expected
    assert sha(study/'evaluation.json')==sha(directory/'evaluation.json')
    models=json.loads((directory/'calibration.json').read_text())['models']
    assert fingerprint(models)==metadata['calibration_hash']
    rollouts=0
    for split,records in data['sets'].items():
        expected_seeds=records['scenario_seeds']
        assert len(expected_seeds)>=50
        for record in records['circuits']:
            methods=record['methods']; means=[]
            for run in methods['dqn']['runs']:
                assert [r['seed'] for r in run['rows']]==expected_seeds
                assert all(r['legal'] for r in run['rows'])
                means.append(float(np.mean([r['position'] for r in run['rows']])))
                rollouts+=len(run['rows'])
            np.testing.assert_allclose(np.mean(means),methods['dqn']['mean'],atol=1e-12)
            np.testing.assert_allclose(np.std(means,ddof=1),methods['dqn']['seed_std'],atol=1e-12)
            for method in ('planner','random','rule','original_dqn'):
                assert [r['seed'] for r in methods[method]['rows']]==expected_seeds
    # Replay a previously opened final case, not a new test used for tuning.
    for model,record in zip(models,data['sets']['untouched']['circuits']):
        run=next(r for r in record['methods']['dqn']['runs'] if r['training_seed']==metadata['seed'])
        actual=rollout(model,predictor,run['rows'][0]['seed'],state=metadata['state_mode'])
        expected=run['rows'][0]
        assert actual['position']==expected['position'] and actual['pit_laps']==expected['pit_laps']
        assert abs(actual['total_time']-expected['total_time'])<1e-9
    suites=ET.parse(study/'tests-after-export.xml').getroot()
    nodes=list(suites.iter('testsuite'))
    tests=sum(int(n.attrib.get('tests',0)) for n in nodes)
    failures=sum(int(n.attrib.get('failures',0))+int(n.attrib.get('errors',0)) for n in nodes)
    assert tests>=35 and failures==0
    verification=dict(tests=tests,failures=failures,fresh_process_shap_error=error,
                      exported_seed=metadata['seed'],feature_count=len(metadata['feature_names']),
                      checkpoint_sha256=sha(directory/'f1_dqn_model.pth'),
                      original_artifact_hashes_verified=True,training_snapshot_hashes_verified=True,
                      all_final_checkpoint_hashes_verified=True,common_scenario_alignment_verified=True,
                      legal_dqn_rollouts_verified=rollouts,exported_policy_replay_verified=True,
                      package_versions={p:importlib.metadata.version(p) for p in ('torch','numpy','gymnasium','shap','joblib')})
    write_json(directory/'verification.json',verification)
    write_json(study/'verification.json',verification)
    (directory/'README.md').write_text(
        f"# Current export\n\nValidation-selected training seed: {metadata['seed']}. "
        f"Observation count: {len(metadata['feature_names'])}.\n\n"
        "This is one checkpoint, not an ensemble. evaluation.json reports the full five-seed experiment; "
        "per-seed rows identify this checkpoint's own results. Simulator scenarios are not real-race results.\n\n"
        "See ../engine/README.md for state ordering, masking, training and SHAP usage, and "
        "../output/rl-diagnosis/REPORT.md for measured diagnosis and results.\n",
        encoding='utf8')
    files={p.name:sha(p) for p in directory.iterdir() if p.is_file() and p.name!='manifest.json'}
    files.update({str(p.relative_to(directory)):sha(p) for p in (directory/'source').rglob('*') if p.is_file()})
    write_json(directory/'manifest.json',dict(schema_version=2,files=files,verification=verification))
    print(json.dumps(verification),flush=True)


if __name__=='__main__':
    main()

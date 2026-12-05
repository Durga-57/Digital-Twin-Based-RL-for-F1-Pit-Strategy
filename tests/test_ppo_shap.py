import hashlib,json
from pathlib import Path
import numpy as np
import pytest
from stable_baselines3 import PPO
from src.explainability.ppo_pilot_explainer import policy_probabilities,MODEL,ROOT

def test_export_matches_saved_policy_and_reconstructs_all_outputs():
    data=json.loads((ROOT/'ppo-explanations.json').read_text())
    assert data['modelSha256']==hashlib.sha256(MODEL.read_bytes()).hexdigest()
    assert len(data['decisions'])==52
    model=PPO.load(MODEL,device='cpu')
    rows=data['decisions'];expected=policy_probabilities(model,[r['state'] for r in rows])
    actual=np.array([r['probabilities'] for r in rows])
    np.testing.assert_allclose(actual,expected,atol=1e-6)
    np.testing.assert_allclose(actual.sum(axis=1),1,atol=1e-6)
    for r in rows:
        np.testing.assert_allclose(np.array(r['baseValues'])+np.array(r['shap']).sum(axis=0),r['probabilities'],atol=1e-5)
        assert r['marginBase']+sum(r['marginContributions'])==pytest.approx(r['margin'],abs=1e-5)
        assert r['override']==(r['requestedAction']!=r['executedAction'])
        assert r['requestedAction']==int(np.argmax(r['probabilities']))

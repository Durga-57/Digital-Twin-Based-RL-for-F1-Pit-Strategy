import json
from pathlib import Path
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pandas as pd
import pytest

from src.research.verified_training import Job, scores, load_verified
from src.research.training_server import Service


def test_failure_never_becomes_ready(tmp_path):
    job = Job(tmp_path/'bad')
    with pytest.raises(ValueError):
        job.execute(episodes=1)
    status = json.loads((tmp_path/'bad/status.json').read_text())
    assert status['state']=='failed' and not status['ready']
    assert (tmp_path/'bad/error.txt').exists()
    assert not (tmp_path/'bad/verified.json').exists()


def test_restart_does_not_invent_or_adopt_training(tmp_path):
    assert Service(tmp_path).status()['state']=='not_trained'
    run = tmp_path/'interrupted'
    run.mkdir()
    (run/'status.json').write_text(json.dumps(dict(state='training',ready=False)))
    (tmp_path/'pending.json').write_text(json.dumps(dict(path=str(run))))
    status = Service(tmp_path).status()
    assert status['state']=='failed' and not status['ready']


def test_active_model_with_missing_files_fails_closed(tmp_path):
    (tmp_path/'active.json').write_text(json.dumps(dict(path=str(tmp_path/'missing'))))
    assert Service(tmp_path).status()['ready'] is False
    with pytest.raises(ValueError,match='No verified model'):
        Service(tmp_path).prediction(dict(circuit='Silverstone'))


def test_regression_scores_are_measured():
    metric = scores([1.,2.,3.],[2.,2.,2.])
    assert metric['mae']==pytest.approx(2/3)
    assert metric['rmse']==pytest.approx(np.sqrt(2/3))
    assert metric['r2']==0


def test_raw_fastf1_preprocessing_without_invented_pit_columns():
    from src.data.preprocessor import preprocess_race
    raw = pd.read_parquet('data/raw/train/2022_Bahrain.parquet')
    clean = preprocess_race(raw)
    assert len(clean)>0 and len(clean)<len(raw)
    assert clean.PitInTime.isna().all() and clean.PitOutTime.isna().all()
    assert (clean.fuel_load>=0).all()
    assert clean.deg_rate.notna().all()
    assert (clean.stint_id==clean.Stint).all()


def test_legacy_environment_cycles_every_episode(monkeypatch):
    import src.agent.trainer as trainer
    visited = []
    class Env(gym.Env):
        observation_space = gym.spaces.Box(0.,1.,shape=(1,))
        action_space = gym.spaces.Discrete(2)
        def __init__(self,episode,driver): self.driver=driver
        def reset(self,**kwargs):
            visited.append(self.driver)
            return np.zeros(1,dtype=np.float32),{}
    monkeypatch.setattr(trainer,'F1PitStrategyEnv',Env)
    episodes = [SimpleNamespace(driver=str(i)) for i in range(9)]
    env = trainer.CyclingEpisodeEnv(episodes)
    for _ in episodes: env.reset()
    assert visited==[str(i) for i in range(9)]


def test_tampered_descriptor_refuses_model(tmp_path):
    from src.research.env import FEATURES
    (tmp_path/'verified.json').write_text(json.dumps(dict(featureNames=FEATURES,artifacts={'model.pt':'bad'})))
    (tmp_path/'model.pt').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='integrity'):
        load_verified(tmp_path)


def test_start_launches_real_worker_and_rejects_duplicate_jobs(tmp_path,monkeypatch):
    import src.research.training_server as server
    calls=[]
    process=SimpleNamespace(poll=lambda:None)
    def launch(command,**kwargs):
        calls.append(command)
        return process
    monkeypatch.setattr(server.subprocess,'Popen',launch)
    service=Service(tmp_path)
    assert service.start()['state']=='queued'
    assert 'src.research.verified_training' in calls[0]
    assert service.status()['ready'] is False
    with pytest.raises(ValueError,match='already running'): service.start()
    process.poll=lambda:1
    assert service.status()['state']=='failed'


def test_legacy_evaluator_refuses_fabricated_scores(tmp_path,monkeypatch):
    import src.explainability.evaluator as evaluator
    import pickle
    monkeypatch.setattr(evaluator,'EXPLANATIONS_DIR',tmp_path)
    with pytest.raises(FileNotFoundError): evaluator.evaluate_all_validation_races()
    (tmp_path/'2023_Bahrain_HAM_shap.pkl').write_bytes(pickle.dumps({1:np.zeros(9)}))
    with pytest.raises(RuntimeError,match='Refusing fabricated'):
        evaluator.evaluate_all_validation_races()

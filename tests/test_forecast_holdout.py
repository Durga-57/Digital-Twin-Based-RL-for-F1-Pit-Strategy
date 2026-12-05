import pytest
from src.research.forecast_holdout import paired_driver_interval, metrics, verify_frozen_inputs

def test_paired_blocks_known_constant_advantage():
    rows=[dict(driver=d,observed=10.,frozen=12.,adaptive=11.) for d in ['A','A','A','B']]
    result=paired_driver_interval(rows,replicates=100)
    assert result['deltaMae']==-1.
    assert result['ci95']==[-1.,-1.]
    assert metrics(rows)['adaptive']['n']==4

def test_driver_blocks_lap_weighted_not_equal_driver_means():
    rows=[dict(driver='A',observed=0.,frozen=2.,adaptive=1.)]*3+[dict(driver='B',observed=0.,frozen=0.,adaptive=3.)]
    result=paired_driver_interval(rows,replicates=1000)
    assert result['deltaMae']==0.
    assert result['ci95']==[-1.,3.]

def test_single_block_and_empty_boundaries():
    assert paired_driver_interval([dict(driver='A',observed=0.,frozen=1.,adaptive=0.)])['ci95'] is None
    with pytest.raises(ValueError): paired_driver_interval([])

def test_locked_artifacts_still_match_protocol():
    verify_frozen_inputs()

def test_fetch_rejects_wrong_event_before_loading(monkeypatch, tmp_path):
    import fastf1
    from src.research import data
    monkeypatch.setattr(data,'ROOT',tmp_path)
    monkeypatch.setattr(fastf1.Cache,'enable_cache',lambda path: None)
    calls=[]
    def wrong(year, name, exact_match):
        calls.append((year,name,exact_match))
        return {'EventName':'Austrian Grand Prix'}
    monkeypatch.setattr(fastf1,'get_event',wrong)
    with pytest.raises(ValueError,match='Exact event identity'):
        data.fetch(2024,'Silverstone')
    assert calls==[(2024,'British Grand Prix',True)]

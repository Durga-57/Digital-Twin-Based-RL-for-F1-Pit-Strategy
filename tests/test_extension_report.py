import pytest
from src.research.extension_report import paired_matrices, METHODS

def grid():
    return [dict(circuit='Bahrain',method=m,trainingSeed=t,seed=s,penalizedPosition=5)
            for m in METHODS for t in [11,22] for s in [50000,50001]]

def test_paired_analysis_rejects_duplicates_missing_pairs_and_changed_controls():
    rows=grid()
    matrices,seeds,scenarios,_=paired_matrices(rows,'Bahrain')
    assert matrices['fixed'].shape==(2,2)
    assert seeds==[11,22] and scenarios==[50000,50001]
    with pytest.raises(ValueError,match='Duplicate'):paired_matrices(rows+[rows[0]],'Bahrain')
    with pytest.raises(ValueError,match='Incomplete'):paired_matrices(rows[:-1],'Bahrain')
    rows[-1]['penalizedPosition']=6
    with pytest.raises(ValueError,match='Control varies'):paired_matrices(rows,'Bahrain')

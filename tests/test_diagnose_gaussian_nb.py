import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from diagnose_gaussian_nb import diagnose


def test_classwise_diagnostics():
    frame = pd.DataFrame({'source_row_id': range(10), 'class': ['NRB']*5+['RB']*5,
                          'a': [1,2,3,4,5]*2, 'b': [2,4,6,8,10]*2,
                          'c': [0]*5+[1,2,3,4,5]})
    rows, pairs, summary = diagnose(frame)
    assert len(rows) == 6
    assert 'source_row_id' not in set(rows.feature)
    assert summary['NRB']['constant_features'] == ['c']
    assert summary['NRB']['shapiro_tested'] == 2
    assert summary['RB']['shapiro_tested'] == 3
    assert summary['NRB']['correlations']['pearson']['pairs_tested'] == 1
    assert summary['NRB']['correlations']['pearson']['abs_ge_0_8'] == 1
    assert len(pairs) == 8

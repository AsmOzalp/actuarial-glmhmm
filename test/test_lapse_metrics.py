import numpy as np
from actuarial_glmhmm.lapse import LapseLogit, lagged_design
from actuarial_glmhmm.metrics import action_priority_score, pr_auc, ndcg_at_fraction
from actuarial_glmhmm.bootstrap import cluster_bootstrap_indices


def test_lapse_fit_and_lagged_design():
    x = np.column_stack([np.ones(30), np.linspace(-1,1,30)])
    y = (x[:,1] > 0).astype(int)
    assert LapseLogit().fit(x,y).predict_proba(x).shape == y.shape
    assert lagged_design(x, np.zeros(30), np.ones(30)).shape == (30,4)


def test_metrics_bootstrap_determinism():
    y = np.array([0,1,0,1])
    assert 0 < pr_auc(y, [.1,.9,.2,.8]) <= 1
    assert np.isclose(ndcg_at_fraction([0,3,1,2], [0,3,1,2], .5), 1)
    assert action_priority_score([0,1,2], [.3,.2,.8]).shape == (3,)
    a = list(cluster_bootstrap_indices([1,1,2,3], n_bootstrap=3, random_state=9))
    b = list(cluster_bootstrap_indices([1,1,2,3], n_bootstrap=3, random_state=9))
    assert all(np.array_equal(i,j) for i,j in zip(a,b))

import numpy as np
import pytest
from scipy.special import logsumexp
from actuarial_glmhmm.hmm import forward_backward


def test_forward_backward_bruteforce():
    initial = np.log([.6, .4]); trans = np.log([[.7, .3], [.2, .8]])
    emissions = np.log([[.9, .1], [.3, .7]])
    result = forward_backward(initial, trans, emissions)
    joint = np.array([initial[i]+emissions[0,i]+trans[i,j]+emissions[1,j]
                      for i in range(2) for j in range(2)]).reshape(2,2)
    assert np.isclose(result.log_likelihood, logsumexp(joint))
    assert np.allclose(result.state_probabilities.sum(1), 1)
    assert np.allclose(result.transition_probabilities.sum((1,2)), 1)


def test_substochastic_transitions_and_validation():
    result = forward_backward(
        np.log([1.0]),
        np.log([[0.8]]),
        np.log([[0.5], [0.4]]),
        stochastic_transitions=False,
    )
    assert result.log_likelihood < 0

    # İki zaman adımı geçişi çalıştırır. İlk geçiş satırının toplamı
    # 0.7 olduğundan, stokastik matris olarak geçersizdir.
    with pytest.raises(ValueError):
        forward_backward(
            np.log([0.5, 0.5]),
            np.log([[0.5, 0.2], [0.2, 0.8]]),
            np.zeros((2, 2)),
        )

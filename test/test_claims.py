import numpy as np
import pytest
from actuarial_glmhmm.emissions import tweedie_logpdf
from actuarial_glmhmm.claims import TweedieGLMHMM


def test_tweedie_zero_atom_and_positive_value():
    value = tweedie_logpdf([0., 2.], [3., 3.], 1.2, 1.5)
    lam = 3**.5/(1.2*.5)
    assert np.isclose(value[0], -lam)
    assert np.isfinite(value[1])


def test_claim_model_smoke():
    rng = np.random.default_rng(5)
    xs = [np.column_stack([np.ones(4), rng.normal(size=4)]) for _ in range(8)]
    ys = [rng.gamma(2, 3, size=4) for _ in xs]
    model = TweedieGLMHMM(2, power=1.5, dispersion=2., max_iter=2, random_state=4)
    model.fit(ys, xs, closed=np.array([True, False]*4))
    assert model.is_fitted_ and model.transition_.shape == (2,3)
    assert np.allclose(model.transition_.sum(1), 1)
    assert model.predict_proba(ys[0], xs[0], closed=True).shape == (4,2)


def test_tweedie_rejects_negative_payment():
    with pytest.raises(ValueError): tweedie_logpdf([-1], [1], 1, 1.5)

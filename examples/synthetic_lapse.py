import numpy as np
from actuarial_glmhmm.simulation import simulate_lapse_dgp

rng = np.random.default_rng(42)
x = np.column_stack([np.ones(100), rng.normal(size=100)])
y, probability = simulate_lapse_dgp(x, np.zeros(100), np.zeros(100), beta=np.array([0., .3]),
                                    cost_effect=.1, reserve_effect=.2, seed=7)
print("Synthetic event fraction:", y.mean())

import numpy as np
from actuarial_glmhmm.hmm import forward_backward

result = forward_backward(np.log([.5, .5]), np.log([[.9, .1], [.2, .8]]),
                          np.log([[.8, .2], [.3, .7], [.6, .4]]))
print("log likelihood:", result.log_likelihood)
print("posterior states:\n", result.state_probabilities)

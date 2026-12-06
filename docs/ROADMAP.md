# Roadmap aligned with the proposal

## Initial implementation
- [x] Package metadata, tests and documented research limitations.
- [x] Log-domain forward-backward with variable sequence length and sub-stochastic active transition support.
- [x] Experimental fixed-parameter Tweedie claims HMM with explicit terminal closure and right censoring.
- [x] Pooled logistic lapse helper, lagged design, APS ranking metrics and cluster resampling primitive.

## Remaining milestones
1. Independently validate Tweedie density, derivatives and EM; implement multi-start, ESS and canonical state ordering.
2. Implement source-state multinomial transition models and evaluate terminal-hazard/censoring likelihood.
3. Add CRPS, rolling-origin evaluation, calibration/tail diagnostics and paired claim/customer block bootstrap.
4. Add documented user-supplied ICHSM and Guillen adapters; do not commit restricted datasets.
5. Implement risk-set/power analysis and Modül B real-data comparison with strictly lagged predictors.
6. Implement Hybrid-DGP with held-out replications, calibration-only transformations and null-scenario checks.
7. Implement full two-stage bootstrap, APS calibration/held-out evaluation and explicitly justified IBNR layer.
8. Profile CPU reference and only then add optional GPU with numerical-equivalence tests; publish reproducible notebooks/API docs.

Roadmap items are not implemented results. Do not claim proposal target sample sizes, accuracy improvements, test coverage, scientific hypotheses, or paper submissions as achieved.

# hmc-numpy

Hamiltonian Monte Carlo in pure NumPy: hand-written gradients for every target, a leapfrog integrator, dual-averaging step size adaptation, a diagonal mass matrix estimated during warmup, and jittered trajectory lengths. A tuned random-walk Metropolis runs alongside as the baseline.

## What is in the box

- `hmc/targets.py`: three targets with exact log densities and hand-written gradients. A correlated Gaussian (rho 0.9), a banana-shaped density, and a Bayesian logistic regression posterior on synthetic data, whose exact Hessian also gives the Laplace approximation.
- `hmc/hmc.py`: leapfrog, the HMC transition, Hoffman-Gelman dual averaging, and a two-phase warmup: half the warmup adapts the step size under a unit mass, the sample variances from that phase become a diagonal mass, then the step size is re-adapted around it. Random-walk Metropolis with an adapted proposal scale lives here too.
- `hmc/ess.py`: effective sample size from FFT autocorrelations, using Geyer's initial positive sequence.
- `experiments/run_experiments.py`: every number below comes from this script. It writes the figures in `assets/` and `results.json`.
- `tests/`: nine tests, including central finite-difference checks of all three target gradients, leapfrog momentum-flip reversibility, the quadratic energy error of the integrator at fixed trajectory time, and posterior recovery on all three targets.

## What the runs show

**Acceptance versus step size** (`assets/acceptance.png`): with 15-step trajectories on the correlated Gaussian, mean acceptance falls smoothly from 0.999 at step 0.05 to 0.80 at 0.6, then falls off a cliff: at 0.8 the trajectories diverge and nothing is accepted. The smooth part is the quadratic energy error of the leapfrog integrator, which the fixed-trajectory-time test checks directly (the error grows by roughly four per doubled step).

**Trajectory length has to be jittered** (`assets/results.json`, key `step_jitter`): with a fixed 15-step trajectory on the logistic posterior, the sampler lands back near where it started, because the trajectory overshoots the half period of the preconditioned Gaussian. Effective sample sizes collapse to between 271 and 378 out of 4000 draws. Jittering the number of leapfrog steps uniformly over 1 to 15 at the same gradient budget gives 2766 to 3505. About eight times the effective samples for one extra random draw per iteration.

**Matched gradient budgets** (`assets/ess.png`): 90,000 gradient evaluations per sampler per target, scored by ESS per 1,000 evaluations on the worst coordinate.

| target | HMC, adapted mass | HMC, unit mass | Metropolis |
| --- | --- | --- | --- |
| correlated Gaussian | 50.0 | 50.0 | 20.2 |
| banana | 17.9 | 32.7 | 36.3 |
| logistic posterior | 34.6 | 40.7 | 31.7 |

## Honest caveats

- Tuned Metropolis is a strong baseline at this scale. HMC's clear win here is on the strongly correlated Gaussian (2.5x per gradient evaluation); on the banana and the logistic posterior it ties or trails slightly. The margin should grow where each gradient evaluation costs real compute, which these three cheap targets do not measure: everything here is compared in effective samples per evaluation, not wall clock.
- The mass matrix comes from sample variances over the second quarter of the first warmup phase, which is crude. It was enough on these targets; nothing here claims it generalizes.
- The logistic posterior's generative model includes an intercept, and the check against ground truth is the sampler's mean and covariance against the Newton MAP and the exact-Hessian Laplace approximation, not against the weights used to generate the data.

## Running it

```
pip install numpy matplotlib pytest
python -m pytest tests/ -q
python experiments/run_experiments.py
```

The experiment run takes about a minute on a laptop.

MIT license. Targets are `b=0.1, s2=4` for the banana and `n=120, seed=7, prior_var=4` for the logistic posterior, so the tables above reproduce exactly.

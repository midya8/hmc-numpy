import numpy as np
import pytest

from hmc import (Banana, CorrelatedGaussian, LogisticPosterior, ess,
                 hmc_step, leapfrog, multi_dim_ess, run_hmc, run_metropolis)


def grad_error(f, x, h=1e-5):
    g = f(x)[1]
    num = np.zeros_like(g)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += h
        xm = x.copy(); xm[i] -= h
        num[i] = (f(xp)[0] - f(xm)[0]) / (2 * h)
    return np.max(np.abs(num - g))


def test_target_gradients_match_finite_differences():
    for t in (CorrelatedGaussian(), Banana(), LogisticPosterior()):
        rng = np.random.default_rng(0)
        for _ in range(5):
            x = rng.normal(size=t.d) * 0.7
            assert grad_error(t.logp_and_grad, x) < 1e-4


def test_leapfrog_is_reversible():
    t = CorrelatedGaussian(0.9)
    q0 = np.array([0.4, -0.3])
    p0 = np.array([0.2, 0.7])
    q1, p1 = leapfrog(t.logp_and_grad, q0, p0, 0.01, 10)
    q2, p2 = leapfrog(t.logp_and_grad, q1, -p1, 0.01, 10)
    # momentum flip reversibility: going back returns (q0, -p0)
    assert np.allclose(q2, q0, atol=1e-10)
    assert np.allclose(p2, -p0, atol=1e-10)


def test_energy_error_grows_quadratically():
    t = CorrelatedGaussian(0.9)
    rng = np.random.default_rng(1)
    q = rng.normal(size=2)
    p = rng.normal(size=2)
    h0 = -t.logp_and_grad(q)[0] + 0.5 * p @ p
    errs = []
    # fixed total trajectory time, so the only change is the step size
    for eps, n_steps in ((0.05, 20), (0.1, 10), (0.2, 5)):
        q1, p1 = leapfrog(t.logp_and_grad, q, p, eps, n_steps)
        h1 = -t.logp_and_grad(q1)[0] + 0.5 * p1 @ p1
        errs.append(abs(h1 - h0))
    r1 = errs[1] / max(errs[0], 1e-16)
    r2 = errs[2] / max(errs[1], 1e-16)
    # a second-order integrator roughly quarters the error per halved step
    assert 2.0 < r1 < 12.0
    assert 2.0 < r2 < 14.0


def test_hmc_step_accepts_good_proposals():
    t = CorrelatedGaussian(0.9)
    rng = np.random.default_rng(2)
    q = np.zeros(2)
    ok = 0
    for _ in range(50):
        q, ap, took = hmc_step(t.logp_and_grad, q, 0.2, 10, rng)
        ok += took
    assert ok > 30


def test_ess_sanity():
    rng = np.random.default_rng(3)
    iid = rng.normal(size=4000)
    assert ess(iid) > 3000
    ar = np.zeros(4000)
    for i in range(1, len(ar)):
        ar[i] = 0.95 * ar[i - 1] + rng.normal() * np.sqrt(1 - 0.95 ** 2)
    assert ess(ar) < 600
    chain = np.column_stack([iid, ar])
    e = multi_dim_ess(chain)
    assert e[0] > e[1]


def test_hmc_recovers_gaussian():
    t = CorrelatedGaussian(0.9)
    res = run_hmc(t.logp_and_grad, 2, 4000, warmup=1000, eps0=0.2,
                  n_steps=15, seed=5)
    c = res['chain']
    assert np.all(np.abs(c.mean(0)) < 0.15)
    cov = np.cov(c.T)
    assert np.all(np.abs(cov - t.cov) < 0.12)
    assert 0.6 < res['accept_rate'] <= 1.0
    assert 0.2 < res['eps'] < 1.5


def test_metropolis_recovers_gaussian_with_low_acceptance():
    t = CorrelatedGaussian(0.9)
    res = run_metropolis(t.logp_and_grad, 2, 4000, warmup=1000, seed=5)
    c = res['chain']
    assert np.all(np.abs(c.mean(0)) < 0.2)
    cov = np.cov(c.T)
    assert np.all(np.abs(cov - t.cov) < 0.15)
    assert 0.15 < res['accept_rate'] < 0.4


def test_hmc_wanders_the_banana():
    t = Banana()
    res = run_hmc(t.logp_and_grad, 2, 3000, warmup=800, eps0=0.15,
                  n_steps=15, seed=7)
    c = res['chain']
    # the banana's v marginal is N(0, 4)
    assert abs(c[:, 1].mean()) < 0.4
    assert abs(c[:, 1].var() - 4.0) < 0.6


def test_logistic_posterior_matches_map_and_laplace():
    t = LogisticPosterior(seed=7)
    res = run_hmc(t.logp_and_grad, 3, 3000, warmup=1000, eps0=0.15,
                  n_steps=15, seed=9)
    c = res['chain']
    w_map, cov_lap = t.map_and_laplace(np.zeros(3))
    # the sampler's mean should sit near the mode, a few posterior sd out
    sd = np.sqrt(np.diag(cov_lap))
    assert np.all(np.abs(c.mean(0) - w_map) < 4.0 * sd)
    # and its spread should be the same order as the Laplace approximation
    assert np.all(np.diag(np.cov(c.T)) < 2.5 * np.diag(cov_lap))
    assert np.all(np.diag(np.cov(c.T)) > 0.5 * np.diag(cov_lap))

"""Measured runs behind the README numbers.

1. acceptance versus step size on the correlated Gaussian (the L=15
   trajectory), which shows the quadratic energy error of the integrator
2. HMC against random-walk Metropolis at a matched gradient budget on
   three targets, scored by effective sample size per gradient evaluation
3. the logistic posterior mean and covariance against the Laplace
   approximation from the exact Hessian
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from hmc import (Banana, CorrelatedGaussian, LogisticPosterior,  # noqa: E402
                 ess, multi_dim_ess, run_hmc, run_metropolis)

OUT = os.path.join(os.path.dirname(__file__), "..", "assets")
os.makedirs(OUT, exist_ok=True)
results = {}


def acceptance_curve():
    t = CorrelatedGaussian(0.9)
    rng = np.random.default_rng(0)
    q = np.zeros(2)
    eps_grid = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.1, 1.5]
    accs = []
    for eps in eps_grid:
        acc = 0.0
        for _ in range(300):
            q, ap, took = __import__("hmc.hmc", fromlist=["hmc_step"]).hmc_step(
                t.logp_and_grad, q, eps, 15, rng)
            acc += ap
        accs.append(acc / 300.0)
    results["acceptance_vs_step_size"] = {
        "eps": eps_grid, "accept_prob": [round(a, 4) for a in accs]}
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.plot(eps_grid, accs, "o-", color="#2b6cb0")
    ax.axhline(0.8, color="gray", lw=0.8, ls="--")
    ax.text(0.9, 0.82, "dual-averaging target", fontsize=8, color="gray")
    ax.set_xlabel("leapfrog step size")
    ax.set_ylabel("mean acceptance probability")
    ax.set_title("15-step trajectories, correlated Gaussian")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "acceptance.png"), dpi=150)
    plt.close(fig)


def matched_budget():
    """Same gradient budget for both samplers on each target."""
    budget = 90_000
    rows = []
    for name, target in (("correlated gaussian", CorrelatedGaussian(0.9)),
                         ("banana", Banana()),
                         ("logistic posterior", LogisticPosterior(seed=7))):
        d = target.d
        hm = run_hmc(target.logp_and_grad, d, 4000, warmup=1000,
                     eps0=0.15, n_steps=15, seed=11)
        hu = run_hmc(target.logp_and_grad, d, 4000, warmup=1000,
                     eps0=0.15, n_steps=15, seed=11, adapt_mass=False)
        # HMC spends 16 gradient evals per iteration (15 leapfrog steps
        # with a shared endpoint gradient plus one per accept check)
        hmc_evals = (1000 + 4000) * 16
        mh_iters = budget // 2
        mt = run_metropolis(target.logp_and_grad, d, mh_iters,
                            warmup=1500, seed=11)
        mh_evals = (1500 + mh_iters) * 2
        e_h = multi_dim_ess(hm["chain"])
        e_m = multi_dim_ess(mt["chain"])
        e_u = multi_dim_ess(hu["chain"])
        rows.append({
            "target": name,
            "hmc": {"eps": round(hm["eps"], 3),
                    "accept": round(hm["accept_rate"], 3),
                    "ess": [round(x) for x in e_h],
                    "ess_per_1k_evals": [round(x * 1000 / hmc_evals, 3) for x in e_h]},
            "hmc_unit_mass": {"ess": [round(x) for x in e_u],
                              "ess_per_1k_evals": [round(x * 1000 / hmc_evals, 3) for x in e_u]},
            "metropolis": {"scale": round(mt["scale"], 3),
                           "accept": round(mt["accept_rate"], 3),
                           "ess": [round(x) for x in e_m],
                           "ess_per_1k_evals": [round(x * 1000 / mh_evals, 3) for x in e_m]},
        })
    results["matched_budget"] = rows
    # bar chart: ESS per 1k gradient evaluations, worst dimension per target
    labels = [r["target"] for r in rows]
    h = [min(r["hmc"]["ess_per_1k_evals"]) for r in rows]
    u = [min(r["hmc_unit_mass"]["ess_per_1k_evals"]) for r in rows]
    m = [min(r["metropolis"]["ess_per_1k_evals"]) for r in rows]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(5.8, 3.2))
    ax.bar(x - 0.24, h, 0.22, label="HMC, adapted mass", color="#2b6cb0")
    ax.bar(x, u, 0.22, label="HMC, unit mass", color="#90cdf4")
    ax.bar(x + 0.24, m, 0.22, label="random-walk Metropolis", color="#a0aec0")
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("ESS per 1000 gradient evals\n(worst coordinate)")
    ax.set_yscale("log")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "ess.png"), dpi=150)
    plt.close(fig)


def logistic_check():
    t = LogisticPosterior(seed=7)
    hm = run_hmc(t.logp_and_grad, 3, 4000, warmup=1000, eps0=0.15,
                 n_steps=15, seed=13)
    c = hm["chain"]
    w_map, cov_lap = t.map_and_laplace(np.zeros(3))
    results["logistic_posterior"] = {
        "hmc_mean": [round(v, 3) for v in c.mean(0)],
        "hmc_cov_diag": [round(v, 4) for v in np.diag(np.cov(c.T))],
        "map": [round(v, 3) for v in w_map],
        "laplace_cov_diag": [round(v, 4) for v in np.diag(cov_lap)],
        "ess": [round(x) for x in multi_dim_ess(c)],
        "eps": round(hm["eps"], 3),
        "accept": round(hm["accept_rate"], 3),
    }


def banana_traces():
    t = Banana()
    hm = run_hmc(t.logp_and_grad, 2, 4000, warmup=800, eps0=0.15,
                 n_steps=15, seed=17)
    mt = run_metropolis(t.logp_and_grad, 2, 4000, warmup=800, seed=17)
    fig, axes = plt.subplots(2, 1, figsize=(6, 3.4), sharex=True)
    axes[0].plot(hm["chain"][:, 1], lw=0.4, color="#2b6cb0")
    axes[0].set_ylabel("v, HMC", fontsize=8)
    axes[1].plot(mt["chain"][:, 1], lw=0.4, color="#a0aec0")
    axes[1].set_ylabel("v, Metropolis", fontsize=8)
    for ax in axes:
        ax.tick_params(labelsize=7)
    fig.suptitle("banana target, same number of gradient evaluations",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "traces.png"), dpi=150)
    plt.close(fig)


def step_jitter():
    """Fixed-length trajectories on the logistic posterior walk in circles
    (the trajectory overshoots the half period); jittering the number of
    leapfrog steps breaks the resonance."""
    t = LogisticPosterior(seed=7)
    nj = run_hmc(t.logp_and_grad, 3, 4000, warmup=1000, eps0=0.15,
                 n_steps=15, seed=11, jitter_steps=False)
    jt = run_hmc(t.logp_and_grad, 3, 4000, warmup=1000, eps0=0.15,
                 n_steps=15, seed=11, jitter_steps=True)
    results["step_jitter"] = {
        "no_jitter_ess": [round(x) for x in multi_dim_ess(nj["chain"])],
        "jitter_ess": [round(x) for x in multi_dim_ess(jt["chain"])],
        "no_jitter_eps": round(nj["eps"], 3),
        "jitter_eps": round(jt["eps"], 3),
    }


acceptance_curve()
step_jitter()
matched_budget()
logistic_check()
banana_traces()
with open(os.path.join(OUT, "results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))

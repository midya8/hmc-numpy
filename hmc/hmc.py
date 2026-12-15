"""Hamiltonian Monte Carlo with a leapfrog integrator and dual-averaging
step size adaptation, plus a random-walk Metropolis baseline."""
import numpy as np


def leapfrog(logp_and_grad, q, p, eps, n_steps, mass=1.0):
    """Standard leapfrog: half a momentum kick, n_steps position and
    momentum half steps, and returns (q, p). mass is a scalar or a
    per-dimension vector (the inverse of the estimated variances)."""
    q = q.copy()
    p = p.copy()
    logp, g = logp_and_grad(q)
    m = mass if np.ndim(mass) else np.array(mass)
    p = p + 0.5 * eps * g
    for i in range(n_steps):
        q = q + eps * p / m
        logp, g = logp_and_grad(q)
        if i < n_steps - 1:
            p = p + eps * g
    p = p + 0.5 * eps * g
    return q, p


def hmc_step(logp_and_grad, q, eps, n_steps, rng, mass=1.0):
    """One HMC transition. Returns (new point, accept prob, accepted)."""
    m = np.broadcast_to(np.asarray(mass, dtype=float), q.shape[0])
    p0 = rng.normal(size=q.shape[0]) * np.sqrt(m)
    current_logp, _ = logp_and_grad(q)
    h0 = -current_logp + 0.5 * np.sum(p0 * p0 / m)
    q1, p1 = leapfrog(logp_and_grad, q, p0, eps, n_steps, mass)
    logp1, _ = logp_and_grad(q1)
    h1 = -logp1 + 0.5 * np.sum(p1 * p1 / m)
    # negative energy differences: accept prob = min(1, exp(h0 - h1))
    delta = h0 - h1
    if not np.isfinite(delta):
        accept_prob = 0.0
    else:
        accept_prob = min(1.0, np.exp(min(0.0, delta)))
    take = rng.uniform() < accept_prob
    return (q1 if take else q), accept_prob, take


def _dual_averaging(eps0, target=0.8, gamma=0.05, t0=10.0, kappa=0.75):
    """Hoffman-Gelman dual averaging state."""
    state = {"mu": np.log(10.0 * eps0), "log_eps_bar": 0.0, "h_bar": 0.0,
             "t": 0, "target": target, "gamma": gamma, "t0": t0,
             "kappa": kappa}
    return state


def _da_update(state, accept_prob):
    state["t"] += 1
    t = state["t"]
    eta = 1.0 / (t + state["t0"])
    state["h_bar"] = (1.0 - eta) * state["h_bar"] + eta * (state["target"] - accept_prob)
    log_eps = state["mu"] - np.sqrt(t) / state["gamma"] * state["h_bar"]
    w = t ** (-state["kappa"])
    state["log_eps_bar"] = w * log_eps + (1.0 - w) * state["log_eps_bar"]
    return np.exp(log_eps), np.exp(state["log_eps_bar"])


def run_hmc(logp_and_grad, d, n_samples, warmup=1500, eps0=0.1, n_steps=20,
            seed=0, target_accept=0.8, adapt_mass=True, jitter_steps=True):
    """Warmup in two phases: the first half adapts the step size with a
    unit mass, then the per-dimension sample variances seen so far become
    a diagonal mass matrix and the second half re-adapts the step size
    around the new one. Returns the chain, the adapted step size, the
    mass used after warmup, and the post-warmup acceptance rate."""
    rng = np.random.default_rng(seed)
    eps = eps0
    q = np.zeros(d)
    mass = np.ones(d)
    chain = np.empty((n_samples, d))
    da_a = _dual_averaging(eps0, target=target_accept)
    history = []
    phase_a = warmup // 2
    accepted = 0
    with np.errstate(over="ignore", invalid="ignore"):
          for i in range(warmup + n_samples):
            n_leap = int(rng.integers(1, n_steps + 1)) if jitter_steps else n_steps
            q, accept_prob, took = hmc_step(logp_and_grad, q, eps, n_leap, rng,
                                            mass)
            if i < warmup:
                if i < phase_a:
                    history.append(q.copy())
                    eps, _ = _da_update(da_a, accept_prob)
                elif i == phase_a:
                    if adapt_mass:
                        var = np.var(np.array(history[-phase_a // 2:]), axis=0)
                        var = np.clip(var, 1e-3, 1e3)
                        mass = 1.0 / var
                    da_b = _dual_averaging(eps, target=target_accept)
                    eps, _ = _da_update(da_b, accept_prob)
                else:
                    eps, _ = _da_update(da_b, accept_prob)
            else:
                if i == warmup:
                    eps = float(np.exp(da_b["log_eps_bar"]))
                j = i - warmup
                chain[j] = q
                accepted += 1 if took else 0
    return {"chain": chain, "eps": float(np.exp(da_b["log_eps_bar"])),
            "accept_rate": accepted / n_samples, "mass": mass,
            "n_samples": n_samples}


def run_metropolis(logp_and_grad, d, n_samples, warmup=1500, scale=0.5,
                   seed=0):
    """Random-walk Metropolis with a Gaussian proposal whose scale is
    adapted during warmup toward a 0.234 acceptance rate."""
    rng = np.random.default_rng(seed)
    log_scale = np.log(scale)
    q = np.zeros(d)
    cur, _ = logp_and_grad(q)
    chain = np.empty((n_samples, d))
    accepts = 0
    for i in range(warmup + n_samples):
        prop = q + np.exp(log_scale) * rng.normal(size=d)
        lp, _ = logp_and_grad(prop)
        if np.log(rng.uniform()) < lp - cur:
            q, cur = prop, lp
            acc = 1.0
        else:
            acc = 0.0
        if i < warmup:
            log_scale += (acc - 0.234) / (i + 1) ** 0.6
        else:
            chain[i - warmup] = q
            accepts += acc
    return {"chain": chain, "scale": float(np.exp(log_scale)),
            "accept_rate": accepts / n_samples, "n_samples": n_samples}

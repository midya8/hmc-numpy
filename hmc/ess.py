"""Effective sample size from autocorrelation, Geyer initial positive
sequence style."""
import numpy as np


def ess(x):
    """ESS of a 1-D chain. Autocorrelations come from an FFT; positive
    pairs rho_{2k} + rho_{2k+1} are summed while they stay positive."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    xc = x - x.mean()
    # pad to a power of two for the FFT
    m = 1
    while m < 2 * n:
        m *= 2
    f = np.fft.rfft(xc, m)
    acov = np.fft.irfft(f * np.conj(f), m)[:n].real
    if acov[0] <= 0:
        return float(n)
    rho = acov / acov[0]
    total = 0.0
    k = 0
    while 2 * k + 1 < n:
        pair = rho[2 * k] + rho[2 * k + 1]
        if pair <= 0:
            break
        total += pair
        k += 1
    tau = 1.0 + 2.0 * max(total - rho[0], 0.0)
    return float(min(n, n / tau))


def multi_dim_ess(chain):
    """ESS per column of a (n, d) chain."""
    return [ess(chain[:, j]) for j in range(chain.shape[1])]

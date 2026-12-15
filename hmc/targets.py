"""Log densities and their hand-written gradients.

Every target returns (logp, grad) at a point x of shape (d,) and exposes the
dimension. The gradients are written out by hand; tests check them against
central finite differences.
"""
import numpy as np


class CorrelatedGaussian:
    """Zero-mean Gaussian with unit scales and correlation rho."""

    def __init__(self, rho=0.9):
        self.rho = rho
        self.d = 2
        self.cov = np.array([[1.0, rho], [rho, 1.0]])
        self.prec = np.linalg.inv(self.cov)

    def logp_and_grad(self, x):
        g = -self.prec @ x
        return -0.5 * x @ self.prec @ x, g


class Banana:
    """A banana-shaped density built the cheap way.

    v ~ N(0, s2), u | v ~ N(b * (v^2 - s2), 1). The joint is the usual
    banana of Haario et al. The gradient falls out of the two terms.
    """

    def __init__(self, b=0.1, s2=4.0):
        self.b, self.s2 = b, s2
        self.d = 2

    def logp_and_grad(self, x):
        u, v = x
        c = self.b * (v * v - self.s2)
        logp = -0.5 * (v * v) / self.s2 - 0.5 * (u - c) ** 2
        du = -(u - c)
        dv = -v / self.s2 + 2.0 * self.b * v * (u - c)
        return logp, np.array([du, dv])


class LogisticPosterior:
    """Bayesian logistic regression posterior on synthetic 2-feature data.

    Coefficients [w0, w1, w2] with an intercept row built into X. Prior is
    N(0, 4 I). logp is the exact posterior up to a constant and the gradient
    is written out term by term.
    """

    def __init__(self, n=120, seed=7, prior_var=4.0):
        rng = np.random.default_rng(seed)
        self.X = rng.normal(size=(n, 2))
        w_true = np.array([1.0, -2.0])
        logits = 1.0 + self.X @ w_true
        p = 1.0 / (1.0 + np.exp(-logits))
        self.y = (rng.uniform(size=n) < p).astype(float)
        self.d = 3
        self.prior_var = prior_var
        # rows of X with a 1 for the intercept
        self.Xd = np.column_stack([np.ones(n), self.X])

    def logp_and_grad(self, w):
        z = self.Xd @ w
        # stable log-sigmoid terms
        logp_lik = np.sum(self.y * -np.logaddexp(0.0, -z)
                          + (1.0 - self.y) * -np.logaddexp(0.0, z))
        logp_prior = -0.5 * (w @ w) / self.prior_var
        logp = logp_lik + logp_prior
        p = 1.0 / (1.0 + np.exp(-z))
        g_lik = self.Xd.T @ (self.y - p)
        g_prior = -w / self.prior_var
        return logp, g_lik + g_prior

    def map_and_laplace(self, w0, steps=200, lr=0.5):
        """Newton descent on the negative log posterior, then the Laplace
        covariance from the exact Hessian."""
        w = w0.copy()
        for _ in range(steps):
            _, g = self.logp_and_grad(w)
            p = 1.0 / (1.0 + np.exp(-(self.Xd @ w)))
            W = p * (1.0 - p)
            H = self.Xd.T @ (W[:, None] * self.Xd) + np.eye(self.d) / self.prior_var
            w = w + np.linalg.solve(H, g)
        p = 1.0 / (1.0 + np.exp(-(self.Xd @ w)))
        W = p * (1.0 - p)
        H = self.Xd.T @ (W[:, None] * self.Xd) + np.eye(self.d) / self.prior_var
        return w, np.linalg.inv(H)

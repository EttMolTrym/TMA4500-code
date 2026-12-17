import numpy as np  # type: ignore[reportMissingImports]
from scipy.signal import lfilter

class Euler_Maruyama:
    def __init__(self, T=1, lamb=2, mu=1, Xzero=1, N=500, seed=123):
        self.T = T
        self.lamb = lamb
        self.mu = mu
        self.Xzero = Xzero
        self.N = N
        self.dt = T / N

        self.rng = np.random.default_rng(seed)

        # Brownian increments
        self.dW = np.sqrt(self.dt) * self.rng.standard_normal(N)

        # Brownian path
        self.W = np.concatenate(([0], np.cumsum(self.dW)))

        # Time grid
        self.t = np.linspace(0, T, N + 1)

    def solve(self):
        """
        Euler-Maruyama approximation of
        dX = lambda * X dt + mu * X dW
        """

        X = np.zeros(self.N + 1)
        X[0] = self.Xzero

        for n in range(self.N):
            X[n + 1] = (X[n] + self.lamb * X[n] * self.dt + self.mu * X[n] * self.dW[n])

        return X

    
    def exact_solution(self):
        Xtrue = self.Xzero * np.exp((self.lamb - 0.5 * self.mu**2) * self.t + self.mu * self.W)

        return Xtrue

class Ornstein_Uhlenbeck:
    def __init__(self, T=1, lamb=2, sigma=1, eta0=0, N=500, seed=123):
        self.T = T
        self.lamb = lamb
        self.sigma = sigma
        self.N = N
        self.dt = T / N
        self.rng = np.random.default_rng(seed)

        # Remember whether eta0 should be redrawn per run in Monte Carlo
        self.eta0_random = isinstance(eta0, str) and eta0 == "random"
        if self.eta0_random:
            # stationary distribution N(0, sigma^2 / (2*lamb))
            self.eta0 = (sigma / np.sqrt(2 * lamb)) * self.rng.standard_normal()
        else:
            self.eta0 = eta0

        self.dW = np.sqrt(self.dt) * self.rng.standard_normal(N)
        self.W = np.concatenate(([0], np.cumsum(self.dW)))
        self.t = np.linspace(0, T, N + 1)

    def solve(self):
        eta = np.zeros(self.N + 1)
        tau = np.zeros(self.N + 1)
        eta[0] = self.eta0

        for n in range(1,self.N +1):
            eta[n] = eta[n-1] - self.lamb*eta[n-1] *self.dt + self.sigma * self.dW[n-1]
            tau[n] = tau[n-1] + self.dt +self.dt/2 * (eta[n-1] +eta[n])
        return eta, tau

    def solve_monte_carlo(self, N_runs):
        # Brownian increments, shape (N, N_runs)
        dW = np.sqrt(self.dt) * self.rng.standard_normal((self.N, N_runs))

        # Independent initial condition per run
        if self.eta0_random:
            eta0 = (self.sigma / np.sqrt(2 * self.lamb)) * self.rng.standard_normal(N_runs)
        else:
            eta0 = np.full(N_runs, self.eta0, dtype=float)

        # eta[n] = a*eta[n-1] + sigma*dW[n-1]  (AR(1), filtered along time axis)
        a = 1.0 - self.lamb * self.dt
        eta_full = np.empty((self.N + 1, N_runs))
        eta_full[0] = eta0
        eta_full[1:], _ = lfilter(
            [1.0], [1.0, -a], self.sigma * dW, axis=0, zi=(a * eta0)[None, :]
        )

        # tau[n] = tau[n-1] + dt + dt/2*(eta[n-1] + eta[n])  ->  cumulative sum
        increments = self.dt * (1.0 + 0.5 * (eta_full[:-1] + eta_full[1:]))
        tau_full = np.zeros_like(eta_full)
        np.cumsum(increments, axis=0, out=tau_full[1:])

        return eta_full, tau_full

    def solve_exact(self):
        eta = np.zeros(self.N + 1)
        tau = np.zeros(self.N + 1)

        eta[0] = self.eta0

        Z = self.rng.standard_normal(self.N)

        exp_factor = np.exp(-self.lamb * self.dt)

        noise_factor = self.sigma * np.sqrt(
            (1 - np.exp(-2 * self.lamb * self.dt))
            / (2 * self.lamb)
        )

        for n in range(self.N):
            eta[n+1] = (
                exp_factor * eta[n]
                + noise_factor * Z[n]
            )

            tau[n+1] = (
                tau[n]
                + self.dt
                + self.dt / 2 * (eta[n] + eta[n+1])
            )

        return eta, tau
"""Linear KdV profiles at a common time T, using the project's OU solver."""
import numpy as np
import matplotlib.pyplot as plt

try:
    from EM import Ornstein_Uhlenbeck
except ModuleNotFoundError as exc:
    if exc.name != "EM":
        raise
    from OU import Ornstein_Uhlenbeck

T = 5
lamb = 2
sigmas = (0.1, 0.5, 1.0)
eta0 = "random"
N = 1024
seed = 1
n_paths = 10

# Spatial grid and initial profile
L = 10
N_x = 256
x = np.linspace(0, L, N_x, endpoint=False)
u0 = np.exp(-10 * (x - L / 2)**2)
#u0 = np.cos(2* np.pi*x/L)
u_hat0 = np.fft.fft(u0)

# Linear KdV phase
k = 2 * np.pi * np.fft.fftfreq(N_x, d=L / N_x)
m = 1 - k**2 / 6


def profile(clock):
    return np.fft.ifft(np.exp(-1j * k * m * clock) * u_hat0).real


fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharex=True, sharey=True)
fig.subplots_adjust(left=0.066, right=0.987, bottom=0.16, top=0.78, wspace=0.09)

# Repeat the periodic endpoint for display only.
x_plot = np.r_[x, L]
u_det = profile(T)
for ax, sigma in zip(axes, sigmas):
    for j in range(n_paths):
        # Reuse each seed across panels to compare the same Brownian paths.
        ou = Ornstein_Uhlenbeck(T=T, lamb=lamb, sigma=sigma, eta0=eta0,
                                N=N, seed=seed + j)
        _, tau = ou.solve()
        u_noisy = profile(tau[-1])
        ax.plot(x_plot, np.r_[u_noisy, u_noisy[0]], color="C0", alpha=0.5,
                lw=1.15, label=f"Stochastic" if j == 0 else None)

    ax.plot(x_plot, np.r_[u_det, u_det[0]], color="black", lw=1.8,
            label="Deterministic")
    ax.set_title(rf"$\sigma = {sigma:g}$", fontsize=14, pad=9)
    ax.set_xlim(0, L)
    ax.set_xlabel(r"$x$", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.3)

axes[0].set_ylabel(r"$u(T,x)$", fontsize=14)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=12)
plt.show()
